"""Tag management for transactions."""

import re
from typing import NamedTuple, cast

from sqlalchemy import CursorResult, delete, func, literal, select, update
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm.base import instance_state

from financial_dashboard.db import Transaction, TransactionTag

MAX_TAGS_PER_TRANSACTION = 50
_TAG_PATTERN = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}$")
_WHITESPACE = re.compile(r"\s+")


class TagResult(NamedTuple):
    """The result of setting one transaction's tags.

    Attributes:
        found: True when the transaction exists.
        tags: The sorted tags after the update.
    """

    found: bool
    tags: list[str]


class BulkTagResult(NamedTuple):
    """The result of one bulk tag change.

    Attributes:
        tag: The normalized tag.
        updated_count: The number of changed tag rows.
    """

    tag: str
    updated_count: int


def clean_tag_query(raw: str | None) -> str | None:
    """Normalize a tag filter value without rejecting invalid tags.

    Args:
        raw: A tag filter value, optionally with leading ``#`` and any case.

    Returns:
        The canonical tag, or None when the value is empty.
    """
    if raw is None:
        return None
    cleaned = _WHITESPACE.sub("-", raw.strip().removeprefix("#").strip().lower())
    return cleaned or None


def normalize_tag(raw: str) -> str:
    """Return the canonical form of a tag.

    Args:
        raw: A tag, optionally with leading ``#`` and any case.

    Returns:
        The normalized tag.

    Raises:
        ValueError: The tag is empty or invalid.
    """
    normalized = clean_tag_query(raw)
    if normalized is None or not _TAG_PATTERN.fullmatch(normalized):
        raise ValueError(f"Invalid tag {raw!r}")
    return normalized


async def _add_tag(session: AsyncSession, txn_ids: set[int], tag: str) -> int:
    """Add ``tag`` to each of ``txn_ids`` that exists and does not carry it.

    A transaction that already has ``MAX_TAGS_PER_TRANSACTION`` tags gets no
    new tag. One statement reads the transactions and writes the tag rows. Thus a
    transaction that a concurrent merge or delete removed gets no tag row, and
    a tag that a concurrent save wrote is not written twice.

    Args:
        session: The open database session.
        txn_ids: The transaction ids.
        tag: The normalized tag.

    Returns:
        The number of inserted tag rows.
    """
    result = await session.execute(
        sqlite_insert(TransactionTag)
        .from_select(
            ["transaction_id", "tag"],
            select(Transaction.id, literal(tag)).where(
                Transaction.id.in_(txn_ids),
                select(func.count())
                .where(TransactionTag.transaction_id == Transaction.id)
                .scalar_subquery()
                < MAX_TAGS_PER_TRANSACTION,
            ),
        )
        .on_conflict_do_nothing(index_elements=["transaction_id", "tag"])
    )
    return cast(CursorResult, result).rowcount


def _expire_loaded_tags(session: AsyncSession, txn_ids: set[int]) -> None:
    """Expire the loaded tags of transactions after a tag write in plain SQL.

    A stale list shows old tags. The ORM delete of a merged row would also
    delete the tags in its stale list, and those tags are on the keeper now.

    Args:
        session: The open database session.
        txn_ids: Transaction ids whose tag state changed.
    """
    for obj in session.identity_map.values():
        if (identity := instance_state(obj).identity) is None:
            continue
        if isinstance(obj, Transaction) and identity[0] in txn_ids:
            session.expire(obj, ["tags"])


async def set_transaction_tags(
    session: AsyncSession, txn_id: int, raw_tags: list[str]
) -> TagResult:
    """Replace the tags on one transaction.

    A repeated or concurrent save of the same list changes nothing.

    Args:
        session: The open database session.
        txn_id: The transaction id.
        raw_tags: Tags to store. Blank strings are ignored.

    Returns:
        The result with the sorted tags, or a missing result when no transaction
        has this id.

    Raises:
        ValueError: A tag is invalid, or there are too many tags.
    """
    desired = sorted({normalize_tag(raw) for raw in raw_tags if raw.strip()})
    if len(desired) > MAX_TAGS_PER_TRANSACTION:
        raise ValueError(f"At most {MAX_TAGS_PER_TRANSACTION} tags per transaction")
    # Delete first, so that the old tags do not use up the tag limit.
    await session.execute(
        delete(TransactionTag).where(
            TransactionTag.transaction_id == txn_id,
            TransactionTag.tag.not_in(desired),
        )
    )
    for tag in desired:
        await _add_tag(session, {txn_id}, tag)
    found = (
        await session.scalar(select(Transaction.id).where(Transaction.id == txn_id))
    ) is not None
    await session.commit()
    _expire_loaded_tags(session, {txn_id})
    return TagResult(found=found, tags=desired if found else [])


async def bulk_add_tag(
    session: AsyncSession, txn_ids: list[int], raw_tag: str
) -> BulkTagResult:
    """Add one tag to many transactions.

    Args:
        session: The open database session.
        txn_ids: The transaction ids. Duplicates and unknown ids are ignored.
        raw_tag: The tag to add.

    Returns:
        The normalized tag and the number of inserted tag rows.
    """
    tag = normalize_tag(raw_tag)
    wanted = set(txn_ids)
    inserted = await _add_tag(session, wanted, tag)
    await session.commit()
    _expire_loaded_tags(session, wanted)
    return BulkTagResult(tag=tag, updated_count=inserted)


async def bulk_remove_tag(
    session: AsyncSession, txn_ids: list[int], raw_tag: str
) -> BulkTagResult:
    """Remove one tag from many transactions.

    Args:
        session: The open database session.
        txn_ids: The transaction ids. Duplicates are ignored.
        raw_tag: The tag to remove.

    Returns:
        The normalized tag and the number of deleted tag rows.
    """
    tag = normalize_tag(raw_tag)
    wanted = set(txn_ids)
    result = await session.execute(
        delete(TransactionTag).where(
            TransactionTag.transaction_id.in_(wanted), TransactionTag.tag == tag
        )
    )
    await session.commit()
    _expire_loaded_tags(session, wanted)
    return BulkTagResult(tag=tag, updated_count=cast(CursorResult, result).rowcount)


async def move_tags(session: AsyncSession, old_id: int, new_id: int) -> dict[str, int]:
    """Move the tags of ``old_id`` to ``new_id`` and drop the collisions.

    The keeper gets at most ``MAX_TAGS_PER_TRANSACTION`` tags. The move drops
    the tags of ``old_id`` that do not fit, last in sort order first.

    Args:
        session: The open database session.
        old_id: The transaction that goes away.
        new_id: The transaction that stays.

    Returns:
        The changed tag row counts.
    """
    await session.flush()
    kept_tags = (
        await session.scalars(
            select(TransactionTag.tag).where(TransactionTag.transaction_id == new_id)
        )
    ).all()
    moved: dict[str, int] = {}
    if kept_tags:
        dropped = await session.execute(
            delete(TransactionTag).where(
                TransactionTag.transaction_id == old_id,
                TransactionTag.tag.in_(kept_tags),
            )
        )
        if count := cast(CursorResult, dropped).rowcount:
            moved["transaction_tags.dropped"] = count
    free_slots = max(0, MAX_TAGS_PER_TRANSACTION - len(kept_tags))
    overflow = (
        await session.scalars(
            select(TransactionTag.tag)
            .where(TransactionTag.transaction_id == old_id)
            .order_by(TransactionTag.tag)
            .offset(free_slots)
        )
    ).all()
    if overflow:
        await session.execute(
            delete(TransactionTag).where(
                TransactionTag.transaction_id == old_id,
                TransactionTag.tag.in_(overflow),
            )
        )
        moved["transaction_tags.over_limit"] = len(overflow)
    result = await session.execute(
        update(TransactionTag)
        .where(TransactionTag.transaction_id == old_id)
        .values(transaction_id=new_id)
    )
    if count := cast(CursorResult, result).rowcount:
        moved["transaction_tags"] = count
    _expire_loaded_tags(session, {old_id, new_id})
    return moved


async def list_all_tags(session: AsyncSession) -> list[str]:
    """Return every distinct tag in sorted order.

    Args:
        session: The open database session.

    Returns:
        The distinct tags in alphabetical order.
    """
    return list(
        await session.scalars(
            select(TransactionTag.tag).distinct().order_by(TransactionTag.tag)
        )
    )
