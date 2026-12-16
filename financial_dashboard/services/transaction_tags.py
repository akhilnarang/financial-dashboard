"""Tag management for transactions."""

import re
from typing import NamedTuple, cast

from sqlalchemy import CursorResult, delete, select, update
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload
from sqlalchemy.orm.base import instance_state

from financial_dashboard.db import Transaction, TransactionTag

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


async def set_transaction_tags(
    session: AsyncSession, txn_id: int, raw_tags: list[str]
) -> TagResult:
    """Replace the tags on one transaction.

    Args:
        session: The open database session.
        txn_id: The transaction id.
        raw_tags: Tags to store. Blank strings are ignored.

    Returns:
        The result with the sorted tags, or a missing result when no transaction
        has this id.
    """
    desired = {
        normalize_tag(raw) for raw in raw_tags if raw is not None and raw.strip()
    }
    transaction = await session.scalar(
        select(Transaction)
        .options(selectinload(Transaction.tags))
        .where(Transaction.id == txn_id)
    )
    if transaction is None:
        return TagResult(found=False, tags=[])
    current = {tag.tag: tag for tag in transaction.tags}
    for name, tag in current.items():
        if name not in desired:
            transaction.tags.remove(tag)
    transaction.tags.extend(
        TransactionTag(tag=name) for name in sorted(desired - current.keys())
    )
    await session.commit()
    return TagResult(found=True, tags=sorted(desired))


def _expire_loaded_tags(session: AsyncSession, txn_ids: set[int] | list[int]) -> None:
    """Expire cached tags on loaded transactions after a bulk tag change.

    Args:
        session: The open database session.
        txn_ids: Transaction ids whose tag state changed.
    """
    changing = set(txn_ids)
    for obj in session.identity_map.values():
        if (identity := instance_state(obj).identity) is None:
            continue
        if isinstance(obj, Transaction) and identity[0] in changing:
            session.expire(obj, ["tags"])


async def bulk_add_tag(
    session: AsyncSession, txn_ids: list[int], raw_tag: str
) -> BulkTagResult:
    """Add one tag to many transactions.

    Args:
        session: The open database session.
        txn_ids: The transaction ids. Duplicates are ignored.
        raw_tag: The tag to add.

    Returns:
        The normalized tag and the number of inserted tag rows.
    """
    tag = normalize_tag(raw_tag)
    wanted = set(txn_ids)
    if not wanted:
        return BulkTagResult(tag=tag, updated_count=0)
    existing_transactions = set(
        (
            await session.scalars(
                select(Transaction.id).where(Transaction.id.in_(wanted))
            )
        ).all()
    )
    inserted = 0
    if existing_transactions:
        result = await session.execute(
            sqlite_insert(TransactionTag)
            .values(
                [
                    {"transaction_id": txn_id, "tag": tag}
                    for txn_id in sorted(existing_transactions)
                ]
            )
            .on_conflict_do_nothing(index_elements=["transaction_id", "tag"])
        )
        if isinstance(result, CursorResult):
            inserted = result.rowcount or 0
    await session.commit()
    _expire_loaded_tags(session, existing_transactions)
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
    deleted = 0
    if wanted:
        result = await session.execute(
            delete(TransactionTag).where(
                TransactionTag.transaction_id.in_(wanted),
                TransactionTag.tag == tag,
            )
        )
        if isinstance(result, CursorResult):
            deleted = result.rowcount or 0
    await session.commit()
    _expire_loaded_tags(session, wanted)
    return BulkTagResult(tag=tag, updated_count=deleted)


async def move_tags(
    session: AsyncSession, old_id: int, new_id: int | None
) -> dict[str, int]:
    """Move the tags of ``old_id`` to ``new_id`` and drop the collisions.

    Args:
        session: The open database session.
        old_id: The transaction that goes away.
        new_id: The transaction that stays, or None for a plain delete.

    Returns:
        The changed tag row counts.
    """
    if new_id is None:
        result = await session.execute(
            delete(TransactionTag).where(TransactionTag.transaction_id == old_id)
        )
        if count := cast(CursorResult, result).rowcount:
            return {"transaction_tags": count}
        return {}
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
