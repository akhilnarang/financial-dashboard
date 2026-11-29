"""Confirmed receivable, category and transaction writes for the assistant.

A write runs only after the user taps Yes. The caller holds the SQLite write
lock and commits.
"""

import hashlib
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from typing import NamedTuple

from pydantic import ValidationError
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from financial_dashboard.core.templating import format_inr_exact
from financial_dashboard.db.enums import (
    PersonIdentifierKind,
    ReceivableKind,
    ReceivableRole,
)
from financial_dashboard.db.models import Receivable, Transaction
from financial_dashboard.exceptions import (
    ConflictException,
    UnprocessableEntityException,
)
from financial_dashboard.schemas.receivables import (
    PersonIdentifierCreate,
    ReceivableCreate,
    ReceivableRead,
    ReceivableUpdate,
)
from financial_dashboard.services.assistant.contracts import (
    AddPersonIdentifier,
    CreateCategory,
    CreateReceivable,
    LinkReceivable,
    AssistantWrite,
    MergeTransactions,
    UpdateReceivable,
    VoidTransaction,
)
from financial_dashboard.services.assistant.mutations import MutationRejected
from financial_dashboard.services.categorization.vocabulary import (
    canonicalize_slug,
    create_category,
)
from financial_dashboard.services.duplicate_merge import (
    PairRefused,
    merge_pair_no_commit,
)
from financial_dashboard.services.person_identifiers import (
    identifier_value,
    store_identifier,
)
from financial_dashboard.services.receivables import (
    apply_update,
    attach_link,
    build_receivable,
    linkable_transaction,
    receivable_read,
)
from financial_dashboard.services.transactions import (
    set_transaction_voided_no_commit,
)


class _ReceivableAmount(NamedTuple):
    share: Decimal
    total: Decimal | None


async def _resolve_create_receivable_amount(
    session: AsyncSession, request: CreateReceivable
) -> _ReceivableAmount:
    """Resolve an explicit amount or an equal share of the linked charges.

    Args:
        session: The turn session.
        request: The validated request.

    Returns:
        The share and the total charges, if the request splits them.

    Raises:
        MutationRejected: The amount or a charge is not valid.
    """
    if request.amount is not None:
        try:
            return _ReceivableAmount(Decimal(request.amount), None)
        except InvalidOperation as exc:
            raise MutationRejected("amount must be a decimal number") from exc
    if (split_ways := request.split_ways) is None:
        raise MutationRejected("provide an amount or split_ways")
    kind = ReceivableKind(request.kind)
    total = Decimal("0.00")
    try:
        for transaction_id in dict.fromkeys(request.charge_transaction_ids):
            txn = await linkable_transaction(
                session, transaction_id, kind, ReceivableRole.charge
            )
            total += txn.amount
    except UnprocessableEntityException as exc:
        raise MutationRejected(str(exc.detail)) from exc
    share = (total / split_ways).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    return _ReceivableAmount(share, total)


async def _receivable(session: AsyncSession, receivable_id: int) -> Receivable:
    """Load a receivable fresh from the database, or refuse the write."""
    if (
        receivable := await session.get(
            Receivable, receivable_id, populate_existing=True
        )
    ) is not None:
        return receivable
    raise MutationRejected(f"receivable #{receivable_id} not found")


def _update_payload(request: UpdateReceivable) -> ReceivableUpdate:
    """Turn the non-null fields of an update into a validated patch, or refuse it."""
    if fields := request.model_dump(
        exclude={"name", "receivable_id"}, exclude_none=True
    ):
        return ReceivableUpdate.model_validate(fields)
    raise MutationRejected("name a field to change")


async def _describe_row(session: AsyncSession, transaction_id: int) -> str:
    """Name a row with its direction, amount, counterparty and date, or refuse."""
    if (txn := await session.get(Transaction, transaction_id)) is None:
        raise MutationRejected(f"transaction #{transaction_id} not found")
    currency = txn.currency or "INR"
    amount = (
        format_inr_exact(txn.amount)
        if currency == "INR"
        else f"{txn.amount} {currency}"
    )
    return (
        f"#{txn.id} ({txn.direction} {amount}, "
        f"{(txn.counterparty or 'unknown')[:200]}, {txn.transaction_date})"
    )


async def apply_assistant_write(session: AsyncSession, request: AssistantWrite) -> str:
    """Apply one receivable, category or transaction write. Do not commit.

    Args:
        session: A session that holds the write lock.
        request: The confirmed write.

    Returns:
        The reply text.

    Raises:
        MutationRejected: The write is not valid.
    """
    try:
        return await _apply_assistant_write(session, request)
    except ValidationError as exc:
        raise MutationRejected(exc.errors()[0]["msg"]) from exc
    except (ValueError, PairRefused) as exc:
        raise MutationRejected(str(exc)) from exc
    except (UnprocessableEntityException, ConflictException) as exc:
        raise MutationRejected(str(exc.detail)) from exc
    except IntegrityError as exc:
        raise MutationRejected(
            "a payment row pays one receivable, and a receivable links a row once"
        ) from exc


async def _apply_assistant_write(session: AsyncSession, request: AssistantWrite) -> str:
    """Dispatch the write and return its confirmation text.

    Args:
        session: The session that holds the write lock.
        request: The confirmed write.

    Returns:
        The result of the write.
    """
    match request:
        case CreateReceivable():
            amount, _ = await _resolve_create_receivable_amount(session, request)
            created = await build_receivable(
                session,
                ReceivableCreate(
                    kind=ReceivableKind(request.kind),
                    person=request.person,
                    amount=amount,
                    note=request.note,
                    charge_transaction_ids=(
                        list(dict.fromkeys(request.charge_transaction_ids))
                        if request.split_ways is not None
                        else request.charge_transaction_ids
                    ),
                ),
            )
            await session.flush()
            return f"Created {created.person} #{created.id}."
        case AddPersonIdentifier():
            row = await store_identifier(
                session,
                PersonIdentifierCreate.model_validate(
                    request.model_dump(exclude={"name"})
                ),
            )
            return f"Saved {row.kind} {row.value} for {row.person}."
        case CreateCategory():
            category = await create_category(session, request.slug, request.bucket)
            return f"Created {request.bucket} category {category.slug}."
        case VoidTransaction():
            if not (
                await set_transaction_voided_no_commit(
                    session, request.transaction_id, True
                )
            ).ok:
                raise MutationRejected(
                    f"transaction #{request.transaction_id} not found"
                )
            return f"Voided #{request.transaction_id}."
        case MergeTransactions():
            report = await merge_pair_no_commit(
                session, request.keep_id, request.duplicate_id
            )
            text = f"Merged #{request.duplicate_id} into #{request.keep_id}."
            if report.conflicts:
                text += f" Not merged: {'; '.join(report.conflicts)}."
            return text
        case LinkReceivable():
            receivable = await _receivable(session, request.receivable_id)
            await attach_link(
                session,
                receivable,
                request.transaction_id,
                ReceivableRole(request.role),
            )
        case UpdateReceivable():
            receivable = await _receivable(session, request.receivable_id)
            await apply_update(session, receivable, _update_payload(request))
    await session.flush()
    read = receivable_read(receivable)
    return (
        f"Saved {read.person} #{read.id}: {read.status}, "
        f"outstanding {format_inr_exact(read.outstanding)}."
    )


def _describe(read: ReceivableRead) -> str:
    """Name a receivable with its kind, status and outstanding for a question."""
    return (
        f"{read.person} #{read.id} ({read.kind}, {read.status}, "
        f"outstanding {format_inr_exact(read.outstanding)})"
    )


async def _describe_create_receivable(
    session: AsyncSession, request: CreateReceivable
) -> str:
    """Show the amount and any charges in the confirmation question.

    Args:
        session: The turn session.
        request: The proposed receivable or payable.

    Returns:
        The question.
    """
    who = (
        f"{request.person} owes you"
        if request.kind == "receivable"
        else f"you owe {request.person}"
    )
    amount, total = await _resolve_create_receivable_amount(session, request)
    text = f"Record that {who} {format_inr_exact(amount)}"
    if request.note:
        text += f" for '{request.note}'"
    charges = ", ".join(f"#{i}" for i in dict.fromkeys(request.charge_transaction_ids))
    if total is not None:
        return f"{text} (1/{request.split_ways} of {format_inr_exact(total)}, charges {charges})?"
    if charges:
        text += f", charges {charges}"
    return text + "?"


async def describe_assistant_write(
    session: AsyncSession, request: AssistantWrite
) -> str:
    """Render the confirmation question from stored data and the request.

    Args:
        session: The turn session.
        request: The proposed write. A dry run has validated it.

    Returns:
        The question.

    Raises:
        MutationRejected: A named receivable or row does not exist.
    """
    match request:
        case CreateReceivable():
            return await _describe_create_receivable(session, request)
        case AddPersonIdentifier():
            value = identifier_value(PersonIdentifierKind(request.kind), request.value)
            return f"Save {request.kind} {value} for {request.person}?"
        case CreateCategory():
            return (
                f"Create the {request.bucket} category "
                f"{canonicalize_slug(request.slug)}?"
            )
        case LinkReceivable():
            read = receivable_read(await _receivable(session, request.receivable_id))
            row = await _describe_row(session, request.transaction_id)
            return f"Link {row} to {_describe(read)} as a {request.role}?"
        case UpdateReceivable():
            read = receivable_read(await _receivable(session, request.receivable_id))
            changes = [
                f"amount to {format_inr_exact(value)}"
                if field == "amount"
                else f"{field} to '{value}'"
                for field, value in _update_payload(request)
                .model_dump(exclude_unset=True)
                .items()
            ]
            return f"Change {_describe(read)}: set {', '.join(changes)}?"
        case VoidTransaction():
            row = await _describe_row(session, request.transaction_id)
            return f"Void {row}? It then counts as no money."
        case MergeTransactions():
            keep = await _describe_row(session, request.keep_id)
            dup = await _describe_row(session, request.duplicate_id)
            return f"Merge {dup} into {keep}? #{request.duplicate_id} is deleted."


async def assistant_write_state_hash(
    session: AsyncSession, request: AssistantWrite
) -> str | None:
    """Fingerprint the state that a confirmation of this write relies on.

    For a link or an update, the hash covers the amount, outstanding,
    status, person, note and links of the receivable. For a create, link, void
    or merge, it covers the state of each transaction in the request.
    A change to these values voids the old button.

    Args:
        session: The turn session.
        request: The proposed write.

    Returns:
        The hash, or ``None`` when the receivable no longer exists.
    """
    receivable_id = None
    transaction_ids: tuple[int, ...] = ()
    match request:
        case LinkReceivable():
            receivable_id = request.receivable_id
            transaction_ids = (request.transaction_id,)
        case UpdateReceivable():
            receivable_id = request.receivable_id
        case VoidTransaction():
            transaction_ids = (request.transaction_id,)
        case MergeTransactions():
            transaction_ids = (request.keep_id, request.duplicate_id)
        case CreateReceivable():
            transaction_ids = tuple(dict.fromkeys(request.charge_transaction_ids))
        case AddPersonIdentifier() | CreateCategory():
            pass
    state = [request.model_dump_json()]
    for transaction_id in transaction_ids:
        txn = await session.get(Transaction, transaction_id, populate_existing=True)
        state += map(
            str,
            (
                txn.amount,
                txn.direction,
                txn.currency,
                txn.voided,
                txn.counterparty,
                txn.source,
                txn.reference_number,
                txn.transaction_date,
                txn.account_id,
                txn.note,
                txn.category,
                txn.exclude_from_cashflow,
                txn.attachment_path,
            )
            if txn is not None
            else (None,),
        )
    if receivable_id is not None:
        receivable = await session.get(
            Receivable, receivable_id, populate_existing=True
        )
        if receivable is None:
            return None
        read = receivable_read(receivable)
        state += map(
            str,
            (
                read.outstanding,
                read.amount,
                read.status,
                read.person,
                read.note,
                read.charge_transaction_ids,
                read.payment_transaction_ids,
            ),
        )
    return hashlib.sha256("\x1f".join(state).encode()).hexdigest()
