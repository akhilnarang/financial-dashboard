"""Suggest and confirm the other leg of an unpaired self-transfer.

An unpaired self-transfer is a leg that the reconcile report cannot pair. Its
other leg can be on the books under another category. Amount and date alone
are weak evidence, so this module only suggests a candidate. The owner
confirms one, and the confirm makes the candidate a self-transfer.
"""

from itertools import batched
from typing import Literal, NamedTuple

from sqlalchemy import and_, or_, select, text
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from financial_dashboard.db.models import Account, Transaction
from financial_dashboard.schemas.reconcile import TransferPairSuggestion
from financial_dashboard.schemas.transactions import TransactionRead
from financial_dashboard.services.cashflow.buckets import SELF_TRANSFER_SLUG
from financial_dashboard.services.categorization.manual import (
    assign_category_no_commit,
)
from financial_dashboard.services.categorization.rules import is_fd_counterparty
from financial_dashboard.services.reconcile import (
    PAIR_WINDOW,
    SELF_TRANSFER_AMOUNT_TOLERANCE,
    self_transfer_partners,
)
from financial_dashboard.services.transaction_reads import transaction_read
from financial_dashboard.services.txn_merge import _normalized_currency

# SQLite limits the depth of one expression, so the legs go in chunks.
_LEG_CHUNK = 200

PairStatus = Literal["paired", "already_paired", "not_found", "refused"]


class PairResult(NamedTuple):
    """The result of a pair confirm.

    Attributes:
        status: What the confirm did.
        error: Why the confirm did nothing. None on success.
    """

    status: PairStatus
    error: str | None = None


def _fits(leg: TransactionRead, other: TransactionRead) -> bool:
    """Return whether a row can be the other leg of a self-transfer.

    The reconcile report pairs two legs by the same test, so a confirmed pair
    stays paired there.

    Args:
        leg: The self-transfer leg.
        other: A row on a bank account.

    Returns:
        True when the row is on another account, in the opposite direction, in
        the same currency, within the amount tolerance and the pair window. A
        fixed deposit is an investment, so it never fits.
    """
    assert leg.transaction_date is not None and other.transaction_date is not None
    return (
        not is_fd_counterparty(other.counterparty, other.bank)
        and other.account_id != leg.account_id
        and other.direction != leg.direction
        and _normalized_currency(other.currency) == _normalized_currency(leg.currency)
        and abs(other.amount - leg.amount) <= SELF_TRANSFER_AMOUNT_TOLERANCE
        and abs(other.transaction_date - leg.transaction_date) <= PAIR_WINDOW
    )


async def _bank_rows(session: AsyncSession, *where) -> list[TransactionRead]:
    """Load the dated, not voided rows on bank accounts that match a filter.

    Args:
        session: The request session.
        *where: More filters on the transaction.

    Returns:
        The rows as read models.
    """
    txns = await session.scalars(
        select(Transaction)
        .options(selectinload(Transaction.tags))
        .join(Account, Account.id == Transaction.account_id)
        .where(
            Account.type == "bank_account",
            Transaction.transaction_date.is_not(None),
            Transaction.voided.is_not(True),
            *where,
        )
        .order_by(Transaction.transaction_date, Transaction.id)
    )
    return [transaction_read(t) for t in txns]


async def _partners(session: AsyncSession) -> dict[int, int]:
    """Pair the self-transfer legs over all dates as the reconcile report does.

    Args:
        session: The request session.

    Returns:
        The partner of each paired leg, in both directions.
    """
    legs = await _bank_rows(session, Transaction.category == SELF_TRANSFER_SLUG)
    return self_transfer_partners(legs)


async def _orphans(session: AsyncSession) -> list[TransactionRead]:
    """Return the self-transfer legs that the reconcile report cannot pair.

    Args:
        session: The request session.

    Returns:
        The unpaired legs over all dates, oldest first.
    """
    legs = await _bank_rows(session, Transaction.category == SELF_TRANSFER_SLUG)
    partners = self_transfer_partners(legs)
    return [leg for leg in legs if leg.id not in partners]


async def suggest_transfer_pairs(
    session: AsyncSession,
) -> list[TransferPairSuggestion]:
    """List each unpaired self-transfer leg with the rows that can pair it.

    A candidate is a row of another category that passes the pair test of the
    reconcile report. A leg with no candidate is left out. Read only.

    Args:
        session: The request session.

    Returns:
        The legs with at least one candidate, oldest first. The candidates of a
        leg are nearest in date first.
    """
    orphans = await _orphans(session)
    if not orphans:
        return []
    near = [
        and_(
            Transaction.transaction_date.between(
                leg.transaction_date - PAIR_WINDOW, leg.transaction_date + PAIR_WINDOW
            ),
            Transaction.amount.between(
                leg.amount - SELF_TRANSFER_AMOUNT_TOLERANCE,
                leg.amount + SELF_TRANSFER_AMOUNT_TOLERANCE,
            ),
        )
        for leg in orphans
        if leg.transaction_date is not None
    ]
    others: dict[int, TransactionRead] = {}
    for chunk in batched(near, _LEG_CHUNK):
        rows = await _bank_rows(
            session,
            or_(
                Transaction.category.is_(None),
                Transaction.category != SELF_TRANSFER_SLUG,
            ),
            or_(*chunk),
        )
        others.update((row.id, row) for row in rows)
    suggestions = []
    for leg in orphans:
        assert leg.transaction_date is not None
        day = leg.transaction_date
        candidates = sorted(
            (row for row in others.values() if _fits(leg, row)),
            key=lambda row: (abs((row.transaction_date or day) - day), row.id),
        )
        if candidates:
            suggestions.append(TransferPairSuggestion(leg=leg, candidates=candidates))
    return suggestions


async def confirm_transfer_pair(
    session: AsyncSession, leg_id: int, candidate_id: int
) -> PairResult:
    """Make one suggested candidate the other leg of a self-transfer.

    The confirm sets the candidate category to ``self_transfer``. It never
    adds a row. It refuses when the leg or the candidate changed after the
    list: the leg is paired, a row is voided or the candidate no longer fits.
    A repeat of a confirm that succeeded changes nothing. This function
    commits, and it rolls back an open transaction of the session first.

    Args:
        session: The request session.
        leg_id: The id of the unpaired self-transfer leg.
        candidate_id: The id of the chosen candidate.

    Returns:
        ``paired`` after a change, ``already_paired`` for a repeat,
        ``not_found`` when a row does not exist and ``refused`` otherwise.
    """
    # Close the read transaction, then take the write lock first: two
    # confirms for one leg must not both see it unpaired.
    await session.rollback()
    async with session.begin():
        if session.get_bind().dialect.name == "sqlite":
            await session.execute(text("BEGIN IMMEDIATE"))
        return await _confirm_locked(session, leg_id, candidate_id)


async def _confirm_locked(
    session: AsyncSession, leg_id: int, candidate_id: int
) -> PairResult:
    """Check and apply one pair confirm inside the write transaction.

    Args:
        session: The session, in a transaction that holds the write lock.
        leg_id: The id of the unpaired self-transfer leg.
        candidate_id: The id of the chosen candidate.

    Returns:
        The result of the confirm. A refusal changes nothing.
    """
    loaded = {
        row.id: row
        for row in await _bank_rows(session, Transaction.id.in_((leg_id, candidate_id)))
    }
    leg, candidate = loaded.get(leg_id), loaded.get(candidate_id)
    if leg is None or candidate is None or leg_id == candidate_id:
        return PairResult("not_found", "No such pair of bank rows that are not voided.")
    if leg.category != SELF_TRANSFER_SLUG:
        return PairResult("refused", "The leg is not a self-transfer.")
    if not _fits(leg, candidate):
        return PairResult("refused", "The candidate does not fit the leg.")
    partners = await _partners(session)
    if candidate.category == SELF_TRANSFER_SLUG:
        if partners.get(leg_id) == candidate_id:
            return PairResult("already_paired")
        return PairResult("refused", "The candidate is a self-transfer already.")
    if leg_id in partners:
        return PairResult("refused", "The leg is paired already.")
    savepoint = await session.begin_nested()
    assigned = await assign_category_no_commit(
        session, candidate_id, SELF_TRANSFER_SLUG, actor="transfer_pair"
    )
    if not assigned.ok:
        await savepoint.rollback()
        return PairResult("refused", "The self_transfer category does not exist.")
    await session.flush()
    # The report pairs greedily, so another leg can take the candidate. Twin
    # transfers can swap partners, so any partner for the leg is a success.
    if leg_id not in await _partners(session):
        await savepoint.rollback()
        return PairResult("refused", "The candidate pairs with another leg.")
    await savepoint.commit()
    return PairResult("paired")
