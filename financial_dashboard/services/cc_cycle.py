"""Shared CC billing-cycle window.

A bill-payment credit belongs to the statement cycle it clears. A payment dated
``D`` clears the bill whose due date is the earliest due date on/after ``D`` —
you pay the bill that is next coming due. So the cycle for a statement due on
``this_due`` is the range ``(prev_due, this_due]``: after the prior bill was due,
up to and including this bill's due date. The latest cycle keeps an open upper
edge so a late payment still counts.

This is expressed as the half-open range ``[prev_due + 1 day, this_due + 1 day)``
so one predicate can place every row. The boundary between two consecutive
statements is a single value derived once (``boundary``), so adjacent cycles
never overlap or leave a gap — even when a due date is unreadable or two
statements share a due date (a duplicate re-send, or an email summary and its
PDF: both share one cycle, and only the newer one is acted on).

Only statements that carry a parseable due date anchor a boundary. A
password-required or parse-error upload has no due date; it must not act as a
cycle edge, or it would strand a payment (and recreate the very bug this fixes).

An earlier version anchored the window on ``created_at`` (the ingestion time, a
proxy for the generation date). A bill paid in the gap between generation and a
late ingestion fell outside its own cycle, so an already-paid statement showed
unpaid and reminded.

Known limitation: ``payment_paid_amount`` is a stored value, recomputed only
when triggered. When a new statement moves an old cycle's upper edge, a LATE
payment that was applied to the old (then-latest) cycle now belongs to the new
one, but the old cycle is not auto-recomputed, so its stored paid amount can go
stale. This only touches a superseded statement's own display. Reminders and
the net-worth snapshot read only the active statement, so they stay correct.
A safe auto-fix needs a "manually paid" marker to avoid reverting a manual Mark
as Paid, so it is deferred.
"""

from datetime import date, datetime, timedelta, timezone
from decimal import InvalidOperation
from typing import NamedTuple

from sqlalchemy import ColumnElement, or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from financial_dashboard.db import StatementUpload, Transaction
from financial_dashboard.services.cc_disambiguation import is_refund_alert
from financial_dashboard.services.statements.cc import (
    parse_cc_amount,
    parse_cc_date,
    reconciliation_from_json,
)


class CycleWindow(NamedTuple):
    """A statement cycle as a half-open date range ``[start, end)``."""

    start: date
    end: date | None  # exclusive upper bound; None = open (latest cycle)


def _due(due_text: str | None) -> date | None:
    if not due_text:
        return None
    try:
        return parse_cc_date(due_text)
    except ValueError, InvalidOperation:
        return None


def _boundary(earlier_due: date | None, later_created: datetime | None) -> date | None:
    """The single date that separates the earlier statement's cycle from the
    later one's. It is the day AFTER the earlier bill was due, so a payment made
    on the earlier due date still clears the earlier bill. When the earlier due
    date is unreadable, fall back to the later statement's ingestion date."""
    if earlier_due is not None:
        return earlier_due + timedelta(days=1)
    if later_created is not None:
        return later_created.date()
    return None


async def cc_cycle_window(
    session: AsyncSession, upload: StatementUpload
) -> CycleWindow:
    """Return ``upload``'s billing-cycle window.

    ``start`` = the boundary with the previous anchor cycle (day after its due
    date), or this statement's ``created_at`` date when there is no earlier
    anchor. ``end`` = the boundary with the next anchor cycle (day after THIS
    due date), or None when this is the latest anchored cycle.

    Neighbours are ordered by DUE DATE, not by ``created_at``: a statement can
    be ingested out of due order (a backfilled old cycle), and its true
    neighbour is the adjacent bill, not the adjacent ingestion. Only anchors (a
    parseable due date) take part; statements that share a due date share
    one window.

    Args:
        session: The database session to read the neighbour statements from.
        upload: The credit card statement whose cycle is wanted.

    Returns:
        The start date and the end date of the cycle. The end is exclusive, and
        None means the cycle is still open.
    """
    created_start = (upload.created_at or datetime.now(timezone.utc)).date()
    this_due = _due(upload.due_date)
    if this_due is None:
        # Not an anchor (e.g. a password-required upload): it owns no due-date
        # cycle. Fall back to the created_at-bounded window so its panel still
        # spans only its own ingestion range, not everything after it.
        later = (
            (
                await session.execute(
                    select(StatementUpload.created_at)
                    .where(
                        StatementUpload.account_id == upload.account_id,
                        StatementUpload.created_at > upload.created_at,
                    )
                    .order_by(StatementUpload.created_at.asc())
                    .limit(1)
                )
            )
            .scalars()
            .first()
        )
        return CycleWindow(
            start=created_start, end=later.date() if later is not None else None
        )

    rows = (
        await session.execute(
            select(
                StatementUpload.id,
                StatementUpload.created_at,
                StatementUpload.due_date,
            ).where(StatementUpload.account_id == upload.account_id)
        )
    ).all()

    anchors: list[tuple[date, int, datetime | None]] = []
    for row in rows:
        due = _due(row.due_date)
        if due is not None:
            anchors.append((due, row.id, row.created_at))
    anchors.sort(key=lambda a: (a[0], a[1]))

    # A statement that shares this due date (a re-send, or an email summary
    # and its PDF) is the same cycle, not a neighbour.
    earlier = [a for a in anchors if a[0] < this_due]
    later = [a for a in anchors if a[0] > this_due]
    prev_due = earlier[-1][0] if earlier else None
    has_next = bool(later)
    next_created = later[0][2] if has_next else None

    # With no earlier bill, a tied group starts at its first ingestion, so a
    # payment between the summary and the later PDF still counts.
    group_created = min(
        (a[2] for a in anchors if a[0] == this_due and a[2] is not None),
        default=upload.created_at,
    )
    start = _boundary(prev_due, group_created) or created_start
    end = _boundary(this_due, next_created) if has_next else None
    return CycleWindow(start=start, end=end)


def transactions_in_cycle(window: CycleWindow) -> ColumnElement[bool]:
    """SQLAlchemy predicate: a Transaction row falls in ``window``.

    A dated row is placed by its ``transaction_date``. A date-less row (unusual;
    digital alerts get a date filled from received_at upstream) is placed by its
    ``created_at``. Both edges are half-open so a row lands in exactly one cycle.

    Args:
        window: The cycle window to test against.

    Returns:
        A SQL expression that is true for each transaction in the window.
    """
    start_dt = datetime.combine(window.start, datetime.min.time(), tzinfo=timezone.utc)
    dated = Transaction.transaction_date >= window.start
    dateless = Transaction.transaction_date.is_(None) & (
        Transaction.created_at >= start_dt
    )
    if window.end is not None:
        end_dt = datetime.combine(window.end, datetime.min.time(), tzinfo=timezone.utc)
        dated = dated & (Transaction.transaction_date < window.end)
        dateless = dateless & (Transaction.created_at < end_dt)
    return dated | dateless


async def cycle_statement_lines(
    session: AsyncSession, upload: StatementUpload
) -> list[dict]:
    """Return the statement lines of the cycle of ``upload``.

    Reads every upload that shares the due date, because an email summary
    carries no reconciliation of its own.

    Args:
        session: The database session to read from.
        upload: The credit card statement whose cycle is wanted.

    Returns:
        The reconciliation entries, matched and missing.
    """
    this_due = _due(upload.due_date)
    siblings = await session.execute(
        select(
            StatementUpload.id,
            StatementUpload.due_date,
            StatementUpload.reconciliation_data,
        ).where(
            StatementUpload.account_id == upload.account_id,
            StatementUpload.reconciliation_data.is_not(None),
        )
    )
    lines: list[dict] = []
    for sibling in siblings:
        if sibling.id == upload.id or (
            this_due is not None and _due(sibling.due_date) == this_due
        ):
            recon = reconciliation_from_json(sibling.reconciliation_data)
            lines += [*recon["matched"], *recon["missing"]]
    return lines


def listed_transaction_ids(lines: list[dict]) -> set[int]:
    """Return the ids of the transactions that statement lines stand for.

    Args:
        lines: The reconciliation entries of a cycle.

    Returns:
        The transaction ids. A line without a transaction gives none.
    """
    return {
        txn_id
        for line in lines
        if (txn_id := line.get("db_txn_id") or line.get("imported_txn_id")) is not None
    }


def _same_shop(name: str | None, other: str | None) -> bool:
    """Say whether one merchant name starts with the other, without spaces.

    A statement prints ``SAMPLE STOREMUMBAI`` for the ``SAMPLE STORE`` of an
    alert. A name of one or two characters is a bad parse and matches nothing.
    """
    short, long = sorted(
        ("".join(filter(str.isalnum, text or "")).casefold() for text in (name, other)),
        key=len,
    )
    return len(short) > 2 and long.startswith(short)


async def refunds_of_billed_charges(
    session: AsyncSession, upload: StatementUpload
) -> list[Transaction]:
    """Return the refunds that lower the amount due of ``upload``.

    A refund that arrives after the bill closes pays part of the bill when its
    charge is on the bill. The bank does not say which charge a refund
    belongs to, so a refund counts only when a billed charge of the merchant
    can hold it and no charge that waits for the next bill can. The refunds
    that one charge holds do not add up to more than the charge. A refund
    dated before the bill closed that the bill does not list reversed a charge
    that never posted. Charges on older bills are not looked at.

    Args:
        session: The database session to read from.
        upload: The credit card statement.

    Returns:
        The refund rows in date order.
    """
    lines = await cycle_statement_lines(session, upload)
    billed = [line for line in lines if line.get("direction") == "debit"]
    if not billed:
        return []
    closed = max(parse_cc_date(line["date"]) for line in lines)
    rows = await session.scalars(
        select(Transaction)
        .where(
            Transaction.account_id == upload.account_id,
            Transaction.currency == "INR",
            Transaction.voided.is_(False),
            # A charge from before the close can post on the next bill.
            or_(
                Transaction.direction == "debit", Transaction.transaction_date > closed
            ),
            transactions_in_cycle(await cc_cycle_window(session, upload)),
            Transaction.id.not_in(listed_transaction_ids(lines)),
        )
        # A charge comes before a refund of the same day.
        .order_by(
            Transaction.transaction_date, Transaction.direction.desc(), Transaction.id
        )
    )
    left = [parse_cc_amount(line["amount"]) for line in billed]
    unbilled: list[Transaction] = []
    refunds: list[Transaction] = []
    for row in rows:
        if row.direction == "debit":
            unbilled.append(row)
            continue
        if not is_refund_alert(row.email_type) or any(
            charge.amount >= row.amount
            and _same_shop(charge.counterparty, row.counterparty)
            for charge in unbilled
        ):
            continue
        for index, line in enumerate(billed):
            if left[index] >= row.amount and _same_shop(
                line["narration"], row.counterparty
            ):
                left[index] -= row.amount
                refunds.append(row)
                break
    return refunds
