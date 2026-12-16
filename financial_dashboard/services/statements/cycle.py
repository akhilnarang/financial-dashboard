"""Rules for one CC statement cycle: its parsed facts and its single row."""

from datetime import date
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import NamedTuple

from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from financial_dashboard.core.dates import parse_statement_date
from financial_dashboard.db import StatementUpload, Transaction


class CycleRow(NamedTuple):
    """The statement row that takes a parse, and a PDF path it dropped."""

    upload: StatementUpload
    replaced_path: str | None


def parse_cc_amount(amount_str: str) -> Decimal:
    """Convert cc-parser amount string '25,000.00' to Decimal.

    Args:
        amount_str: The amount text, which can have thousands separators.

    Returns:
        The amount.

    Raises:
        decimal.InvalidOperation: The text is not a number.
    """
    return Decimal(amount_str.replace(",", ""))


def parse_cc_date(date_str: str) -> date:
    """Convert cc-parser date 'DD/MM/YYYY' to date object.

    Args:
        date_str: The date text.

    Returns:
        The date.
    """
    return parse_statement_date(date_str)


def _due_value(text: str | None) -> date | str | None:
    """Return a due date as a date, or as text when it does not parse."""
    if not text:
        return None
    try:
        return parse_cc_date(text)
    except ValueError, OverflowError:
        return text


def _total_value(text: str | None) -> Decimal | str | None:
    """Return a total due as an amount, or as text when it does not parse."""
    if not text:
        return None
    try:
        return parse_cc_amount(text)
    except InvalidOperation:
        return text


def apply_statement_facts(
    upload: StatementUpload, due_date: str | None, total_amount_due: str | None
) -> None:
    """Write a new parse's due date and total onto a CC statement.

    The totals are compared as amounts, not as text, so a change of format
    only keeps the payment state. A real change of the total clears the
    payment state, so a "Mark as Paid" for the old total does not hide the
    new one. The caller must then start tracking again. A real change of
    the due date keeps the payment state but clears the sent reminders, so
    the reminders for the new date are sent.

    Args:
        upload: The statement to update.
        due_date: The parsed due date text.
        total_amount_due: The parsed total due text.
    """
    due_changed = _due_value(upload.due_date) != _due_value(due_date)
    total_changed = _total_value(upload.total_amount_due) != _total_value(
        total_amount_due
    )
    upload.due_date = due_date
    upload.total_amount_due = total_amount_due
    if due_changed:
        upload.payment_sent_offsets = "[]"
        upload.payment_last_reminded_at = None
    if total_changed:
        upload.payment_status = None
        upload.payment_paid_amount = Decimal(0)
        upload.payment_paid_at = None
        upload.payment_sent_offsets = "[]"
        upload.payment_last_reminded_at = None


async def find_cycle_upload(
    session: AsyncSession,
    account_id: int,
    due_date: str | None,
    *,
    exclude_id: int | None = None,
) -> StatementUpload | None:
    """Find the statement row that already holds a billing cycle.

    A cycle is one account and one due date. The dates are compared as
    dates, so "05/05/2026" and "5/5/2026" are one cycle. Only a real date
    identifies a cycle. SBI prints "NO PAYMENT REQUIRED" on every zero-due
    statement, so that text identifies no cycle. Call this in the
    transaction that writes the row. A check after the flush of a new row
    holds the write lock, so two ingests of one statement cannot both pass.

    Args:
        session: The session that writes the new row.
        account_id: The card account.
        due_date: The parsed due date text.
        exclude_id: The new row itself, when it is already flushed.

    Returns:
        The oldest other row with the same due date, or None.
    """
    if not due_date:
        return None
    try:
        due = parse_cc_date(due_date)
    except ValueError, OverflowError:
        return None
    query = (
        select(StatementUpload)
        .where(StatementUpload.account_id == account_id)
        .order_by(StatementUpload.id)
    )
    if exclude_id is not None:
        query = query.where(StatementUpload.id != exclude_id)
    for upload in (await session.execute(query)).scalars():
        try:
            if upload.due_date and parse_cc_date(upload.due_date) == due:
                return upload
        except ValueError, OverflowError:
            continue
    return None


async def hand_to_cycle_holder(
    session: AsyncSession, upload: StatementUpload, due_date: str | None
) -> CycleRow:
    """Give a first parse of an upload to the row that already holds its cycle.

    An upload with no due date yet, such as a password-locked one, can be a
    re-send of a cycle that another row holds. That row takes the
    transactions linked to this upload, and this upload is deleted, so one
    cycle keeps one row. The holder keeps its own PDF when that file exists,
    else it takes this upload's PDF.

    Args:
        session: The session that writes the parse.
        upload: The upload that was parsed.
        due_date: The parsed due date text.

    Returns:
        The row to write the parse to, and the PDF path that no row uses now.
    """
    if (
        upload.due_date is not None
        or (
            holder := await find_cycle_upload(
                session, upload.account_id, due_date, exclude_id=upload.id
            )
        )
        is None
    ):
        return CycleRow(upload, None)
    await session.execute(
        update(Transaction)
        .where(Transaction.statement_upload_id == upload.id)
        .values(statement_upload_id=holder.id)
    )
    await session.delete(upload)
    if holder.file_path and Path(holder.file_path).is_file():
        return CycleRow(holder, upload.file_path)
    replaced_path = holder.file_path
    holder.filename = upload.filename
    holder.file_path = upload.file_path
    holder.source_kind = "pdf"
    return CycleRow(holder, replaced_path)
