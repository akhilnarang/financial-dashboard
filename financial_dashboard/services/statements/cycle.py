"""Rules for one CC statement cycle: its parsed facts and its single row."""

from decimal import Decimal, InvalidOperation

from financial_dashboard.db import StatementUpload
from financial_dashboard.services.statements.cc import parse_cc_amount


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
    new one. The caller must then start tracking again.

    Args:
        upload: The statement to update.
        due_date: The parsed due date text.
        total_amount_due: The parsed total due text.
    """
    total_changed = _total_value(upload.total_amount_due) != _total_value(
        total_amount_due
    )
    upload.due_date = due_date
    upload.total_amount_due = total_amount_due
    if total_changed:
        upload.payment_status = None
        upload.payment_paid_amount = Decimal(0)
        upload.payment_paid_at = None
        upload.payment_sent_offsets = "[]"
        upload.payment_last_reminded_at = None
