"""Decide whether a parsed alert opens a ledger row."""

from typing import Literal

DECLINED_DIRECTION = "declined"

# The parser roles that do not open a ledger row: a pre-announcement whose
# settlement is a later message, or a redundant echo of an earlier one.
NOTIFY_ONLY_ROLES = ("provisional", "restatement")

NonLedgerKind = Literal["notify_only", "declined"]


def non_ledger_kind(
    ledger_role: str, direction: str, *, settle_provisional: bool = False
) -> NonLedgerKind | None:
    """Return why a parsed alert must not open a ledger row.

    Every channel and every reparse calls this before the matcher. A declined
    charge moves no money. A provisional or restatement credit announces or
    repeats a payment that another message carries. Both are notify-only. A
    debit with such a role is not gated: it goes on to the matcher.

    Args:
        ledger_role: The parser's ``ledger_role`` for the message.
        direction: The parsed direction: ``debit``, ``credit`` or ``declined``.
        settle_provisional: True when the user settles a provisional credit
            by hand. A restatement stays notify-only.

    Returns:
        ``"declined"`` or ``"notify_only"`` when the alert opens no row. None
        when the alert goes on to the completion step or the matcher.
    """
    if direction == DECLINED_DIRECTION:
        return "declined"
    if (
        ledger_role in NOTIFY_ONLY_ROLES
        and direction == "credit"
        and not (settle_provisional and ledger_role == "provisional")
    ):
        return "notify_only"
    return None
