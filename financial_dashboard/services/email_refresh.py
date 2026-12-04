"""Decide how an email reparse may change the row that the email owns."""

import json

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from financial_dashboard.db import (
    BankStatementUpload,
    ReceivableLink,
    StatementUpload,
    Transaction,
)
from financial_dashboard.exceptions import ConflictException
from financial_dashboard.services.categorization.engine import (
    requeue_after_enrichment,
)
from financial_dashboard.services.categorization.self_transfer import (
    apply_reference_self_transfer_rule,
)
from financial_dashboard.services.cc_disambiguation import (
    should_auto_reconcile_statement,
)
from financial_dashboard.services.receivables import payment_state, sync_statuses
from financial_dashboard.services.reminders import resync_tracked_cc_payment_state
from financial_dashboard.services.txn_merge import (
    EnrichmentDiff,
    _alias_must_not_replace,
    compute_enrichment_diff,
    sync_counterparty_source,
)

# These columns describe how the stored row was made. A refresh sets them
# from the values it writes, not from the parser output.
_ROW_DESCRIPTION_FIELDS = (
    "transaction_time_is_received_time",
    "identifies_by",
    "counterparty_source",
)
_EMAIL_ONLY_SOURCES = (None, "email")
# A change to one of these fields changes what a card payment pays.
_CARD_PAYMENT_FIELDS = frozenset(
    {"amount", "currency", "direction", "email_type", "transaction_date"}
)
# A change to one of these fields changes what a receivable payment pays.
_RECEIVABLE_FIELDS = frozenset({"amount", "currency"})


async def _named_by_statement(session: AsyncSession, txn_id: int) -> bool:
    """Return whether a stored statement reconciliation names the row.

    A statement match writes its amount, name and holder onto the row. The
    match is recorded only in the statement's reconciliation data.
    """
    for model in (StatementUpload, BankStatementUpload):
        uploads = await session.scalars(
            select(model.reconciliation_data).where(
                model.reconciliation_data.contains(str(txn_id))
            )
        )
        for data in uploads:
            recon = json.loads(data or "{}")
            for entry in recon.get("matched", []) + recon.get("missing", []):
                if txn_id in (entry.get("db_txn_id"), entry.get("imported_txn_id")):
                    return True
    return False


async def protection_reasons(session: AsyncSession, txn: Transaction) -> list[str]:
    """Return why a reparse must not overwrite the row that the email owns.

    An empty list means the email is still the row's only source of truth.
    A reparse then writes the new parse over the row.

    Args:
        session: Open session.
        txn: The row that the reparsed email owns.

    Returns:
        Each reason that protects the row: ``manual_amount``,
        ``statement_link``, ``statement_match``, ``other_source``,
        ``attachment`` or ``receivable_link``. At most four reasons are
        returned.
    """
    reasons = []
    if txn.amount_source == "manual":
        reasons.append("manual_amount")
    if txn.statement_upload_id is not None or txn.bank_statement_upload_id is not None:
        reasons.append("statement_link")
    elif await _named_by_statement(session, txn.id):
        reasons.append("statement_match")
    if txn.source not in _EMAIL_ONLY_SOURCES or txn.sms_message_id is not None:
        reasons.append("other_source")
    # A screenshot attach writes its time, reference and name, and keeps the
    # source.
    if txn.attachment_path is not None:
        reasons.append("attachment")
    if await session.scalar(
        select(ReceivableLink.id).where(ReceivableLink.transaction_id == txn.id)
    ):
        reasons.append("receivable_link")
    return reasons[:4]


def email_fill_diff(existing: Transaction, txn_data: dict) -> EnrichmentDiff:
    """Project the changes when the email's parse only fills the row.

    The parse fills empty fields. A name that a bank states also replaces a
    user label. No other stored value changes.

    Args:
        existing: The row that the email owns.
        txn_data: Normalized transaction fields from the parser.

    Returns:
        The filled and overwritten fields.
    """
    return compute_enrichment_diff(existing, txn_data, "sms")


def email_overwrite_diff(existing: Transaction, txn_data: dict) -> EnrichmentDiff:
    """Project the changes when the email's parse overwrites the row.

    Every non-empty parser value replaces the stored one. A user label still
    does not replace a name that a bank stated.

    Args:
        existing: The row that the email owns.
        txn_data: Normalized transaction fields from the parser.

    Returns:
        The filled and overwritten fields.
    """
    filled: dict[str, object] = {}
    overwritten: dict[str, tuple[object, object]] = {}
    for key, value in txn_data.items():
        if value is None or key in _ROW_DESCRIPTION_FIELDS:
            continue
        old = getattr(existing, key)
        if (
            key == "counterparty"
            and old is not None
            and _alias_must_not_replace(existing, txn_data)
        ):
            continue
        if old is None:
            filled[key] = value
        elif old != value:
            overwritten[key] = (old, value)
    return EnrichmentDiff(filled=filled, overwritten=overwritten)


async def refresh_from_email(
    session: AsyncSession, existing: Transaction, txn_data: dict, *, overwrite: bool
) -> EnrichmentDiff:
    """Apply the email's parse to the row that the email owns.

    The source and the links of the row stay. A changed card payment
    re-derives the paid sum of its open statement. A changed receivable
    payment settles or reopens its receivable.

    Args:
        session: Open session. The caller owns the transaction.
        existing: The row that the email owns.
        txn_data: Normalized transaction fields from the parser.
        overwrite: True to write every parser value over the row. False to
            fill only the empty fields.

    Returns:
        The fields that changed.

    Raises:
        ConflictException: The parse changes the direction of a receivable
            row, or moves it out of INR.
    """
    was_card_payment = should_auto_reconcile_statement(existing)
    diff = (
        email_overwrite_diff(existing, txn_data)
        if overwrite
        else email_fill_diff(existing, txn_data)
    )
    changes_payment_kind = "direction" in diff.changed_fields or (
        "currency" in diff.changed_fields and txn_data["currency"] != "INR"
    )
    if changes_payment_kind and await session.scalar(
        select(ReceivableLink.id).where(ReceivableLink.transaction_id == existing.id)
    ):
        raise ConflictException(
            detail="A row linked to a receivable keeps its direction and stays in INR"
        )
    was_paid_in_full = await payment_state(session, [existing.id])
    for key, value in diff.filled.items():
        setattr(existing, key, value)
    for key, (_old, value) in diff.overwritten.items():
        setattr(existing, key, value)
    changed = set(diff.changed_fields)
    if {"amount", "currency"} & changed:
        existing.amount_source = "bank"
    if "transaction_time" in changed:
        existing.transaction_time_is_received_time = bool(
            txn_data.get("transaction_time_is_received_time")
        )
    sync_counterparty_source(existing, txn_data)
    await session.flush()
    if _RECEIVABLE_FIELDS & changed:
        await sync_statuses(session, was_paid_in_full)
    await apply_reference_self_transfer_rule(session, existing)
    await requeue_after_enrichment(session, existing)
    if (
        existing.account_id is not None
        and (was_card_payment or should_auto_reconcile_statement(existing))
        and _CARD_PAYMENT_FIELDS & changed
        and (
            upload := await session.scalar(
                select(StatementUpload)
                .where(
                    StatementUpload.account_id == existing.account_id,
                    StatementUpload.is_active.is_(True),
                )
                .order_by(StatementUpload.id.desc())
                .limit(1)
            )
        )
        is not None
    ):
        await resync_tracked_cc_payment_state(session, upload)
    return diff
