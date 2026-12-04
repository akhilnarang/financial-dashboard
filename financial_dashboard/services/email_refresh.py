"""Decide how an email reparse may change the row that the email owns."""

import json

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from financial_dashboard.db import BankStatementUpload, StatementUpload, Transaction
from financial_dashboard.services.categorization.engine import (
    requeue_after_enrichment,
)
from financial_dashboard.services.categorization.self_transfer import (
    apply_reference_self_transfer_rule,
)
from financial_dashboard.services.txn_merge import (
    EnrichmentDiff,
    _alias_must_not_replace,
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
        ``statement_link``, ``statement_match`` or ``other_source``.
    """
    reasons = []
    if txn.amount_source == "manual":
        reasons.append("manual_amount")
    if txn.statement_upload_id is not None or txn.bank_statement_upload_id is not None:
        reasons.append("statement_link")
    elif await _named_by_statement(session, txn.id):
        reasons.append("statement_match")
    if txn.source not in _EMAIL_ONLY_SOURCES:
        reasons.append("other_source")
    return reasons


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


async def overwrite_from_email(
    session: AsyncSession, existing: Transaction, txn_data: dict
) -> EnrichmentDiff:
    """Write the email's parse over the row that the email owns.

    Args:
        session: Open session. The caller owns the transaction.
        existing: The row that the email owns.
        txn_data: Normalized transaction fields from the parser.

    Returns:
        The fields that changed.
    """
    diff = email_overwrite_diff(existing, txn_data)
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
    await apply_reference_self_transfer_rule(session, existing)
    await requeue_after_enrichment(session, existing)
    return diff
