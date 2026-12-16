"""Stable fingerprints for enrichment retries and delayed assistant writes.

Enrichment compares classifier inputs before requeuing unresolved LLM results;
the sweep also retries them after vocabulary changes.
"""

import hashlib
import json
from decimal import Decimal
from typing import TypedDict

from financial_dashboard.db.models import Transaction
from financial_dashboard.services.categorization.normalize import (
    normalize_counterparty,
    normalize_text,
)


class InputPayload(TypedDict):
    raw_description: str
    counterparty: str
    direction: str | None
    amount: str
    currency: str
    channel: str
    bank: str
    email_type: str
    account_type: str


def build_input_payload(txn: Transaction, account_type: str | None) -> InputPayload:
    """Collect the fields that decide the category of a transaction.

    The hash of this payload tells if a stored category is still based on the
    current data. The text fields are normalized, so a cosmetic change does not
    change the hash.

    Args:
        txn: The transaction.
        account_type: The type of its account, or None.

    Returns:
        The classifier input fields.
    """
    return {
        "raw_description": normalize_text(txn.raw_description),
        "counterparty": normalize_counterparty(txn.counterparty),
        "direction": txn.direction,
        "amount": str(txn.amount),
        "currency": txn.currency or "INR",
        "channel": txn.channel or "",
        "bank": txn.bank,
        "email_type": txn.email_type,
        "account_type": account_type or "",
    }


def compute_input_hash(payload: InputPayload) -> str:
    """Hash a classifier input payload.

    Args:
        payload: The payload from ``build_input_payload``.

    Returns:
        The SHA-256 hex digest of the payload in a stable JSON form.
    """
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def build_confirmation_payload(
    txn: Transaction, account_type: str | None
) -> dict[str, object]:
    """Build the state fingerprint for delayed assistant writes and confirmations.

    Confirmation state includes both the mutable fields a pending action may
    change, transaction context, and the classifier input hash. Model responses
    and later affirmative replies must fail closed after an intervening edit.

    Args:
        txn: The transaction.
        account_type: The type of its account, or None.

    Returns:
        The fields whose change must make a pending confirmation stale.
    """
    input_state = build_input_payload(txn, account_type)
    # SQLite restores Numeric scale on reload; 50 and 50.00 are the same money.
    input_state["amount"] = str(Decimal(input_state["amount"]).normalize())
    return {
        "category": txn.category,
        "note": txn.note,
        "exclude_from_cashflow": txn.exclude_from_cashflow,
        "voided": txn.voided,
        "transaction_date": txn.transaction_date,
        "account_id": txn.account_id,
        "card_id": txn.card_id,
        "reference_number": txn.reference_number,
        "category_input_hash": txn.category_input_hash,
        "input_state": input_state,
    }


def compute_confirmation_hash(payload: dict[str, object]) -> str:
    """Hash a confirmation payload.

    Args:
        payload: The payload from ``build_confirmation_payload``.

    Returns:
        The SHA-256 hex digest of the payload in a stable JSON form.
    """
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def compute_transaction_confirmation_hash(
    txn: Transaction, account_type: str | None
) -> str:
    """Fingerprint the state of a transaction for a pending confirmation.

    Args:
        txn: The transaction.
        account_type: The type of its account, or None.

    Returns:
        The hash. It changes when a field that a confirmation depends on
        changes.
    """
    return compute_confirmation_hash(build_confirmation_payload(txn, account_type))
