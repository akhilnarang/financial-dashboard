"""Bank account statement PDF parsing and reconciliation.

Parallel to statements.py (which handles CC statements). Provides:

- parse_bank_statement(): parses a bank account statement PDF using
  bank-statement-parser's extract_raw_pdf + get_parser(bank).

- reconcile_bank_statement(): matches statement transactions against
  existing DB transactions by (date, amount, direction) with ±1-day
  tolerance and optional reference_number matching.

- enrich_matched_transactions(): writes the statement counterparty and
  narration back to matched DB transactions.

- process_bank_statement_email(): end-to-end pipeline called by the
  fetcher fallback chain when CC statement processing returns None.

Inline imports (from financial_dashboard.db, financial_dashboard.linker)
are used inside async functions to avoid circular import issues.
"""

import asyncio
from collections import Counter
import json
import logging
import re
import tempfile
from datetime import date as date_type, timedelta
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

from sqlalchemy import select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

if TYPE_CHECKING:
    from bank_statement_parser.models import BankTransaction, ParsedBankStatement
from financial_dashboard.core.references import payment_references_differ
from financial_dashboard.db import (
    Account,
    BankStatementUpload,
    Card,
    Transaction,
    async_session,
)

from financial_dashboard.config import get_fernet
from financial_dashboard.core.dates import parse_statement_date
from financial_dashboard.core.masks import mask_last4
from financial_dashboard.core.uploads import safe_upload_filename, save_statement_pdf
from financial_dashboard.integrations.parsers import parse_bank_statement_pdf
from financial_dashboard.services.linker import (
    LinkContext,
    build_link_context,
    link_transaction,
)
from financial_dashboard.services.categorization.rules import is_fd_counterparty
from financial_dashboard.services.categorization.engine import requeue_after_enrichment
from financial_dashboard.services.categorization.self_transfer import (
    apply_reference_self_transfer_rule,
)
from financial_dashboard.services.snapshots import emit_bank_snapshot
from financial_dashboard.services.settings import (
    get_setting_int,
    get_telegram_chat_id,
    is_telegram_configured,
    should_notify_transactions,
)
from financial_dashboard.services.statements.cc import extract_pdf_from_email
from financial_dashboard.services.statements.contention import (
    candidate_evidence,
    contended_miss,
)
from financial_dashboard.services.statements.hint import extract_password_hint
from financial_dashboard.services.statements.held_rows import (
    assign_row_keys,
    hold_row,
    load_ignored,
    take_ignored,
)
from financial_dashboard.services.statements.skip_summary import import_skip_summary
from financial_dashboard.services.statements.upload_counts import refresh_upload_counts
from financial_dashboard.services.telegram import (
    build_account_label,
    NotifiedTransaction,
    send_bulk_summary,
    send_statement_balance_note,
    send_transaction_notification,
)

logger = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"[A-Za-z]{4,}")
_MIN_REF_SUBSTRING_LEN = 6
_OVERLAP_STOPWORDS: frozenset[str] = frozenset(
    {
        "PAYMENT",
        "PAYMENTS",
        "PAID",
        "CREDIT",
        "CREDITS",
        "CREDITED",
        "CRED",
        "DEBIT",
        "DEBITS",
        "DEBITED",
        "TRANSFER",
        "TRANSFERS",
        "TRANSFERRED",
        "SELFTRANSFER",
        "SELF",
        "BANK",
        "ACCOUNT",
        "BENEFICIARY",
        "REMITTER",
        "SENDER",
        "FROM",
        "VIA",
        "FOR",
        "WITH",
        "RECEIVED",
        "RECEIPT",
        "SENT",
        "AMOUNT",
        "BALANCE",
        "AVAILABLE",
        "INDIA",
        "INTERNATIONAL",
        "TRANSACTION",
        "TXNRECONCILE",
        "TXN",
        "REFUND",
        "REFUNDS",
        "REVERSAL",
        "REVERSED",
        "UPI",
        "IMPS",
        "NEFT",
        "RTGS",
        "ACH",
        "NACH",
        "SLICE",
        "ICICI",
        "HDFC",
        "AXIS",
        "KOTAK",
        "IDFC",
        "INDUSIND",
        "SBI",
        "YESBANK",
        "EQUITAS",
        "JUPITER",
        "ONECARD",
        "HSBC",
        "OKAXIS",
        "OKICICI",
        "OKHDFCBANK",
        "OKSBI",
        "YBL",
        "PAYTM",
    }
)
_BANK_RECONCILIATION_GATES = (
    "account_scope",
    "reference_direction",
    "reference_amount_compatibility",
    "direction_amount",
    "date_window_plus_minus_one_day",
    "reference_or_narration_compatibility",
    "unique_unconsumed_candidate",
    "contention",
)
_GENERIC_COUNTERPARTIES = {"payment received", "payment successful", "payment done"}
# A counterparty that is only a label and a mask, e.g. "Mobile XXXXXXXXX006",
# "Acct xxxxxxxxxx1234" or a bare "xxxxxxxxxx5678". A mask names nobody. The
# match must cover the whole value, so a counterparty that holds a mask AND a
# name ("Acct XXXXXXX7703/AKHIL JYOT") stays authoritative. The trailing digits
# are required: every mask keeps some of the number, so an X-run on its own is
# not evidence of a mask and must not condemn a name.
_MASK_ONLY_COUNTERPARTY = re.compile(
    r"(?:mobile|acct|account)?\s*x{3,}\d+", re.IGNORECASE
)
_CODED_COUNTERPARTY = re.compile(r"BIL\*(?:NEFT|RTGS|IMPS|UPI)\*[A-Z0-9]+", re.I)


class BankStatementProcessingError(Exception):
    """Raised when a bank statement was identified for processing but
    processing failed in a way the caller should surface to the user.

    Returning ``None`` from ``process_bank_statement_email`` is reserved
    for *skips* (not a bank statement, no PDF, no matching account, etc.)
    where the email simply doesn't apply. Anything past that boundary —
    PDF unparseable, encryption deadlock, post-parse import collapse —
    raises this error so the caller can put a real message in front of
    the user instead of "Statement processing returned no result".
    """


# ---------------------------------------------------------------------------
# Parsing helpers
# ---------------------------------------------------------------------------


class CompatibleCandidates(NamedTuple):
    """Candidate IDs from one date bucket that could match a statement row.

    ``strong_ids`` is the subset with reference-substring evidence;
    ``compatible_ids`` contains every candidate that passed the gates.
    """

    strong_ids: list[int]
    compatible_ids: list[int]


class RefreshIdentity(NamedTuple):
    """What distinguishes two statement rows competing for the same DB row.

    Two rows with equal identities are interchangeable as *winners*: pairing
    either with the same DB row leaves it in the same state. ``counterparty``
    holds the value enrichment would land — falling back to the narration
    exactly as enrichment does — not the raw field, which would read two rows
    with merely *absent* counterparties as identical. ``channel`` is not
    written by any refresh today but stays as a semantic discriminator: rows
    arriving through different channels are not obviously the same event, and
    keeping it can only err toward a spare demotion.
    """

    counterparty: str
    channel: str | None


class ManualBankUploadResult(NamedTuple):
    """Outcome of one manual bank statement upload."""

    parsed: ParsedBankStatement | None
    recon: dict | None
    upload: BankStatementUpload | None
    error: str | None


def parse_bank_statement(
    pdf_path: Path, bank: str, password: str | None = None
) -> ParsedBankStatement:
    """Parse a bank account statement PDF. Returns a ParsedBankStatement.

    Args:
        pdf_path: The path of the PDF file.
        bank: The bank whose statement parser must be used.
        password: The PDF password, or None for an open file.

    Returns:
        The parsed statement.
    """
    return parse_bank_statement_pdf(pdf_path, bank, password)


def _parse_amount(amount_str: str) -> Decimal:
    """Convert amount string '25,000.00' to Decimal."""
    return Decimal(amount_str.replace(",", ""))


def _parse_date(date_str: str) -> date_type:
    """Convert 'DD/MM/YYYY' to date object."""
    return parse_statement_date(date_str)


def _match_key(txn_date: date_type, amount: Decimal, direction: str) -> tuple:
    return (txn_date, amount, direction)


def _balances_disagree(entry: dict) -> bool:
    """Say whether a matched entry holds two known, different balances."""
    alert_balance, statement_balance = entry.get("db_balance"), entry.get("balance")
    if alert_balance is None or statement_balance is None:
        return False
    try:
        return _parse_amount(alert_balance) != _parse_amount(statement_balance)
    except InvalidOperation, ValueError:
        # An unparseable value is unknown evidence, not a disagreement.
        return False


def _reference_compatible_ids(
    candidate_ids: list[int] | None,
    db_by_id: dict[int, Transaction],
    *,
    amount: Decimal,
) -> list[int]:
    """Filter exact-reference candidates by amount alone.

    An exact, non-null reference is the strongest identity signal the
    reconciler has. Balance must not veto it: an SMS-sourced row reports
    available balance while the statement reports book balance, so equal
    references with unequal balances is expected. ``uq_transactions_ref`` is
    unique on ``(bank, reference_number, direction)``, so one account holds at
    most one row per reference bucket — balance has nothing to arbitrate.
    """
    return [
        candidate_id
        for candidate_id in candidate_ids or []
        if (candidate := db_by_id.get(candidate_id)) is not None
        and Decimal(str(candidate.amount)) == amount
    ]


def _take_sole_unconsumed(
    candidates: list[int] | None, consumed: set[int]
) -> int | None:
    """Return the id in ``candidates`` not already consumed, iff there is
    exactly one.

    A reference bucket is keyed on ``(reference_number, direction)`` alone,
    and that is not an identity — ``uq_transactions_ref`` keys on ``bank`` as
    well, so two DB rows from different banks may legitimately share a
    reference. A reference therefore decides only when it decides alone;
    otherwise the row falls through to the date pass, and its non-empty
    candidate set surfaces it as an ambiguous miss rather than a guess.
    """
    if not candidates:
        return None
    pool = [cid for cid in candidates if cid not in consumed]
    if len(pool) == 1:
        return pool[0]
    return None


def _ref_key(ref: str | None) -> str | None:
    """Return a numeric reference without leading zeros.

    One bank prints the same numeric reference at different zero-padded
    widths in different statement layouts. An all-zero reference carries no
    identity, so the result is ``None``. Other references do not change.
    """
    if ref and ref.isdigit():
        return ref.lstrip("0") or None
    return ref or None


def _ref_appears_in(ref: str | None, text: str | None) -> bool:
    """Word-boundary-aware containment check used as fuzzy match evidence.

    Plain ``ref in text`` is too permissive — a short ref can fall
    accidentally inside an unrelated longer numeric/alphanumeric run.
    We require:

    - ``ref`` is at least ``_MIN_REF_SUBSTRING_LEN`` chars (cuts out
      noise-prone short tokens), and
    - ``ref`` appears at an alphanumeric word boundary in ``text``
      (so e.g. ``"3456"`` does NOT match inside ``"12345678901234"``,
      but ``"123456789012"`` does match in ``"ref 123456789012 to"``).
    """
    if not ref or not text or len(ref) < _MIN_REF_SUBSTRING_LEN:
        return False
    return bool(
        re.search(
            r"(?<![A-Za-z0-9])" + re.escape(ref) + r"(?![A-Za-z0-9])",
            text,
        )
    )


def _significant_tokens(
    text: str | None, exclude: frozenset[str] | set[str]
) -> set[str]:
    """Extract alphabetic tokens of length ≥ 4 (upper-cased), minus the
    excluded set. Used to test whether two narrations share a distinctive
    counterparty token."""
    if not text:
        return set()
    return {tok.upper() for tok in _TOKEN_RE.findall(text)} - exclude


def _holder_name_tokens(name: str | None) -> set[str]:
    """Tokens making up the account holder's own name. We exclude these
    when scoring overlap because they appear in BOTH self-transfer
    narrations and as the user's beneficiary name on inward transfers,
    so they are not distinctive evidence."""
    if not name:
        return set()
    return {tok.upper() for tok in _TOKEN_RE.findall(name)}


def _is_statement_candidate_compatible(
    candidate_transaction: Transaction,
    *,
    statement_reference: str | None,
    statement_narration: str | None,
    statement_channel: str | None,
    account_holder_tokens: set[str],
    has_date_offset: bool,
) -> bool:
    """Decide whether a DB candidate could be the statement transaction.

    Args:
        candidate_transaction: Existing transaction with the same amount and
            direction whose date is within the permitted matching window.
        statement_reference: Reference number parsed from the statement row.
        statement_narration: Description parsed from the statement row.
        statement_channel: Normalized payment channel parsed from the statement,
            such as ``"upi"``.
        account_holder_tokens: Name tokens excluded from narration overlap because
            they are common to unrelated self-transfers.
        has_date_offset: Whether the candidate and statement dates differ. A
            one-day offset is tolerated only when stronger evidence does not
            contradict the match.

    Compatibility rules:

    - Balance never refuses a pairing. An alert reports the available
      balance, which excludes held funds such as an IPO block. The statement
      prints the book balance. The two differ while funds are held.

    - Refs agree, or at least one side has no ref → compatible. This is
      the common case: email parsers often miss the ref, statement
      parsers usually capture one. Allowed at any date offset (the ±1
      day window stays for timezone slop in the no-ref-disagreement
      case).

    - Both rows have refs and they differ → ambiguous by ref alone.
      We *only* attempt this rescue at exact date — once both sides have
      refs, a mismatch is already a strong negative signal and we should
      not double the collision window on top. So we refuse outright when
      the date is fuzzy. At exact date we look for narration evidence:

        a) DB ref appears at a word boundary inside stmt narration (UPI
           case where the email-extracted UTR is embedded in the stmt
           narration but the stmt ref column carries the bank's internal
           txn id), OR
        b) Stmt ref appears at a word boundary inside DB raw_description
           (symmetric but rarer), OR
        c) Channel is UPI on BOTH sides AND counterparty narration
           shares at least one distinctive token (excluding the account
           holder's own name and a stopword list of banking/purpose
           words).

      Strict-channel-UPI on (c) is deliberate: IMPS self-transfers
      collide easily on the holder's name and lack distinctive merchant
      tokens, so we prefer false-split there over false-merge. The
      word-boundary check on (a)/(b) prevents short refs from matching
      accidentally as embedded substrings of unrelated long ids. (c) never
      applies to a screenshot row when both refs are 12-digit UTRs.

    - Otherwise → incompatible.
    """
    candidate_reference = candidate_transaction.reference_number
    candidate_key = _ref_key(candidate_reference)
    statement_key = _ref_key(statement_reference)
    candidate_narration = (
        candidate_transaction.raw_description or candidate_transaction.counterparty
    )
    candidate_channel = candidate_transaction.channel

    # Equal references match at any date offset.
    if statement_key and candidate_key and statement_key == candidate_key:
        return True
    if not (statement_key and candidate_key):
        return True

    if has_date_offset:
        return False

    if _ref_appears_in(candidate_reference, statement_narration):
        return True
    if _ref_appears_in(statement_reference, candidate_narration):
        return True

    # A screenshot row holds the payment's UTR. A line with another reference of
    # the same form is another payment, even to the same payee.
    if (candidate_transaction.source or "").startswith(
        "screenshot"
    ) and payment_references_differ(candidate_reference, statement_reference):
        return False

    if (
        statement_channel == "upi"
        and candidate_channel == "upi"
        and (
            _significant_tokens(
                candidate_narration, _OVERLAP_STOPWORDS | account_holder_tokens
            )
            & _significant_tokens(
                statement_narration, _OVERLAP_STOPWORDS | account_holder_tokens
            )
        )
    ):
        return True

    return False


def _compatible_candidates(
    candidate_ids: list[int] | None,
    consumed_ids: set[int],
    transactions_by_id: dict[int, Transaction],
    *,
    statement_reference: str | None,
    statement_narration: str | None,
    statement_channel: str | None,
    account_holder_tokens: set[str],
    has_date_offset: bool,
) -> CompatibleCandidates:
    """Classify candidates from one date bucket for a statement row.

    Args:
        candidate_ids: Existing transaction IDs sharing the row's normalized
            date, amount, and direction identity.
        consumed_ids: IDs already claimed by earlier statement rows.
        transactions_by_id: Existing transaction records keyed by ID.
        statement_reference: Reference number parsed from the statement row.
        statement_narration: Description parsed from the statement row.
        statement_channel: Normalized payment channel from the statement row.
        account_holder_tokens: Holder-name tokens excluded from narration overlap.
        has_date_offset: Whether this bucket is one day away from the statement
            date rather than an exact-date bucket.
    """
    strong_ids: list[int] = []
    compatible_ids: list[int] = []
    for candidate_id in candidate_ids or []:
        if candidate_id in consumed_ids:
            continue
        candidate_transaction = transactions_by_id.get(candidate_id)
        if candidate_transaction is None:
            continue
        if not _is_statement_candidate_compatible(
            candidate_transaction,
            statement_reference=statement_reference,
            statement_narration=statement_narration,
            statement_channel=statement_channel,
            account_holder_tokens=account_holder_tokens,
            has_date_offset=has_date_offset,
        ):
            continue
        compatible_ids.append(candidate_id)
        candidate_reference = candidate_transaction.reference_number
        candidate_narration = (
            candidate_transaction.raw_description or candidate_transaction.counterparty
        )
        if _ref_appears_in(candidate_reference, statement_narration) or (
            _ref_appears_in(statement_reference, candidate_narration)
        ):
            strong_ids.append(candidate_id)

    return CompatibleCandidates(
        strong_ids=strong_ids,
        compatible_ids=compatible_ids,
    )


def _select_unique_compatible(candidates: CompatibleCandidates) -> int | None:
    """Return the unique compatible candidate in one bucket, or ``None``.

    Uniqueness is enforced in two tiers so distinctive narration evidence
    can break ties: if any candidate carries ref-substring evidence,
    restrict to that set; otherwise consider all compatible candidates.

    Within the chosen tier, return the candidate iff exactly one passes —
    never silently pick the first of multiple. Refusal pushes the row
    into ``missing`` so the operator can resolve manually rather than
    have us merge into the wrong sibling row.

    This is per-bucket, so it says nothing about rivals a day away: the
    caller compares the whole ±1-day window before trusting the pick
    enough to overwrite a narration with it.
    """
    pool_to_use = candidates.strong_ids or candidates.compatible_ids
    if len(pool_to_use) == 1:
        return pool_to_use[0]
    return None


def _refresh_identity(txn: BankTransaction) -> RefreshIdentity:
    counterparty = (txn.counterparty or "").strip()
    narration = (txn.narration or "").strip()
    return RefreshIdentity(counterparty or narration, txn.channel)


def _missing_entry(
    statement_row_index: int,
    direction: str,
    statement_transaction: BankTransaction,
    *,
    ambiguous: bool = False,
    candidate_ids: set[int] | None = None,
    reason: str = "unparseable_statement_identity",
    gates: tuple[str, ...] = ("parse_amount", "parse_date"),
) -> dict[str, object]:
    """Build reconciliation evidence for one unmatched statement row.

    Args:
        statement_row_index: Zero-based position of the row in the statement.
        direction: Normalized transaction direction used during reconciliation.
        statement_transaction: Parsed statement row that remained unmatched.
        ambiguous: Whether candidates existed but reconciliation refused to choose.
        candidate_ids: Existing transaction IDs the row could potentially claim.
        reason: Stable machine-readable explanation of the outcome.
        gates: Matching checks applied before reaching the outcome.
    """
    return {
        "stmt_idx": statement_row_index,
        "ambiguous": ambiguous,
        "date": statement_transaction.date,
        "amount": statement_transaction.amount,
        "direction": direction,
        "narration": statement_transaction.narration,
        "counterparty": statement_transaction.counterparty,
        "reference_number": statement_transaction.reference_number,
        "channel": statement_transaction.channel,
        "balance": statement_transaction.balance,
        "imported": False,
        **candidate_evidence(
            candidate_ids or set(),
            reason=reason,
            gates=gates,
        ),
    }


def _matched_entry(
    statement_row_index: int,
    direction: str,
    statement_transaction: BankTransaction,
    matched_transaction: Transaction,
    *,
    candidate_ids: set[int],
    reason: str,
) -> dict[str, object]:
    """Build reconciliation evidence for one matched statement row.

    Args:
        statement_row_index: Zero-based position of the row in the parsed statement.
        direction: Normalized transaction direction used during reconciliation.
        statement_transaction: Parsed statement row that produced the match.
        matched_transaction: Existing database transaction selected for the row.
        candidate_ids: Every database transaction ID that the row could have claimed.
        reason: Stable machine-readable explanation of the matching decision.
    """
    return {
        "stmt_idx": statement_row_index,
        "date": statement_transaction.date,
        "amount": statement_transaction.amount,
        "direction": direction,
        "narration": statement_transaction.narration,
        "counterparty": statement_transaction.counterparty,
        "reference_number": statement_transaction.reference_number,
        "channel": statement_transaction.channel,
        "balance": statement_transaction.balance,
        "db_txn_id": matched_transaction.id,
        "db_balance": (
            None
            if matched_transaction.balance is None
            else str(matched_transaction.balance)
        ),
        "db_counterparty": matched_transaction.counterparty,
        "db_reference": matched_transaction.reference_number,
        "db_date": (
            str(matched_transaction.transaction_date)
            if matched_transaction.transaction_date
            else None
        ),
        **candidate_evidence(
            candidate_ids,
            reason=reason,
            gates=_BANK_RECONCILIATION_GATES,
        ),
    }


# ---------------------------------------------------------------------------
# Reconciliation
# ---------------------------------------------------------------------------


def reconcile_bank_statement(
    parsed: ParsedBankStatement, db_transactions: list, account_id: int
) -> dict:
    """Match statement transactions against DB transactions.

    Two-pass matching:

    1. Walk every statement row that has a ``reference_number`` and claim
       the DB row sharing ``(reference_number, direction)``. These are
       deterministic high-confidence matches.

    2. For statement rows still unmatched, fall back to
       ``(date ±1 day, amount, direction)``. The fallback is *reference-
       aware*: if the statement row carries a non-null ref and the DB
       candidate carries a different non-null ref, we refuse the fuzzy
       match — they cannot be the same logical transaction.

    Splitting these passes prevents an early statement row whose ref
    happens to be absent from the DB from greedily eating, via the
    date-fallback, a DB row that a later statement row legitimately owns
    by reference.

    Returns a dict with matched, missing lists and balance verification.

    Args:
        parsed: The parsed statement.
        db_transactions: The stored transactions of the account to match against.
        account_id: The account that the statement belongs to.

    Returns:
        The reconciliation, with the ``matched`` and ``missing`` lists and the
        result of the balance check.
    """
    stmt_txns: list[tuple[str, BankTransaction]] = [
        (txn.transaction_type, txn) for txn in parsed.transactions or []
    ]

    # Pre-parse amount/date once so every pass uses the same normalized form
    # and parse failures land in `missing` immediately.
    parsed_rows: list[
        tuple[int, str, BankTransaction, Decimal | None, date_type | None]
    ] = []
    matched = []
    missing = []
    for stmt_idx, (direction, txn) in enumerate(stmt_txns):
        try:
            amount = _parse_amount(txn.amount)
            txn_date = _parse_date(txn.date)
        except ValueError, InvalidOperation:
            missing.append(_missing_entry(stmt_idx, direction, txn))
            continue
        parsed_rows.append((stmt_idx, direction, txn, amount, txn_date))

    # A voided charge never posts, so a same-amount statement row is a new charge.
    # A row a statement imported did post, so it stays a candidate.
    db_transactions = [
        txn
        for txn in db_transactions
        if not txn.voided or txn.bank_statement_upload_id is not None
    ]

    # Build DB candidate pools.
    # ref_pool: (reference key, direction) — UPI refunds may reuse the
    # same ref with the opposite direction, so direction stays in the key.
    # date_pool: (date, amount, direction) for fuzzy fallback.
    db_by_id: dict[int, Transaction] = {db_txn.id: db_txn for db_txn in db_transactions}
    ref_pool: dict[tuple[str, str], list[int]] = {}
    date_pool: dict[tuple, list[int]] = {}
    for db_txn in db_transactions:
        if (db_ref := _ref_key(db_txn.reference_number)) and db_txn.direction:
            ref_pool.setdefault((db_ref, db_txn.direction), []).append(db_txn.id)
        if db_txn.transaction_date and db_txn.amount is not None and db_txn.direction:
            key = _match_key(
                db_txn.transaction_date,
                Decimal(str(db_txn.amount)),
                db_txn.direction,
            )
            date_pool.setdefault(key, []).append(db_txn.id)

    consumed: set[int] = set()
    matched_db_ids: dict[int, Transaction] = {}
    # Which DB row each matched statement row claimed. The claim has to be
    # re-examined once every row's reach is known, so the id is kept, not just
    # the object.
    claimed_ids: dict[int, int] = {}
    reference_matched_indices: set[int] = set()

    # Keep two reference sets per statement row. Every exact-reference row is
    # retained as evidence so an amount contradiction remains ambiguous
    # rather than looking absent and being imported. Only compatible rows enter
    # contention, however: contradictory evidence cannot demote a valid winner.
    reference_evidence_sets: dict[int, set[int]] = {}
    compatible_reference_ids: dict[int, list[int]] = {}
    for stmt_idx, direction, txn, amount, _txn_date in parsed_rows:
        statement_ref = _ref_key(txn.reference_number)
        if not statement_ref or amount is None:
            continue
        reference_ids = ref_pool.get((statement_ref, direction))
        if not reference_ids:
            continue
        reference_evidence_sets[stmt_idx] = set(reference_ids)
        compatible_reference_ids[stmt_idx] = _reference_compatible_ids(
            reference_ids,
            db_by_id,
            amount=amount,
        )

    # Pass 1: reference-number matches across all stmt rows.
    for stmt_idx, _direction, _txn, _amount, _txn_date in parsed_rows:
        compatible_ids = compatible_reference_ids.get(stmt_idx, [])
        candidate_id = _take_sole_unconsumed(compatible_ids, consumed)
        if candidate_id is None:
            continue
        consumed.add(candidate_id)
        matched_db_ids[stmt_idx] = db_by_id[candidate_id]
        claimed_ids[stmt_idx] = candidate_id
        reference_matched_indices.add(stmt_idx)

    # Pass 2: date+amount+direction fallback for stmt rows still unmatched.
    # Compatibility is ref-and-narration-aware (see
    # ``_is_statement_candidate_compatible``).
    # The ±1 day window stays as the date-pool walk so timezone-slop
    # cases (DB row dated one off, stmt is exact, neither side has a
    # disagreeing ref) still match. Per-candidate exactness for the
    # both-refs-disagree path lives inside
    # ``_is_statement_candidate_compatible`` via the
    # ``is_fuzzy_date`` flag.
    account_holder_tokens = _holder_name_tokens(parsed.account_holder_name)

    # What each statement row could claim by date: every DB candidate across
    # its window that passes the same compatibility rule the picker applies.
    # Evaluated as though nothing had been consumed — consumption is the
    # *outcome* of the race, so it cannot be an input to deciding who was in
    # it: hiding a DB row because pass 1 claimed it would make the rival that
    # also reached it read as a brand-new transaction and import a second
    # copy. The pick still respects `consumed`; only this analysis is blind
    # to it.
    unconsumed: set[int] = set()
    fuzzy_sets: dict[int, set[int]] = {}
    for stmt_idx, direction, txn, amount, txn_date in parsed_rows:
        if amount is None or txn_date is None:
            continue
        reachable: set[int] = set()
        for offset in (0, -1, 1):
            key = _match_key(txn_date + timedelta(days=offset), amount, direction)
            reachable.update(
                _compatible_candidates(
                    date_pool.get(key),
                    unconsumed,
                    db_by_id,
                    statement_reference=txn.reference_number,
                    statement_narration=txn.narration,
                    statement_channel=txn.channel,
                    account_holder_tokens=account_holder_tokens,
                    has_date_offset=offset != 0,
                ).compatible_ids
            )
        fuzzy_sets[stmt_idx] = reachable

    # One set per statement row, spanning both passes: what it could claim by
    # reference, plus what it could claim by date. Contention is read off these.
    candidate_sets: dict[int, set[int]] = {
        stmt_idx: reference_evidence_sets.get(stmt_idx, set())
        | fuzzy_sets.get(stmt_idx, set())
        for stmt_idx, *_ in parsed_rows
    }
    contention_sets: dict[int, set[int]] = {
        stmt_idx: set(compatible_reference_ids.get(stmt_idx, []))
        | fuzzy_sets.get(stmt_idx, set())
        for stmt_idx, *_ in parsed_rows
    }

    for stmt_idx, direction, txn, amount, txn_date in parsed_rows:
        if stmt_idx in matched_db_ids:
            continue
        # Pass 1 already routes unparseable amount/date entries to
        # `missing` and they wouldn't appear in `parsed_rows`, so a
        # None here would mean an upstream invariant broke. Route to
        # `missing` (don't silently drop) and log so the issue is
        # debuggable rather than disappearing from both buckets.
        if txn_date is None or amount is None:
            logger.warning(
                "Bank reconcile: parsed_rows entry for stmt_idx=%d has "
                "None amount/date despite pass-1 parse — routing to "
                "missing.",
                stmt_idx,
            )
            missing.append(
                _missing_entry(
                    stmt_idx,
                    direction,
                    txn,
                    reason="invalid_normalized_identity",
                )
            )
            continue
        statement_reference = txn.reference_number
        # The pick: first bucket to yield a unique compatible candidate wins,
        # exact date first. Whether a row that got *no* pick may be imported is
        # a separate question, answered by the candidate sets above.
        chosen_id: int | None = None
        for offset in (0, -1, 1):
            key = _match_key(txn_date + timedelta(days=offset), amount, direction)
            chosen_id = _select_unique_compatible(
                _compatible_candidates(
                    date_pool.get(key),
                    consumed,
                    db_by_id,
                    statement_reference=statement_reference,
                    statement_narration=txn.narration,
                    statement_channel=txn.channel,
                    account_holder_tokens=account_holder_tokens,
                    has_date_offset=offset != 0,
                )
            )
            if chosen_id is not None:
                break

        if chosen_id is None:
            continue
        consumed.add(chosen_id)
        matched_db_ids[stmt_idx] = db_by_id[chosen_id]
        claimed_ids[stmt_idx] = chosen_id

    # Demote contested winners. Both passes are greedy, so a winner won on
    # statement order, which is not evidence: where a rival also reached its
    # DB row, committing the winner would let enrichment write the wrong
    # merchant and swallow the winner's own — possibly new — transaction.
    # Exception: rivals with equal refresh identities are interchangeable as
    # winners (either pairing lands the same values), so the winner keeps its
    # match. The loser is held back regardless — it is a second statement row
    # for a transaction the DB holds once.
    txn_by_idx = {stmt_idx: txn for stmt_idx, _direction, txn, *_rest in parsed_rows}
    final = {
        i for i in reference_matched_indices if len(reference_evidence_sets[i]) == 1
    }
    contested = []
    for stmt_idx, db_id in claimed_ids.items():
        reach = compatible_reference_ids if stmt_idx in final else contention_sets
        rivals = [
            other_idx
            for other_idx, candidates in reach.items()
            if other_idx != stmt_idx and db_id in candidates
        ]
        if not rivals:
            continue
        if len({_refresh_identity(txn_by_idx[i]) for i in (stmt_idx, *rivals)}) > 1:
            contested.append(stmt_idx)
    for stmt_idx in contested:
        del matched_db_ids[stmt_idx]

    # Build matched / missing entries in original statement order.
    for stmt_idx, direction, txn, _amount, _txn_date in parsed_rows:
        candidate_transaction = matched_db_ids.get(stmt_idx)
        candidates = candidate_sets.get(stmt_idx, set())
        if candidate_transaction is not None:
            matched.append(
                _matched_entry(
                    stmt_idx,
                    direction,
                    txn,
                    candidate_transaction,
                    candidate_ids=candidates,
                    reason=(
                        "matched_reference"
                        if stmt_idx in reference_matched_indices
                        else "matched_date_amount"
                    ),
                )
            )
        else:
            missing.append(
                _missing_entry(
                    stmt_idx,
                    direction,
                    txn,
                    ambiguous=contended_miss(candidates),
                    candidate_ids=candidates,
                    reason=(
                        "contested_match_demoted"
                        if stmt_idx in contested
                        else "candidate_refused_or_consumed"
                        if candidates
                        else "no_candidate"
                    ),
                    gates=_BANK_RECONCILIATION_GATES,
                )
            )

    # Balance verification
    balance_verification = None
    if parsed.opening_balance and parsed.closing_balance:
        opening = _parse_amount(parsed.opening_balance)
        closing = _parse_amount(parsed.closing_balance)
        credits = _parse_amount(parsed.credit_total or "0")
        debits = _parse_amount(parsed.debit_total or "0")
        computed_closing = opening + credits - debits
        delta = closing - computed_closing
        balance_verification = {
            "opening_balance": parsed.opening_balance,
            "closing_balance": parsed.closing_balance,
            "computed_closing": f"{computed_closing:,.2f}",
            "delta": f"{delta:,.2f}",
            "is_balanced": abs(delta) < Decimal("1"),
        }

    return {
        "matched": matched,
        "missing": missing,
        "balance_verification": balance_verification,
        "debit_total": parsed.debit_total,
        "credit_total": parsed.credit_total,
        "opening_balance": parsed.opening_balance,
        "closing_balance": parsed.closing_balance,
    }


def is_placeholder_counterparty(value: str) -> bool:
    """Say whether a stored counterparty names nobody.

    Args:
        value: The counterparty text.

    Returns:
        True for a mask, a generic phrase, or a coded transfer label.
    """
    cleaned = value.strip()
    return (
        cleaned.lower() in _GENERIC_COUNTERPARTIES
        or _MASK_ONLY_COUNTERPARTY.fullmatch(cleaned) is not None
        or _CODED_COUNTERPARTY.fullmatch(cleaned) is not None
    )


async def enrich_matched_transactions(recon: dict) -> int:
    """Write the statement counterparty and narration onto matched DB rows.

    Prefers the parser-derived `counterparty` (clean merchant/beneficiary
    pulled out of structured narrations like UPI/MMT/IMPS) and falls back
    to the raw narration when the parser couldn't extract one.

    The two fields are decided separately. A row can hold a real name and still
    have no narration: an SMS alert carries no description at all, and the
    statement is the only source that does. Returns the number of rows that
    gained either field.

    A matched screenshot row gets a bank source, so it is no longer
    provisional and the 60-day sweep skips it.

    Args:
        recon: The reconciliation of the statement.

    Returns:
        The number of stored rows that gained a counterparty or a narration.
    """
    enriched = 0
    async with async_session() as session:
        await session.execute(
            update(Transaction)
            .where(
                Transaction.id.in_(
                    [
                        entry["db_txn_id"]
                        for entry in recon.get("matched", [])
                        if entry.get("db_txn_id")
                    ]
                ),
                Transaction.source.startswith("screenshot"),
                Transaction.source.not_like("%bank_statement%"),
            )
            .values(source=Transaction.source + "+bank_statement")
        )
        for entry in recon.get("matched", []):
            counterparty = (entry.get("counterparty") or "").strip()
            narration = (entry.get("narration") or "").strip()
            new_value = counterparty or narration
            # new_value falls back to narration, so an empty new_value means the
            # entry carries neither field and there is nothing to write.
            if not new_value:
                continue

            db_txn_id = entry.get("db_txn_id")
            if not db_txn_id:
                continue

            txn = await session.get(Transaction, db_txn_id)
            if not txn:
                continue

            changed = False
            existing = (txn.counterparty or "").strip()
            # An existing, identifying counterparty is authoritative and kept.
            # The one exception is migrating the "Self" placeholder to a
            # "<Bank> FD" label: FD rows first imported as "Self" must pick up
            # the label that protects them from the reference-pair self-transfer
            # rule. A real name is never overwritten, even by an FD-labeled
            # re-parse that reconciliation matched on date/amount alone.
            fd_upgrade = (
                is_fd_counterparty(new_value, txn.bank) and existing.lower() == "self"
            )
            # A counterparty is written only from the parser-derived value. That
            # the parser found a party is the evidence that the value names one.
            # A raw narration can be a channel label such as "MOBILE BANKING",
            # which names nobody and would then look authoritative and block any
            # later name. The narration still reaches raw_description either way.
            writes_name = bool(counterparty) and (
                not existing
                or is_placeholder_counterparty(existing)
                or txn.counterparty_source == "user_alias"
            )
            if new_value != existing and (writes_name or fd_upgrade):
                txn.counterparty = new_value
                # A statement narration is a name the bank states.
                txn.counterparty_source = "bank"
                changed = True
            elif new_value == existing and writes_name:
                # The statement states the name the row already holds. The
                # text is a bank name, so the column must stop calling it a
                # label, or the next label overwrites a confirmed name.
                txn.counterparty_source = "bank"

            # The statement narration is the only description these rows ever
            # get. Fill it when absent; never overwrite one already stored.
            if narration and not (txn.raw_description or "").strip():
                txn.raw_description = narration
                changed = True

            if changed:
                await requeue_after_enrichment(session, txn)
                enriched += 1
                entry["enriched"] = True

        await session.commit()

    return enriched


async def notify_balance_mismatches(
    upload: BankStatementUpload, recon: dict, account_label: str
) -> None:
    """Send one note when the statement does not tally and rows need a check.

    Balance does not refuse a match, so two kinds of row need a check: a match
    whose alert balance differs from the statement balance, and a row held
    back as ambiguous. Funds on hold explain both when the statement tallies.
    Otherwise a match may be wrong or a held row may be new. Rows held because
    the parsed statement does not reconcile always get a note.

    Args:
        upload: The imported statement.
        recon: Its reconciliation after import.
        account_label: Label of the statement account.

    Returns:
        None. A failed check is logged and not raised.
    """
    mismatches = [e for e in recon["matched"] if _balances_disagree(e)]
    held = [e for e in recon["missing"] if e.get("ambiguous") and not e.get("imported")]
    unreconciled = sum(1 for e in recon["missing"] if e.get("held_unreconciled"))
    if not (mismatches or held or unreconciled) or not is_telegram_configured():
        return
    # function-local: services.reconcile imports this module.
    from financial_dashboard.services.reconcile import statement_gap

    try:
        async with async_session() as session:
            gap = await statement_gap(session, upload)
    except Exception:
        # The import is already committed. A failed check must not undo it.
        logger.warning("Statement tally check failed", exc_info=True)
        gap = None
    # balance_verification uses the same 1-unit tolerance.
    if gap is None or abs(gap) < 1:
        if not unreconciled:
            return
        gap, mismatches, held = None, [], []
    await send_statement_balance_note(
        get_telegram_chat_id(),
        account_label=account_label,
        mismatches=mismatches,
        held=held,
        gap=gap,
        unreconciled=unreconciled,
    )


def reconciliation_to_json(data: dict) -> str:
    """Serialize reconciliation data to JSON.

    Args:
        data: The reconciliation dict.

    Returns:
        The JSON text to store on the upload row.
    """
    return json.dumps(data)


def reconciliation_from_json(data: str) -> dict:
    """Deserialize reconciliation data from JSON.

    Args:
        data: The JSON text from the upload row.

    Returns:
        The reconciliation dict.
    """
    return json.loads(data)


# ---------------------------------------------------------------------------
# Sync PDF parsing helper
# ---------------------------------------------------------------------------


def _parse_pdf_bytes_sync(
    pdf_bytes: bytes, bank: str, password: str | None = None
) -> ParsedBankStatement:
    """Save PDF bytes to temp file, parse, and clean up."""
    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as f:
        f.write(pdf_bytes)
        tmp_path = Path(f.name)
    try:
        return parse_bank_statement(tmp_path, bank, password)
    finally:
        tmp_path.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# Account lookup
# ---------------------------------------------------------------------------


def _last4(account_number: str | None) -> str | None:
    """Last 4 digits of an account number; the short suffix we do have
    when fewer than 4 (statements sometimes show e.g. "XX34")."""
    return mask_last4(account_number, partial=True)


async def _find_bank_account(
    bank: str, parsed: ParsedBankStatement
) -> "Account | None":
    """Find an existing bank_account Account. Returns None when no match;
    statements do not auto-create accounts.
    """
    stmt_acct_number = parsed.account_number
    stmt_last4 = _last4(stmt_acct_number)

    async with async_session() as session:
        bank_accounts = (
            (
                await session.execute(
                    select(Account).where(
                        Account.bank == bank,
                        Account.type == "bank_account",
                        Account.active.is_(True),
                    )
                )
            )
            .scalars()
            .all()
        )

    # Try to match by account number
    account = None
    if stmt_last4:
        for acc in bank_accounts:
            if _last4(acc.account_number) == stmt_last4:
                account = acc
                break
    elif stmt_acct_number:
        # Full or partial match
        for acc in bank_accounts:
            if acc.account_number and stmt_acct_number in acc.account_number:
                account = acc
                break

    # Fallback: if exactly one bank_account for this bank, use it
    if not account and len(bank_accounts) == 1:
        account = bank_accounts[0]

    if account:
        return account

    logger.info(
        "No matching bank_account for bank=%s account=%s; statement not imported",
        bank,
        stmt_acct_number,
    )
    return None


# ---------------------------------------------------------------------------
# Missing-transaction import (shared by email, manual upload, and retry paths)
# ---------------------------------------------------------------------------


async def import_bank_row(
    session: AsyncSession,
    upload: BankStatementUpload,
    bank: str,
    account_number: str | None,
    account: Account,
    entry: dict,
    link_ctx: LinkContext,
) -> Transaction | None:
    """Create one bank-statement row as a ``Transaction`` and link it.

    The row is added inside its own SAVEPOINT. A duplicate or an unexpected
    error tags the entry and leaves the rest of the import intact.

    Args:
        session: Open async session. The caller owns the transaction.
        upload: The statement the row comes from.
        bank: Bank of the statement.
        account_number: Account number that the statement prints, or None.
        account: The bank account.
        entry: The missing reconciliation entry. Mutated in place: it gets
            ``imported`` and ``imported_txn_id``, or the failure tags.
        link_ctx: Card and account lookups for ``link_transaction``.

    Returns:
        The new transaction, or None when the row was not created.
    """
    try:
        amount = _parse_amount(entry["amount"])
        txn_date = _parse_date(entry["date"])
    except ValueError, KeyError, InvalidOperation:
        entry["import_error"] = "could not parse amount/date"
        return None

    txn = Transaction(
        bank_statement_upload_id=upload.id,
        account_id=account.id,
        bank=bank,
        email_type="bank_statement",
        direction=entry["direction"],
        amount=amount,
        currency="INR",
        transaction_date=txn_date,
        counterparty=entry.get("counterparty") or entry.get("narration"),
        account_mask=_last4(account_number),
        reference_number=entry.get("reference_number"),
        channel=entry.get("channel") or "bank_statement",
        raw_description=entry.get("narration"),
    )

    try:
        async with session.begin_nested():
            session.add(txn)
            await session.flush()
            link_transaction(link_ctx, txn)
            await session.flush()
    except IntegrityError as e:
        entry["duplicate"] = True
        entry["import_error"] = "duplicate transaction"
        logger.info(
            "Skipping duplicate %s stmt txn (ref=%s direction=%s "
            "date=%s amount=%s): %s",
            bank,
            entry.get("reference_number"),
            entry["direction"],
            entry["date"],
            entry["amount"],
            e.orig,
        )
        return None
    except Exception as e:
        entry["import_failed"] = True
        entry["import_error"] = f"{type(e).__name__}: {e}"
        logger.exception(
            "Unexpected error importing stmt txn (ref=%s)",
            entry.get("reference_number"),
        )
        return None

    await apply_reference_self_transfer_rule(session, txn)

    entry["imported"] = True
    entry["imported_txn_id"] = txn.id
    return txn


async def import_missing_bank_txns(
    session: AsyncSession,
    upload: "BankStatementUpload",
    parsed: ParsedBankStatement,
    account: "Account",
    recon: dict,
    *,
    import_unreconciled: bool = False,
) -> list["Transaction"]:
    """Import ``recon["missing"]`` entries as bank-statement ``Transaction`` rows.

    Used by every code path that processes a bank statement — polling,
    manual upload, and password-entry retry — so they stay in sync. Each row
    imports inside its own SAVEPOINT so a single duplicate / constraint
    violation or unexpected error cannot abort the entire statement import.
    Failures are tagged on the missing entry (``duplicate`` /
    ``import_error`` / ``import_failed``); the upload row stays committed
    with whatever subset succeeded.

    When the parser checked the balances and they do not reconcile, a parse
    error can glue or split rows. Then no row is imported. Each held entry
    gets ``held_unreconciled=True`` so the owner can examine it first.
    ``recon["unreconciled"]`` records the check. A row that the owner ignored
    is never held or imported again. Each missing entry gets a ``row_key``.

    Args:
        session: Open async SQLAlchemy session. The caller owns the
            transaction; this function calls ``flush`` but never ``commit``.
        upload: The ``BankStatementUpload`` row this statement belongs to.
            Must already be flushed (``upload.id`` is read and set on each
            new transaction).
        parsed: The bank-statement-parser ``ParsedBankStatement`` — used for
            ``parsed.bank`` and ``parsed.account_number`` on each row.
        account: The matching bank_account ``Account``.
        recon: Reconciliation dict from ``reconcile_bank_statement``. Mutated
            in place: each imported entry gets ``imported=True`` and
            ``imported_txn_id=<new txn id>``; failed entries get
            ``duplicate``/``import_error``/``import_failed`` tags. Entries
            already marked ``imported`` are skipped, making this function
            idempotent.
        import_unreconciled: Import the rows even when the statement does not
            reconcile. Only an explicit owner action sets it.

    Returns:
        The newly-created ``Transaction`` objects, in order of processing.
        Excludes rows already imported in a prior call. Callers that only
        need the count can take ``len()`` of the result.
    """
    check = parsed.reconciliation
    recon["unreconciled"] = (
        check is not None and check.balance_delta is not None and not check.reconciled
    )
    hold = recon["unreconciled"] and not import_unreconciled
    ignored_left = Counter(load_ignored(upload.ignored_rows).counts)
    assign_row_keys(recon["missing"])
    link_ctx = await build_link_context(session)
    imported: list[Transaction] = []
    for entry in recon["missing"]:
        if entry.get("imported"):
            continue
        if entry.get("ambiguous"):
            entry["import_error"] = (
                "ambiguous match — the DB may already hold this transaction under a "
                "row it could not be safely paired with; resolve manually"
            )
            continue
        if take_ignored(entry, ignored_left):
            continue
        if hold:
            hold_row(entry)
            continue
        if (
            txn := await import_bank_row(
                session,
                upload,
                parsed.bank or account.bank,
                parsed.account_number,
                account,
                entry,
                link_ctx,
            )
        ) is not None:
            imported.append(txn)

    return imported


async def upload_bank_statement(
    session: AsyncSession,
    account: Account,
    filename: str | None,
    content: bytes,
    password: str | None,
    *,
    dry_run: bool = False,
) -> ManualBankUploadResult:
    """Parse, reconcile and import one manually uploaded bank statement PDF.

    A real run saves the PDF, records an upload row, enriches matched rows and
    imports the missing rows. A dry run only parses and reconciles against the
    account rows. It writes nothing.

    Args:
        session: Open async session. A real run commits it.
        account: The bank_account the statement belongs to.
        filename: Client file name. It is sanitized before use.
        content: Raw PDF bytes.
        password: PDF password, or None.
        dry_run: Skip every write when True.

    Returns:
        The parsed statement, the reconciliation dict, the upload row (None in
        a dry run) and the parse error text (None on success).
    """
    safe_name = safe_upload_filename(filename)
    file_path = None if dry_run else save_statement_pdf(content, safe_name)
    try:
        parsed = await asyncio.to_thread(
            _parse_pdf_bytes_sync, content, account.bank, password
        )
    except Exception as e:
        error_msg = str(e)
        if file_path is None:
            return ManualBankUploadResult(None, None, None, error_msg)
        is_encrypted = "encrypt" in error_msg.lower() or "password" in error_msg.lower()
        upload = BankStatementUpload(
            account_id=account.id,
            bank=account.bank,
            filename=safe_name,
            file_path=str(file_path),
            status="password_required" if is_encrypted else "parse_error",
            error=error_msg,
        )
        session.add(upload)
        await emit_bank_snapshot(session, upload)
        await session.commit()
        return ManualBankUploadResult(None, None, upload, error_msg)

    db_txns = list(
        (
            await session.execute(
                select(Transaction).where(Transaction.account_id == account.id)
            )
        )
        .scalars()
        .all()
    )
    recon = reconcile_bank_statement(parsed, db_txns, account.id)
    if file_path is None:
        return ManualBankUploadResult(parsed, recon, None, None)

    await enrich_matched_transactions(recon)

    upload = BankStatementUpload(
        account_id=account.id,
        bank=parsed.bank or account.bank,
        filename=safe_name,
        file_path=str(file_path),
        status="parsed",
        account_number=parsed.account_number,
        account_holder_name=parsed.account_holder_name,
        opening_balance=parsed.opening_balance,
        closing_balance=parsed.closing_balance,
        statement_period_start=parsed.statement_period_start,
        statement_period_end=parsed.statement_period_end,
        parsed_txn_count=len(recon["matched"]) + len(recon["missing"]),
        matched_count=len(recon["matched"]),
        missing_count=len(recon["missing"]),
        reconciliation_data=reconciliation_to_json(recon),
    )
    session.add(upload)
    await session.flush()

    # One bad row must not abort the whole manual upload.
    await import_missing_bank_txns(session, upload, parsed, account, recon)

    upload.reconciliation_data = reconciliation_to_json(recon)
    await refresh_upload_counts(session, upload)
    _dupes, _errs, skip_error = import_skip_summary(recon)
    if skip_error:
        upload.error = skip_error
    await emit_bank_snapshot(session, upload)
    await session.commit()
    await notify_balance_mismatches(upload, recon, account.label)
    return ManualBankUploadResult(parsed, recon, upload, None)


# ---------------------------------------------------------------------------
# End-to-end email processing
# ---------------------------------------------------------------------------


async def process_bank_statement_email(
    bank: str,
    raw_bytes: bytes,
    email_subject: str,
    source_id: int | None = None,
    password_hint: str | None = None,
) -> dict | None:
    """Try to process an email as a bank account statement.

    Returns a dict with bank_statement_upload_id and stats if successful, None
    otherwise.

    Args:
        bank: The bank of the fetch rule.
        raw_bytes: The raw email message.
        email_subject: The subject line. It must name a statement and must not name a
            card.
        source_id: The id of the email source, used in the saved file name.
        password_hint: The password hint from the email body, or None.

    Returns:
        The upload id and the import stats, or None when the email is not a
        bank statement that can be processed.
    """
    subject_lower = (email_subject or "").lower()

    # Must contain "statement"
    if "statement" not in subject_lower:
        return None

    # Accept bank account statements: "account statement" without "card"
    # Also accept generic "statement" that doesn't look like a CC statement
    is_bank_stmt = "account statement" in subject_lower and "card" not in subject_lower
    is_cc_stmt = any(
        kw in subject_lower for kw in ("credit card", "card statement", "cc statement")
    )
    if is_cc_stmt:
        return None  # Let the CC handler deal with it
    if not is_bank_stmt and "statement" in subject_lower:
        # Ambiguous — we'll try parsing and see if the PDF looks like a bank statement
        pass

    # Require at least one bank account for this bank; statements must not
    # auto-create accounts.
    async with async_session() as session:
        has_bank_account = (
            await session.execute(
                select(Account.id).where(
                    Account.bank == bank,
                    Account.type == "bank_account",
                    Account.active.is_(True),
                )
            )
        ).first() is not None
    if not has_bank_account:
        logger.info("Skipping bank statement path: no bank_account for bank=%s", bank)
        return None

    # Extract PDF attachments
    pdfs = extract_pdf_from_email(raw_bytes)
    if not pdfs:
        logger.info(
            "Bank statement email has no PDF attachment: bank=%s subject=%r",
            bank,
            email_subject[:80] if email_subject else "",
        )
        return None

    filename, pdf_bytes = pdfs[0]
    logger.info(
        "Found PDF in bank statement email: bank=%s file=%s (%d bytes)",
        bank,
        filename,
        len(pdf_bytes),
    )

    # Use pre-extracted hint from parse_email(), fall back to direct extraction
    if not password_hint:
        password_hint = extract_password_hint(raw_bytes, bank=bank)
    if password_hint:
        logger.info("Password hint: %s", password_hint)

    # Parse the PDF
    parsed = None
    try:
        parsed = await asyncio.to_thread(_parse_pdf_bytes_sync, pdf_bytes, bank)
    except ValueError as e:
        if "encrypt" not in str(e).lower() and "password" not in str(e).lower():
            logger.warning("Failed to parse bank statement PDF: %s", e)
            raise BankStatementProcessingError(
                f"Failed to parse {bank} statement PDF {filename!r}: {e}"
            ) from e

        # PDF is encrypted — try stored passwords
        fernet = get_fernet()
        async with async_session() as session:
            bank_accounts = (
                (
                    await session.execute(
                        select(Account).where(
                            Account.bank == bank,
                            Account.type == "bank_account",
                            Account.active.is_(True),
                        )
                    )
                )
                .scalars()
                .all()
            )

        passwords_to_try = []
        accounts_without_password = []
        for acc in bank_accounts:
            if not acc.statement_password:
                accounts_without_password.append(acc.label)
                continue
            try:
                pw = fernet.decrypt(acc.statement_password.encode()).decode()
                passwords_to_try.append((acc, pw))
            except Exception as e:
                logger.warning(
                    "Failed to decrypt stored statement_password for %s (%s): %s",
                    bank,
                    acc.label,
                    e,
                )
        logger.info(
            "Encrypted PDF: %d/%d bank accounts have a stored password for bank=%s (no password: %s)",
            len(passwords_to_try),
            len(bank_accounts),
            bank,
            accounts_without_password or "none",
        )

        for acc, pw in passwords_to_try:
            try:
                parsed = await asyncio.to_thread(
                    _parse_pdf_bytes_sync, pdf_bytes, bank, pw
                )
                logger.info(
                    "Decrypted bank statement PDF using stored password for %s (%s)",
                    bank,
                    acc.label,
                )
                break
            except Exception as e:
                logger.info(
                    "Stored password for %s (%s) did not unlock PDF: %s",
                    bank,
                    acc.label,
                    e,
                )
                continue

        if not parsed:
            # Save for manual retry
            safe_name = safe_upload_filename(filename)
            file_path = save_statement_pdf(pdf_bytes, safe_name)

            # Only attach if there's exactly one bank account for this bank;
            # otherwise we'd mis-attribute the PDF and (worse) leak the hint to
            # the wrong account.
            account = bank_accounts[0] if len(bank_accounts) == 1 else None
            if not account:
                logger.warning(
                    "Encrypted bank statement received but %d candidate accounts for bank=%s — leaving unassigned (%s)",
                    len(bank_accounts),
                    bank,
                    safe_name,
                )
            if account:
                async with async_session() as session:
                    upload = BankStatementUpload(
                        account_id=account.id,
                        bank=bank,
                        filename=safe_name,
                        file_path=str(file_path),
                        status="password_required",
                        error="PDF is encrypted — provide password via Statements page",
                    )
                    if (
                        password_hint
                        and not account.statement_password_hint
                        and (account_row := await session.get(Account, account.id))
                    ):
                        account_row.statement_password_hint = password_hint
                    session.add(upload)
                    await emit_bank_snapshot(session, upload)
                    await session.commit()
                    logger.info(
                        "Encrypted bank statement saved for manual password entry: %s",
                        safe_name,
                    )
                    return {
                        "bank_statement_upload_id": upload.id,
                        "matched": 0,
                        "missing": 0,
                        "imported": 0,
                    }
            raise BankStatementProcessingError(
                f"Encrypted {bank} statement PDF could not be decrypted with any "
                f"stored password and {len(bank_accounts)} candidate accounts exist "
                f"for this bank — leaving unassigned ({safe_name})"
            )
    except BankStatementProcessingError:
        raise
    except Exception as e:
        logger.exception("Failed to parse bank statement PDF")
        raise BankStatementProcessingError(
            f"Unexpected error processing {bank} statement PDF {filename!r}: {e}"
        ) from e

    # Verify it looks like a bank account statement (not a CC statement)
    # If the parsed result has no transactions, bail
    if not parsed.transactions:
        logger.info("Bank statement parsing returned no transactions for %s", filename)
        return None

    account = await _find_bank_account(bank, parsed)
    if account is None:
        return None

    # Reconcile
    async with async_session() as session:
        db_txns = (
            (
                await session.execute(
                    select(Transaction).where(Transaction.account_id == account.id)
                )
            )
            .scalars()
            .all()
        )

    recon = reconcile_bank_statement(parsed, list(db_txns), account.id)

    # Enrich before the reconciliation is stored. Enrichment marks the rows it
    # changed, and the statement page reads those markers from the stored
    # reconciliation, so the two must be written together. It runs on its own
    # session, which must commit before the session below holds a dirty upload.
    enriched = await enrich_matched_transactions(recon)

    # Save the PDF to disk
    safe_name = safe_upload_filename(filename)
    file_path = save_statement_pdf(pdf_bytes, safe_name)

    # Create BankStatementUpload and import missing transactions
    async with async_session() as session:
        # Store password hint on the account if we found one
        if password_hint:
            acct_row = await session.get(Account, account.id)
            if acct_row and not acct_row.statement_password_hint:
                acct_row.statement_password_hint = password_hint

        upload = BankStatementUpload(
            account_id=account.id,
            bank=parsed.bank or bank,
            filename=safe_name,
            file_path=str(file_path),
            status="parsed",
            account_number=parsed.account_number,
            account_holder_name=parsed.account_holder_name,
            opening_balance=parsed.opening_balance,
            closing_balance=parsed.closing_balance,
            statement_period_start=parsed.statement_period_start,
            statement_period_end=parsed.statement_period_end,
            parsed_txn_count=len(recon["matched"]) + len(recon["missing"]),
            matched_count=len(recon["matched"]),
            missing_count=len(recon["missing"]),
            reconciliation_data=reconciliation_to_json(recon),
        )
        session.add(upload)
        await session.flush()

        # Auto-import all missing transactions. Each row runs inside its own
        # SAVEPOINT so a single duplicate / constraint violation cannot abort
        # the entire statement import. The upload row stays committed with
        # whatever subset succeeded; failures are tagged on the missing
        # entries so the UI can show them.
        imported_rows = await import_missing_bank_txns(
            session, upload, parsed, account, recon
        )

        imported_txns: list[NotifiedTransaction] = []
        for txn in imported_rows:
            account_obj = (
                await session.get(Account, txn.account_id) if txn.account_id else None
            )
            card_obj = await session.get(Card, txn.card_id) if txn.card_id else None
            imported_txns.append(
                NotifiedTransaction(
                    txn.id,
                    {
                        "bank": txn.bank,
                        "direction": txn.direction,
                        "amount": txn.amount,
                        "counterparty": txn.counterparty,
                        "transaction_date": txn.transaction_date,
                        "transaction_time": txn.transaction_time,
                        "card_mask": txn.card_mask,
                        "account_label": build_account_label(account_obj, card_obj),
                        "channel": txn.channel,
                    },
                )
            )

        imported = len(imported_rows)
        upload.reconciliation_data = reconciliation_to_json(recon)
        await refresh_upload_counts(session, upload)
        _dupes, _errs, skip_error = import_skip_summary(recon)
        if skip_error:
            upload.error = skip_error
        await emit_bank_snapshot(session, upload)
        await session.commit()
        upload_id = upload.id

    # Notifications run outside the DB session so that network I/O does not
    # hold the session open.
    if imported_txns and should_notify_transactions():
        chat_id = get_telegram_chat_id()
        bulk_threshold = get_setting_int("telegram.bulk_threshold", 5)
        if len(imported_txns) <= bulk_threshold:
            for txn_id, txn_info in imported_txns:
                await send_transaction_notification(txn_id, txn_info, chat_id)
        else:
            await send_bulk_summary(
                len(imported_txns),
                chat_id,
                account_label=account.label,
                source="bank_statement",
                txns=imported_txns,
            )

    await notify_balance_mismatches(upload, recon, account.label)

    duplicate_count, import_error_count, _skip_msg = import_skip_summary(recon)
    logger.info(
        "Processed bank statement email: bank=%s account=%s matched=%d missing=%d "
        "imported=%d duplicates=%d errors=%d enriched=%d",
        bank,
        account.label,
        len(recon["matched"]),
        len(recon["missing"]),
        imported,
        duplicate_count,
        import_error_count,
        enriched,
    )
    return {
        "bank_statement_upload_id": upload_id,
        "matched": len(recon["matched"]),
        "missing": len(recon["missing"]),
        "imported": imported,
        "duplicates": duplicate_count,
        "import_errors": import_error_count,
        "enriched": enriched,
    }
