"""CC statement PDF parsing and reconciliation for financial-dashboard.

Provides:
- parse_statement(): parses a CC statement PDF file using cc-parser's
  extract_raw_pdf + get_parser("auto", ...) auto-detection pipeline.

- reconcile_statement(): matches statement transactions against existing DB
  transactions for an account by (date, amount, direction) with a ±1-day
  tolerance. Returns matched, missing (in statement but not DB), and extra
  (in DB but not statement) lists.

- enrich_matched_transactions(): writes statement narration back to the DB
  counterparty field for matched transactions where the existing counterparty
  is null or a generic placeholder (e.g. "payment received").

- extract_pdf_from_email(): extracts PDF attachments from raw RFC822 email
  bytes. Skips known non-statement PDFs (MITC, T&C docs).

- process_statement_email(): end-to-end pipeline called by fetcher.poll_all()
  when a normal email parse fails. Checks that the subject contains "statement",
  extracts the PDF, tries parsing with and without stored passwords, finds the
  matching Account, reconciles, auto-imports missing transactions, and creates
  a StatementUpload row.

- _find_account(): finds the existing credit card Account whose card the
  statement's mask denotes, via _match_account_by_mask (checking both
  account_number and cards table, comparing masks positionally rather than
  by last-4). Returns None unless exactly one account matches — statements
  do not auto-create accounts.

Inline imports (from financial_dashboard.db, financial_dashboard.linker) are
used inside async functions to avoid circular import issues.
"""

import asyncio
import email as email_lib
from collections import Counter
from collections.abc import Iterable, Mapping
import json
import logging
import re
import tempfile
import unicodedata
from difflib import SequenceMatcher
from datetime import date as date_type, time, timedelta
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import NamedTuple

from sqlalchemy import func, select, update
from sqlalchemy.exc import IntegrityError

from sqlalchemy.ext.asyncio import AsyncSession
from financial_dashboard.db import (
    Account,
    Card,
    StatementUpload,
    Transaction,
    async_session,
)

from financial_dashboard.config import get_fernet
from financial_dashboard.core.uploads import safe_upload_filename, save_statement_pdf
from financial_dashboard.core.masks import (
    mask_digits,
    mask_last4,
    mask_matches,
    normalize_mask,
    trailing_visible_digits,
)

# Aliased: the statement parser's row model shares its name with the DB model.
from cc_parser.parsers.models import (
    AdjustmentPair,
    ParsedStatement,
    Transaction as ParsedCcTransaction,
)
from cc_parser.parsers.narration import normalize_merchant_name
from bank_email_parser.models import Money, ParsedEmail

from financial_dashboard.integrations.parsers import parse_cc_statement_pdf
from financial_dashboard.services.categorization.engine import requeue_after_enrichment
from financial_dashboard.services.categorization.self_transfer import (
    apply_reference_self_transfer_rule,
)
from financial_dashboard.services.linker import (
    LinkContext,
    build_link_context,
    link_transaction,
)
from financial_dashboard.services.receivables import payment_state, sync_statuses
from financial_dashboard.services.snapshots import emit_cc_snapshot
from financial_dashboard.services.txn_merge import _normalized_currency
from financial_dashboard.services.statements.cycle import (
    apply_statement_facts,
    find_cycle_upload,
    parse_cc_amount,
    parse_cc_date,
)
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
from financial_dashboard.services.settings import (
    get_setting_int,
    get_telegram_chat_id,
    should_notify_transactions,
)
from financial_dashboard.services.telegram import (
    build_account_label,
    NotifiedTransaction,
    send_bulk_summary,
    send_transaction_notification,
)

# A fuel surcharge adds about 1% at settlement.
SETTLEMENT_BAND = Decimal("0.012")

# cc-parser tags a credit row that is bank-internal bookkeeping, not money
# that reached the card. HSBC prints one such ``CR`` row before each billed
# EMI instalment (``emi_installment_transfer``): it moves the instalment off
# the loan ledger, the debit twin bills it, and the payable amount does not
# change. Such a row is not a card transaction, so it must not become one.
INTERNAL_TRANSFER_CREDIT_REASONS = frozenset({"emi_installment_transfer"})

# ZWNJ / ZWJ: zero-width join controls that sit within a word in Indic and
# Perso-Arabic scripts, so they continue a word rather than bound it.
_JOIN_CONTROLS = ("\u200c", "\u200d")

# A run of plain separators between two other characters of a merchant name.
# Each run is one word break, so ``SAMPLE.COM`` names ``SAMPLE COM``. Other
# symbols, such as ``+`` or ``&``, and a separator at an edge, such as the
# ``*`` in ``SAMPLE*``, stay part of the name.
_MERCHANT_SEPARATORS = re.compile(r"(?<=[^\s.,/*-])[\s.,/*-]+(?=[^\s.,/*-])")

# The currency and amount that a statement prints after a foreign merchant.
_PRINTED_FOREIGN_AMOUNT = re.compile(r"\b([A-Z]{3}) (\d[\d,]*\.\d{2})$")

# The similarity two merchant names need when neither contains the other.
MERCHANT_SIMILARITY = 0.8

_CC_RECONCILIATION_GATES = (
    "account_scope",
    "direction_amount",
    "date_window_plus_minus_one_day",
    "registered_card_compatibility",
    "unique_unconsumed_candidate",
    "contention",
)

_CC_FOREIGN_GATES = (
    "account_scope",
    "direction",
    "date_window_plus_minus_one_day",
    "registered_card_compatibility",
    "printed_foreign_amount",
    "whole_word_merchant",
    "certain_pairing",
)

# A statement line as the reconciler holds it: (source list, direction, line).
StatementLine = tuple[str, str, ParsedCcTransaction]

_LINE_KEYS = (
    "stmt_idx",
    "stmt_list",
    "date",
    "amount",
    "direction",
    "narration",
    "counterparty",
    "card_number",
    "person",
)

_GENERIC_COUNTERPARTIES = {"payment received", "payment successful", "payment done"}

_MIN_TRUNCATED_CHARS = 4

# Some statements name an add-on holder only by the card's last 4 digits.
_ADDON_PERSON = re.compile(r"\s*addon\s*(\d{4})\s*", re.IGNORECASE)

_SKIP_PDF_NAMES = {
    "most important terms",
    "mitc",
    "terms & conditions",
    "terms and conditions",
    "tnc",
}


class MatchKey(NamedTuple):
    """What a statement row and a stored row must share to pair."""

    day: date_type
    amount: Decimal
    direction: str


class TwinKey(NamedTuple):
    """What a debit and its ledger twin both state."""

    card_number: str | None
    date: str
    amount: str
    narration: str


class DayKey(NamedTuple):
    """One day of stored rows that run one way."""

    day: date_type
    direction: str


class StoredAmount(NamedTuple):
    """The amount a stored row states, and its id."""

    amount: Decimal
    txn_id: int


class RefreshIdentity(NamedTuple):
    """What a refresh writes onto the stored row that a statement row wins."""

    narration: str
    holder: str | None


class ReachGroup(NamedTuple):
    """Lines and stored rows that reach each other, directly or through others."""

    lines: set[int]
    rows: set[int]


class CopyKey(NamedTuple):
    """What a statement row states, and so what its recorded copy states."""

    amount: Decimal
    day: date_type
    direction: str
    merchant: str


logger = logging.getLogger(__name__)


class CardLabel(NamedTuple):
    """The mask and the label of one registered card."""

    mask: str
    label: str | None


class PdfAttachment(NamedTuple):
    filename: str
    content: bytes


def parse_statement(
    pdf_path: Path, password: str | None = None, bank: str = "auto"
) -> ParsedStatement:
    """Parse a CC statement PDF. Returns a ParsedStatement.

    Args:
        pdf_path: The path of the PDF file.
        password: The PDF password, or None for an open file.
        bank: The bank whose statement parser must be used. ``auto`` detects it.

    Returns:
        The parsed statement.
    """
    return parse_cc_statement_pdf(pdf_path, password, bank=bank)


def format_cc_amount(amount: Decimal) -> str:
    """Render a ``Decimal`` in cc-parser's comma-grouped string shape.

    Args:
        amount: Decimal amount, e.g. ``Decimal("1234.56")``.

    Returns:
        Comma-grouped, two-decimal string, e.g. ``"1,234.56"``. Matches the
        shape cc-parser writes to ``parsed.statement_total_amount_due``, so
        summary-only and PDF-derived ``StatementUpload`` rows stay
        indistinguishable to downstream consumers.
    """
    return f"{amount:,.2f}"


def last4_from_card(card_str: str | None) -> str | None:
    """Extract last 4 digits from a card number string, or None if < 4.

    Args:
        card_str: The card number text, masked or not, or None.

    Returns:
        The last 4 digits, or None when the text has fewer than 4 digits.
    """
    return mask_last4(card_str)


def _extract_digits(card_str: str | None) -> str:
    """Extract all digit characters from a card string (even if < 4)."""
    return mask_digits(card_str)


def cc_card_compatible(db_card_mask: str | None, account_card_masks: list[str]) -> bool:
    """Could a DB row masked ``db_card_mask`` be a row on this account's
    statement?

    Asked only by the picker, to decide whether a pairing is allowed — never
    when assembling the evidence a row is judged against. Answering ``False``
    therefore costs a match and nothing more: the row keeps its candidates,
    claims nothing, and surfaces for a human.

    The question is asked at **account** grain: a DB row is compatible if its
    mask can be *any* card the account holds, primary or add-on. The statement
    row's own card field is deliberately not consulted — banks stamp the
    statement *header* mask onto every row they print, so read as per-row
    evidence it would turn every add-on card's transaction into a card
    conflict with the primary's header. Account scoping keeps this safe: the
    reconciler is handed one account's rows, so nothing here can match across
    accounts.

    Identity is positional, never a last-4: ``5100XXXXXXXX9012`` and
    ``4111XXXXXXXX9012`` are different cards that flatten to the same digits,
    while ``XX9012`` and the full masked PAN are one card in two spellings.
    ``mask_matches`` compares right-aligned, so visible digits conflict where
    they meet and wildcards absorb what a mask cannot see. That also makes a
    visible-digit floor unnecessary and harmful: a short mask like ``XX34``
    can only conflict on a digit it actually shows, and dismissing it as
    "unknown" would throw that evidence away.

    Either side unknown means unknown, not conflict: an absent or unreadable
    DB mask stays compatible, and an account recording no cards at all gates
    nothing.

    Args:
        db_card_mask: The DB row's card mask, as stored (not normalized).
        account_card_masks: Every card the account answers to, already
            normalized — see ``load_account_card_masks``. Collected once per
            reconcile, not per row.

    Returns:
        True when the mask can be a card of the account, or when either side is
        not known. False only when the visible digits conflict with all cards.
    """
    db_mask = normalize_mask(db_card_mask)
    if not db_mask or not account_card_masks:
        return True
    return any(mask_matches(db_mask, card_mask) for card_mask in account_card_masks)


def _identifies_one_card(mask: str, account_card_masks: list[str]) -> bool:
    """Whether ``mask`` singles out one card this account holds.

    True when it matches at least one registered card and every card it matches
    is mutually compatible — they could all be the one card. A wildcard-only,
    bank-prefix, or shared-suffix mask that spans two conflicting cards names no
    single card, so it is not an identification. ``mask`` is already normalized.
    """
    matched = [card for card in account_card_masks if mask_matches(mask, card)]
    if not matched:
        return False
    return all(
        mask_matches(matched[i], matched[j])
        for i in range(len(matched))
        for j in range(i + 1, len(matched))
    )


def _confirmed_same_card(
    stmt_card: str | None,
    db_card_mask: str | None,
    account_card_masks: list[str],
) -> bool:
    """True only when both masks single out the same registered card.

    Positional agreement alone is not enough: a short suffix such as ``XX12``
    can denote two cards one account holds. Both sides must resolve to one card,
    and ``mask_matches`` between them then settles identity — two masks that
    named different cards would conflict. See ``cc_card_compatible``.
    """
    stmt_mask, db_mask = normalize_mask(stmt_card), normalize_mask(db_card_mask)
    return (
        mask_matches(stmt_mask, db_mask)
        and _identifies_one_card(stmt_mask, account_card_masks)
        and _identifies_one_card(db_mask, account_card_masks)
    )


def _confirmed_different_card(stmt_card: str | None, db_card_mask: str | None) -> bool:
    """True only when both masks are known and identify different cards.

    Unknown on either side is not a conflict.
    """
    stmt_mask, db_mask = normalize_mask(stmt_card), normalize_mask(db_card_mask)
    return bool(stmt_mask) and bool(db_mask) and not mask_matches(stmt_mask, db_mask)


def _refresh_identity(txn: ParsedCcTransaction) -> RefreshIdentity:
    """Everything a refresh would write onto the DB row a statement row wins.

    Two statement rows with equal identities are interchangeable as *winners*:
    pairing either with the same DB row leaves it holding the same value. On
    this path a refresh writes the narration and the cardholder.
    """
    return RefreshIdentity((txn.narration or "").strip(), card_holder_name(txn.person))


def _match_key(txn_date: date_type, amount: Decimal, direction: str) -> MatchKey:
    return MatchKey(txn_date, amount, direction)


def settles_within_band(settled: Decimal, authorised: Decimal) -> bool:
    """Returns whether the difference between two amounts is within the settlement band.

    Calculates the tolerance from the larger amount to make comparisons symmetric.

    Args:
        settled: The amount on the statement.
        authorised: The amount of the stored alert.

    Returns:
        True when the two amounts can be one charge that settled at a slightly
        different value.
    """
    gap, larger = abs(settled - authorised), max(abs(settled), abs(authorised))
    return gap <= larger * SETTLEMENT_BAND


def _ledger_twin_key(txn: ParsedCcTransaction) -> TwinKey:
    return TwinKey(txn.card_number, txn.date, txn.amount, txn.narration.upper())


def internal_transfer_debit_twins(
    debits: list[ParsedCcTransaction],
) -> Counter[TwinKey]:
    """Count the debit rows a tagged credit may claim as its ledger twin.

    The tag alone is not proof. cc-parser sets it from the narration, and
    only treats the row as a transfer when a debit twin with the same date,
    amount and narration exists. A tagged credit with no twin is a real
    credit, such as a reversed instalment, and must stay a transaction.

    The result is a count, not a set: each debit row is one twin, so two
    tagged credits cannot both claim it. The key carries the card number, so
    a row on one card cannot claim a twin on another.

    Args:
        debits: The debit rows of the statement.

    Returns:
        The number of debit rows for each twin key.
    """
    return Counter(_ledger_twin_key(txn) for txn in debits)


def claim_internal_transfer_twin(
    txn: ParsedCcTransaction,
    twins: Counter[TwinKey],
) -> bool:
    """Claim a debit twin for a tagged credit row.

    Args:
        txn: A cc-parser credit row from ``parsed.payments_refunds``.
        twins: Unclaimed debit twins, from ``internal_transfer_debit_twins``.
            A successful claim consumes one.

    Returns:
        True when ``credit_reasons`` names an internal transfer and an
        unclaimed debit twin exists on the same statement. The row is then
        bank-internal bookkeeping, not a transaction.
    """
    if txn.credit_reasons not in INTERNAL_TRANSFER_CREDIT_REASONS:
        return False
    key = _ledger_twin_key(txn)
    if twins[key] <= 0:
        return False
    twins[key] -= 1
    return True


def _normalize_narration(text: str | None) -> str:
    """Compose (NFC), lower-case, and collapse whitespace for a containment
    comparison.

    NFC folds a decomposed accent (``E`` + combining acute) back into its
    single precomposed character, so a short counterparty cannot match across
    an accented boundary: ``CAFÉTERIA`` composes to a single ``É`` and no
    longer contains ``CAFE``. Composition is canonical, not compatibility, so
    distinct accented names stay distinct (``CAFE`` does not match ``CAFÉ``)
    and forms like the digit ``①`` are left alone.
    """
    if not text:
        return ""
    return unicodedata.normalize("NFC", " ".join(text.split()).casefold())


def _is_word_char(ch: str) -> bool:
    """Whether a character continues a word, for boundary checks.

    Word constituents are alphanumerics, combining marks (Unicode category
    ``M*``, any script), connector punctuation (``Pc``, which includes the
    underscore), and the ZWNJ/ZWJ join controls. A match adjacent to any of
    these sits inside a longer word. ``re``'s ``\\w`` misses the marks and join
    controls, so it lets a short token match across a decomposed accent, a
    Devanagari matra, or a Perso-Arabic ZWNJ.
    """
    if not ch:
        return False
    if ch in _JOIN_CONTROLS:
        return True
    category = unicodedata.category(ch)
    return ch.isalnum() or category == "Pc" or category.startswith("M")


def _contains_whole_token(haystack: str, needle: str) -> bool:
    """Whether ``needle`` occurs in ``haystack`` bounded by non-word characters
    on both sides, judged by ``_is_word_char``.

    Plain string search, so regex metacharacters in ``needle`` (e.g. the ``*``
    in ``raz*swiggy``) are literal and there is no backtracking.
    """
    if not needle:
        return False
    length = len(needle)
    start = 0
    while (index := haystack.find(needle, start)) != -1:
        before = haystack[index - 1] if index > 0 else ""
        after = haystack[index + length] if index + length < len(haystack) else ""
        if not _is_word_char(before) and not _is_word_char(after):
            return True
        start = index + 1
    return False


def _fold_separators(text: str) -> str:
    """Turn each inner run of plain separators into one space.

    Args:
        text: A narration already passed through ``_normalize_narration``.

    Returns:
        ``text`` with each ``_MERCHANT_SEPARATORS`` run as one space.
        ``sample.com`` gives ``sample com``. ``sample*`` stays ``sample*``.
    """
    return _MERCHANT_SEPARATORS.sub(" ", text)


def _same_merchant(row_narration: str | None, db_txn: Transaction) -> bool:
    """Returns whether a statement description and a stored transaction match the same
    merchant.

    Compares normalized names using substring checks and similarity ratios.
    """
    narration = normalize_merchant_name(row_narration or "")
    stored = normalize_merchant_name(db_txn.counterparty or "")
    if not narration or not stored:
        return False

    short, long = sorted((narration, stored), key=len)
    if short in long:
        return True
    return SequenceMatcher(None, narration, stored).ratio() >= MERCHANT_SIMILARITY


def _counterparty_singles_out(row_narration: str | None, db_txn: Transaction) -> bool:
    """Whether a statement row specifically names one DB candidate.

    True when the candidate's counterparty appears as a whole word-bounded run
    inside the row narration, or the two narrations are equal after
    normalization. Token overlap is deliberately avoided, and containment is
    word-bounded so a short counterparty cannot match inside an unrelated
    longer word (``MOB`` must not be read inside ``MOBILE`` or ``MOBILÉ``, nor
    ``राम`` inside ``रामा``). Containment also holds when each inner run of
    plain separators is one space, so ``SAMPLE.COM`` names ``SAMPLE COM``.

    Args:
        row_narration: The statement row's narration.
        db_txn: The stored candidate transaction.

    Returns:
        True when the row names the candidate.
    """
    narration = _normalize_narration(row_narration)
    if not narration:
        return False
    counterparty = _normalize_narration(db_txn.counterparty)
    if counterparty and (
        _contains_whole_token(narration, counterparty)
        or _contains_whole_token(
            _fold_separators(narration), _fold_separators(counterparty)
        )
    ):
        return True
    db_narration = _normalize_narration(db_txn.raw_description)
    return bool(db_narration) and db_narration == narration


def _is_glued_prefix(row_narration: str | None, db_txn: Transaction) -> bool:
    """Whether a narration is the counterparty plus one glued word of letters.

    HDFC prints ``SAMPLE FOOD`` + ``MUMBAI`` as ``SAMPLE FOODMUMBAI``. The
    rule does not prove that the glued word is a city.
    """
    narration = _normalize_narration(row_narration)
    counterparty = _normalize_narration(db_txn.counterparty)
    return (
        len(counterparty) >= 8
        and (" " in counterparty or "*" in counterparty)
        and narration.startswith(counterparty)
        and narration[len(counterparty) :].isalpha()
    )


def _row_names(
    stmt_idx: int,
    cids: set[int],
    txn_by_idx: dict[int, ParsedCcTransaction],
    db_by_id: dict[int, Transaction],
) -> set[int]:
    """The candidates a statement row names as its own.

    A candidate on a confirmed different card is never named. The
    reachability sets are card-blind, so the card check is applied here. A
    whole-word or exact match outranks a glued prefix. A glued prefix counts
    only when the row names no candidate by a whole-word or exact match. Thus
    a short merchant name cannot rival a longer one.
    """
    row = txn_by_idx[stmt_idx]
    same_card = [
        cid
        for cid in cids
        if not _confirmed_different_card(row.card_number, db_by_id[cid].card_mask)
    ]
    whole = {
        cid
        for cid in same_card
        if _counterparty_singles_out(row.narration, db_by_id[cid])
    }
    return whole or {
        cid for cid in same_card if _is_glued_prefix(row.narration, db_by_id[cid])
    }


def _resolve_contested_by_counterparty(
    contested: list[dict],
    candidate_sets: dict[int, set[int]],
    txn_by_idx: dict,
    db_by_id: dict,
) -> set[int]:
    """Reassign contested winners that each name one distinct candidate.

    A group of statement rows tied on amount, date, and direction with no
    reference is only a genuine tie when their narrations cannot tell the
    candidates apart. It resolves only when the naming is unambiguous on both
    sides of the pairing:

    - Row side: every contested winner names exactly one of the candidates it
      can reach — claimed by the greedy pass or not. A row that also names an
      unclaimed tied candidate is ambiguous and stays demoted, so the outcome
      never turns on which candidates the greedy pass happened to claim.
    - Candidate side: every won candidate is named by exactly one reaching row.
      A rival that lost the greedy race, or a same-tie duplicate, still counts,
      so it spoils the resolution instead of being ignored.

    When both hold, the greedy pick merely crossed the pairing: rewrite each
    entry's ``db_txn_id`` to the named candidate and keep the match.
    Reassignment stays within the candidates the group already won, so the
    group's total claim never grows. Returns the ``id(entry)`` of every entry
    that resolved and must not be demoted; anything else stays contested.
    """
    resolved: set[int] = set()
    if len(contested) < 2:
        return resolved

    # Group contested entries by shared reachability: two entries belong to the
    # same tie when their candidate windows overlap.
    parent = list(range(len(contested)))

    def find(x: int) -> int:
        """Find the root of the group that holds an item.

        The function shortens the path to the root as it walks.

        Args:
            x: The index of the item.

        Returns:
            The index of the root item of the group.
        """
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        """Join the groups of two items into one group.

        Args:
            a: The index of the first item.
            b: The index of the second item.
        """
        parent[find(a)] = find(b)

    for i in range(len(contested)):
        for j in range(i + 1, len(contested)):
            si = candidate_sets.get(contested[i]["stmt_idx"], set())
            sj = candidate_sets.get(contested[j]["stmt_idx"], set())
            if si & sj:
                union(i, j)

    groups: dict[int, list[int]] = {}
    for i in range(len(contested)):
        groups.setdefault(find(i), []).append(i)

    for members in groups.values():
        if len(members) < 2:
            continue
        entries = [contested[i] for i in members]
        entry_by_row = {entry["stmt_idx"]: entry for entry in entries}
        group_rows = set(entry_by_row)
        # Each contested winner holds one distinct greedily-won candidate.
        group_candidate_ids = {entry["db_txn_id"] for entry in entries}

        # Row side: each winner names exactly one candidate it can reach, and
        # that candidate is one the group won (an unclaimed candidate cannot be
        # reassigned without growing the claim, so its naming only adds doubt).
        assignment: dict[int, int] = {}  # stmt_idx -> candidate id
        singled_out = True
        for stmt_idx in group_rows:
            named = _row_names(
                stmt_idx, candidate_sets.get(stmt_idx, set()), txn_by_idx, db_by_id
            )
            if len(named) != 1 or not named <= group_candidate_ids:
                singled_out = False
                break
            assignment[stmt_idx] = next(iter(named))
        if not singled_out:
            continue
        # The winners must pair bijectively with the candidates they won.
        if set(assignment.values()) != group_candidate_ids:
            continue

        # Candidate side: every won candidate is named by exactly one reaching
        # row. A rival that lost the greedy race, or a same-tie duplicate, still
        # counts, so a genuinely contended candidate spoils the resolution.
        contesting_rows = {
            stmt_idx
            for stmt_idx, reachable in candidate_sets.items()
            if reachable & group_candidate_ids
        }
        spoiled = any(
            sum(
                1
                for stmt_idx in contesting_rows
                if cid
                in _row_names(stmt_idx, candidate_sets[stmt_idx], txn_by_idx, db_by_id)
            )
            != 1
            for cid in group_candidate_ids
        )
        if spoiled:
            continue

        for stmt_idx, cid in assignment.items():
            entry = entry_by_row[stmt_idx]
            db_txn = db_by_id[cid]
            entry["db_txn_id"] = db_txn.id
            entry["db_counterparty"] = db_txn.counterparty
            entry["db_reference"] = db_txn.reference_number
            entry["db_date"] = str(db_txn.transaction_date)
            # The greedy reason described the candidate this row first won; a
            # cross-date swap can make it stale, so recompute exact-vs-offset
            # from the reassigned candidate.
            row_date = parse_cc_date(txn_by_idx[stmt_idx].date)
            entry["decision_reason"] = (
                "matched_exact_date"
                if db_txn.transaction_date == row_date
                else "matched_date_offset"
            )
            resolved.add(id(entry))
    return resolved


def _reach_group(
    start: int, candidate_sets: dict[int, set[int]], users: dict[int, set[int]]
) -> ReachGroup:
    """Collect every line and row that ``start`` reaches through shared rows.

    Args:
        start: The index of a line with candidates.
        candidate_sets: Each line's reachable rows, in or near the band.
        users: Each row ID mapped to the indexes of the lines that reach it.

    Returns:
        The lines and the rows of the group.
    """
    lines, rows, frontier = {start}, set(), [start]
    while frontier:
        for row_id in candidate_sets[frontier.pop()] - rows:
            rows.add(row_id)
            frontier.extend(users[row_id] - lines)
            lines |= users[row_id]
    return ReachGroup(lines, rows)


def _pair_exact_ties(
    stmt_txns: list[StatementLine],
    candidate_sets: dict[int, set[int]],
    exact_sets: dict[int, set[int]],
    db_by_id: dict[int, Transaction],
    account_card_masks: list[str],
    matched: list[dict],
    missing: list[dict],
    unsure: set[int],
) -> set[int]:
    """Pair a closed group of same-amount lines with same-amount rows.

    Two equal card payments on one day give two lines and two alerts. No
    narration names an alert, so contention cannot tell which alert is which
    line. The ledger does not care: it holds two rows either way. Any pairing
    is then correct, so the lines pair in date order.

    A statement never prints a purchase twice, so each line is a real event.
    When the group has more lines than rows, the lines left over are new and
    import. When it has more rows than lines, the rows left over stay as they
    are.

    A group pairs only when all of these are true:

    - No line or row outside the group reaches into it.
    - The group has at least three lines and rows in total.
    - Every line and every row has the same amount and direction.
    - Every row can be on a card of this account and on the card of each line.
    - No row has a reference. A row's counterparty is blank, generic, or named
      by every line.
    - A row that names a cardholder pairs with a line of that holder. Each
      such row takes the first free line of its holder, in date order. A
      row of a holder that no free line has leaves the group unpaired.
    - Then each free line, in date order, takes the first free row it
      reaches that names no holder.
    - This pairs as many lines as the smaller side holds.

    Other groups stay as they are.

    Args:
        stmt_txns: The statement's lines, indexed by ``stmt_idx``.
        candidate_sets: Each line's reachable rows, in or near the band.
        exact_sets: Each line's reachable rows of the same amount.
        db_by_id: The account's rows by ID.
        account_card_masks: Every card the account answers to.
        matched: The matched entries. A group's paired lines are added, and its
            old entries are removed.
        missing: The missing entries. A group's lines left over are added as
            new rows to import, and its old entries are removed.
        unsure: The indexes of contested and held lines. Only a group that
            holds one of them is examined.

    Returns:
        The indexes of every line in a group that paired.
    """
    users: dict[int, set[int]] = {}
    for idx, rows in candidate_sets.items():
        for row_id in rows:
            users.setdefault(row_id, set()).add(idx)
    entries = {entry["stmt_idx"]: entry for entry in (*matched, *missing)}
    seen: set[int] = set()
    paired: set[int] = set()
    for start in sorted(unsure):
        if start in seen:
            continue
        lines, rows = _reach_group(start, candidate_sets, users)
        seen |= lines
        if len(lines) + len(rows) < 3:
            continue
        line_txns = [stmt_txns[idx] for idx in lines]
        keys = {
            (parse_cc_amount(txn.amount), direction) for _l, direction, txn in line_txns
        }
        if len(keys) != 1:
            continue
        [(amount, direction)] = keys
        group_rows = [db_by_id[row_id] for row_id in rows]
        if not all(
            Decimal(str(row.amount)) == amount
            and row.direction == direction
            and not row.reference_number
            and cc_card_compatible(row.card_mask, account_card_masks)
            and not any(
                _confirmed_different_card(txn.card_number, row.card_mask)
                for _l, _d, txn in line_txns
            )
            and (
                _normalize_narration(row.counterparty) in ("", *_GENERIC_COUNTERPARTIES)
                or all(
                    _counterparty_singles_out(txn.narration, row)
                    for _l, _d, txn in line_txns
                )
            )
            for row in group_rows
        ):
            continue
        ordered_rows = sorted(
            group_rows,
            key=lambda row: (
                row.transaction_date,
                row.transaction_time or time.min,
                row.id,
            ),
        )
        ordered_lines = sorted(
            lines, key=lambda idx: (parse_cc_date(stmt_txns[idx][2].date), idx)
        )
        holders = {idx: card_holder_name(stmt_txns[idx][2].person) for idx in lines}
        pairs: dict[int, Transaction] = {}
        closed = False
        for row in ordered_rows:
            if (holder := card_holder_name(row.card_holder)) is None:
                continue
            idx = next(
                (
                    idx
                    for idx in ordered_lines
                    if idx not in pairs
                    and holders[idx] == holder
                    and row.id in exact_sets[idx]
                ),
                None,
            )
            if idx is None:
                break
            pairs[idx] = row
        else:
            closed = True
            for idx in ordered_lines:
                if idx in pairs:
                    continue
                if (
                    row := next(
                        (
                            row
                            for row in ordered_rows
                            if card_holder_name(row.card_holder) is None
                            and row.id in exact_sets[idx]
                            and row not in pairs.values()
                        ),
                        None,
                    )
                ) is not None:
                    pairs[idx] = row
        if not closed or len(pairs) != min(len(lines), len(rows)):
            continue
        for idx in lines:
            entry = entries[idx]
            (matched if any(e is entry for e in matched) else missing).remove(entry)
            line = {key: entry[key] for key in _LINE_KEYS}
            if (row := pairs.get(idx)) is None:
                missing.append(
                    line
                    | {
                        "ambiguous": False,
                        "settlement_hold": False,
                        "imported": False,
                        "imported_txn_id": None,
                        **candidate_evidence(
                            candidate_sets[idx],
                            reason="unpaired_exact_tie",
                            gates=_CC_RECONCILIATION_GATES,
                        ),
                    }
                )
            else:
                matched.append(
                    line
                    | {
                        "db_txn_id": row.id,
                        "db_counterparty": row.counterparty,
                        "db_reference": row.reference_number,
                        "db_date": str(row.transaction_date),
                        **candidate_evidence(
                            candidate_sets[idx],
                            reason="matched_exact_tie",
                            gates=_CC_RECONCILIATION_GATES,
                        ),
                    }
                )
            paired.add(idx)
    matched.sort(key=lambda entry: entry["stmt_idx"])
    return paired


def _names_foreign_row(narration: str, row: Transaction) -> bool:
    """Tell if a statement line names one foreign-currency row.

    The row's counterparty must occur in the narration as a whole word. When
    the narration prints a foreign amount, the row must also have that
    currency and amount. The counterparty can then be a cut form of the
    narration. A row with a manual rupee amount has no foreign amount to
    compare.

    Args:
        narration: The line's narration.
        row: The foreign-currency row.

    Returns:
        True when the line names the row.
    """
    named = _counterparty_singles_out(narration, row)
    printed = _PRINTED_FOREIGN_AMOUNT.search(narration)
    currency = _normalized_currency(row.currency)
    if printed is None or currency == "INR":
        return named
    cut = _alnum_upper(row.counterparty or "")
    return (currency, row.amount) == (printed[1], parse_cc_amount(printed[2])) and (
        named
        or len(cut) >= _MIN_TRUNCATED_CHARS
        and _alnum_upper(narration).startswith(cut)
    )


def _foreign_candidates(
    txn: ParsedCcTransaction,
    direction: str,
    foreign: list[Transaction],
    account_card_masks: list[str],
) -> frozenset[int]:
    """Return the foreign-currency rows that can be one rupee statement line.

    The rupee amount cannot pair the two, so the card, direction, date and
    merchant must, with the foreign amount when the line prints it.

    Args:
        txn: The statement line.
        direction: The line's direction, ``debit`` or ``credit``.
        foreign: The account's foreign-currency rows.
        account_card_masks: Every card the account answers to.

    Returns:
        The IDs of the rows that can be this line. Empty when the line's date
        or amount does not parse.
    """
    try:
        txn_date = parse_cc_date(txn.date)
        parse_cc_amount(txn.amount)
    except ValueError, InvalidOperation:
        return frozenset()
    return frozenset(
        row.id
        for row in foreign
        if row.direction == direction
        and row.transaction_date is not None
        and abs(row.transaction_date - txn_date) <= timedelta(days=1)
        and cc_card_compatible(row.card_mask, account_card_masks)
        and _names_foreign_row(txn.narration, row)
    )


def _certain_group(
    lines: list[int],
    rows: frozenset[int],
    users: dict[int, set[int]],
    stmt_txns: list[StatementLine],
    db_by_id: dict[int, Transaction],
) -> bool:
    """Tell if every pairing of the lines with the rows writes the same values.

    No other line may name these rows, and the counts must be equal. All lines
    must have one amount and narration, and all rows one amount and currency.

    Args:
        lines: The indexes of the lines that name exactly ``rows``.
        rows: The IDs of the foreign rows these lines name.
        users: Each foreign row ID mapped to the indexes of every line that
            names it.
        stmt_txns: The statement's lines, indexed by ``stmt_idx``.
        db_by_id: The foreign rows by ID.

    Returns:
        True when the lines can pair with the rows in any order.
    """
    if any(users[row_id] - set(lines) for row_id in rows) or len(lines) != len(rows):
        return False
    line_values = {
        (parse_cc_amount(stmt_txns[i][2].amount), _refresh_identity(stmt_txns[i][2]))
        for i in lines
    }
    row_values = {
        (db_by_id[r].amount, _normalized_currency(db_by_id[r].currency)) for r in rows
    }
    return len(line_values) == len(row_values) == 1


def _foreign_match(entry: dict, row: Transaction) -> dict:
    """Return the ``matched`` entry for a line paired with a foreign row.

    Args:
        entry: The line's ``missing`` entry.
        row: The foreign-currency row the line pairs with.

    Returns:
        The entry. ``foreign_amount`` tells enrichment to write the rupee
        amount onto the row.
    """
    return {key: entry[key] for key in _LINE_KEYS} | {
        "db_txn_id": row.id,
        "db_counterparty": row.counterparty,
        "db_reference": row.reference_number,
        "db_date": str(row.transaction_date),
        "foreign_amount": str(row.amount),
        **candidate_evidence(
            {row.id}, reason="matched_foreign_currency", gates=_CC_FOREIGN_GATES
        ),
    }


def _pair_foreign_alerts(
    stmt_txns: list[StatementLine],
    db_transactions: list[Transaction],
    account_card_masks: list[str],
    matched: list[dict],
    missing: list[dict],
) -> None:
    """Pair unmatched rupee statement lines with foreign-currency alert rows.

    An alert for a foreign spend carries the foreign amount. The statement
    prints the rupee amount. A certain pairing moves the line from ``missing``
    to ``matched``. Any other line stays and imports. A merge with the
    ``currency`` override can then fold its alert into it. A matched or held
    line does not pair, but it still contends for the rows it names.

    Args:
        stmt_txns: The statement's lines, indexed by ``stmt_idx``.
        db_transactions: The account's rows.
        account_card_masks: Every card the account answers to.
        matched: The matched entries. Paired lines are added.
        missing: The missing entries. Paired lines are removed.
    """
    taken = {entry["db_txn_id"] for entry in matched}
    foreign = [
        r
        for r in db_transactions
        if (_normalized_currency(r.currency) != "INR" or r.amount_source == "manual")
        and r.id not in taken
    ]
    if not foreign:
        return
    # Every line contends for the rows it names. Only an unmatched line that
    # nothing holds may pair.
    links = {
        idx: rows
        for idx, (_list, direction, txn) in enumerate(stmt_txns)
        if (rows := _foreign_candidates(txn, direction, foreign, account_card_masks))
    }
    users: dict[int, set[int]] = {}
    for idx, rows in links.items():
        for row_id in rows:
            users.setdefault(row_id, set()).add(idx)
    db_by_id = {row.id: row for row in foreign}
    entries = {entry["stmt_idx"]: entry for entry in missing}
    held = set(links) - {
        idx for idx, entry in entries.items() if not entry.get("ambiguous")
    }
    for rows in {named for idx, named in links.items() if idx not in held}:
        lines = sorted(
            idx for idx, named in links.items() if named == rows and idx not in held
        )
        if not _certain_group(lines, rows, users, stmt_txns, db_by_id):
            continue
        for idx, row_id in zip(lines, sorted(rows)):
            matched.append(_foreign_match(entries[idx], db_by_id[row_id]))
            missing.remove(entries[idx])


def reconcile_statement(
    parsed: ParsedStatement,
    db_transactions: list,
    account_id: int,
    account_card_masks: list[str],
) -> dict:
    """Match statement transactions against DB transactions.

    Args:
        parsed: The parsed statement.
        db_transactions: This account's DB rows to reconcile against.
        account_id: The account the statement was resolved to.
        account_card_masks: Every card the account answers to, normalized —
            see ``load_account_card_masks``. Required rather than defaulted,
            because an empty list legitimately disables the card check and a
            caller that forgot to look the masks up would silently get that.

    Returns a dict with matched, missing, and extra lists.

    Returns:
        The reconciliation, with the ``matched``, ``missing`` and ``extra``
        lists.
    """
    # A voided charge never posts, so a same-amount statement row is a new charge.
    # A row a statement imported did post, so it stays a candidate.
    db_transactions = [
        txn
        for txn in db_transactions
        if not txn.voided or txn.statement_upload_id is not None
    ]
    # Build all statement transactions (debits + credits)
    # Adjustment pairs reference the same Transaction objects already in
    # parsed.transactions / parsed.payments_refunds, so we do NOT re-add them.
    stmt_txns = []
    for txn in parsed.transactions or []:
        stmt_txns.append(("transactions", "debit", txn))
    twins = internal_transfer_debit_twins(parsed.transactions or [])
    for txn in parsed.payments_refunds or []:
        # Not a candidate-set predicate: the row is dropped as a non-transaction
        # before any DB lookup, so it can neither match nor import.
        if claim_internal_transfer_twin(txn, twins):
            continue
        stmt_txns.append(("payments_refunds", "credit", txn))

    # Build DB candidate pool indexed by (date, amount, direction) for fast lookup
    # Each key maps to a list of DB transactions (multiple txns can share the same key)
    db_pool: dict[MatchKey, list] = {}
    for db_txn in db_transactions:
        # Only a rupee row can match a statement row.
        if _normalized_currency(db_txn.currency) != "INR":
            continue
        if db_txn.transaction_date and db_txn.amount is not None:
            key = _match_key(
                db_txn.transaction_date, Decimal(str(db_txn.amount)), db_txn.direction
            )
            db_pool.setdefault(key, []).append(db_txn)

    # Each statement row's evidence set (see ``contention``): this account's
    # DB rows in its date/amount/direction window, built from the pool before
    # any row draws from it so a rival stays visible after it loses. The card
    # check deliberately stays out: it is judged against the account's
    # registered cards, and that registry drifts (an add-on nobody recorded,
    # or one deleted after its transactions were stored), so a card conflict
    # must surface as ambiguity — the picker declines the pairing and the row
    # is held back — rather than empty the set and read as "import it".
    pool_snapshot: dict[MatchKey, list] = {
        key: list(rows) for key, rows in db_pool.items()
    }

    # Group by day and direction, so a band check reads three days, not the whole pool.
    by_day: dict[DayKey, list[StoredAmount]] = {}

    for (day, amount, direction), rows in pool_snapshot.items():
        bucket = by_day.setdefault(DayKey(day, direction), [])
        bucket.extend(StoredAmount(amount, row.id) for row in rows)

    def _reachable(
        amount: Decimal, direction: str, txn_date: date_type
    ) -> list[StoredAmount]:
        """Returns the stored rows within one day and inside the settlement band."""
        return [
            stored
            for offset in (0, -1, 1)
            for stored in by_day.get(
                DayKey(txn_date + timedelta(days=offset), direction), []
            )
            if settles_within_band(amount, stored.amount)
        ]

    candidate_sets: dict[int, set[int]] = {}
    exact_sets: dict[int, set[int]] = {}
    rows_by_id = {db_txn.id: db_txn for db_txn in db_transactions}
    for stmt_idx, (_stmt_list, direction, txn) in enumerate(stmt_txns):
        try:
            amount = parse_cc_amount(txn.amount)
            banded = _reachable(amount, direction, parse_cc_date(txn.date))
            exact_sets[stmt_idx] = {s.txn_id for s in banded if s.amount == amount}
            # A banded row must name the same merchant. An exact amount need not.
            candidate_sets[stmt_idx] = {
                s.txn_id
                for s in banded
                if s.amount == amount
                or _same_merchant(txn.narration, rows_by_id[s.txn_id])
            }
        except ValueError, InvalidOperation:
            continue

    matched = []
    missing = []

    for stmt_idx, (stmt_list, direction, txn) in enumerate(stmt_txns):
        try:
            amount = parse_cc_amount(txn.amount)
            txn_date = parse_cc_date(txn.date)
        except ValueError, InvalidOperation:
            # Can't parse — treat as missing
            missing.append(
                {
                    "stmt_idx": stmt_idx,
                    "stmt_list": stmt_list,
                    "date": txn.date,
                    "amount": txn.amount,
                    "direction": direction,
                    "narration": txn.narration,
                    "counterparty": txn.counterparty,
                    "card_number": txn.card_number,
                    "person": txn.person,
                    "imported": False,
                    "imported_txn_id": None,
                    **candidate_evidence(
                        set(),
                        reason="unparseable_statement_identity",
                        gates=("parse_amount", "parse_date"),
                    ),
                }
            )
            continue

        # Try exact date, then +/-1 day
        found = False
        for date_offset in (0, -1, 1):
            candidate_date = txn_date + timedelta(days=date_offset)
            key = _match_key(candidate_date, amount, direction)
            candidates = db_pool.get(key, [])
            # Greedy, but never across a known card conflict: a row on a card
            # this account does not hold is not this transaction, and taking it
            # would both corrupt that row's narration and swallow this
            # statement row.
            pick = next(
                (
                    idx
                    for idx, cand in enumerate(candidates)
                    if cc_card_compatible(cand.card_mask, account_card_masks)
                ),
                None,
            )
            if pick is not None:
                db_txn = candidates.pop(pick)
                if not candidates:
                    del db_pool[key]
                matched.append(
                    {
                        "stmt_idx": stmt_idx,
                        "stmt_list": stmt_list,
                        "date": txn.date,
                        "amount": txn.amount,
                        "direction": direction,
                        "narration": txn.narration,
                        "counterparty": txn.counterparty,
                        "card_number": txn.card_number,
                        "person": txn.person,
                        "db_txn_id": db_txn.id,
                        "db_counterparty": db_txn.counterparty,
                        "db_reference": db_txn.reference_number,
                        "db_date": str(db_txn.transaction_date),
                        **candidate_evidence(
                            candidate_sets.get(stmt_idx, set()),
                            reason=(
                                "matched_exact_date"
                                if date_offset == 0
                                else "matched_date_offset"
                            ),
                            gates=_CC_RECONCILIATION_GATES,
                        ),
                    }
                )
                found = True
                break

        if not found:
            missing.append(
                {
                    "stmt_idx": stmt_idx,
                    "stmt_list": stmt_list,
                    # No DB match, but a non-empty candidate set means it may
                    # only have lost a race — hold it back, don't import.
                    "ambiguous": contended_miss(candidate_sets[stmt_idx]),
                    # Only a row near an alert's amount is recorded and asked about.
                    "settlement_hold": contended_miss(candidate_sets[stmt_idx])
                    and not exact_sets[stmt_idx],
                    "date": txn.date,
                    "amount": txn.amount,
                    "direction": direction,
                    "narration": txn.narration,
                    "counterparty": txn.counterparty,
                    "card_number": txn.card_number,
                    "person": txn.person,
                    "imported": False,
                    "imported_txn_id": None,
                    **candidate_evidence(
                        candidate_sets.get(stmt_idx, set()),
                        reason=(
                            "candidate_refused_or_consumed"
                            if candidate_sets.get(stmt_idx)
                            else "no_candidate"
                        ),
                        gates=_CC_RECONCILIATION_GATES,
                    ),
                }
            )

    # Demote contested winners. The pick is greedy, so a winner won on
    # statement order, which is not evidence: where a rival also reached its
    # DB row, committing the winner would let enrichment write the wrong
    # narration and swallow the winner's own — possibly new — transaction.
    # Exception: rivals with equal refresh identities are interchangeable as
    # winners (either pairing lands the same narration), so the winner keeps
    # its match. The loser is held back regardless — it is a second statement
    # row for a transaction the DB holds once.
    txn_by_idx = {
        stmt_idx: txn for stmt_idx, (_list, _dir, txn) in enumerate(stmt_txns)
    }
    db_by_id = {db_txn.id: db_txn for db_txn in db_transactions}
    contested = []
    for entry in matched:
        # Rivals come from exact amounts only.
        rivals = [
            stmt_idx
            for stmt_idx, candidates in exact_sets.items()
            if stmt_idx != entry["stmt_idx"] and entry["db_txn_id"] in candidates
        ]
        if not rivals:
            continue
        # A rival on a different card cannot be the DB row this entry won, so it
        # does not contest it. Prune such rivals only when this entry is itself
        # card-confirmed on that row: a statement that stamps one header mask on
        # every printed row carries no per-row card, so it stays conservative
        # and keeps demoting. See ``cc_card_compatible``.
        won_mask = db_by_id[entry["db_txn_id"]].card_mask
        if _confirmed_same_card(entry["card_number"], won_mask, account_card_masks):
            rivals = [
                stmt_idx
                for stmt_idx in rivals
                if not _confirmed_different_card(
                    txn_by_idx[stmt_idx].card_number, won_mask
                )
            ]
            if not rivals:
                continue
        identities = {
            _refresh_identity(txn_by_idx[i]) for i in (entry["stmt_idx"], *rivals)
        }
        if len(identities) > 1:
            contested.append(entry)

    # A contested group is not a genuine tie when each row names one distinct
    # candidate by counterparty. The greedy pick may have crossed the pairing;
    # reassign within the group and keep the matches. Only positive,
    # group-injective evidence resolves — anything short of it stays demoted.
    resolved = _resolve_contested_by_counterparty(
        contested, exact_sets, txn_by_idx, db_by_id
    )
    contested = [entry for entry in contested if id(entry) not in resolved]
    paired = _pair_exact_ties(
        stmt_txns,
        candidate_sets,
        exact_sets,
        db_by_id,
        account_card_masks,
        matched,
        missing,
        {entry["stmt_idx"] for entry in contested}
        | {entry["stmt_idx"] for entry in missing if entry.get("ambiguous")},
    )
    contested = [entry for entry in contested if entry["stmt_idx"] not in paired]

    for entry in contested:
        matched.remove(entry)
        missing.append(
            {
                "stmt_idx": entry["stmt_idx"],
                "stmt_list": entry["stmt_list"],
                "ambiguous": True,
                "settlement_hold": False,
                "date": entry["date"],
                "amount": entry["amount"],
                "direction": entry["direction"],
                "narration": entry["narration"],
                "counterparty": entry["counterparty"],
                "card_number": entry["card_number"],
                "person": entry["person"],
                "imported": False,
                "imported_txn_id": None,
                **candidate_evidence(
                    candidate_sets.get(entry["stmt_idx"], set()),
                    reason="contested_match_demoted",
                    gates=_CC_RECONCILIATION_GATES,
                ),
            }
        )
    # A statement never prints a purchase twice. When kept matches hold every
    # row of a held line's group, no row is free to hold the line, so it is
    # new. One free row anywhere in the group could still be this line.
    kept = {entry["db_txn_id"] for entry in matched}
    users: dict[int, set[int]] = {}
    for idx, reached in candidate_sets.items():
        for row_id in reached:
            users.setdefault(row_id, set()).add(idx)
    for entry in missing:
        if (
            entry.get("ambiguous")
            and _reach_group(entry["stmt_idx"], candidate_sets, users).rows <= kept
        ):
            entry |= {
                "ambiguous": False,
                "settlement_hold": False,
                "decision_reason": "candidates_held_by_matches",
            }
    _pair_foreign_alerts(
        stmt_txns, db_transactions, account_card_masks, matched, missing
    )
    # Demoted rows are appended after the rows that missed outright; restore
    # statement order so the operator reads the sheet in the order it arrived.
    missing.sort(key=lambda entry: entry["stmt_idx"])

    return {
        "matched": matched,
        "missing": missing,
        "card_summaries": [
            {
                "card_number": cs.card_number,
                "person": cs.person,
                "transaction_count": cs.transaction_count,
                "total_amount": cs.total_amount,
                "reward_points_total": cs.reward_points_total,
            }
            for cs in (parsed.card_summaries or [])
        ],
        "payments_refunds_total": parsed.payments_refunds_total,
        "adjustment_pairs": [
            {
                "pair_id": p.pair_id,
                "kind": p.kind,
                "confidence": p.confidence,
                "score": p.score,
                "debit_narration": p.debit.narration if p.debit else None,
                "debit_amount": p.debit.amount if p.debit else None,
                "debit_date": p.debit.date if p.debit else None,
                "credit_narration": p.credit.narration if p.credit else None,
                "credit_amount": p.credit.amount if p.credit else None,
                "credit_date": p.credit.date if p.credit else None,
                "amount_delta": p.amount_delta,
            }
            for p in (parsed.possible_adjustment_pairs or [])
        ],
        "adjustments_debit_total": _calculate_adjustment_total(
            parsed.possible_adjustment_pairs or [], "debit"
        ),
        "adjustments_credit_total": _calculate_adjustment_total(
            parsed.possible_adjustment_pairs or [], "credit"
        ),
        "overall_total": parsed.overall_total,
        "overall_reward_points": parsed.overall_reward_points,
    }


def _calculate_adjustment_total(pairs: list[AdjustmentPair], direction: str) -> str:
    """Calculate total adjustment amount for high-confidence pairs in given direction."""
    from decimal import Decimal

    total = Decimal("0")
    for pair in pairs:
        if pair.confidence == "high":
            if direction == "debit" and pair.debit:
                total += parse_cc_amount(pair.debit.amount or "0")
            elif direction == "credit" and pair.credit:
                total += parse_cc_amount(pair.credit.amount or "0")

    return format_cc_amount(total)


def card_holder_name(person: str | None) -> str | None:
    """Return a statement's cardholder name in title case.

    Args:
        person: The person that the statement prints for a line.

    Returns:
        The name, or None when the statement names nobody.
    """
    return " ".join(person.split()).title() if person and person.strip() else None


def addon_card_label(person: str | None, cards: Iterable[CardLabel]) -> str | None:
    """Return the label of the add-on card that a statement names by its digits.

    Args:
        person: The person that the statement prints, such as ``ADDON 0000``.
        cards: The ``(card_mask, label)`` pairs that the account registers.

    Returns:
        The first non-blank label of a card whose mask ends in those digits,
        or None when the person is not an add-on number or no such card exists.
    """
    if (match := _ADDON_PERSON.fullmatch(person or "")) is None:
        return None
    for mask, label in cards:
        if normalize_mask(mask).endswith(match[1]) and (label := (label or "").strip()):
            return label
    return None


async def statement_card_holder(
    session: AsyncSession, account_id: int | None, person: str | None
) -> str | None:
    """Return the cardholder that a statement line names.

    An add-on number takes the label of the account's card with those digits.

    Args:
        session: Open async session. Only read.
        account_id: The account of the row, or None when it is unknown.
        person: The person that the statement prints for the line.

    Returns:
        The card label, else the title-cased person, else None.
    """
    if account_id is not None and _ADDON_PERSON.fullmatch(person or ""):
        cards = await session.execute(
            select(Card.card_mask, Card.label)
            .where(Card.account_id == account_id)
            .order_by(Card.id)
        )
        if label := addon_card_label(
            person, (CardLabel(row.card_mask, row.label) for row in cards)
        ):
            return label
    return card_holder_name(person)


def _take_statement_rupees(txn: Transaction, entry: dict) -> bool:
    """Write the statement's rupee amount over a paired foreign-currency row.

    The row keeps the foreign amount in its raw description. A row with a
    manual amount takes the billed amount too, on any match.

    Args:
        txn: The matched row.
        entry: The line's ``matched`` entry.

    Returns:
        True when the row changed.
    """
    if txn.amount_source == "manual":
        txn.amount_source = "bank"
    elif "foreign_amount" not in entry or _normalized_currency(txn.currency) == "INR":
        return False
    txn.amount = parse_cc_amount(entry["amount"])
    txn.currency = "INR"
    return True


def _alnum_upper(text: str) -> str:
    """Return the text in upper case with only its letters and digits."""
    return "".join(ch for ch in text.upper() if ch.isalnum())


def takes_narration(txn: Transaction, narration: str) -> bool:
    """Tell if the row's counterparty must take the statement narration.

    A card alert often cuts the merchant name short, for example "SHOP SW"
    for "SHOP*SWEETS,CITY". The statement narration then replaces it. The
    check ignores case and every character that is not a letter or a digit.

    Args:
        txn: The matched row.
        narration: The line's narration, stripped.

    Returns:
        True when the narration is set and the counterparty is empty, a
        generic placeholder, a user alias or a truncation of the narration.
        A truncation has at least ``_MIN_TRUNCATED_CHARS`` letters and
        digits, and the narration has more.
    """
    existing = (txn.counterparty or "").strip()
    short = _alnum_upper(existing)
    full = _alnum_upper(narration)
    return bool(narration) and (
        not existing
        or existing.lower() in _GENERIC_COUNTERPARTIES
        or txn.counterparty_source == "user_alias"
        or (
            len(short) >= _MIN_TRUNCATED_CHARS
            and len(full) > len(short)
            and full.startswith(short)
        )
    )


def statement_name(txn: Transaction, entry: dict) -> str | None:
    """Return the name that a matched statement line gives the row.

    The name is the parsed counterparty, else the narration. The row takes it
    when ``takes_narration`` accepts the name. The row also takes it when
    ``takes_narration`` accepts the narration: a row from an older parser can
    hold a cut form of the narration with its rail prefix, such as
    "Upi-sample Sto" for "UPI-SAMPLE STORE".

    Args:
        txn: The matched row.
        entry: The statement line from the reconciliation.

    Returns:
        The name to write, or None when the row keeps its counterparty.
    """
    narration = (entry.get("narration") or "").strip()
    name = (entry.get("counterparty") or "").strip() or narration
    if txn.counterparty == name:
        return None
    if takes_narration(txn, name) or (
        name != narration and takes_narration(txn, narration)
    ):
        return name
    return None


async def enrich_matched_transactions(recon: dict) -> int:
    """Update matched DB transactions from their statement lines.

    The counterparty takes the statement narration when it is empty, a generic
    placeholder, a user alias or a truncation of the narration. A paired foreign-currency row takes the
    statement's rupee amount, and so does a row with a manual amount. The row
    takes the cardholder that the statement names for the line. A screenshot
    row that is the only candidate of its line gets ``+cc_statement``
    appended to its source.

    Args:
        recon: The reconciliation from ``reconcile_statement``. Each updated
            ``matched`` entry gets ``enriched=True``.

    Returns:
        The count of transactions that changed.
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
                        if entry.get("db_txn_id") and entry["candidate_count"] == 1
                    ]
                ),
                Transaction.source.startswith("screenshot"),
                Transaction.source.not_like("%cc_statement%"),
            )
            .values(source=Transaction.source + "+cc_statement")
        )
        for entry in recon.get("matched", []):
            db_txn_id = entry.get("db_txn_id")
            if not db_txn_id or not (txn := await session.get(Transaction, db_txn_id)):
                continue

            was_paid_in_full = await payment_state(session, [txn.id])
            if converted := _take_statement_rupees(txn, entry):
                await sync_statuses(session, was_paid_in_full)
            if named := (name := statement_name(txn, entry)) is not None:
                txn.counterparty = name
                txn.counterparty_source = "bank"
            holder = await statement_card_holder(
                session, txn.account_id, entry.get("person")
            )
            if held := holder is not None and txn.card_holder != holder:
                txn.card_holder = holder
            if not (converted or named or held):
                continue
            await requeue_after_enrichment(session, txn)
            enriched += 1
            entry["enriched"] = True

        await session.commit()

    return enriched


def _take_copy(
    copies: list[Transaction], holder: str | None, number_holder: str | None
) -> Transaction | None:
    """Pick the recorded copy of a held row and name its holder.

    Args:
        copies: The unclaimed copies of the row.
        holder: The holder that the row names now.
        number_holder: The title-cased statement person. A copy recorded
            before its add-on card had a label holds this name.

    Returns:
        The copy that holds the person, else the copy of this holder, else a
        copy with no holder, else any copy. None when there is no copy.
    """
    order = (number_holder, holder, None)
    copy = min(
        copies,
        key=lambda txn: (
            order.index(txn.card_holder) if txn.card_holder in order else len(order)
        ),
        default=None,
    )
    if copy is not None and holder is not None:
        copy.card_holder = holder
    return copy


async def resolve_cc_card_mask(
    session: AsyncSession,
    account: Account | None,
    raw: str | None,
) -> str | None:
    """Resolve a statement's card-number string to a canonical last-4 mask.

    Statement PDFs print the card number in many shapes — `XXXX XXXX XXXX
    1234`, `XX1234`, `XX34` (SBI), or just blank. This collapses all of
    those to a single last-4 string (or None) so downstream rows can match
    across sources, and falls back to addon-card and account-level matches
    when the raw value is only a partial suffix.

    Resolution order:

    1. Parse ``raw`` directly with ``last4_from_card``. Returns it if found.
    2. If ``raw`` has at least one digit but didn't match in (1) — meaning
       the statement only printed a partial suffix — check each card
       registered on ``account`` and return the one whose last-4 ends with
       that partial suffix.
    3. Fall back to ``last4_from_card(account.account_number)`` — the
       account itself may have been manually created with a last-4 in
       ``account_number``.

    Args:
        session: Open async SQLAlchemy session, used to look up
            ``account``'s cards. Only read, no writes.
        account: The ``Account`` we're importing into. ``None`` short-
            circuits the function back to the direct parse (step 1 only).
        raw: The raw card-number string from the statement entry. May be
            ``None`` / empty.

    Returns:
        A 4-digit ``str`` when any of the three steps resolves, otherwise
        ``None``.
    """
    if l4 := last4_from_card(raw):
        return l4
    if account is None:
        return None
    account_cards = (
        (await session.execute(select(Card).where(Card.account_id == account.id)))
        .scalars()
        .all()
    )
    card_last4s = [
        v for v in (last4_from_card(c.card_mask) for c in account_cards) if v
    ]
    if partial := _extract_digits(raw):
        for cl4 in card_last4s:
            if cl4.endswith(partial):
                return cl4
    return last4_from_card(account.account_number)


async def _recorded_by_a_statement(
    session: AsyncSession, upload: StatementUpload
) -> dict[CopyKey, list[Transaction]]:
    """Maps (amount, date, direction, merchant) to the rows a statement recorded.

    Filters by ``cc_statement`` to prevent reusing merged card alerts as statement
    copies.
    """
    result = await session.scalars(
        select(Transaction)
        .where(
            Transaction.account_id == upload.account_id,
            Transaction.statement_upload_id.is_not(None),
            Transaction.email_type == "cc_statement",
        )
        .order_by(Transaction.id)
    )
    by_key: dict[CopyKey, list[Transaction]] = {}
    for txn in result:
        if txn.transaction_date is None:
            continue
        key = CopyKey(
            Decimal(str(txn.amount)),
            txn.transaction_date,
            txn.direction,
            _normalize_narration(txn.raw_description or txn.counterparty),
        )
        by_key.setdefault(key, []).append(txn)
    return by_key


def _settle_ambiguous(
    entry: dict,
    recorded: dict[CopyKey, list[Transaction]],
    claimed: set[int],
    holder: str | None,
) -> bool:
    """Fold an ambiguous row onto its earlier copy, or refuse it.

    A held row that a statement recorded before names that copy, and is not
    imported again. A row without a copy and without a settlement hold is
    refused, because the DB may already hold it.

    Args:
        entry: The ambiguous missing entry. Mutated in place.
        recorded: Rows that statements of this account recorded, by copy key.
        claimed: Row ids that matched or folded rows hold. Mutated in place.
        holder: Card holder of the entry, or None.

    Returns:
        True when the entry is done and must not be imported.
    """
    try:
        key = CopyKey(
            parse_cc_amount(entry["amount"]),
            parse_cc_date(entry["date"]),
            entry["direction"],
            _normalize_narration(entry.get("narration")),
        )
    except ValueError, InvalidOperation, KeyError:
        copies = []
    else:
        copies = recorded.get(key, [])
    copy = _take_copy(
        [txn for txn in copies if txn.id not in claimed],
        holder,
        card_holder_name(entry.get("person")),
    )
    if copy is not None:
        entry["imported"] = True
        entry["imported_txn_id"] = copy.id
        entry["import_error"] = None
        claimed.add(copy.id)
        return True
    if not entry.get("settlement_hold"):
        entry["import_error"] = (
            "ambiguous match — the DB may already hold this transaction under a "
            "row it could not be safely paired with; resolve manually"
        )
        return True
    return False


async def import_cc_row(
    session: AsyncSession,
    upload: StatementUpload,
    bank: str,
    account: Account | None,
    entry: dict,
    link_ctx: LinkContext,
    holder: str | None,
) -> Transaction | None:
    """Create one CC-statement row as a ``Transaction`` and link it.

    The row is added inside its own SAVEPOINT. A duplicate or an unexpected
    error tags the entry and leaves the rest of the import intact.

    Args:
        session: Open async session. The caller owns the transaction.
        upload: The statement the row comes from.
        bank: Bank of the statement.
        account: The card account, the last fallback for the card mask.
        entry: The missing reconciliation entry. Mutated in place: it gets
            ``imported`` and ``imported_txn_id``, or the failure tags.
        link_ctx: Card and account lookups for ``link_transaction``.
        holder: Card holder that the statement names for the row, or None.

    Returns:
        The new transaction, or None when the row was not created.
    """
    try:
        amount = parse_cc_amount(entry["amount"])
        txn_date = parse_cc_date(entry["date"])
    except ValueError, KeyError:
        entry["import_error"] = "could not parse amount/date"
        return None
    txn = Transaction(
        statement_upload_id=upload.id,
        account_id=upload.account_id,
        bank=bank,
        email_type="cc_statement",
        direction=entry["direction"],
        amount=amount,
        currency="INR",
        transaction_date=txn_date,
        counterparty=entry.get("counterparty") or entry.get("narration"),
        card_mask=await resolve_cc_card_mask(
            session, account, entry.get("card_number")
        ),
        channel="cc_statement",
        raw_description=entry.get("narration"),
        card_holder=holder,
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
            "Skipping duplicate CC stmt txn (direction=%s date=%s amount=%s): %s",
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
            "Unexpected error importing CC stmt txn (direction=%s date=%s amount=%s)",
            entry["direction"],
            entry["date"],
            entry["amount"],
        )
        return None

    await apply_reference_self_transfer_rule(session, txn)
    entry["imported"] = True
    entry["imported_txn_id"] = txn.id
    return txn


async def import_missing_cc_txns(
    session: AsyncSession,
    upload: StatementUpload,
    parsed: ParsedStatement,
    account: Account | None,
    recon: dict,
    *,
    import_unreconciled: bool = False,
) -> list[Transaction]:
    """Import ``recon["missing"]`` entries as CC-statement ``Transaction`` rows.

    Used by every code path that processes a CC statement — initial upload,
    polling, password-entry retry, and manual reprocess — so they stay in
    sync. Each new row is linked to ``upload`` via ``statement_upload_id``,
    scoped to ``upload.account_id``, and run through ``link_transaction`` so
    the card mask resolves to an addon card when possible.

    Each row imports inside its own SAVEPOINT so a single duplicate /
    constraint violation or unexpected error cannot abort the entire
    statement import — symmetric with bank imports. Failures are tagged on
    the missing entry (``duplicate`` / ``import_error``) so the UI and the
    upload's ``error`` summary can surface them; the upload row stays
    committed with whatever subset succeeded.

    A held row is recorded only when its candidates are near its amount, as
    with a fuel surcharge. Telegram then asks whether to fold it into the
    alert. A held row with a same-amount candidate is not imported. It gets an
    ``import_error``, and a person must resolve it.

    When cc-parser read every input and the statement does not reconcile, a
    parse error can glue or split rows. Then no new row is created. Each held
    entry gets ``held_unreconciled=True`` so the owner can examine it first.
    ``recon["unreconciled"]`` records the check. A row that the owner ignored
    is never held or imported again. Each missing entry gets a ``row_key``.

    Args:
        session: Open async SQLAlchemy session. The caller owns the
            transaction; this function calls ``flush`` but never ``commit``.
        upload: The ``StatementUpload`` row this statement belongs to. Must
            already be flushed (``upload.id`` is read and set on each new
            transaction).
        parsed: The cc-parser ``ParsedStatement`` — used for ``parsed.bank``
            on each created row.
        account: The matching credit_card ``Account`` (or None if unknown).
            Used as a last-resort fallback for card-mask resolution when
            the statement entry's card number can't be resolved via the
            account's linked ``cards``.
        recon: Reconciliation dict from ``reconcile_statement``. Mutated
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
    recon["unreconciled"] = parsed.reconciliation.reconciled is False
    hold = recon["unreconciled"] and not import_unreconciled
    ignored_left = Counter(load_ignored(upload.ignored_rows).counts)
    assign_row_keys(recon["missing"])
    link_ctx = await build_link_context(session)
    recorded = await _recorded_by_a_statement(session, upload)
    # A held row must not take a row that a matched row holds.
    claimed = {
        row["db_txn_id"]
        for row in recon.get("matched", [])
        if row.get("db_txn_id") is not None
    }
    imported: list[Transaction] = []
    for entry in recon["missing"]:
        if entry.get("imported"):
            continue
        holder = await statement_card_holder(
            session, upload.account_id, entry.get("person")
        )
        if entry.get("ambiguous") and _settle_ambiguous(
            entry, recorded, claimed, holder
        ):
            continue
        if take_ignored(entry, ignored_left):
            continue
        if hold:
            hold_row(entry)
            continue
        if (
            txn := await import_cc_row(
                session, upload, parsed.bank, account, entry, link_ctx, holder
            )
        ) is not None:
            imported.append(txn)

    return imported


def reconciliation_to_json(data: Mapping[str, object]) -> str:
    """Serialize reconciliation data to JSON.

    Args:
        data: The reconciliation mapping.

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


def group_recon_by_person(recon: dict) -> list[dict]:
    """Group debit-transaction reconciliation entries by person for per-card display.

    Only groups entries with stmt_list=="transactions" (debits). Payments/refunds
    and adjustments are shown in their own global sections.

    Returns a list of person groups with matched/imported entries and summary info.
    Returns [] if only 1 unique person (signals flat layout).

    Args:
        recon: The reconciliation of the statement.

    Returns:
        One group per cardholder, or an empty list when there is at most one
        cardholder.
    """
    from collections import defaultdict

    card_summaries = recon.get("card_summaries", [])
    cs_by_person = {(cs["person"] or "Unknown"): cs for cs in card_summaries}

    # Only group debit transactions — payments/refunds/adjustments have their own sections
    all_entries: list[tuple[str, dict]] = []
    for entry in recon.get("matched", []):
        if entry.get("stmt_list") == "transactions":
            all_entries.append(("matched", entry))
    for entry in recon.get("missing", []):
        if entry.get("imported") and entry.get("stmt_list") == "transactions":
            all_entries.append(("imported", entry))

    persons: set[str] = set()
    for _, entry in all_entries:
        persons.add(entry.get("person") or "")

    if len(persons) <= 1:
        return []

    groups: dict[str, dict] = defaultdict(
        lambda: {
            "matched": [],
            "imported": [],
            "card_numbers": set(),
        }
    )
    for entry_type, entry in all_entries:
        person = entry.get("person") or "Unknown"
        groups[person][entry_type].append(entry)
        cn = entry.get("card_number")
        if cn:
            groups[person]["card_numbers"].add(cn)

    result = []
    for person in sorted(groups.keys()):
        g = groups[person]
        card_numbers = sorted(g["card_numbers"])
        summary = cs_by_person.get(person)
        result.append(
            {
                "person": person,
                "card_number": card_numbers[0] if card_numbers else None,
                "matched": g["matched"],
                "imported": g["imported"],
                "matched_count": len(g["matched"]),
                "imported_count": len(g["imported"]),
                "total_count": len(g["matched"]) + len(g["imported"]),
                "summary": summary,
            }
        )

    return result


# ---------------------------------------------------------------------------
# Email-based statement processing
# ---------------------------------------------------------------------------


def _format_cc_date(value: date_type | None) -> str | None:
    """Render a ``StatementSummary.due_date`` in CC storage shape.

    Args:
        value: The parsed due date, or ``None`` if the parser didn't find one.

    Returns:
        DD/MM/YYYY string (what cc-parser emits and what
        ``StatementUpload.due_date`` stores), or ``None`` if input is ``None``.
        Keeping the same shape lets ``parse_cc_date`` consume summary-only
        rows in the reminder pipeline without special-casing.
    """
    if value is None:
        return None
    return value.strftime("%d/%m/%Y")


def _format_cc_money(value: Money | None) -> str | None:
    """Render a ``StatementSummary`` money field in CC storage shape.

    Args:
        value: The ``Money`` object from the parser, or ``None`` if absent.

    Returns:
        Comma-grouped two-decimal string (``"1,234.56"``), or ``None`` if
        input is ``None``. Matches the shape cc-parser writes to
        ``total_amount_due`` in PDF-backed uploads so both row flavors look
        identical to the dashboard and reminder code.
    """
    if value is None:
        return None
    return format_cc_amount(value.amount)


async def _summary_cycle_row(
    session: AsyncSession,
    account_id: int,
    due_date: str | None,
    total: str | None,
    *,
    exclude_id: int,
) -> StatementUpload | None:
    """Find the row that already holds an email summary's cycle.

    Any row of the cycle counts, a PDF row too. A summary with no real due
    date names no cycle, so only an equal earlier summary matches it.

    Args:
        session: The session that writes the summary.
        account_id: The card account.
        due_date: The summary's due date text.
        total: The summary's total due text.
        exclude_id: The new summary row itself.

    Returns:
        The row to update, or None.
    """
    if (
        holder := await find_cycle_upload(
            session, account_id, due_date, exclude_id=exclude_id
        )
    ) is not None:
        return holder
    return (
        (
            await session.execute(
                select(StatementUpload)
                .where(
                    StatementUpload.source_kind == "email_summary",
                    StatementUpload.account_id == account_id,
                    StatementUpload.due_date == due_date,
                    StatementUpload.total_amount_due == total,
                    StatementUpload.id != exclude_id,
                )
                .order_by(StatementUpload.id)
            )
        )
        .scalars()
        .first()
    )


async def process_cc_statement_email_summary(
    bank: str,
    parsed_email: ParsedEmail,
    email_id: int | None,
) -> dict | None:
    """Persist a CC statement summary extracted directly from the email body.

    Used when the email itself carries the total amount due / minimum / due
    date (e.g. OneCard) — no PDF exists, so there's nothing to reconcile.
    Creates a ``StatementUpload`` with ``source_kind="email_summary"`` so the
    UI / reprocess paths can treat it distinctly, then kicks off payment
    tracking. Telegram notifications are handled by the reminder pipeline,
    not fired here.

    Args:
        bank: Bank name as it appears on the ``FetchRule`` (e.g. ``"onecard"``).
            Matched case-insensitively against ``Account.bank``.
        parsed_email: ``ParsedEmail`` whose ``.statement`` carries the summary.
            If ``.statement`` is ``None`` this function is a no-op.
        email_id: ``Email`` row id to link the upload to, or ``None`` when the
            email row doesn't exist yet (the caller links it after this
            function returns). See comment in ``parse_email_by_kind``.

    Returns:
        ``{"statement_upload_id": int, "summary_only": True}`` on success.
        ``{"statement_upload_id": None, "summary_only": True}`` for a summary
        with nothing due and no due date, or for a summary of a cycle that a
        PDF row holds: the email is done, and links no row. ``None`` when the summary was refused. Refusal happens for
        any of: missing ``total_amount_due``/``due_date`` on the parsed
        summary, no active credit_card ``Account`` for ``bank``, or an
        ambiguous match across multiple accounts. Each refusal is logged at
        INFO or WARNING.
    """
    summary = parsed_email.statement
    if summary is None:
        return None

    # Summary uploads are not retryable once stored — refuse the insert
    # unless the two dashboard-critical fields are both present. The
    # ``StatementSummary`` contract allows partial payloads (for future
    # parsers that only extract subsets), but persisting a summary row
    # without ``total_amount_due`` + ``due_date`` would create a phantom
    # entry that the dashboard/reminder pipeline can't act on and that
    # the user can't fix via reprocess. A zero-due summary has no due date
    # and nothing to pay or track, so the email is done without a row.
    if (
        summary.total_amount_due is not None
        and summary.total_amount_due.amount == 0
        and summary.due_date is None
    ):
        logger.info("statement summary for bank=%s has nothing due", bank)
        return {"statement_upload_id": None, "summary_only": True}
    if summary.total_amount_due is None or summary.due_date is None:
        logger.info(
            "incomplete statement summary for bank=%s "
            "(has_total=%s has_due_date=%s); refusing to persist",
            bank,
            summary.total_amount_due is not None,
            summary.due_date is not None,
        )
        return None

    async with async_session() as session:
        cc_accounts = (
            (
                await session.execute(
                    select(Account).where(
                        func.lower(Account.bank) == bank.lower(),
                        Account.type == "credit_card",
                        Account.active.is_(True),
                    )
                )
            )
            .scalars()
            .all()
        )

    if not cc_accounts:
        logger.info("no CC account for bank=%s; skipping summary email", bank)
        return None

    card_mask = summary.card_mask
    stmt_mask = normalize_mask(card_mask)
    if len(cc_accounts) == 1:
        # One account on the bank: the question is not which account this
        # summary picks but whether it *refutes* the only one there is.
        # Attach unless the mask positively disagrees — that keeps banks that
        # print no mask, and accounts configured without a card number,
        # working.
        account = cc_accounts[0]
        async with async_session() as session:
            stored = await _stored_masks_by_account(session, list(cc_accounts))
        if _mask_refutes(stmt_mask, stored[account.id]):
            logger.warning(
                "summary card=%r disagrees with the only credit_card account "
                "for bank=%s (account_id=%s); refusing to attach",
                card_mask,
                bank,
                account.id,
            )
            return None
    else:
        # Several accounts: picking one needs trailing visible digits — a
        # leading BIN can refute an account but never single one out.
        if trailing_visible_digits(stmt_mask) == 0:
            logger.warning(
                "multiple CC accounts for bank=%s; refusing to auto-pick "
                "(card_mask=%r)",
                bank,
                card_mask,
            )
            return None
        async with async_session() as session:
            match = await _match_account_by_mask(session, list(cc_accounts), stmt_mask)
        if match is None:
            logger.warning(
                "summary card=%r matches no single credit_card account of the "
                "%d for bank=%s; refusing to auto-pick",
                card_mask,
                len(cc_accounts),
                bank,
            )
            return None
        account = match

    due_date_str = _format_cc_date(summary.due_date)
    total_str = _format_cc_money(summary.total_amount_due)
    min_str = _format_cc_money(summary.minimum_amount_due)

    async with async_session() as session:
        upload = StatementUpload(
            account_id=account.id,
            email_id=email_id,
            bank=parsed_email.bank or bank,
            filename="",
            file_path="",
            source_kind="email_summary",
            status="parsed",
            card_number=card_mask,
            due_date=due_date_str,
            total_amount_due=total_str,
            minimum_amount_due=min_str,
            parsed_txn_count=0,
            matched_count=0,
            missing_count=0,
            imported_count=0,
            reconciliation_data=None,
        )
        session.add(upload)
        # The flush takes the write lock, so the check below cannot race a
        # parallel ingest of the same summary.
        await session.flush()
        if (
            existing := await _summary_cycle_row(
                session, account.id, due_date_str, total_str, exclude_id=upload.id
            )
        ) is not None:
            await session.delete(upload)
            # A PDF row holds better data than an email summary of it.
            if existing.source_kind == "email_summary":
                existing.bank = parsed_email.bank or bank
                existing.card_number = card_mask
                existing.minimum_amount_due = min_str
                existing.email_id = email_id or existing.email_id
                apply_statement_facts(existing, due_date_str, total_str)
            upload = existing
        links_email = upload.source_kind == "email_summary"
        # Only emit here when init_payment_tracking won't (no due_date
        # → no payment status set → no follow-up emit). When due_date
        # is present, init_payment_tracking handles the emit with the
        # correct payment_status — avoids a 'wrong intermediate value'
        # window between the two commits.
        if not upload.due_date:
            await emit_cc_snapshot(session, upload)
        await session.commit()
        upload_id = upload.id
    # function-local: breaks cycle with services.reminders (reminders imports services.statements at top)
    from financial_dashboard.services.reminders import init_payment_tracking

    await init_payment_tracking(upload_id)

    return {
        "statement_upload_id": upload_id if links_email else None,
        "summary_only": True,
    }


async def _stored_masks_by_account(
    session: AsyncSession,
    cc_accounts: list[Account],
) -> dict[int, list[str]]:
    """Every readable mask each account answers to, normalized.

    An account may record its card in two places — ``Account.account_number``
    (older accounts that stored the card number directly) and the ``cards``
    table (primary + add-on cards) — and an account with an add-on legitimately
    answers to several. Both routes are gathered together so no caller has to
    know which one a given account happened to use; an account holding nothing
    readable maps to an empty list.
    """
    cc_account_ids = {acc.id for acc in cc_accounts}
    cards = (
        (await session.execute(select(Card).where(Card.account_id.in_(cc_account_ids))))
        .scalars()
        .all()
    )
    stored: dict[int, list[str]] = {acc.id: [] for acc in cc_accounts}
    for acc in cc_accounts:
        if acc_mask := normalize_mask(acc.account_number):
            stored[acc.id].append(acc_mask)
    for card in cards:
        if card_mask := normalize_mask(card.card_mask):
            stored[card.account_id].append(card_mask)
    return stored


async def load_account_card_masks(session: AsyncSession, account_id: int) -> list[str]:
    """Every card mask one account answers to, normalized.

    Read once per reconcile and handed to ``reconcile_statement``. An account
    with nothing recorded yields ``[]``, which ``cc_card_compatible`` reads as
    "no cards known" rather than "no cards match".

    Args:
        session: The database session to read from.
        account_id: The id of the account.

    Returns:
        The normalized masks. An empty list when the account does not exist or
        has no masks.
    """
    account = await session.get(Account, account_id)
    if account is None:
        return []
    return (await _stored_masks_by_account(session, [account]))[account_id]


def _mask_refutes(stmt_mask: str, stored_masks: list[str]) -> bool:
    """Whether a normalized statement mask positively disagrees with an account.

    Answers "is this statement definitely *not* about this account?" — cheaper
    than selection: any position where the two masks both show a digit and the
    digits differ settles it, so no trailing digits are needed. Disagreement
    must be positive — a mask with no visible digit, and an account recording
    no readable mask, each say nothing, and silence is not disagreement.
    Comparison is right-aligned, so a shorter mask can only disagree where the
    two actually overlap. An account answering to several masks is refuted
    only if *none* of them can be this statement's card — an add-on card is
    still this account's.
    """
    if not any("0" <= ch <= "9" for ch in stmt_mask):
        return False
    if not stored_masks:
        return False
    return not any(mask_matches(stmt_mask, stored) for stored in stored_masks)


async def _match_account_by_mask(
    session: AsyncSession,
    cc_accounts: list[Account],
    stmt_mask: str,
) -> Account | None:
    """Pick the CC account whose card ``stmt_mask`` denotes.

    The single rule for *selecting* one account out of several. Identity is
    positional, never a last-4: flattening a mask to its digits reads
    ``5100XXXXXXXX9012`` and ``4111XXXXXXXX9012`` as the same card, and reads
    the BIN ``1234XXXXXXXX`` as a suffix that claims an account *ending*
    ``1234``. ``mask_matches`` right-aligns and compares, so visible digits
    conflict where they meet and wildcards absorb what neither side can see;
    the stored side is normalized, not flattened.

    Both stored routes (``Account.account_number`` and the ``cards`` table)
    are gathered before either decides — stopping at the first route to
    produce something would hide a conflict the other route can see. An
    account that records no readable mask is never selected: silence neither
    disagrees with a statement nor identifies one, and promoting such an
    account when nothing matches would make it a wildcard absorbing every
    unclaimed statement. (Refuting a *lone* account is the cheaper question
    answered by ``_mask_refutes``.)

    Args:
        session: Active async DB session; used to query the ``cards`` table.
        cc_accounts: Candidate active credit_card accounts for the bank
            (already filtered by caller).
        stmt_mask: The statement's card mask, already normalized. Callers
            must reject a mask with no trailing visible digits before
            calling: a leading BIN is shared by every card an issuer prints,
            so it denotes nothing to select on.

    Returns:
        The matching ``Account`` iff exactly one account has a stored mask
        that ``stmt_mask`` can denote; ``None`` when zero or several do —
        refusing to choose is what guards against the wrong account. The
        multi-match case logs a WARNING listing the ambiguous account ids.
    """
    stored = await _stored_masks_by_account(session, cc_accounts)

    # A stored mask identifies an account only if it carries a trailing
    # visible digit of its own. mask_matches right-aligns, so a BIN-only
    # stored mask (5100XXXXXXXX — digits at the left, wildcard suffix) lands
    # its wildcards over the statement's real digits and matches every card
    # of that issuer. Selecting on it would route a statement to an account
    # that merely shares a BIN and import every row there.
    account_id_matches: set[int] = {
        acc_id
        for acc_id, masks in stored.items()
        if any(
            trailing_visible_digits(m) > 0 and mask_matches(stmt_mask, m) for m in masks
        )
    }

    if len(account_id_matches) != 1:
        if len(account_id_matches) > 1:
            logger.warning(
                "ambiguous CC account match for card=%s across accounts=%s; "
                "refusing to auto-pick",
                stmt_mask,
                sorted(account_id_matches),
            )
        return None
    matched_id = next(iter(account_id_matches))
    for acc in cc_accounts:
        if acc.id == matched_id:
            return acc
    return None


def extract_pdf_from_email(raw_bytes: bytes) -> list[PdfAttachment]:
    """Extract PDF attachments from raw RFC822 email bytes.

    Args:
        raw_bytes: The raw email message.

    Returns:
        The file name and the bytes of each PDF attachment. Documents with
        terms and conditions are left out.
    """
    msg = email_lib.message_from_bytes(raw_bytes)
    pdfs: list[PdfAttachment] = []
    if msg.is_multipart():
        for part in msg.walk():
            ct = part.get_content_type()
            filename = part.get_filename() or ""
            # Trust the .pdf extension regardless of MIME type — CDSL CAS
            # emails (eCAS@cdslstatement.com) mislabel the PDF as text/plain
            # while still attaching real PDF bytes with a .pdf filename.
            is_pdf = ct == "application/pdf" or filename.lower().endswith(".pdf")
            if not is_pdf:
                continue
            # Skip known non-statement PDFs (MITC, T&C docs)
            if any(skip in filename.lower() for skip in _SKIP_PDF_NAMES):
                logger.debug("Skipping non-statement PDF: %s", filename)
                continue
            pdf_bytes = part.get_payload(decode=True)
            if isinstance(pdf_bytes, bytes) and pdf_bytes:
                pdfs.append(PdfAttachment(filename or "statement.pdf", pdf_bytes))
    return pdfs


def _parse_pdf_bytes_sync(
    pdf_bytes: bytes, password: str | None = None, bank: str = "auto"
) -> ParsedStatement:
    """Save PDF bytes to temp file, parse, and clean up. Returns ParsedStatement."""
    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as f:
        f.write(pdf_bytes)
        tmp_path = Path(f.name)
    try:
        return parse_statement(tmp_path, password, bank=bank)
    finally:
        tmp_path.unlink(missing_ok=True)


async def _find_account(bank: str, parsed: ParsedStatement) -> Account | None:
    """Find an existing credit_card account matching the statement's card.

    Returns None if nothing matches — statements must not auto-create accounts.

    This decides which account an entire statement lands in, so the card is
    an identity question, answered by ``_match_account_by_mask`` and nothing
    else. What guards against the wrong account is that helper's refusal to
    choose between several, not a floor on visible digits: a short suffix
    reaching exactly one account is trusted deliberately (SBI never prints
    more than two digits), and one reaching several refuses on its own. The
    only real floor is a mask with no trailing visible digits — it denotes
    nothing to compare, and is refused rather than matched loosely.
    """
    stmt_mask = normalize_mask(parsed.card_number)
    if trailing_visible_digits(stmt_mask) == 0:
        logger.info(
            "Statement card=%s for bank=%s shows no trailing digits to identify "
            "an account; statement not imported",
            parsed.card_number,
            bank,
        )
        return None

    async with async_session() as session:
        cc_accounts = (
            (
                await session.execute(
                    select(Account).where(
                        func.lower(Account.bank) == bank.lower(),
                        Account.type == "credit_card",
                        Account.active.is_(True),
                    )
                )
            )
            .scalars()
            .all()
        )
        account = await _match_account_by_mask(session, list(cc_accounts), stmt_mask)

    if account is not None:
        return account

    # WARNING because it is actionable: a card is missing from the config or
    # its mask is wrong, and both are silent until someone looks.
    logger.warning(
        "No single credit_card account for bank=%s card=%s; statement not imported",
        bank,
        parsed.card_number,
    )
    return None


async def process_statement_email(
    bank: str,
    raw_bytes: bytes,
    email_subject: str,
    source_id: int | None = None,
    password_hint: str | None = None,
) -> dict | None:
    """Try to process an email as a CC statement.

    Returns a dict with statement_upload_id and stats if successful, None otherwise.

    Args:
        bank: The bank of the fetch rule.
        raw_bytes: The raw email message.
        email_subject: The subject line. It must name a statement and must not be a bank
            account statement.
        source_id: The id of the email source, used in the saved file name.
        password_hint: The password hint from the email body, or None.

    Returns:
        The upload id and the import stats, or None when the email is not a
        credit card statement that can be processed.
    """
    # Only process emails whose subject indicates a CC statement
    subject_lower = (email_subject or "").lower()
    if "statement" not in subject_lower:
        logger.debug(
            "Skipping non-statement email: %r",
            email_subject[:80] if email_subject else "",
        )
        return None
    # Reject bank/savings statements — CC subjects mention "card".
    if (
        "account statement" in subject_lower
        or "bank statement" in subject_lower
        or "savings statement" in subject_lower
    ) and "card" not in subject_lower:
        logger.debug(
            "Skipping bank account statement (not CC): %r",
            email_subject[:80] if email_subject else "",
        )
        return None

    # Require at least one CC account for this bank; statements must not
    # auto-create accounts.
    async with async_session() as session:
        has_cc_account = (
            await session.execute(
                select(Account.id).where(
                    func.lower(Account.bank) == bank.lower(),
                    Account.type == "credit_card",
                    Account.active.is_(True),
                )
            )
        ).first() is not None
    if not has_cc_account:
        logger.info(
            "Skipping CC statement path: no credit_card account for bank=%s", bank
        )
        return None

    if not password_hint:
        password_hint = extract_password_hint(raw_bytes, bank=bank)
    if password_hint:
        logger.info("Password hint: %s", password_hint)

    # Extract PDF attachments
    pdfs = extract_pdf_from_email(raw_bytes)
    if not pdfs:
        logger.info(
            "Statement email has no PDF attachment: bank=%s subject=%r",
            bank,
            email_subject[:80] if email_subject else "",
        )
        return None

    filename, pdf_bytes = pdfs[0]
    logger.info(
        "Found PDF attachment in statement email: bank=%s file=%s (%d bytes)",
        bank,
        filename,
        len(pdf_bytes),
    )

    # Parse the PDF — try without password first, then with stored passwords
    parsed = None
    try:
        parsed = await asyncio.to_thread(_parse_pdf_bytes_sync, pdf_bytes, None, bank)
    except ValueError as e:
        if "encrypt" not in str(e).lower() and "password" not in str(e).lower():
            logger.warning("Failed to parse statement PDF from email: %s", e)
            return None

        # PDF is encrypted — try stored passwords from credit card accounts
        # Use case-insensitive bank name matching so 'axis' (fetch rule)
        # matches 'Axis' (account)
        fernet = get_fernet()
        async with async_session() as session:
            cc_accounts = (
                (
                    await session.execute(
                        select(Account).where(
                            func.lower(Account.bank) == bank.lower(),
                            Account.type == "credit_card",
                            Account.active.is_(True),
                        )
                    )
                )
                .scalars()
                .all()
            )

        passwords_to_try = []
        accounts_without_password = []
        for acc in cc_accounts:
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
            "Encrypted PDF: %d/%d CC accounts have a stored password for bank=%s (no password: %s)",
            len(passwords_to_try),
            len(cc_accounts),
            bank,
            accounts_without_password or "none",
        )

        for acc, pw in passwords_to_try:
            try:
                parsed = await asyncio.to_thread(
                    _parse_pdf_bytes_sync, pdf_bytes, pw, bank
                )
                logger.info(
                    "Decrypted statement PDF using stored password for %s (%s)",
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
            # No stored password worked — save for manual retry.
            safe_name = safe_upload_filename(filename)
            file_path = save_statement_pdf(pdf_bytes, safe_name)

            # Only attach if there's exactly one CC account for this bank;
            # otherwise we'd mis-attribute the PDF.
            account = cc_accounts[0] if len(cc_accounts) == 1 else None
            if not account:
                logger.warning(
                    "Encrypted CC statement received but %d candidate accounts for bank=%s — leaving unassigned (%s)",
                    len(cc_accounts),
                    bank,
                    safe_name,
                )
                return None

            async with async_session() as session:
                upload = StatementUpload(
                    account_id=account.id,
                    bank=account.bank,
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
                await emit_cc_snapshot(session, upload)
                await session.commit()
                logger.info(
                    "Encrypted CC statement saved for manual password entry: %s",
                    safe_name,
                )
                return {
                    "statement_upload_id": upload.id,
                    "matched": 0,
                    "missing": 0,
                    "imported": 0,
                }
    except Exception as e:
        logger.warning("Failed to parse statement PDF from email: %s", e)
        return None

    account = await _find_account(bank, parsed)
    if account is None:
        return None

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
        card_masks = await load_account_card_masks(session, account.id)

    recon = reconcile_statement(parsed, list(db_txns), account.id, card_masks)
    safe_name = safe_upload_filename(filename)

    async with async_session() as session:
        upload = StatementUpload(
            account_id=account.id,
            bank=parsed.bank or bank,
            filename=safe_name,
            file_path="",
            status="parsed",
            card_number=parsed.card_number,
            statement_name=parsed.name,
            due_date=parsed.due_date,
            total_amount_due=parsed.statement_total_amount_due,
            parsed_txn_count=len(recon["matched"]) + len(recon["missing"]),
            matched_count=len(recon["matched"]),
            missing_count=len(recon["missing"]),
            reconciliation_data=reconciliation_to_json(recon),
        )
        session.add(upload)
        await session.flush()
        if (
            existing := await find_cycle_upload(
                session, account.id, parsed.due_date, exclude_id=upload.id
            )
        ) is not None:
            existing_id = existing.id
            await session.rollback()
            logger.info(
                "duplicate CC statement email ignored: existing upload id=%s "
                "source_id=%s account_id=%s due_date=%s",
                existing_id,
                source_id,
                account.id,
                parsed.due_date,
            )
            return {
                "statement_upload_id": existing_id,
                "matched": 0,
                "missing": 0,
                "imported": 0,
            }
        upload.file_path = str(save_statement_pdf(pdf_bytes, safe_name))

        imported_rows = await import_missing_cc_txns(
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

        upload.reconciliation_data = reconciliation_to_json(recon)
        await refresh_upload_counts(session, upload)
        _dupes, _errs, skip_error = import_skip_summary(recon)
        if skip_error:
            upload.error = skip_error
        await emit_cc_snapshot(session, upload)
        await session.commit()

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
                    source="cc_statement",
                    txns=imported_txns,
                )

        from financial_dashboard.services.statement_settlement import (
            ask_about_held_rows,
        )

        await ask_about_held_rows(upload.id)

        enriched = await enrich_matched_transactions(recon)

        # function-local: breaks cycle with services.reminders (reminders imports services.statements at top)
        from financial_dashboard.services.reminders import init_payment_tracking

        await init_payment_tracking(upload.id)

        logger.info(
            "Processed statement email: bank=%s account=%s matched=%d missing=%d imported=%d enriched=%d",
            bank,
            account.label,
            len(recon["matched"]),
            len(recon["missing"]),
            len(imported_rows),
            enriched,
        )
        return {
            "statement_upload_id": upload.id,
            "matched": len(recon["matched"]),
            "missing": len(recon["missing"]),
            "imported": len(imported_rows),
            "enriched": enriched,
        }
