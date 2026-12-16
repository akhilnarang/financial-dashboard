"""Transaction-to-account linker.

Resolves account_id and card_id on Transaction rows by matching the
card_mask / account_mask emitted by the parser against the accounts and
cards tables.

Indian bank emails and SMSes use at least these mask formats:

    "XX1234"               -- short X-prefix, last-4 suffix
    "xx1234"               -- same, lowercase
    "XX123"                -- short X-prefix, last-3 (ICICI savings SMSes)
    "XXXXXXX1234"          -- long X-prefix, last-4 suffix
    "0000 XXXX XXXX 1234"  -- full 16-digit card layout with spaces
    "12XXXXXX1234"         -- partial mask, digits at both ends
    "1234"                 -- bare last-4 (SBI, some bare-numeric forms)
    "12***21234"           -- partial mask, '*' wildcard, digits at both ends

The matcher is **positional**: both the incoming mask and the stored
account_number / card_mask are normalized to digits-and-wildcards
(`core.masks.normalize_mask`), right-aligned, and compared over their
overlap — equal digits match, and a wildcard on either side matches any
digit. The stored side is a mask too, so it must NOT be flattened to its
digits either; doing so would corrupt `4000 XXXX XXXX 1234` into the
non-contiguous run `40001234` and lose the BIN's position.

Overhang beyond the overlap is ignored, so a mask shorter than the value
it masks still matches: `XX234` denotes account_number `000000001234`.

A minimum of 3 *trailing* visible digits is required. A mask whose digits
are all leading (`123XXXXXXXXX`) identifies only a bank/branch prefix,
which accounts share, so it is refused.

Lookup is scoped by bank, so a card in one bank cannot collide with
an unrelated account in another bank that happens to share the same
trailing digits.

Lookup precedence (per transaction):
  1. card_mask  -> cards table  (sets both card_id AND account_id)
  2. card_mask  -> accounts table  (debit cards stored as account_number)
  3. account_mask -> accounts table
  4. bank-only  -> accounts table  (only when no mask at all and exactly one
                                     account exists for that bank)

When more than one account/card within the same bank shares the matched
suffix, the linker refuses to guess and leaves the row unlinked.

Batch usage:

    ctx = await build_link_context(session)
    for txn in orphan_transactions:
        link_transaction(ctx, txn)
    await session.commit()
"""

import logging
from dataclasses import dataclass, field
from typing import NamedTuple

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from financial_dashboard.core.masks import (
    is_usable_mask,
    mask_matches,
    normalize_mask,
)
from financial_dashboard.db import Account, Card, Transaction

logger = logging.getLogger(__name__)

# A card bill paid from a savings account. The debit is on the savings
# account, although the type names the card.
BANK_SIDE_CC_EMAIL_TYPES = frozenset({"kotak_cc_bill_paid"})


# ---------------------------------------------------------------------------
# Link context (preloaded lookup tables)
# ---------------------------------------------------------------------------


@dataclass
class LinkContext:
    """Preloaded lookup structures built once and reused for a batch.

    Stored masks are kept **normalized, not flattened** — a Card.card_mask
    carries wildcards of its own, and collapsing it to a digit run would lose
    where those wildcards sat.

    cards_by_bank:
        bank (lowercase) -> list of (normalized_mask, account_id, card_id)
        One entry per Card, from Card.card_mask. Matched positionally against
        the incoming transaction's normalized mask.

    accounts_by_bank_with_masks:
        bank (lowercase) -> list of (normalized_mask, account_id)
        One entry per Account that has a non-empty account_number. A bare
        account number normalizes to itself. Matched the same way as cards.

    accounts_by_bank:
        bank (lowercase) -> list[account_id]
        Used only for the maskless bank-only fallback: if a transaction
        carries no mask at all and exactly one account exists for that
        bank, we link to it.
    """

    cards_by_bank: dict[str, list[tuple[str, int, int]]] = field(default_factory=dict)
    accounts_by_bank_with_masks: dict[str, list[tuple[str, int]]] = field(
        default_factory=dict
    )
    accounts_by_bank: dict[str, list[int]] = field(default_factory=dict)
    account_types: dict[int, str] = field(default_factory=dict)
    """account_id -> account.type (e.g. 'bank_account', 'credit_card'). Used by
    the bank-only fallback to disambiguate between e.g. Slice Savings vs
    Slice CC when the SMS body carries no mask."""


class CardMatch(NamedTuple):
    """The account and card that a card mask denotes."""

    account_id: int
    card_id: int


def expected_account_type(email_type: str | None) -> str | None:
    """Infer the Account.type a transaction's email_type implies.

    Returns:
      - "bank_account" for a card bill paid from a savings account
      - "credit_card" for any other '*_cc_*' email_type
      - "bank_account" for any '*_account_*' or '*_dc_*' email_type (the
        debit-card-on-savings shape)
      - None when the email_type doesn't carry an account-vs-card hint

    Args:
        email_type: The parser type of the alert, or None.
    """
    if not email_type:
        return None
    if email_type in BANK_SIDE_CC_EMAIL_TYPES:
        return "bank_account"
    if "_cc_" in email_type:
        return "credit_card"
    if "_account_" in email_type or "_dc_" in email_type:
        return "bank_account"
    return None


async def build_link_context(session: AsyncSession) -> LinkContext:
    """Load all accounts and cards from the DB and build lookup tables.

    Call this once before processing a batch of transactions. The
    returned LinkContext is a plain Python object — no further DB
    queries are needed until you want to refresh it.

    Args:
        session: The database session to read from.

    Returns:
        The lookup tables of accounts and cards, keyed by bank and mask.
    """
    ctx = LinkContext()

    accounts = (await session.execute(select(Account))).scalars().all()
    for acct in accounts:
        bank_key = acct.bank.strip().lower()
        ctx.accounts_by_bank.setdefault(bank_key, []).append(acct.id)
        if acct.type:
            ctx.account_types[acct.id] = acct.type

        if acct.account_number:
            stored = normalize_mask(acct.account_number)
            if stored:
                ctx.accounts_by_bank_with_masks.setdefault(bank_key, []).append(
                    (stored, acct.id)
                )

    cards = (await session.execute(select(Card))).scalars().all()
    for card in cards:
        stored = normalize_mask(card.card_mask)
        if not stored:
            continue
        # Look up the card's owning account to get its bank.
        acct = next((a for a in accounts if a.id == card.account_id), None)
        if acct is None:
            continue
        bank_key = acct.bank.strip().lower()
        ctx.cards_by_bank.setdefault(bank_key, []).append(
            (stored, card.account_id, card.id)
        )

    logger.debug(
        "LinkContext built: %d banks with cards, %d banks with accounts, %d banks total",
        len(ctx.cards_by_bank),
        len(ctx.accounts_by_bank_with_masks),
        len(ctx.accounts_by_bank),
    )
    return ctx


def _find_card_match(
    ctx: LinkContext, bank_key: str, incoming: str
) -> CardMatch | None:
    """Find the card in *bank_key* whose stored mask *incoming* can denote.

    Both sides are normalized masks, matched positionally.
    Returns (account_id, card_id) on a unique match, None otherwise.
    Logs a warning when several cards match (ambiguous — refuse to guess).
    """
    matches = [
        CardMatch(acct_id, card_id)
        for stored, acct_id, card_id in ctx.cards_by_bank.get(bank_key, [])
        if mask_matches(incoming, stored)
    ]
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        logger.warning(
            "Ambiguous card-mask match in bank %r: incoming mask %r matched "
            "%d cards %r — refusing to link.",
            bank_key,
            incoming,
            len(matches),
            matches,
        )
    return None


def _find_account_match(ctx: LinkContext, bank_key: str, incoming: str) -> int | None:
    """Find the account in *bank_key* whose account_number *incoming* can denote.

    Both sides are normalized masks, matched positionally.
    Returns account_id on a unique match, None otherwise.
    Logs a warning on ambiguity.
    """
    matches = [
        acct_id
        for stored, acct_id in ctx.accounts_by_bank_with_masks.get(bank_key, [])
        if mask_matches(incoming, stored)
    ]
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        logger.warning(
            "Ambiguous account-mask match in bank %r: incoming mask %r matched "
            "%d accounts %r — refusing to link.",
            bank_key,
            incoming,
            len(matches),
            matches,
        )
    return None


# ---------------------------------------------------------------------------
# Single-transaction linker
# ---------------------------------------------------------------------------


def link_transaction(ctx: LinkContext, txn: Transaction) -> bool:
    """Attempt to set account_id (and card_id) on *txn* using *ctx*.

    Mutates *txn* in place.  The caller is responsible for committing the
    session.

    Returns True if a link was established, False otherwise.

    Precedence
    ----------
    1. card_mask -> cards table
       Best match: identifies the exact physical card, and the card row
       carries a FK to its parent account, so both card_id and account_id
       are set.  This is the only path that populates card_id.

    2. card_mask -> accounts table
       Fallback for cards that are stored directly as Account rows (e.g.
       a debit card whose account_number IS the last-4).  Sets account_id
       only.

    3. account_mask -> accounts table
       Savings / current account masks like "xx2222".

    4. bank-only
       When neither mask is present and the bank has exactly one account
       registered, we link to it.  This covers banks that never include a
       mask in their emails (some UPI alert formats).

    Args:
        ctx: The lookup tables from ``build_link_context``.
        txn: The transaction to link. The function changes it in place.

    Returns:
        True when the function set the account. False when the transaction was
        already linked or no rule matched.
    """
    if txn.account_id is not None:
        # Already linked -- nothing to do.
        return True

    bank_key = txn.bank.strip().lower() if txn.bank else ""

    card_mask = normalize_mask(txn.card_mask)
    account_mask = normalize_mask(txn.account_mask)

    # ---- 1. card_mask -> cards table ----
    if is_usable_mask(card_mask):
        hit = _find_card_match(ctx, bank_key, card_mask)
        if hit is not None:
            acct_id, card_id = hit
            txn.account_id = acct_id
            txn.card_id = card_id
            logger.debug(
                "txn %s: linked via cards table (mask=%r -> %s, account=%s card=%s)",
                txn.id,
                txn.card_mask,
                card_mask,
                acct_id,
                card_id,
            )
            return True

    # ---- 2. card_mask -> accounts table ----
    if is_usable_mask(card_mask):
        hit = _find_account_match(ctx, bank_key, card_mask)
        if hit is not None:
            txn.account_id = hit
            logger.debug(
                "txn %s: linked via accounts table by card_mask (mask=%r -> %s, account=%s)",
                txn.id,
                txn.card_mask,
                card_mask,
                hit,
            )
            return True

    # ---- 3. account_mask -> accounts table ----
    if is_usable_mask(account_mask):
        hit = _find_account_match(ctx, bank_key, account_mask)
        if hit is not None:
            txn.account_id = hit
            logger.debug(
                "txn %s: linked via accounts table by account_mask (mask=%r -> %s, account=%s)",
                txn.id,
                txn.account_mask,
                account_mask,
                hit,
            )
            return True

    # ---- 4. bank-only fallback ----
    # Used when the message body carries no mask (typical for CC bill-paid
    # / statement-ready alerts, and some maskless payment-received shapes).
    # The candidate set is narrowed by the account *type* the email_type
    # implies — '*_cc_*' restricts to credit_card accounts, '*_account_*'
    # / '*_dc_*' to bank_account. This disambiguates a bank that has both
    # a savings account and a CC registered without needing a mask.
    if not txn.card_mask and not txn.account_mask:
        bank_key = txn.bank.strip().lower()
        acct_ids = ctx.accounts_by_bank.get(bank_key, [])
        expected_type = expected_account_type(txn.email_type)
        if expected_type is not None:
            acct_ids = [
                a for a in acct_ids if ctx.account_types.get(a) == expected_type
            ]
        if len(acct_ids) == 1:
            txn.account_id = acct_ids[0]
            logger.debug(
                "txn %s: linked via bank-only fallback (bank=%r, type=%r, account=%s)",
                txn.id,
                txn.bank,
                expected_type,
                txn.account_id,
            )
            return True
        if len(acct_ids) > 1:
            logger.warning(
                "txn %s: bank-only fallback skipped -- %d candidates for "
                "bank %r type=%r (no card_mask / account_mask; leaving unlinked "
                "to avoid wrong attribution)",
                txn.id,
                len(acct_ids),
                txn.bank,
                expected_type,
            )

    logger.debug(
        "txn %s: no link found (bank=%r card_mask=%r account_mask=%r)",
        txn.id,
        txn.bank,
        txn.card_mask,
        txn.account_mask,
    )
    return False
