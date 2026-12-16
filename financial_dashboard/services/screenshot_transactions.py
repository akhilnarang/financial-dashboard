"""Provisional transactions from screenshots sent to the Telegram bot.

The screenshot shows a UPI payment or a card notification. A card or UPI
screenshot of a refund or a reversal also becomes a provisional row.
The vision model reads the screenshot. Code checks every mandatory field.
Nothing is saved without a Yes tap. A bank alert or statement for the same
payment later confirms the row. A row that no bank source confirms in 60 days
is flagged once on Telegram. The owner replies with what happened, and the
assistant proposes the fix.
"""

import datetime
import logging
import re
from decimal import Decimal
from typing import Literal, NamedTuple

from pydantic import ValidationError
from sqlalchemy import ColumnElement, func, or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from financial_dashboard.core.references import (
    BANK_UTR_PATTERN,
    RRN_PATTERN,
    reference_form,
)
from financial_dashboard.core.dates import IST, parse_datetime
from financial_dashboard.core.masks import mask_last4
from financial_dashboard.core.templating import format_inr_exact
from financial_dashboard.db import async_session
from financial_dashboard.db.models import (
    Account,
    AuditInteraction,
    Card,
    Transaction,
    utc_now,
)
from financial_dashboard.services.assistant.contracts import (
    ScreenshotTransaction,
    ScreenshotTransactionConfirmation,
    UpiParty,
)
from financial_dashboard.services.assistant.mutations import MutationRejected
from financial_dashboard.services.categorization.engine import requeue_after_enrichment
from financial_dashboard.services.categorization.manual import (
    assign_category_no_commit,
)
from financial_dashboard.services.categorization.self_transfer import (
    apply_reference_self_transfer_rule,
)
from financial_dashboard.services.settings import (
    get_self_identifier_tokens,
    get_telegram_chat_id,
    is_telegram_assistant_enabled,
    is_telegram_configured,
)
from financial_dashboard.services.statements.bank import is_placeholder_counterparty
from financial_dashboard.services.statements.cc import takes_narration
from financial_dashboard.services.transaction_attachments import (
    StoredAttachment,
    attach_downloaded_attachment,
    resolve_attachment_path,
)
from financial_dashboard.services.transactions import set_transaction_voided_no_commit
from financial_dashboard.services.txn_merge import shortened_reference_match

logger = logging.getLogger(__name__)

FLAG_AGE = datetime.timedelta(days=60)

ACCOUNT_FIELD = "account (last 4 digits or bank)"

DUPLICATE_WINDOW = datetime.timedelta(days=1)

_UTR = re.compile(r"(?<!\d)\d{12}(?!\d)")
_REFERENCE_RULES: frozendict[str, tuple[str, str]] = frozendict(
    {
        "upi": (RRN_PATTERN, "UTR (12 digits)"),
        "imps": (RRN_PATTERN, "UTR (12 digits)"),
        "neft": (BANK_UTR_PATTERN, "UTR (16 to 22 letters and digits)"),
        "rtgs": (BANK_UTR_PATTERN, "UTR (16 to 22 letters and digits)"),
    }
)
_REFERENCE_WORD = re.compile(r"\b(?:utr|ref|rrn|reference|transaction id)\b", re.I)
_NON_ALPHANUMERIC = re.compile(r"[^a-z0-9]")
_TRAILING_LAST4 = re.compile(r"(\d{4})[\s).]*$")
# Full bank names that do not contain the bank key of the account.
_BANK_NAMES = {
    "statebankofindia": "sbi",
    "bankofbaroda": "bob",
    "unionbankofindia": "uboi",
}
_IFSC_CODE = re.compile(r"\b([A-Z]{4})\b")
_FULL_IFSC = re.compile(r"\b(?!XXXX)([A-Z]{4})0[A-Z0-9]{6}\b")
_IFSC_BANKS = frozendict(
    {
        "AUBL": "au",
        "BARB": "bob",
        "FDRL": "federal",
        "HDFC": "hdfc",
        "ICIC": "icici",
        "IDFB": "idfc",
        "INDB": "indusind",
        "KKBK": "kotak",
        "NESF": "slice",
        "SBIN": "sbi",
        "UBIN": "uboi",
        "UTIB": "axis",
        "YESB": "yesbank",
    }
)
_KEYED_AMOUNT = re.compile(
    r"(?:(?:is|was)\s+)?(?:₹|rs\.?|inr)?\s*(\d[\d,]*(?:\.\d{1,2})?)"
    r"\s*(?:rupees|rs\.?|inr|/-)?\.?",
    re.IGNORECASE,
)
_SELF_WORDS = frozenset(
    {"self", "self transfer", "self-transfer", "own account", "transfer to self"}
)
_RUPEES = re.compile(
    r"(?:₹|\brs\.?|\binr)\s*(\d[\d,]*(?:\.\d{1,2})?)(?![.,]?\d)", re.IGNORECASE
)


class ScreenshotTarget(NamedTuple):
    """The account and card that a read points at, or the cards it may mean.

    ``choices`` lists the accounts or cards that an ambiguous hint fits, as
    "label 1234".
    """

    account: Account | None
    card: Card | None = None
    choices: tuple[str, ...] = ()


class ScreenshotCheck(NamedTuple):
    """The resolved target, the failed mandatory fields and a stored duplicate."""

    target: ScreenshotTarget
    missing: list[str]
    duplicate: Transaction | None


class SelfTransferLeg(NamedTuple):
    """The read oriented to the leg to record, and the leg already stored."""

    read: ScreenshotTransaction
    recorded: Transaction | None


class ScreenshotReview(NamedTuple):
    """The reply to a screenshot, and the action a Yes applies, if any."""

    text: str
    action: ScreenshotTransactionConfirmation | None


def _saved_status(read: ScreenshotTransaction) -> bool:
    """Tell if the read shows a payment that a provisional row can hold.

    A card screenshot saves only a refund. A card bill payment or a card
    spend has its own alert, and that alert must create the row.
    """
    return read.status == "reversed" or (
        read.status == "success" and read.channel != "card"
    )


def _is_owner(party: UpiParty | None, self_tokens: tuple[str, ...]) -> bool:
    """Tell if a receipt party is the owner.

    The owner sends only their own receipts, so any of their identifiers is
    enough. A token with an @ must equal the VPA. Another token matches a
    whole word run in the name, or sits inside the VPA before the @ with its
    spaces removed.

    Args:
        party: The From or To block of the receipt.
        self_tokens: The owner's names and VPAs.

    Returns:
        True when the party is the owner.
    """
    if party is None:
        return False
    name = (party.name or "").lower()
    vpa = (party.vpa or "").lower()
    handle = _NON_ALPHANUMERIC.sub("", vpa.partition("@")[0])
    for token in (t.lower() for t in self_tokens):
        if "@" in token:
            if token == vpa:
                return True
        elif re.search(rf"\b{re.escape(token)}\b", name) or (
            handle and _NON_ALPHANUMERIC.sub("", token) in handle
        ):
            return True
    return False


def owner_side(
    read: ScreenshotTransaction, self_tokens: tuple[str, ...]
) -> Literal["payer", "payee"] | None:
    """Return the receipt block that is the owner.

    When both blocks are the owner, the receipt shows a transfer between the
    owner's own accounts. Then the direction of the read names the side: the
    payer for a debit, the payee for a credit.

    Args:
        read: The read from the vision model.
        self_tokens: The owner's names and VPAs.

    Returns:
        The payer or the payee. None when neither block matches.
    """
    match _is_owner(read.payer, self_tokens), _is_owner(read.payee, self_tokens):
        case True, True:
            return "payer" if read.direction == "debit" else "payee"
        case True, False:
            return "payer"
        case False, True:
            return "payee"
        case _:
            return None


def is_self_transfer(read: ScreenshotTransaction, self_tokens: tuple[str, ...]) -> bool:
    """Tell if both receipt blocks are the owner.

    Args:
        read: The read from the vision model.
        self_tokens: The owner's names and VPAs.

    Returns:
        True when the From and To blocks both match the owner.
    """
    return _is_owner(read.payer, self_tokens) and _is_owner(read.payee, self_tokens)


def direction_unclear(
    read: ScreenshotTransaction, self_tokens: tuple[str, ...]
) -> bool:
    """Tell if the owner must say whether they received or paid.

    Args:
        read: The read from the vision model.
        self_tokens: The owner's names and VPAs.

    Returns:
        True when both receipt blocks show a party and neither of them is
        the owner. A screen without both blocks keeps the model's direction.
    """
    both = all(p is not None and (p.name or p.vpa) for p in (read.payer, read.payee))
    return both and owner_side(read, self_tokens) is None


def direction_word(text: str) -> Literal["credit", "debit", "self"] | None:
    """Return the direction that the owner's reply names.

    Only a reply part that is the word itself counts, such as "received",
    or a "direction credit" part. A forwarded "Sent you money" and a value
    such as "name Credit Suisse" do not count. A reply such as "self
    transfer" says that both sides are the owner.

    Args:
        text: The owner's reply.

    Returns:
        Credit for received or credit. Debit for paid or debit. Self for a
        transfer between the owner's own accounts. None when no part names
        one, or the parts disagree.
    """
    found: set[Literal["credit", "debit", "self"]] = set()
    for part in re.split(r"[;\n,]", text.lower()):
        key, _, value = part.strip().rstrip(".!").partition(" ")
        word = value.strip() if key == "direction" else part.strip().rstrip(".!")
        if word in ("received", "credit"):
            found.add("credit")
        elif word in ("paid", "debit"):
            found.add("debit")
        elif word in _SELF_WORDS:
            found.add("self")
    if len(found) != 1:
        return None
    return found.pop()


def orient_read(
    read: ScreenshotTransaction,
    self_tokens: tuple[str, ...],
    side: Literal["payer", "payee"] | None = None,
) -> ScreenshotTransaction:
    """Set the direction and the other party of a read from its receipt blocks.

    When the owner's block is known, the read takes the direction, and the
    other party's name and VPA when shown. For a transfer between the owner's
    own accounts, the other party is the owner's other account. A hint that
    ends in last 4 digits that the other party's block does not show stays.
    Else the owner's bank text, or none, replaces the hint, because a bank
    name alone can be the other party's bank. With none, the review asks for
    the account. The read validates again, so a refund stays a credit.

    Args:
        read: The read from the vision model.
        self_tokens: The owner's names and VPAs.
        side: The owner's block when the owner named it, else None.

    Returns:
        The read with these fields set.
    """
    if (side := side or owner_side(read, self_tokens)) is None:
        return read
    payer_is_owner = side == "payer"
    own, other = (
        (read.payer, read.payee) if payer_is_owner else (read.payee, read.payer)
    )
    updates: dict[str, object] = {"direction": "debit" if payer_is_owner else "credit"}
    if other is not None:
        updates |= {
            field: value
            for field, value in (("counterparty", other.name), ("vpa", other.vpa))
            if value
        }
    last4 = _TRAILING_LAST4.search(read.account_hint or "")
    other_bank = (other.bank_text if other else None) or ""
    if not last4 or last4.group(1) in other_bank:
        updates["account_hint"] = own.bank_text if own else None
    return ScreenshotTransaction.model_validate(read.model_dump() | updates)


async def _self_transfer_leg(
    session: AsyncSession, read: ScreenshotTransaction
) -> SelfTransferLeg:
    """Orient a self transfer read to the leg that no live row holds yet.

    A self transfer has a debit leg on the sending account and a credit leg
    on the receiving account. Both legs carry the same UTR. Often an alert
    records one leg and no source records the other. When live rows with the
    UTR hold exactly one direction, the read turns to the other leg. Else the
    read stays, and the duplicate check finds any stored leg. The new leg
    never takes the account of the stored leg. Then the hint becomes the
    bank of the owner's block on the new leg, else none, and the review
    asks for the account.

    Args:
        session: The turn session.
        read: The fields read off the screenshot.

    Returns:
        The oriented read, and the stored leg when the read turned.
    """
    if (utr := read.utr if reference_form(read.utr) is not None else None) is None:
        return SelfTransferLeg(read, None)
    rows = (
        await session.scalars(
            select(Transaction)
            .where(
                func.upper(Transaction.reference_number) == utr,
                Transaction.voided.is_(False),
            )
            .order_by(Transaction.id)
        )
    ).all()
    if len({row.direction for row in rows}) != 1:
        return SelfTransferLeg(read, None)
    recorded = rows[0]
    missing = "credit" if recorded.direction == "debit" else "debit"
    turned = orient_read(read, (), side="payee" if missing == "credit" else "payer")
    if turned.direction != missing:
        return SelfTransferLeg(read, None)
    own = turned.payee if missing == "credit" else turned.payer
    for hint in (turned.account_hint, own.bank_text if own else None):
        candidate = turned.model_copy(update={"account_hint": hint})
        target = await _resolve_target(session, candidate)
        if target.account is None or target.account.id != recorded.account_id:
            return SelfTransferLeg(candidate, recorded)
    return SelfTransferLeg(turned.model_copy(update={"account_hint": None}), recorded)


async def bare_account_hint(session: AsyncSession, text: str) -> str | None:
    """Return the account hint that a reply of only a bank or account names.

    The whole reply must be a bank key, with or without the word "bank", a
    full bank name, a 4-letter IFSC bank code or an account label, such as
    "SBI", "HDFC Bank", "SBIN" or "Axis savings".
    A part of a word never counts, so a name such as "Paul" never names the
    "au" bank.

    Args:
        session: The turn session.
        text: The owner's reply.

    Returns:
        The label and last 4 digits of the one active bank account that the
        reply names. None when the reply names no account or several.
    """
    reply = text.strip().rstrip(".!")
    if not (normalized := _normalize_hint(reply)):
        return None
    keys = {
        _IFSC_BANKS.get(reply.upper(), normalized),
        normalized.removesuffix("bank"),
    }
    accounts = await session.scalars(
        select(Account).where(Account.type == "bank_account", Account.active.is_(True))
    )
    matched = [
        account
        for account in accounts
        if _normalize_hint(account.bank) in keys
        or normalized == _normalize_hint(account.label)
    ]
    if len(matched) != 1:
        return None
    account = matched[0]
    if last4 := mask_last4(account.account_number):
        return f"{account.label} {last4}"
    return account.label


def _named_accounts(hint: str, accounts: list[Account]) -> list[Account]:
    """Return the accounts whose bank key or label appears in a hint.

    Args:
        hint: The bank or card text that the screen shows.
        accounts: The accounts to choose from.

    Returns:
        Each account whose bank key or label is in the hint. A hint with a
        4-letter IFSC bank code, such as "SBIN", or a full bank
        name, such as "State Bank of India", selects only the accounts with
        that exact bank key.
    """
    raw = _NON_ALPHANUMERIC.sub("", hint.lower())
    codes = {
        _IFSC_BANKS[code]
        for code in _IFSC_CODE.findall(hint.upper())
        if code in _IFSC_BANKS
    }
    key = (
        codes.pop()
        if len(codes) == 1
        else next((k for name, k in _BANK_NAMES.items() if name in raw), None)
    )
    if key:
        return [account for account in accounts if _normalize_hint(account.bank) == key]
    if not (normalized := _normalize_hint(hint)):
        return []
    return [
        account
        for account in accounts
        if any(
            name and name in normalized
            for name in (_normalize_hint(account.bank), _normalize_hint(account.label))
        )
    ]


def _normalize_hint(text: str) -> str:
    """Reduce a bank or card text to its lowercase letters and digits.

    A full bank name becomes its bank key, such as "sbi".

    Args:
        text: The bank or card text.

    Returns:
        The letters and digits only, in lowercase.
    """
    normalized = _NON_ALPHANUMERIC.sub("", text.lower())
    for name, key in _BANK_NAMES.items():
        normalized = normalized.replace(name, key)
    return normalized


async def _resolve_credit_card_target(
    session: AsyncSession, hint: str
) -> ScreenshotTarget:
    """Resolve a card read to one credit card account and its card.

    A last-4 run at the end of the hint selects the card with that mask.
    Without one, the bank name or the label of one credit card account must appear in the
    hint. An account with one card returns that card. An ambiguous hint
    returns an empty target, so the reply asks for the card.

    Args:
        session: The turn session.
        hint: The card or bank text that the screen shows.

    Returns:
        The account and its card, or an empty target when no unique card
        matches. An ambiguous name lists the cards that it fits.
    """
    accounts = list(
        await session.scalars(
            select(Account).where(
                Account.type == "credit_card", Account.active.is_(True)
            )
        )
    )
    cards = list(
        await session.scalars(
            select(Card)
            .where(Card.active.is_(True), Card.account_id.in_([a.id for a in accounts]))
            .order_by(Card.id)
        )
    )
    if (found := _TRAILING_LAST4.search(hint)) is not None:
        matched = [c for c in cards if mask_last4(c.card_mask) == found.group(1)]
        if len(matched) != 1:
            return ScreenshotTarget(None)
        card = matched[0]
        return ScreenshotTarget(
            next(a for a in accounts if a.id == card.account_id), card
        )
    selected = {account.id for account in _named_accounts(hint, accounts)}
    owned = [card for card in cards if card.account_id in selected]
    if len(selected) == 1 and len(owned) <= 1:
        account = next(a for a in accounts if a.id in selected)
        return ScreenshotTarget(account, owned[0] if owned else None)
    labels = {a.id: a.label for a in accounts}
    return ScreenshotTarget(
        None,
        choices=tuple(
            f"{labels[card.account_id]} {last4}"
            for card in owned
            if (last4 := mask_last4(card.card_mask))
        ),
    )


async def _resolve_target(
    session: AsyncSession, read: ScreenshotTransaction
) -> ScreenshotTarget:
    """Resolve the account and card that one screenshot read points at.

    A UPI read resolves by an exact last-4 match to exactly one active bank
    account, when the hint ends with 4 digits. When no bank account has those
    digits, the read resolves to the credit card with them, because a UPI or
    BBPS payment can go to a card bill. Such a target only finds a stored
    card row to attach to; the check still asks for a bank account before a
    new row is saved. Else the bank name or the
    account label must name one active bank account. A card read resolves by
    the card digits, else by the bank name or the account label. An ambiguous
    name lists its choices. A full IFSC code counts as its 4-letter bank
    code, so its branch digits never match an account.

    Args:
        session: The turn session.
        read: The fields read off the screenshot.

    Returns:
        The account and card of the read. A field is None when it does not
        resolve to one row.
    """
    hint = _FULL_IFSC.sub(r"\1", read.account_hint or "")
    if read.channel == "card":
        return await _resolve_credit_card_target(session, hint)
    accounts = list(
        await session.scalars(
            select(Account).where(
                Account.type == "bank_account", Account.active.is_(True)
            )
        )
    )
    if (found := _TRAILING_LAST4.search(hint)) is not None:
        matched = [
            a for a in accounts if mask_last4(a.account_number) == found.group(1)
        ]
        if not matched:
            return await _resolve_credit_card_target(session, hint)
    else:
        matched = _named_accounts(hint, accounts)
    if len(matched) == 1:
        return ScreenshotTarget(matched[0])
    return ScreenshotTarget(
        None,
        choices=tuple(
            f"{a.label} {last4}"
            for a in matched
            if (last4 := mask_last4(a.account_number))
        ),
    )


def _owner_filter(target: ScreenshotTarget) -> ColumnElement[bool] | None:
    """Return the filter that names the card or the account of one target.

    A card target matches rows on that card, and also rows on its account that
    record no card yet.

    Args:
        target: The account and card that a read resolves to.

    Returns:
        The card filter when the target has a card, else the account filter.
        None when the target has no account.
    """
    if target.account is None:
        return None
    if target.card is not None:
        return or_(
            Transaction.card_id == target.card.id,
            (Transaction.account_id == target.account.id)
            & Transaction.card_id.is_(None),
        )
    return Transaction.account_id == target.account.id


async def _find_duplicate(
    session: AsyncSession,
    read: ScreenshotTransaction,
    target: ScreenshotTarget,
    not_duplicates: list[int],
) -> Transaction | None:
    """Find the stored row that holds the same payment as the read.

    A row with the same UTR and direction holds the payment. When the read
    names no account of the owner, the screenshot shows the other party's
    side, so the one row with that UTR holds the payment in either direction.
    Otherwise a live row for the same target, direction and amount within one
    day holds it, when its reference is not another UTR.

    Args:
        session: The turn session.
        read: The fields read off the screenshot.
        target: The account and card that the read resolves to.
        not_duplicates: Rows that the owner called another payment.

    Returns:
        The stored row, or None when no row holds the payment.
    """
    utr = read.utr if reference_form(read.utr) is not None else None
    if utr:
        found = await session.scalar(
            select(Transaction)
            .where(
                func.upper(Transaction.reference_number) == utr,
                Transaction.direction == read.direction,
            )
            .order_by(Transaction.id)
            .limit(1)
        )
        if found is not None:
            return found
        if target.account is None:
            rows = (
                await session.scalars(
                    select(Transaction)
                    .where(func.upper(Transaction.reference_number) == utr)
                    .limit(2)
                )
            ).all()
            if len(rows) == 1:
                return rows[0]
    owner = _owner_filter(target)
    if owner is None or not read.amount or read.occurred_at is None:
        return None
    day = read.occurred_at.date()
    stmt = (
        select(Transaction)
        .where(
            owner,
            Transaction.direction == read.direction,
            Transaction.amount == read.amount,
            Transaction.transaction_date.between(
                day - DUPLICATE_WINDOW, day + DUPLICATE_WINDOW
            ),
            Transaction.id.not_in(not_duplicates),
            Transaction.voided.is_(False),
        )
        .order_by(Transaction.id)
        .limit(1)
    )
    if (rule := _REFERENCE_RULES.get(read.channel)) is not None:
        stmt = stmt.where(
            or_(
                Transaction.reference_number.is_(None),
                ~Transaction.reference_number.regexp_match(f"^{rule[0]}$"),
            )
        )
    return await session.scalar(stmt)


async def _check(
    session: AsyncSession, read: ScreenshotTransaction, not_duplicates: list[int]
) -> ScreenshotCheck:
    """Run the mandatory-field and duplicate checks on one read.

    Args:
        session: The turn session.
        read: The fields read off the screenshot.
        not_duplicates: Rows that the owner called another payment.

    Returns:
        The resolved target, the failed mandatory fields and the stored
        duplicate if one exists.
    """
    target = await _resolve_target(session, read)
    now = datetime.datetime.now(IST).replace(tzinfo=None)
    checks = [
        ("amount", read.amount is not None and read.amount > 0),
        ("name or VPA", bool(read.counterparty or read.vpa)),
        ("date and time", read.occurred_at is not None and read.occurred_at <= now),
    ]
    if (rule := _REFERENCE_RULES.get(read.channel)) is not None:
        pattern, label = rule
        checks.append((label, re.fullmatch(pattern, read.utr or "") is not None))
    if read.channel == "card":
        checks.append(("card", target.account is not None))
    else:
        # A card target only finds a card row to attach to. A transfer saves
        # a new row only on a bank account.
        checks.append(
            (
                ACCOUNT_FIELD,
                target.account is not None and target.card is None,
            )
        )
    missing = [field for field, ok in checks if not ok]
    duplicate = await _find_duplicate(session, read, target, not_duplicates)
    return ScreenshotCheck(target, missing, duplicate)


def _headline(read: ScreenshotTransaction) -> str:
    """Word the first line of the question for one read.

    Args:
        read: The fields read off the screenshot.

    Returns:
        The line that names the source, the amount and the other party.
    """
    credit = read.direction == "credit"
    amount_text = format_inr_exact(read.amount) if read.amount is not None else "?"
    party = (
        " ".join(
            part
            for part in (read.counterparty, f"({read.vpa})" if read.vpa else "")
            if part
        )[:200]
        or "?"
    )
    if read.channel == "card":
        # A card screenshot saves only a refund, so no other card read gets here.
        return f"Card refund: {amount_text} from {party}"
    return (
        f"{read.channel.upper()} screenshot ({read.app}): "
        f"{'received' if credit else 'paid'} "
        f"{amount_text} {'from' if credit else 'to'} {party}"
    )


def _detail_line(read: ScreenshotTransaction, target: ScreenshotTarget) -> str:
    """Word the second line of the question for one read.

    The line holds the UTR when a bank source can confirm the row with it, the
    date and time, and the account or card that the read resolves to.

    Args:
        read: The fields read off the screenshot.
        target: The account and card that the read resolves to.

    Returns:
        The detail line.
    """
    parts = []
    if read.utr:
        parts.append(f"UTR {read.utr}")
    parts.append(
        read.occurred_at.strftime("%Y-%m-%d %H:%M") if read.occurred_at else "?"
    )
    parts.append(target.account.label if target.account else read.account_hint or "?")
    return " · ".join(parts)


async def review_screenshot(
    session: AsyncSession,
    read: ScreenshotTransaction,
    *,
    attachment_path: str,
    media_type: str,
    not_duplicates: list[int],
    notes: list[str],
    direction_settled: bool,
    owner_direction: Literal["credit", "debit"] | None = None,
    self_transfer: bool = False,
) -> ScreenshotReview:
    """Check one screenshot read and word the question for the owner.

    A screenshot that does not show a success or a reversal is refused. A
    duplicate offers to attach the screenshot to the stored row. A read with
    a missing field names each field and asks for it. Otherwise the question
    asks to save. A self transfer with one leg stored records the other leg.

    Args:
        session: The turn session.
        read: The fields read off the screenshot, with any corrections.
        attachment_path: The stored screenshot file.
        media_type: Its MIME type.
        notes: The owner's caption and replies, oldest first.
        direction_settled: False when the owner must say received or paid.
        owner_direction: What the owner said, kept for the next read.
        self_transfer: True when the money moved between the owner's own
            accounts.

    Returns:
        The reply text, and the action that a Yes applies. The action is
        ``None`` for a refused screenshot.
    """
    if not _saved_status(read):
        return ScreenshotReview(
            "This card screenshot is not a refund. I save only refunds from "
            "card screenshots. I saved nothing."
            if read.channel == "card"
            else f"This screenshot shows a {read.status} payment, not a success. "
            "I saved nothing.",
            None,
        )
    recorded = None
    if self_transfer:
        read, recorded = await _self_transfer_leg(session, read)
    target, missing, duplicate = await _check(session, read, not_duplicates)
    if not direction_settled:
        missing.append("received or paid")
        duplicate = None
    if recorded is not None and duplicate is not None and duplicate.id == recorded.id:
        duplicate = None
    lines = [
        _headline(read),
        _detail_line(read, target),
    ]
    if recorded is not None and duplicate is None:
        lines.append(
            f"Self transfer: the {recorded.direction} is already #{recorded.id}. "
            f"I will record the {read.direction}"
            + (
                f" on {target.account.label}."
                if target.account is not None
                else ". Which account "
                + ("received it?" if read.direction == "credit" else "sent it?")
            )
        )
    if (
        duplicate is not None
        and read.utr
        and (duplicate.reference_number or "").upper() == read.utr
        and duplicate.direction != read.direction
    ):
        lines.append(
            f"This is the other side of #{duplicate.id}, the {duplicate.direction} "
            "on your account, which is voided. Attach the screenshot and un-void "
            "it? The screenshot shows a success."
            if duplicate.voided
            else f"This is the other side of #{duplicate.id}, the "
            f"{duplicate.direction} on your account. Attach the screenshot to it?"
        )
    elif (
        duplicate is not None
        and read.utr
        and (duplicate.reference_number or "").upper() == read.utr
    ):
        lines.append(
            f"This is recorded as #{duplicate.id}, which is voided. Attach the "
            "screenshot and un-void it? The screenshot shows a success."
            if duplicate.voided
            else f"This is already recorded as #{duplicate.id}. "
            "Attach the screenshot to it instead?"
        )
    elif duplicate is not None:
        lines.append(
            f"This may already be recorded as #{duplicate.id} "
            f"({(duplicate.counterparty or 'unknown')[:200]}, "
            f"{duplicate.transaction_date}). Attach the screenshot to it, or "
            'reply "new" if it is another payment.'
        )
    elif missing:
        lines.append(f"Missing or not valid: {', '.join(missing)}.")
        if not direction_settled:
            lines.append(
                "I could not tell which side is you. Did you receive or pay "
                'this? Reply "received" or "paid".'
            )
        if target.choices:
            noun = "card" if read.channel == "card" else "account"
            lines.append(f"Which {noun}: {', '.join(target.choices)}?")
        example = (
            '"card 1234, amount 100"'
            if read.channel == "card"
            else '"utr 123456789012, account 1234"'
        )
        lines.append(f"Reply with the values, for example {example}, or tap Skip.")
    else:
        lines.append("Save this as a provisional transaction?")
    return ScreenshotReview(
        "\n".join(lines),
        ScreenshotTransactionConfirmation(
            kind="screenshot_transaction",
            read=read,
            attachment_path=attachment_path,
            media_type=media_type,
            missing=missing,
            duplicate_of=duplicate.id if duplicate is not None else None,
            duplicate_voided=duplicate is not None and duplicate.voided,
            not_duplicates=not_duplicates,
            notes=notes,
            direction_settled=direction_settled,
            owner_direction=owner_direction,
            self_transfer=self_transfer,
        ),
    )


def apply_corrections(read: ScreenshotTransaction, text: str) -> ScreenshotTransaction:
    """Apply the owner's reply, such as "utr 123456789012, account 1234".

    Each comma, semicolon or line holds one ``key value`` pair. A comma before
    a digit groups the digits of an amount instead. A part with no known key
    can still give a 12-digit UTR when the read has none and the part names a
    reference or is the bare number, such as "UPI ref ID is 123456789012". It
    can also give a rupee amount, such as "it was ₹950". A value that does not parse is
    ignored, so the checks name its field again.

    Args:
        read: The current read.
        text: The reply.

    Returns:
        The read with the corrected fields, validated again.
    """
    updates: dict[str, str | Decimal | datetime.datetime | None] = {}
    for part in re.split(r"[;\n]|,(?!\d)", text):
        key, _, value = part.strip().partition(" ")
        value = value.strip()
        match key.lower().rstrip(":"):
            case "utr" | "ref" | "rrn":
                updates["utr"] = value
            case "account" | "acct" | "a/c":
                updates["account_hint"] = value
            case "card":
                updates["account_hint"] = value
                updates["channel"] = "card"
            case "name" | "to" | "from":
                updates["counterparty"] = value or None
            case "vpa" | "upi" if "@" in value or not value:
                updates["vpa"] = value or None
            case "amount":
                if (found := _KEYED_AMOUNT.fullmatch(value)) is not None:
                    updates["amount"] = Decimal(found.group(1).replace(",", ""))
            case "date" | "time" | "on" | "at":
                try:
                    updates["occurred_at"] = parse_datetime(
                        value,
                        dayfirst=True,
                        default=read.occurred_at
                        or datetime.datetime.now(IST).replace(
                            hour=0, minute=0, second=0, microsecond=0, tzinfo=None
                        ),
                    )
                except ValueError, OverflowError:
                    logger.info("Screenshot date correction did not parse")
            case _ if (
                "utr" not in updates
                and not _UTR.fullmatch(read.utr or "")
                and (_REFERENCE_WORD.search(part) or _UTR.fullmatch(part.strip()))
                and (found := _UTR.search(part))
            ):
                updates["utr"] = found.group(0)
            case _ if (found := _RUPEES.search(part)) is not None:
                updates["amount"] = Decimal(found.group(1).replace(",", ""))
    for field, value in updates.items():
        try:
            read = ScreenshotTransaction.model_validate(
                read.model_dump() | {field: value}
            )
        except ValidationError:
            logger.info("Screenshot %s correction did not validate", field)
    return read


def _row_fields(read: ScreenshotTransaction, target: ScreenshotTarget) -> dict:
    """Build the row columns that a confirmed screenshot saves.

    Args:
        read: The fields read off the screenshot.
        target: The account and card that the read resolves to.

    Returns:
        The column values of the new row.
    """
    account, card = target.account, target.card
    assert account is not None
    suffix = "refund_screenshot" if read.status == "reversed" else "screenshot"
    return {
        "bank": account.bank.strip().lower(),
        "account_id": account.id,
        "account_mask": f"XX{last4}"
        if (last4 := mask_last4(account.account_number))
        else None,
        "card_id": card.id if card is not None else None,
        "card_mask": card.card_mask if card is not None else None,
        "source": "screenshot",
        "email_type": f"{read.channel}_{suffix}",
        "channel": read.channel,
        "direction": read.direction,
        "amount": read.amount,
        "currency": "INR",
        "reference_number": read.utr,
        "counterparty": read.counterparty or read.vpa,
        "raw_description": read.vpa,
    }


async def _categorize_attached_screenshot(
    session: AsyncSession,
    txn: Transaction,
    action: ScreenshotTransactionConfirmation,
    changed: list[str],
) -> None:
    """Apply the screenshot's transfer evidence or retry categorization.

    Args:
        session: The confirmation session.
        txn: The transaction with the attachment.
        action: The confirmed screenshot action.
        changed: The names of the transaction details that changed.

    Returns:
        None.
    """
    if "reference_number" in changed:
        await apply_reference_self_transfer_rule(session, txn)
    if action.self_transfer or is_self_transfer(
        action.read, get_self_identifier_tokens()
    ):
        if not txn.category or txn.category_method != "manual":
            await assign_category_no_commit(
                session, txn.id, "self_transfer", actor="screenshot"
            )
    elif changed:
        await requeue_after_enrichment(session, txn)


def _enrich_from_screenshot(txn: Transaction, read: ScreenshotTransaction) -> list[str]:
    """Fill missing or less specific details with values from a screenshot.

    Args:
        txn: The stored duplicate transaction.
        read: The fields read off the screenshot.

    Returns:
        The names of the transaction details that changed.
    """
    changed = []
    reference = (txn.reference_number or "").strip()
    if (
        read.utr
        and reference_form(read.utr) is not None
        and (
            not reference
            or (
                reference_form(reference) is None
                and len(reference) < len(read.utr)
                and shortened_reference_match(reference, read.utr)
            )
        )
    ):
        txn.reference_number = read.utr
        changed.append("reference_number")

    counterparty = (txn.counterparty or "").strip()
    vpa = (read.vpa or "").strip()
    if (
        (incoming_counterparty := (read.counterparty or "").strip() or vpa)
        and incoming_counterparty != counterparty
        and (
            is_placeholder_counterparty(counterparty)
            or takes_narration(txn, incoming_counterparty)
        )
    ):
        txn.counterparty = incoming_counterparty
        # The payment app states this name, so the row no longer holds a user label.
        txn.counterparty_source = "bank"
        changed.append("counterparty")
    if vpa and not (txn.raw_description or "").strip():
        txn.raw_description = vpa
        changed.append("raw_description")
    if (
        read.occurred_at is not None
        and read.occurred_at.date() == txn.transaction_date
        and (txn.transaction_time is None or txn.transaction_time_is_received_time)
    ):
        txn.transaction_time = read.occurred_at.time()
        txn.transaction_time_is_received_time = False
        changed.append("transaction_time")
    if not (txn.channel or "").strip():
        txn.channel = read.channel
        changed.append("channel")
    if changed:
        txn.enriched_at = datetime.datetime.now(datetime.UTC)
    return changed


async def save_screenshot_transaction(
    session: AsyncSession,
    action: ScreenshotTransactionConfirmation,
    *,
    interaction_id: int | None,
) -> str:
    """Save the row a screenshot shows, or attach the screenshot to its duplicate.

    The checks run again here, because a row can arrive or change after the
    question.

    Args:
        session: The confirmation session, which holds the write lock.
        action: The confirmed screenshot action.
        interaction_id: The turn that owns the audit action.

    Returns:
        The reply text.

    Raises:
        MutationRejected: A check fails now.
    """
    stored = StoredAttachment(
        action.attachment_path,
        resolve_attachment_path(action.attachment_path),
        action.media_type,
    )
    read = action.read
    if not action.direction_settled:
        raise MutationRejected("missing or not valid: received or paid")
    target, missing, duplicate = await _check(session, read, action.not_duplicates)
    if action.duplicate_of is not None:
        if (
            (found := duplicate) is None
            or found.id != action.duplicate_of
            or found.voided != action.duplicate_voided
        ):
            raise MutationRejected(
                f"#{action.duplicate_of} no longer matches this screenshot"
            )
        if found.attachment_path:
            raise MutationRejected(f"#{found.id} already has an attachment")
        await attach_downloaded_attachment(
            session, found.id, stored, interaction_id=interaction_id
        )
        changed = _enrich_from_screenshot(found, read)
        await session.flush()
        await _categorize_attached_screenshot(session, found, action, changed)
        if found.voided:
            await set_transaction_voided_no_commit(session, found.id, False)
            return f"Attached the screenshot to #{found.id} and un-voided it."
        return f"Attached the screenshot to #{found.id}."
    if duplicate is not None:
        raise MutationRejected(f"already recorded as #{duplicate.id}")
    if (
        missing
        or target.account is None
        or read.amount is None
        or read.occurred_at is None
        or not _saved_status(read)
    ):
        raise MutationRejected(f"missing or not valid: {', '.join(missing)}")
    txn = Transaction(
        **_row_fields(read, target),
        transaction_date=read.occurred_at.date(),
        transaction_time=read.occurred_at.time(),
    )
    session.add(txn)
    await session.flush()
    if action.self_transfer or is_self_transfer(read, get_self_identifier_tokens()):
        await assign_category_no_commit(
            session, txn.id, "self_transfer", actor="screenshot"
        )
    await attach_downloaded_attachment(
        session, txn.id, stored, interaction_id=interaction_id
    )
    if read.utr is None:
        return (
            f"Saved #{txn.id} with the screenshot. It stays provisional until a "
            "bank alert or statement confirms it."
        )
    return (
        f"Saved #{txn.id} with the screenshot. It stays provisional until a bank "
        "alert or statement shows the same UTR."
    )


async def run_screenshot_flag_sweep() -> int:
    """Ask once about each screenshot row that no bank source matched in 60 days.

    The prompt goes through the Telegram outbox. A reply to it reaches the
    assistant with the row as its target.

    Returns:
        The number of prompts sent. 0 when Telegram or the assistant is off.
    """
    from financial_dashboard.services import telegram
    from financial_dashboard.services.assistant.delivery import make_delivery

    if (
        not is_telegram_configured()
        or not is_telegram_assistant_enabled()
        or telegram.tg_app is None
    ):
        return 0
    chat_id = get_telegram_chat_id()
    delivery_ids = []
    async with async_session() as session:
        rows = await session.scalars(
            select(Transaction)
            .where(
                Transaction.source == "screenshot",
                Transaction.voided.is_(False),
                Transaction.screenshot_flagged_at.is_(None),
                Transaction.transaction_date
                <= datetime.datetime.now(IST).date() - FLAG_AGE,
            )
            .order_by(Transaction.id)
        )
        for txn in rows.all():
            credit = txn.direction == "credit"
            text = (
                f"#{txn.id} {format_inr_exact(txn.amount)} "
                f"{'from' if credit else 'to'} {(txn.counterparty or 'unknown')[:200]} "
                f"on {txn.transaction_date} came from a screenshot and no bank "
                "record ever matched it. What happened? Reply to this message."
            )
            owner = AuditInteraction(
                inbound_chat_id=chat_id,
                trigger="screenshot_flag",
                transaction_id=txn.id,
                status="ready_to_send",
                outcome="screenshot_flag",
                assistant_text=text,
            )
            session.add(owner)
            await session.flush()
            delivery = make_delivery(
                recipient_chat_id=chat_id,
                text=text,
                ordinal=0,
                interaction_id=owner.id,
                transaction_id=txn.id,
            )
            # The token lets a reply find this row if the send outlives a crash.
            delivery.text = f"{text}\n\nRef: {delivery.delivery_token}"
            session.add(delivery)
            await session.flush()
            txn.screenshot_flagged_at = utc_now()
            delivery_ids.append(delivery.id)
        await session.commit()
    for delivery_id in delivery_ids:
        await telegram.dispatch_saved_delivery(delivery_id)
    return len(delivery_ids)
