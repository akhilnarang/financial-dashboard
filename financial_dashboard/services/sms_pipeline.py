"""SMS pipeline: from `sms_messages` row → Transaction + notifications.

Entry point: ``process_sms_row(session, sms_row, link_context)``. Called
by the ``POST /api/sms`` endpoint after the raw row is inserted, and by
the reparse endpoints. Caller owns the outer transaction — this module
does NOT commit and does NOT fire Telegram.
"""

import datetime
import logging
from dataclasses import dataclass
from decimal import Decimal
from typing import Literal, NamedTuple

from sqlalchemy.ext.asyncio import AsyncSession

from bank_sms_parser import parse_sms
from bank_sms_parser.exceptions import ParseError, UnsupportedSmsTypeError
from bank_sms_parser.models import ParsedSms

from financial_dashboard.core.dates import IST
from financial_dashboard.core.masks import is_usable_mask, mask_matches, normalize_mask
from financial_dashboard.db import SmsMessage, Transaction
from financial_dashboard.services.ledger_gate import non_ledger_kind
from financial_dashboard.services.linker import LinkContext, link_transaction
from financial_dashboard.services.txn_merge import (
    EnrichmentDiff,
    DUP_DEFER_NOTE,
    _bank_name_replaces_alias,
    merge_transaction,
)

logger = logging.getLogger(__name__)


@dataclass
class ProcessSmsOutcome:
    status: Literal["parsed", "enriched", "error", "skipped"]
    transaction_id: int | None
    primary_notification: dict | None = None
    enrichment_notification: tuple[int, EnrichmentDiff, dict] | None = None
    """(txn_id, EnrichmentDiff, txn_info_payload) — txn_info matches the
    shape of primary_notification so the Telegram renderer can produce a
    concise inline message with bank/amount/counterparty context."""
    pending_payment_check: tuple[int, int, Decimal] | None = None
    """(txn_id, account_id, amount) — fires check_payment_received post-commit
    when the SMS is a CC payment-received alert with a resolved account_id."""
    pending_disambiguation: dict | None = None
    """{txn_id, candidate_account_ids, amount, bank} — fires the Telegram
    inline-keyboard prompt when account_id couldn't be resolved (the user
    has more than one CC for this bank registered)."""
    pending_duplicate_disambiguation: dict | None = None
    """Deferred SMS duplicate prompt payload for post-commit dispatch."""


class CompletionMatch(NamedTuple):
    """The result of matching a completion leg to its primary row."""

    primary: Transaction | None
    count: int


def parsed_sms_to_txn_data(parsed: ParsedSms, sms_row: SmsMessage) -> dict | None:
    """Map ``ParsedSms.transaction`` → ``txn_data`` dict shape used by
    ``merge_transaction``. Returns ``None`` if ``parsed.transaction`` is
    ``None`` (non-transaction SMS shape, e.g. OneCard statement-ready).

    Falls back to ``sms_row.received_at`` (converted IST) for
    ``transaction_date`` and ``transaction_time`` when the parsed body
    didn't extract them — matches bank-sms-parser §10 date fallback.

    Args:
        parsed: The result of the SMS parser.
        sms_row: The stored SMS, for the fallback date and time.

    Returns:
        The transaction fields, or None when the SMS has no transaction.
    """
    txn = parsed.transaction
    if txn is None:
        return None

    transaction_date = txn.transaction_date
    transaction_time = txn.transaction_time
    if transaction_date is None or transaction_time is None:
        # Convert UTC received_at → IST then extract date/time.
        # SQLite drops tzinfo on round-trip, but `schemas/sms.py` normalises
        # incoming payloads to UTC at insert time, so re-attaching UTC here
        # is correct. Without this guard `.astimezone()` would interpret
        # the naive datetime in the system's local tz.
        received_utc = sms_row.received_at
        if received_utc.tzinfo is None:
            received_utc = received_utc.replace(tzinfo=datetime.UTC)
        ist = received_utc.astimezone(IST)
        if transaction_date is None:
            transaction_date = ist.date()
        if transaction_time is None:
            transaction_time = ist.time().replace(microsecond=0)

    return {
        "bank": parsed.bank,
        "email_type": parsed.email_type,
        "direction": txn.direction,
        "amount": Decimal(str(txn.amount.amount)),
        "currency": txn.amount.currency,
        "transaction_date": transaction_date,
        "transaction_time": transaction_time,
        "counterparty": txn.counterparty,
        "card_mask": txn.card_mask,
        "account_mask": txn.account_mask,
        "reference_number": txn.reference_number,
        "channel": txn.channel,
        "balance": Decimal(str(txn.balance.amount)) if txn.balance else None,
        "raw_description": txn.raw_description,
        # The parser declares where the time of the event comes from. Record
        # it, because the matcher gives a supplied time a smaller window.
        # Do not also test whether the parser left the time empty. This
        # parser fills the time from the time of receipt itself, so that test
        # is always false and the column would always be false with it.
        "transaction_time_is_received_time": (
            parsed.event_time_source == "message_arrival"
        ),
        # The parser declares which field shows the event. Record it: the
        # matcher needs it for a stored row and not only an incoming one.
        "identifies_by": parsed.identifies_by,
    }


# A parser sets `ledger_role="completion"` on a message that supplies a field an
# earlier message left out. The field is usually a reference. The earlier
# message recorded the event. A completion message does not open its own row.
# The consumer stamps the reference onto the earlier row. See bank_sms_parser
# ParsedSms.ledger_role.
COMPLETION_ROLE = "completion"

# A cap on the coarse candidate fetch for a completion leg. The predicate is
# already narrow: exact bank, direction, channel, amount, currency, and date.
# More matches than this cannot prove a unique primary. So the fetch stays
# bounded, and hitting the cap makes the completion skip (fail-closed) rather
# than trust a truncated set.
_COMPLETION_COARSE_CAP = 25


async def _find_completion_primary(
    session: AsyncSession, txn_data: dict
) -> CompletionMatch:
    """Return the one primary row a completion leg completes, and the count.

    Build the match from the completion leg itself: same bank, direction,
    channel, amount, currency, and date. The primary must already have an
    account. Its reference must be missing, or a shortened form of this leg's
    reference. A shortened form covers a primary whose alert truncated the
    reference. Return ``(row, 1)`` on exactly one eligible row. Return
    ``(None, n)`` otherwise. A caller must then fail closed. This is read-only;
    the execution path and the preview path both use it.
    """
    from sqlalchemy import func as sa_func, select

    from financial_dashboard.services.txn_merge import shortened_reference_match

    reference = (txn_data.get("reference_number") or "").strip()
    channel = txn_data.get("channel")
    if not reference or not channel:
        return CompletionMatch(None, 0)

    result = await session.execute(
        select(Transaction)
        .where(
            Transaction.bank == txn_data["bank"],
            Transaction.direction == txn_data["direction"],
            Transaction.channel == channel,
            Transaction.amount == txn_data["amount"],
            sa_func.coalesce(Transaction.currency, "INR")
            == (txn_data.get("currency") or "INR"),
            Transaction.transaction_date == txn_data["transaction_date"],
            Transaction.account_mask.is_not(None),
        )
        .limit(_COMPLETION_COARSE_CAP + 1)
    )
    coarse = list(result.scalars().all())
    if len(coarse) > _COMPLETION_COARSE_CAP:
        # Too many coarse matches to prove a unique primary. Fail closed.
        return CompletionMatch(None, len(coarse))
    # The primary either has no reference yet, or a shortened form of this one.
    # A candidate with a different full reference is a different event. Drop it.
    candidates = [
        c
        for c in coarse
        if not (c.reference_number or "").strip()
        or shortened_reference_match(c.reference_number, reference)
    ]
    if len(candidates) != 1:
        return CompletionMatch(None, len(candidates))
    return CompletionMatch(candidates[0], 1)


# A parser sets `ledger_role="settlement"` on the bank's later message when it
# posts the event to the account, for example a card refund a day after the
# merchant's reversal alert. The earlier alert may have recorded the event.
SETTLEMENT_ROLE = "settlement"
_SETTLEMENT_LOOKBACK_DAYS = 3
# Shorter bank names are too common to tell two merchants apart.
_MIN_PAYEE_LETTERS = 5


def _letters(name: str | None) -> str:
    """Return the letters of a name in upper case.

    Args:
        name: A counterparty, or None.

    Returns:
        The letters only, for example "SAMPLESHOPVIAPAYGATE".
    """
    return "".join(ch for ch in (name or "").upper() if ch.isalpha())


def _same_event(row: Transaction, txn_data: dict) -> bool:
    """Tell if a row and a settlement name the same event.

    The proof is an equal reference, or the same merchant. The two alerts
    write one merchant differently: "SHOPSVIASMAR" and "SHOPS VIA SMARTBUY
    MUMBAI IND". So compare the letters: one must start the other, and the shorter
    must have at least five letters. A missing name or reference proves nothing.

    Args:
        row: The candidate row.
        txn_data: The transaction fields of the settlement SMS.

    Returns:
        True when the reference or the merchant shows the same event.
    """
    reference = (txn_data.get("reference_number") or "").strip()
    stored = (row.reference_number or "").strip()
    if reference and stored:
        return reference == stored
    if reference:
        return False
    a, b = _letters(row.counterparty), _letters(txn_data.get("counterparty"))
    shorter, longer = sorted((a, b), key=len)
    return len(shorter) >= _MIN_PAYEE_LETTERS and longer.startswith(shorter)


async def _rows_with_settlement(
    session: AsyncSession, row_ids: list[int], sms_row: SmsMessage
) -> set[int]:
    """Return the rows that another settlement message already posted to.

    A linked SMS that no longer parses counts as a settlement. The row is then
    not taken, which can add a row but never hides a refund.

    Args:
        session: The database session.
        row_ids: The candidate rows.
        sms_row: The incoming SMS, which does not count.

    Returns:
        The ids of the rows that are taken.
    """
    from sqlalchemy import select

    linked = (
        await session.execute(
            select(SmsMessage).where(
                SmsMessage.transaction_id.in_(row_ids),
                SmsMessage.id != sms_row.id,
                SmsMessage.status.in_(("parsed", "enriched")),
            )
        )
    ).scalars()
    taken: set[int] = set()
    for other in linked:
        received_at = other.received_at
        if received_at is not None and received_at.tzinfo is None:
            received_at = received_at.replace(tzinfo=datetime.UTC)
        try:
            parsed = parse_sms(
                other.bank, other.body, sender=other.sender, received_at=received_at
            )
        except ParseError, UnsupportedSmsTypeError:
            parsed = None
        if other.transaction_id is not None and (
            parsed is None
            or (
                parsed.ledger_role == SETTLEMENT_ROLE and parsed.transaction is not None
            )
        ):
            taken.add(other.transaction_id)
    return taken


async def find_settled_row(
    session: AsyncSession, sms_row: SmsMessage, txn_data: dict
) -> Transaction | None:
    """Return the earlier row that a settlement message posts, or None.

    An SMS linked to another kind of row keeps that row, so a reparse never
    moves it. An SMS that made its own row goes back to the matcher, which keeps
    that row too. Otherwise the row has the same bank, direction, channel,
    amount and currency, a usable card mask that matches, and the same
    reference or merchant. Its date is at most three days before the
    settlement date. It came from a different kind of message, it is not void,
    and no other settlement message posted to it yet. The earliest row wins,
    so settlements pair with alerts in order. Each pair is the same money, so
    the totals stay right when two rows could take the message.

    Args:
        session: The database session.
        sms_row: The settlement SMS.
        txn_data: The transaction fields of the settlement SMS.

    Returns:
        The row to link the SMS to. None when the SMS goes to the matcher.
    """
    from sqlalchemy import func as sa_func, select

    if sms_row.transaction_id is not None:
        linked = await session.get(Transaction, sms_row.transaction_id)
        if linked is None or linked.email_type == txn_data["email_type"]:
            return None
        return linked

    card = normalize_mask(txn_data.get("card_mask"))
    settled_on = txn_data.get("transaction_date")
    channel = txn_data.get("channel")
    if not is_usable_mask(card) or settled_on is None or not channel:
        return None
    coarse = (
        await session.execute(
            select(Transaction)
            .where(
                Transaction.bank == txn_data["bank"],
                Transaction.direction == txn_data["direction"],
                Transaction.channel == channel,
                Transaction.amount == txn_data["amount"],
                sa_func.coalesce(Transaction.currency, "INR")
                == (txn_data.get("currency") or "INR"),
                Transaction.transaction_date
                >= settled_on - datetime.timedelta(days=_SETTLEMENT_LOOKBACK_DAYS),
                Transaction.transaction_date <= settled_on,
                Transaction.email_type != txn_data["email_type"],
                Transaction.voided.is_(False),
            )
            .order_by(
                Transaction.transaction_date,
                Transaction.transaction_time,
                Transaction.id,
            )
        )
    ).scalars()
    candidates = [
        row
        for row in coarse
        if is_usable_mask(stored := normalize_mask(row.card_mask))
        and mask_matches(card, stored)
        and _same_event(row, txn_data)
    ]
    if not candidates:
        return None
    taken = await _rows_with_settlement(session, [r.id for r in candidates], sms_row)
    return next((row for row in candidates if row.id not in taken), None)


def _attach_settlement(
    sms_row: SmsMessage, row: Transaction, txn_data: dict
) -> ProcessSmsOutcome:
    """Link a settlement SMS to the row that already holds its event.

    The SMS adds no row and changes no field of the row. It does not take the
    SMS slot of the row, so a later alert SMS can still merge into the row.
    The first link sends a notification that names the row, because the
    message could be separate money. A reparse of the link sends nothing.

    Args:
        sms_row: The settlement SMS.
        row: The row that holds the event.
        txn_data: The transaction fields of the settlement SMS.

    Returns:
        The enriched status, the row id and the notification of a new link.
    """
    is_new_link = sms_row.transaction_id is None
    sms_row.status = "enriched"
    sms_row.transaction_id = row.id
    return ProcessSmsOutcome(
        status="enriched",
        transaction_id=row.id,
        primary_notification=(
            {**txn_data, "_ledger_role": SETTLEMENT_ROLE} if is_new_link else None
        ),
    )


async def _complete_reference(
    session: AsyncSession, sms_row: SmsMessage, txn_data: dict
) -> ProcessSmsOutcome:
    """Stamp a completion leg's reference onto its one matching primary row.

    Find the primary with ``_find_completion_primary``. It is fail-closed: on
    zero rows or more than one, this skips and makes no row. On a match, write
    the full reference onto the row. Write the counterparty too when the row has
    none. Then run the reference self-transfer rule, so the event can net
    against its opposite leg. A reparse repeats this safely.
    """
    from financial_dashboard.services.categorization.self_transfer import (
        apply_reference_self_transfer_rule,
    )

    reference = (txn_data.get("reference_number") or "").strip()
    channel = txn_data.get("channel")
    # A completion leg must name a reference and a channel. Without both it
    # cannot identify its primary row.
    if not reference or not channel:
        sms_row.status = "skipped"
        sms_row.parse_error = "completion leg: no reference or channel to complete"
        return ProcessSmsOutcome(status="skipped", transaction_id=None)

    # A reparse must not act twice. If this SMS already completed a row, and
    # that row now carries this reference, keep the link and stop.
    if sms_row.transaction_id is not None:
        existing = await session.get(Transaction, sms_row.transaction_id)
        if (
            existing is not None
            and (existing.reference_number or "").strip() == reference
        ):
            sms_row.status = "parsed"
            sms_row.parse_error = None
            return ProcessSmsOutcome(status="parsed", transaction_id=existing.id)

    primary, count = await _find_completion_primary(session, txn_data)
    if primary is None:
        sms_row.status = "skipped"
        sms_row.transaction_id = None
        sms_row.parse_error = (
            f"completion leg: no unique primary row to complete "
            f"(found {count}); left unpaired"
        )
        return ProcessSmsOutcome(status="skipped", transaction_id=None)

    primary.reference_number = reference
    if (incoming_cp := txn_data.get("counterparty")) and (
        primary.counterparty is None or _bank_name_replaces_alias(primary, txn_data)
    ):
        primary.counterparty = incoming_cp
        primary.counterparty_source = str(txn_data.get("counterparty_source") or "bank")
    sms_row.status = "parsed"
    sms_row.transaction_id = primary.id
    sms_row.parse_error = None
    await session.flush()
    await apply_reference_self_transfer_rule(session, primary)
    return ProcessSmsOutcome(status="parsed", transaction_id=primary.id)


async def process_sms_row(
    session: AsyncSession,
    sms_row: SmsMessage,
    link_context: LinkContext,
    *,
    force_new: bool = False,
    settle_provisional: bool = False,
) -> ProcessSmsOutcome:
    """Parse one ``SmsMessage`` and merge into Transaction.

    Caller owns the outer transaction; this function never commits.
    Returns a ``ProcessSmsOutcome`` carrying status + pending notification
    payloads, which the caller dispatches after commit.

    ``force_new=True`` (manual "Parse" of a [dup-defer] row) bypasses the
    duplicate matcher and forces a new transaction; idempotent on a row
    already linked to a transaction.

    ``settle_provisional=True`` (manual "Settle" of a provisional bill-payment
    SMS) skips the notify-only pre-gate for THIS row, so the provisional credit
    flows through the normal create path and becomes a real Transaction. The
    bank's own settlement message never arrived; the user asserts the payment
    is real. Every downstream step (merge, link, account resolution, paid-amount
    recompute) is the same as for a bank-sent settlement.

    Args:
        session: The database session. The caller commits.
        sms_row: The SMS to process. The function sets its status.
        link_context: The preloaded accounts and cards used to link the transaction.
        force_new: True to skip the duplicate matcher and create a new transaction.
        settle_provisional: True to turn a provisional payment SMS into a transaction.

    Returns:
        The status, the transaction id, and the notifications to send after the
        commit.
    """
    now = datetime.datetime.now(datetime.UTC)
    sms_row.parsed_at = now

    # 1. Parse.
    # SQLite drops tzinfo on round-trip, but schemas/sms.py normalises
    # incoming payloads to UTC at insert time. bank-sms-parser rejects
    # naive datetimes for the IST date-fallback path, so re-attach UTC
    # before handing the value over.
    received_at_for_parser = sms_row.received_at
    if received_at_for_parser is not None and received_at_for_parser.tzinfo is None:
        received_at_for_parser = received_at_for_parser.replace(tzinfo=datetime.UTC)
    try:
        parsed = parse_sms(
            sms_row.bank,
            sms_row.body,
            sender=sms_row.sender,
            received_at=received_at_for_parser,
        )
    except UnsupportedSmsTypeError as e:
        sms_row.status = "skipped"
        sms_row.parse_error = str(e)
        return ProcessSmsOutcome(status="skipped", transaction_id=None)
    except ParseError as e:
        # Known-stub shapes (e.g. onecard_cc_statement_notice_stub) are
        # intentional non-transaction outcomes from the parser — disposition
        # them as `skipped`, not `error`, so the dashboard's failed-rows
        # view doesn't fill with them. `bank-sms-parser` raises these with
        # a `_stub` suffix in the message text.
        msg = str(e)
        if "_stub" in msg.lower():
            sms_row.status = "skipped"
            sms_row.parse_error = msg
            return ProcessSmsOutcome(status="skipped", transaction_id=None)
        sms_row.status = "error"
        sms_row.parse_error = msg
        return ProcessSmsOutcome(status="error", transaction_id=None)

    txn_data = parsed_sms_to_txn_data(parsed, sms_row)
    if txn_data is None:
        sms_row.status = "skipped"
        sms_row.parse_error = "non-transaction SMS shape"
        return ProcessSmsOutcome(status="skipped", transaction_id=None)

    # Parse succeeded. Clear any stale parse_error from a prior failed
    # attempt so a now-resolved row (e.g. after a reparse) doesn't keep
    # showing the old error alongside its parsed/enriched status. Every
    # success path below (provisional, declined, merge) relies on this.
    sms_row.parse_error = None

    # A notify-only or declined message opens no row and fires no payment
    # hook. ``settle_provisional`` lifts the gate only for a provisional
    # credit, which the user settles by hand. Read the role off ``parsed``:
    # ``txn_data`` is unpacked into a Transaction row.
    match non_ledger_kind(
        parsed.ledger_role,
        txn_data["direction"],
        settle_provisional=settle_provisional,
    ):
        case "notify_only":
            sms_row.status = "parsed"
            # Keep any link from an earlier parse. Clearing it would orphan
            # the row and break the force_new idempotency contract.
            return ProcessSmsOutcome(
                status="parsed",
                transaction_id=sms_row.transaction_id,
                primary_notification={
                    **txn_data,
                    "_ledger_role": parsed.ledger_role,
                },
            )
        case "declined":
            sms_row.status = "parsed"
            return ProcessSmsOutcome(
                status="parsed",
                transaction_id=None,
                primary_notification={**txn_data, "_declined": True},
            )

    # 2. Completion leg. The parser marks this message ledger_role="completion".
    # It supplies a reference for an event an earlier message recorded. It opens
    # no row of its own. Route it to the completion step before merge, so its
    # transaction never reaches the matcher.
    if parsed.ledger_role == COMPLETION_ROLE:
        return await _complete_reference(session, sms_row, txn_data)

    # A settlement message posts an event that an earlier alert may hold. Link
    # it to that row. With no such row, it records the event through the merge.
    if (
        parsed.ledger_role == SETTLEMENT_ROLE
        and not force_new
        and (settled := await find_settled_row(session, sms_row, txn_data))
    ):
        return _attach_settlement(sms_row, settled, txn_data)

    # 3. Merge.
    outcome, txn_row, diff = await merge_transaction(
        session, "sms", txn_data, sms_message_id=sms_row.id, force_new=force_new
    )

    # A deferred merge means find_match found an ambiguous possible-duplicate
    # it couldn't safely resolve, so no Transaction row was created. Mark the
    # SMS `skipped` with the [dup-defer] sentinel so the review queue can tell
    # it apart from the other skip shapes. The user clicks Parse (force_new) to
    # force a real row if it's a genuine second transaction. Handled before any
    # `txn_row.id` access below, which would be None here.
    if outcome == "deferred":
        sms_row.status = "skipped"
        sms_row.transaction_id = None
        sms_row.parse_error = DUP_DEFER_NOTE
        return ProcessSmsOutcome(
            status="skipped",
            transaction_id=None,
            pending_duplicate_disambiguation={
                "sms_id": sms_row.id,
                "reason": diff.deferral_reason,
                "resolution_candidate_ids": list(diff.resolution_candidate_ids),
                "bank": txn_data["bank"],
                "direction": txn_data["direction"],
                "amount": txn_data["amount"],
                "currency": txn_data.get("currency"),
                "counterparty": txn_data.get("counterparty"),
                "transaction_date": txn_data.get("transaction_date"),
            },
        )

    assert txn_row is not None  # outcome is "created" or "enriched" here

    # 4. Link.
    if outcome == "created":
        link_transaction(link_context, txn_row)
        await session.flush()
    elif outcome == "enriched":
        if txn_row.account_id is None and (
            diff.filled.get("card_mask") or diff.filled.get("account_mask")
        ):
            link_transaction(link_context, txn_row)
            await session.flush()

    # 5. CC bill-payment account resolution (runs BEFORE the notification
    # payload so the primary message includes the resolved account label).
    # The helper handles single-CC short-circuit + amount-match against
    # open statements; returns the prompt payload only when both fail.
    pending_payment_check = None
    pending_disambiguation = None
    if outcome == "created":
        from financial_dashboard.services.cc_disambiguation import (
            resolve_cc_payment_account,
            should_auto_reconcile_statement,
        )

        pending_disambiguation = await resolve_cc_payment_account(session, txn_row)
        # The redundant `account_id is not None` check is for ty —
        # should_auto_reconcile_statement already guarantees it at
        # runtime but ty can't narrow through helper calls.
        if should_auto_reconcile_statement(txn_row) and txn_row.account_id is not None:
            pending_payment_check = (txn_row.id, txn_row.account_id, txn_row.amount)

    # 6. Record row state and notification payload.
    # Use a literal-typed local so both `sms_row.status` (a plain str
    # column in the DB) and `ProcessSmsOutcome.status` (a Literal in
    # the dataclass) are assigned from the same narrowed value. This
    # also makes future control-flow edits visible at the type-check
    # layer — if a new code path sets a different status, ty will
    # flag it.
    final_status: Literal["parsed", "enriched"] = (
        "parsed" if outcome == "created" else "enriched"
    )
    sms_row.transaction_id = txn_row.id
    sms_row.status = final_status

    primary_notification = None
    enrichment_notification = None
    if outcome == "created":
        primary_notification = await _notification_payload(txn_row, session)
    elif outcome == "enriched" and diff.changed_fields:
        enrichment_notification = (
            txn_row.id,
            diff,
            await _notification_payload(txn_row, session),
        )

    return ProcessSmsOutcome(
        status=final_status,
        transaction_id=txn_row.id,
        primary_notification=primary_notification,
        enrichment_notification=enrichment_notification,
        pending_payment_check=pending_payment_check,
        pending_disambiguation=pending_disambiguation,
    )


async def _notification_payload(txn_row: Transaction, session: AsyncSession) -> dict:
    """Build the dict shape that send_transaction_notification expects."""
    from financial_dashboard.db import Account, Card
    from financial_dashboard.services.telegram import build_account_label

    account_obj = (
        await session.get(Account, txn_row.account_id) if txn_row.account_id else None
    )
    card_obj = await session.get(Card, txn_row.card_id) if txn_row.card_id else None
    return {
        "bank": txn_row.bank,
        "direction": txn_row.direction,
        "amount": txn_row.amount,
        "currency": txn_row.currency,
        "counterparty": txn_row.counterparty,
        "transaction_date": txn_row.transaction_date,
        "transaction_time": txn_row.transaction_time,
        "card_mask": txn_row.card_mask,
        "account_label": build_account_label(account_obj, card_obj),
        "channel": txn_row.channel,
    }
