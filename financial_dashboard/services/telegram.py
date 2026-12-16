"""Telegram bot for transaction notifications and note replies.

Sends a notification for each new transaction (post-backfill only).
If the user replies to a notification, the reply text is saved as the
transaction's note. Only the configured chat_id is authorized.
"""

import asyncio
import html
import logging
import re
import time
import warnings
from collections.abc import Iterable
from decimal import Decimal
from typing import TYPE_CHECKING, Literal, NamedTuple, TypedDict

from datetime import timedelta

from telegram import (
    CallbackQuery,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    Message,
    Update,
)
from telegram.error import NetworkError, RetryAfter, TelegramError
from telegram.warnings import PTBDeprecationWarning
from telegram.ext import (
    Application,
    CallbackQueryHandler,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)
from sqlalchemy import select, text
from sqlalchemy.exc import OperationalError

from financial_dashboard.db import Account, Card, Transaction, async_session
from financial_dashboard.services.settings import (
    get_telegram_chat_id,
    is_telegram_assistant_enabled,
    should_notify_transactions,
)

if TYPE_CHECKING:
    from financial_dashboard.services.txn_merge import EnrichmentDiff


class SettlementCallback(NamedTuple):
    """What a settlement button names: the row, as the prompt showed it, and the target."""

    upload_id: int
    stmt_idx: int
    digest: str
    target: int


class PromptCandidate(TypedDict):
    """A stored row that a settlement prompt offers to fold into."""

    id: int
    amount: str
    counterparty: str | None
    date: str | None
    card_mask: str | None


class SettlementPrompt(TypedDict):
    """The held statement row that a settlement prompt asks about."""

    upload_id: int
    stmt_idx: int
    digest: str
    bank: str
    amount: str
    narration: str | None
    date: str
    candidates: list[PromptCandidate]


class _SendPacer:
    """Start bot sends at least one interval apart, first come first served.

    The lock queues callers in arrival order. The holder sleeps until one
    interval has passed since the last send started, so a burst drains as a
    queue.
    """

    def __init__(self, interval_s: float) -> None:
        self._interval_s = interval_s
        self._lock = asyncio.Lock()
        self._last_start = float("-inf")

    async def wait_turn(self) -> None:
        """Wait in line, then until one interval after the last start."""
        async with self._lock:
            while (now := time.monotonic()) < (
                ready := self._last_start + self._interval_s
            ):
                await asyncio.sleep(ready - now)
            self._last_start = now


logger = logging.getLogger(__name__)

tg_app: Application | None = None

_send_pacer = _SendPacer(interval_s=1.0)

_DUPLICATE_PROMPT_HEADER = re.compile(
    r"^\s*⚠️\s+(?:<b>)?[^<\n]+?(?:</b>)?\s+"
    r"(?:DEBIT|CREDIT)\s+(?:SMS|EMAIL)\s+#\d+\s*$",
    re.IGNORECASE,
)
_DUPLICATE_CALLBACK_CHANNELS: dict[str, Literal["sms", "email"]] = {
    "smsdup": "sms",
    "emaildup": "email",
}
_DUPLICATE_CALLBACK_PREFIXES = {
    channel: prefix for prefix, channel in _DUPLICATE_CALLBACK_CHANNELS.items()
}
_CALLBACK_ANSWER_LIMIT = 200


class NotifiedTransaction(NamedTuple):
    """One imported transaction and the fields that its notification shows."""

    txn_id: int
    info: dict


class DuplicateCallback(NamedTuple):
    """The choice that a duplicate-SMS or duplicate-email button carries."""

    channel: Literal["sms", "email"]
    action: Literal["merge", "create_new"]
    source_id: int
    transaction_id: int | None


def is_duplicate_prompt(text: str) -> bool:
    """Identify the exact deferred SMS or email prompt in Bot API or rendered form.

    Args:
        text: The text of a Telegram message.

    Returns:
        True when the first line is the header of a duplicate prompt.
    """
    first_line = text.splitlines()[0] if text else ""
    return bool(_DUPLICATE_PROMPT_HEADER.fullmatch(first_line))


def _telegram_file_base_url(base_url: str) -> str:
    """Derive PTB's file endpoint from the configured Bot API endpoint."""
    normalized = base_url.rstrip("/")
    if normalized.endswith("/bot"):
        return f"{normalized[:-4]}/file/bot"
    return f"{normalized}/file/bot"


async def init_telegram(token: str, base_url: str | None = None) -> None:
    """Initialize the Telegram bot application.

    ``base_url`` overrides the Bot API server (e.g. a self-hosted local Bot
    API server). When None, PTB defaults to https://api.telegram.org/bot.

    Args:
        token: The token of the bot.
        base_url: The base URL of the Bot API server, or None for the default.
    """
    global tg_app
    builder = Application.builder().token(token)
    if base_url:
        builder = builder.base_url(base_url).base_file_url(
            _telegram_file_base_url(base_url)
        )
    app = builder.build()
    # Application.updater is Optional in the PTB type stubs because some
    # builders (webhook mode, custom updater=None) intentionally produce
    # an app without one. The standard builder we use here always sets it;
    # assert so downstream attribute access types cleanly and we get a
    # loud failure if PTB ever changes the default.
    updater = app.updater
    assert updater is not None, "Application.builder().build() returned no updater"
    app.add_handler(CommandHandler("ask", _handle_ask))
    app.add_handler(
        MessageHandler(filters.TEXT & filters.REPLY & ~filters.COMMAND, _handle_reply)
    )
    app.add_handler(
        MessageHandler(
            (filters.PHOTO | filters.Document.ALL) & filters.REPLY,
            _handle_attachment_reply,
        )
    )
    app.add_handler(
        MessageHandler(
            (filters.PHOTO | filters.Document.IMAGE) & ~filters.REPLY,
            _handle_screenshot,
        )
    )
    app.add_handler(CallbackQueryHandler(_handle_callback))
    try:
        await app.initialize()
        await app.start()
        await updater.start_polling(
            drop_pending_updates=False, allowed_updates=["message", "callback_query"]
        )
    except Exception:
        try:
            if updater.running:
                await updater.stop()
            if app.running:
                await app.stop()
            await app.shutdown()
        except Exception:
            pass
        raise
    tg_app = app
    async with async_session() as session:
        from financial_dashboard.services.assistant.delivery import (
            recover_assistant_work,
        )

        await recover_assistant_work(session)
        await session.commit()
    if is_telegram_assistant_enabled():
        from financial_dashboard.services.assistant.orchestrator import (
            resume_claimed_interactions,
        )

        try:
            await resume_claimed_interactions(bot=app.bot)
        except Exception:
            logger.exception(
                "Assistant interaction recovery failed at Telegram startup"
            )
    if is_telegram_assistant_enabled():
        try:
            await dispatch_pending_deliveries()
        except Exception:
            logger.exception("Assistant delivery recovery failed at Telegram startup")
    logger.info("Telegram bot started")


async def shutdown_telegram() -> None:
    """Shutdown the Telegram bot."""
    global tg_app
    if tg_app:
        app = tg_app
        tg_app = None
        try:
            updater = app.updater
            if updater is not None and updater.running:
                await updater.stop()
            if app.running:
                await app.stop()
            await app.shutdown()
        except Exception as e:
            logger.warning("Error during Telegram shutdown: %s", e)
        logger.info("Telegram bot stopped")


def build_account_label(account: Account | None, card: Card | None) -> str:
    """Render the "Account: …" label used in Telegram notifications.

    Pure function — callers pass already-loaded Account / Card ORM rows (both
    relationships are ``lazy="joined"``) so the notification path doesn't open
    a DB session per send.

    Args:
        account: The account of the transaction, or None.
        card: The card of the transaction, or None.

    Returns:
        The account label, then the card label when there is a card. Empty when
        both are None.
    """
    if card:
        card_label = card.label or card.card_mask
        if account:
            return f"{account.label} - {card_label}"
        return card_label
    if account:
        return account.label
    return ""


async def _send_with_retry(
    app: Application,
    *,
    chat_id: int,
    text: str,
    parse_mode: str | None = "HTML",
    reply_markup: InlineKeyboardMarkup | None = None,
    attempts: int = 3,
) -> Message:
    """Send a message with retries on transient network errors.

    - Sends start at most once per second, in the order callers ask.
    - Retries up to `attempts` total tries on `telegram.error.NetworkError`
      (which includes `TimedOut`), with exponential backoff (1s, 2s, 4s, ...).
    - On `RetryAfter`, sleeps the bot's recommended duration plus a small
      buffer before retrying. RetryAfter does NOT consume an attempt —
      it's a server-issued rate-limit, not a transient network failure.
    - Re-raises the last `NetworkError` if all attempts fail.
    """
    network_attempt = 0
    while True:
        await _send_pacer.wait_turn()
        try:
            kwargs = {"chat_id": chat_id, "text": text, "parse_mode": parse_mode}
            if reply_markup is not None:
                kwargs["reply_markup"] = reply_markup
            return await app.bot.send_message(**kwargs)
        except RetryAfter as e:
            # PTB warns on every int read until the env opt-in is set.
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", PTBDeprecationWarning)
                retry_after = e.retry_after
            match retry_after:
                case timedelta():
                    delay = retry_after.total_seconds()
                case _:
                    delay = float(retry_after)
            await asyncio.sleep(delay + 0.5)
            continue
        except NetworkError as e:
            network_attempt += 1
            if network_attempt >= attempts:
                raise
            backoff = 2 ** (network_attempt - 1)  # 1s, 2s, 4s, ...
            logger.warning(
                "Telegram send attempt %d/%d failed (%s); retrying in %ds",
                network_attempt,
                attempts,
                e,
                backoff,
            )
            await asyncio.sleep(backoff)


def format_money(amount: Decimal | float, currency: str | None) -> str:
    """Render an amount with its currency: "\u20b91,234.00" for INR, "USD 12.34"
    for any other currency. A foreign amount must never wear the rupee sign.

    Args:
        amount: The amount to show.
        currency: The ISO currency code. None means INR.

    Returns:
        The amount with two decimals and thousands separators, after the
        rupee sign or the currency code.
    """
    amount_str = f"{amount:,.2f}"
    code = (currency or "INR").strip().upper()
    if code == "INR":
        return f"\u20b9{amount_str}"
    return f"{html.escape(code)} {amount_str}"


async def send_transaction_notification(
    txn_id: int,
    txn_info: dict,
    chat_id: int,
    *,
    source: Literal["sms", "email"] | None = None,
) -> None:
    """Send a transaction notification. Includes #txn_id for reply matching.

    Args:
        txn_id: The id of the transaction. 0 means the alert has no ledger row.
        txn_info: The fields to show, such as bank, direction, amount and counterparty.
        chat_id: The chat to send to.
        source: The channel that delivered the alert, shown as a badge. None shows no
            badge.
    """
    app = tg_app
    if not app:
        return
    try:
        is_declined = txn_info.get("_declined", False)
        # A notify-only message carries no ledger row; its parser role picks the
        # label. "declined" is a separate axis (a transaction outcome) and keeps
        # its own flag.
        ledger_role = txn_info.get("_ledger_role")
        direction = txn_info.get("direction", "")
        if is_declined:
            direction_emoji = "\U0001f6ab"
            direction_label = "DECLINED"
        elif ledger_role == "provisional":
            # A payment seen but not yet settled — no transaction row exists
            # yet; the settlement message that follows becomes the row.
            direction_emoji = "⏳"  # hourglass
            direction_label = "PAYMENT RECEIVED — NOT YET SETTLED"
        elif ledger_role == "restatement":
            # A message restating a payment already on the ledger from an
            # earlier one — the gate that sets this makes no row for it.
            direction_emoji = "\U0001f501"  # repeat
            direction_label = "PAYMENT CONFIRMED — ALREADY RECORDED"
        elif direction == "debit":
            direction_emoji = "\U0001f534"
            direction_label = "DEBIT"
        else:
            direction_emoji = "\U0001f7e2"
            direction_label = "CREDIT"
        sign = "-" if direction == "debit" else "+"
        money = format_money(txn_info.get("amount", 0), txn_info.get("currency"))
        bank = html.escape(str(txn_info.get("bank", "")).upper())
        counterparty = html.escape(str(txn_info.get("counterparty", "") or ""))
        card_mask = html.escape(str(txn_info.get("card_mask", "") or ""))
        txn_date = txn_info.get("transaction_date", "")
        txn_time = txn_info.get("transaction_time", "")
        channel = txn_info.get("channel", "")
        account_label = txn_info.get("account_label", "") or ""

        # Build notification text
        id_suffix = f"  #{txn_id}" if txn_id else ""
        lines = [
            f"{direction_emoji} <b>{bank}</b> {direction_label}"
            f"{' · via SMS' if source == 'sms' else ' · via Email' if source == 'email' else ''}"
            f"{id_suffix}",
            f"<b>{sign}{money}</b>",
        ]
        if counterparty:
            # Add channel badge if present
            if channel:
                lines.append(f"{counterparty} \u00b7 <code>{channel}</code>")
            else:
                lines.append(counterparty)

        # Date line with account/card info
        details_parts = []
        if txn_date:
            date_str = html.escape(str(txn_date))
            if txn_time:
                date_str += f" {html.escape(str(txn_time)[:5])}"
            details_parts.append(date_str)
        if account_label:
            details_parts.append(f"Account: {html.escape(account_label)}")
        elif card_mask:
            details_parts.append(f"Card: {card_mask}")
        if details_parts:
            lines.append(" \u00b7 ".join(details_parts))

        text = "\n".join(lines)

        sent = await _send_with_retry(app, chat_id=chat_id, text=text)
        from financial_dashboard.services.assistant.message_context import (
            record_physical_message,
        )

        async with async_session() as session:
            await record_physical_message(
                session,
                chat_id=chat_id,
                message_id=int(sent.message_id),
                transaction_id=txn_id or None,
                context_kind="transaction_notification",
            )
            await session.commit()
    except Exception as e:
        logger.warning(
            "Failed to send Telegram notification for txn #%s: %s", txn_id, e
        )


async def send_bulk_summary(
    count: int,
    chat_id: int,
    *,
    account_label: str | None = None,
    source: str | None = None,
    txns: list[NotifiedTransaction] | None = None,
) -> None:
    """Send a single summary when too many transactions arrive at once.

    Args:
        count: The number of imported transactions.
        chat_id: The chat to send to.
        account_label: The label of the account, or None.
        source: The import source, such as a statement or an email. None shows no
            source.
        txns: The imported transactions to list by direction, or None.
    """
    app = tg_app
    if not app:
        return
    try:
        lines = [f"\U0001f4e5 Imported <b>{count}</b> transactions"]

        detail_parts = []
        if account_label:
            detail_parts.append(html.escape(account_label))
        if source:
            _source_display = {"cc_statement": "CC statement", "email": "Email"}
            detail_parts.append(_source_display.get(source, source))
        if detail_parts:
            lines.append(" \u00b7 ".join(detail_parts))

        if txns:
            parts = []
            for direction in ("debit", "credit"):
                rows = [t for _, t in txns if t.get("direction") == direction]
                if not rows:
                    continue
                # Each currency gets its own total. A sum across currencies has no meaning.
                totals: dict[str, Decimal] = {}
                for t in rows:
                    code = (t.get("currency") or "INR").strip().upper()
                    totals[code] = totals.get(code, Decimal(0)) + Decimal(
                        str(t.get("amount", 0))
                    )
                money = " + ".join(format_money(v, k) for k, v in totals.items())
                parts.append(f"{len(rows)} {direction}s ({money})")
            if parts:
                lines.append(" \u00b7 ".join(parts))

        text = "\n".join(lines)
        await _send_with_retry(app, chat_id=chat_id, text=text)
    except Exception as e:
        logger.warning("Failed to send Telegram bulk summary: %s", e)


_BALANCE_NOTE_ROWS = 10


def _capped(rows: Iterable[str]) -> list[str]:
    """Escape the first ``_BALANCE_NOTE_ROWS`` rows and count the rest."""
    rows = list(rows)
    lines = [html.escape(row) for row in rows[:_BALANCE_NOTE_ROWS]]
    if (extra := len(rows) - _BALANCE_NOTE_ROWS) > 0:
        lines.append(f"and {extra} more")
    return lines


async def send_statement_balance_note(
    chat_id: int,
    *,
    account_label: str,
    mismatches: list[dict],
    held: list[dict],
    gap: Decimal | None,
    unreconciled: int = 0,
) -> None:
    """Warn that a statement does not tally and list the rows to check.

    The note lists at most ``_BALANCE_NOTE_ROWS`` rows of each kind, so it
    stays under the Telegram text limit and shows both kinds.

    Args:
        chat_id: Telegram chat to send to.
        account_label: Label of the statement account.
        mismatches: Matched reconciliation entries whose alert and statement
            balances differ.
        held: Missing entries held back as ambiguous.
        gap: DB net minus the statement balance change. None when it tallies
            or could not be checked.
        unreconciled: Count of new rows held because the parsed statement
            does not reconcile.

    Returns:
        None. A failure is logged and not raised.
    """
    app = tg_app
    if not app:
        return
    try:
        lines = [
            f"\u26a0\ufe0f <b>{html.escape(account_label)}</b> statement does not tally"
        ]
        if gap is not None:
            lines.append(f"DB net minus statement change: {format_money(gap, 'INR')}")
        if unreconciled:
            lines.append(
                f"Parsed rows do not reconcile. {unreconciled} new rows are held. "
                "Check them on the statement page."
            )
        lines += _capped(
            f"{e['date']} {e['direction']} \u20b9{e['amount']}: alert balance "
            f"\u20b9{e['db_balance']} vs statement \u20b9{e['balance']}"
            for e in mismatches
        )
        lines += _capped(
            f"{e['date']} {e['direction']} \u20b9{e['amount']}: held, may match "
            "an existing row"
            for e in held
        )
        await _send_with_retry(app, chat_id=chat_id, text="\n".join(lines))
    except Exception as e:
        logger.warning("Failed to send statement balance note: %s", e)


def _reply_markup_from_json(raw: str | None) -> InlineKeyboardMarkup | None:
    if not raw:
        return None
    import json

    rows = json.loads(raw)
    return InlineKeyboardMarkup(
        [
            [
                InlineKeyboardButton(
                    str(button["text"]), callback_data=str(button["callback_data"])
                )
                for button in row
            ]
            for row in rows
        ]
    )


async def dispatch_saved_delivery(delivery_id: int) -> bool:
    """Send one already committed outbox row without repeating its owner work.

    Args:
        delivery_id: The id of the outbound delivery row.

    Returns:
        True when the delivery is delivered, by this call or by an earlier one.
        False when the bot is off, the delivery cannot be claimed, or the send
        fails.
    """
    app = tg_app
    if app is None or not is_telegram_assistant_enabled():
        return False
    from financial_dashboard.db import (
        AuditInteraction,
        CategoryReviewDecision,
        TelegramOutboundDelivery,
    )
    from financial_dashboard.db.models import utc_now
    from sqlalchemy import func, select, update
    from financial_dashboard.services.assistant.audit import mark_authorization_changed
    from financial_dashboard.services.assistant.delivery import (
        abandon_exhausted,
        claim_delivery,
        mark_delivery_delivered,
        mark_delivery_unknown,
        refresh_interaction_delivery_status,
    )
    from financial_dashboard.services.assistant.message_context import (
        record_physical_message,
    )

    async with async_session() as session:
        saved = await session.get(TelegramOutboundDelivery, delivery_id)
        if saved is None or saved.status in {"delivered", "cancelled", "abandoned"}:
            return saved is not None and saved.status == "delivered"
        if saved.recipient_chat_id != get_telegram_chat_id():
            saved.status = "cancelled"
            if saved.interaction_id is not None:
                await mark_authorization_changed(session, saved.interaction_id)
            await session.commit()
            return False
        delivery, worker_token = await claim_delivery(session, delivery_id)
        if delivery is None:
            await abandon_exhausted(session)
            if saved.interaction_id is not None:
                await refresh_interaction_delivery_status(session, saved.interaction_id)
            await session.commit()
            return False
        recipient_chat_id = delivery.recipient_chat_id
        text = delivery.text
        parse_mode = delivery.parse_mode
        reply_markup = _reply_markup_from_json(delivery.reply_markup_json)
        await session.commit()

    try:
        sent = await _send_with_retry(
            app,
            chat_id=recipient_chat_id,
            text=text,
            parse_mode=parse_mode,
            reply_markup=reply_markup,
        )
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        async with async_session() as session:
            await mark_delivery_unknown(
                session, delivery_id, worker_token, error=str(exc)[:500]
            )
            await abandon_exhausted(session)
            delivery = await session.get(TelegramOutboundDelivery, delivery_id)
            if delivery is not None and delivery.interaction_id is not None:
                await refresh_interaction_delivery_status(
                    session, delivery.interaction_id
                )
            await session.commit()
        return False

    async with async_session() as session:
        delivery = await session.get(TelegramOutboundDelivery, delivery_id)
        if delivery is None:
            return False
        if not await mark_delivery_delivered(session, delivery_id, worker_token):
            await session.rollback()
            settled = await session.get(
                TelegramOutboundDelivery, delivery_id, populate_existing=True
            )
            return settled is not None and settled.status == "delivered"
        conversation_id = None
        context_kind = "category_review"
        if delivery.interaction_id is not None:
            interaction = await session.get(AuditInteraction, delivery.interaction_id)
            conversation_id = interaction.conversation_id if interaction else None
            context_kind = (
                "query_result"
                if delivery.transaction_id is not None
                else "assistant_response"
            )
        elif delivery.category_review_decision_id is not None:
            if delivery.ordinal == 0:
                active_decision = select(CategoryReviewDecision.id).where(
                    CategoryReviewDecision.id == delivery.category_review_decision_id,
                    CategoryReviewDecision.status == "active",
                    CategoryReviewDecision.source_interaction_id.is_(None),
                )
                await session.execute(
                    update(Transaction)
                    .where(
                        Transaction.id == delivery.transaction_id,
                        Transaction.review_status == "pending",
                        active_decision.exists(),
                    )
                    .values(
                        review_status="notified",
                        last_notified_at=utc_now(),
                        notify_attempts=func.coalesce(Transaction.notify_attempts, 0)
                        + 1,
                    )
                    .execution_options(synchronize_session=False)
                )
        await record_physical_message(
            session,
            chat_id=recipient_chat_id,
            message_id=int(sent.message_id),
            context_kind=context_kind,
            conversation_id=conversation_id,
            transaction_id=delivery.transaction_id,
            interaction_id=delivery.interaction_id,
            outbound_delivery_id=delivery.id,
        )
        if delivery.interaction_id is not None:
            await refresh_interaction_delivery_status(session, delivery.interaction_id)
        await session.commit()
    return True


async def dispatch_pending_deliveries(*, limit: int = 50) -> int:
    """Replay pending outbox rows through the same idempotent dispatcher.

    Args:
        limit: The maximum number of deliveries to try in one call.

    Returns:
        The number of deliveries that are now delivered.
    """
    from sqlalchemy import select

    from financial_dashboard.db import TelegramOutboundDelivery

    async with async_session() as session:
        ids = list(
            (
                await session.scalars(
                    select(TelegramOutboundDelivery.id)
                    .where(
                        TelegramOutboundDelivery.status.in_(
                            ["pending", "delivery_unknown"]
                        )
                    )
                    .order_by(TelegramOutboundDelivery.id)
                    .limit(limit)
                )
            ).all()
        )
    sent = 0
    for delivery_id in ids:
        sent += int(await dispatch_saved_delivery(delivery_id))
    return sent


async def _handle_callback(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Route callback queries to appropriate handlers."""
    query = update.callback_query
    if not query or not query.data:
        return

    if query.data.startswith(("cat:v1:", "undo:v1:", "pc:v1:")):
        if not query.message or query.message.chat.id != get_telegram_chat_id():
            await query.answer("Unauthorized")
            return
        if not is_telegram_assistant_enabled():
            await query.answer("Assistant is disabled")
            return
        await _call_assistant(
            update,
            context,
            trigger={"cat": "category_button", "pc": "confirm_button"}.get(
                query.data.split(":", 1)[0], "undo"
            ),
        )
        return

    if query.data.startswith("paid:"):
        # function-local: breaks cycle with services.reminders (reminders imports telegram at top)
        from financial_dashboard.services.reminders import handle_mark_paid_callback

        await handle_mark_paid_callback(update, context)
        return
    if query.data.startswith(("smsdup:v1:", "emaildup:v1:")):
        await _handle_duplicate_callback(update)
        return
    if query.data.startswith("rcv:v1:"):
        await _handle_receivable_match_callback(query)
        return
    if query.data.startswith("st:"):
        await _handle_settlement_callback(update, context)
        return
    if query.data.startswith("cc_pay_pick:"):
        await _handle_cc_pay_pick_callback(update, context)
        return
    await query.answer("Unknown action")


async def _call_assistant(
    update: Update, context: ContextTypes.DEFAULT_TYPE, *, trigger: str
) -> bool:
    """Invoke the assistant through its narrow Telegram-facing entrypoint."""
    if not is_telegram_assistant_enabled():
        return False
    try:
        from financial_dashboard.services.assistant.orchestrator import (
            handle_telegram_update,
        )
    except ImportError:
        logger.warning("Telegram assistant orchestrator is unavailable")
        return False
    await handle_telegram_update(update, context, trigger=trigger)
    return True


async def _handle_ask(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    msg = update.message
    if not msg or msg.chat_id != get_telegram_chat_id():
        return
    if not is_telegram_assistant_enabled():
        await msg.reply_text("/ask is disabled")
        return
    await _call_assistant(update, context, trigger="ask")


async def _handle_attachment_reply(
    update: Update, context: ContextTypes.DEFAULT_TYPE
) -> None:
    msg = update.message
    if not msg or msg.chat_id != get_telegram_chat_id():
        return
    if not msg.reply_to_message or not msg.reply_to_message.from_user:
        return
    if msg.reply_to_message.from_user.id != context.bot.id:
        return
    if not is_telegram_assistant_enabled():
        await msg.reply_text("Assistant is disabled")
        return
    await _call_assistant(update, context, trigger="attachment")


async def _handle_screenshot(
    update: Update, context: ContextTypes.DEFAULT_TYPE
) -> None:
    """Read a UPI screenshot that the authorized chat sends on its own."""
    msg = update.message
    if not msg or msg.chat_id != get_telegram_chat_id():
        return
    if not is_telegram_assistant_enabled():
        await msg.reply_text("Assistant is disabled")
        return
    await _call_assistant(update, context, trigger="screenshot")


async def _handle_reply(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle reply messages — save as transaction note. Only authorized chat."""
    msg = update.message
    if not msg or not msg.text:
        return
    # Only accept from configured chat
    if msg.chat_id != get_telegram_chat_id():
        return
    if not msg.reply_to_message or not msg.reply_to_message.text:
        return
    # Only accept replies to messages sent by this bot
    if (
        not msg.reply_to_message.from_user
        or msg.reply_to_message.from_user.id != context.bot.id
    ):
        return

    if is_telegram_assistant_enabled():
        await _call_assistant(update, context, trigger="reply")
        return

    # Parse transaction ID from the first line of the notification (e.g., "#1234")
    original_text = msg.reply_to_message.text
    first_line = original_text.splitlines()[0] if original_text else ""
    # Duplicate prompts use ``SMS #<sms-id>`` or ``EMAIL #<email-id>`` and never
    # identify a transaction. Keep the compatibility parser deliberately narrow.
    if is_duplicate_prompt(original_text):
        return
    match = re.search(r"#(\d+)\s*$", first_line)
    if not match:
        return
    txn_id = int(match.group(1))

    reply_text = msg.text.strip()
    if not reply_text:
        return

    # Reply format: note on line 1, optional category on line 2+.
    # If the reply has no second line, category is left untouched.
    first_line, sep, rest = reply_text.partition("\n")
    note_text = first_line.strip() or None
    category_text = rest.strip() if sep else None

    async with async_session() as session:
        txn = await session.get(Transaction, txn_id)
        if txn:
            txn.note = note_text
            await session.commit()
            category_saved = False
            if category_text is not None:
                from financial_dashboard.services.categorization.manual import (
                    assign_category_manual,
                )

                category_saved, _ = await assign_category_manual(
                    session, txn_id, category_text or ""
                )
            saved = "note" + (" + category" if category_saved else "")
            reply = f"Saved {saved} for #{txn_id}"
            if category_text and not category_saved:
                reply += f" (category {category_text!r} was invalid, not saved)"
            await msg.reply_text(reply)
        else:
            await msg.reply_text(f"Transaction #{txn_id} not found")


def _format_diff_value(
    key: str, value: object
) -> str:  # convention: allow object-annotation (turns any diff value into text)
    """Render a diff value compactly. Time values keep HH:MM:SS so a
    diff like 12:55:35→12:55:20 doesn't render as 12:55→12:55 (which
    looks like a no-op). Everything else is HTML-escaped."""
    if key == "transaction_time" and value is not None:
        return html.escape(str(value)[:8])
    return html.escape(str(value))


async def send_enrichment_notification(
    txn_id: int,
    diff: EnrichmentDiff,
    chat_id: int,
    *,
    source: Literal["sms", "email"],
    txn_info: dict | None = None,
) -> None:
    """Fire a follow-up Telegram message describing what changed when
    a second source enriched an existing Transaction.

    Caller MUST gate this on ``diff.changed_fields`` being non-empty.
    When ``txn_info`` is provided (bank/direction/amount/counterparty),
    the notification renders as a single inline line:

        🔄 HDFC #1234 -₹500.00 Zomato — filled transaction_time

    Otherwise it falls back to the txn-id-only form.

    Args:
        txn_id: The id of the enriched transaction.
        diff: The fields that the second source filled or changed.
        chat_id: The chat to send to.
        source: The channel of the second source.
        txn_info: The fields of the transaction for the one-line form, or None.
    """
    app = tg_app
    if not app:
        return
    badge = "via SMS" if source == "sms" else "via Email"
    try:
        # Build the diff fragment: ignore raw_description (debug-only).
        filled = [
            f"{k}={_format_diff_value(k, v)}"
            for k, v in diff.filled.items()
            if k != "raw_description"
        ]
        overwritten = [
            f"{k}: {_format_diff_value(k, old)}→{_format_diff_value(k, new)}"
            for k, (old, new) in diff.overwritten.items()
            if k != "raw_description"
        ]
        diff_parts = []
        if filled:
            diff_parts.append(f"filled {', '.join(filled)}")
        if overwritten:
            diff_parts.append(f"updated {', '.join(overwritten)}")
        if not diff_parts:
            # Only raw_description changed — stay silent.
            return
        diff_text = " · ".join(diff_parts)

        if txn_info:
            direction = txn_info.get("direction", "")
            sign = "-" if direction == "debit" else "+"
            money = format_money(txn_info.get("amount", 0), txn_info.get("currency"))
            bank = html.escape(str(txn_info.get("bank", "")).upper())
            counterparty = html.escape(str(txn_info.get("counterparty", "") or ""))
            header = f"\U0001f504 <b>{bank}</b> {sign}{money}"
            if counterparty:
                header += f" {counterparty}"
            header += f" — {diff_text} ({badge}) #{txn_id}"
            text = header
        else:
            text = f"\U0001f504 enriched {badge} — {diff_text} #{txn_id}"
        sent = await _send_with_retry(app, chat_id=chat_id, text=text)
        # Enrichment messages are replyable assistant context even though they
        # are emitted by legacy source paths. Persist the physical mapping after
        # send; the trailing transaction id remains a guarded recovery fallback
        # for the crash window between Telegram accepting the message and this
        # write completing.
        async with async_session() as session:
            from financial_dashboard.services.assistant.message_context import (
                record_physical_message,
            )

            await record_physical_message(
                session,
                chat_id=chat_id,
                message_id=int(sent.message_id),
                context_kind="enrichment",
                transaction_id=txn_id,
            )
            await session.commit()
    except Exception as e:
        logger.warning(
            "Failed to send enrichment notification for txn #%s: %s", txn_id, e
        )


def _parse_duplicate_callback(data: str) -> DuplicateCallback | None:
    """Read the channel, the action and the ids from duplicate-button data.

    Args:
        data: The callback data of the button. The form is
            ``<prefix>:v1:m:<source-id>:<txn-id>`` or
            ``<prefix>:v1:n:<source-id>``. The prefix is ``smsdup`` or
            ``emaildup``.

    Returns:
        The parsed choice, or None when the data is not valid.
    """
    if len(data.encode()) > 64:
        return None
    parts = data.split(":")
    channel = _DUPLICATE_CALLBACK_CHANNELS.get(parts[0])
    if channel is None or parts[1:2] != ["v1"]:
        return None
    if len(parts) == 5 and parts[2] == "m":
        action: Literal["merge", "create_new"] = "merge"
    elif len(parts) == 4 and parts[2] == "n":
        action = "create_new"
    else:
        return None
    try:
        ids = [int(value) for value in parts[3:]]
    except ValueError:
        return None
    if any(value <= 0 for value in ids):
        return None
    transaction_id = ids[1] if action == "merge" else None
    return DuplicateCallback(channel, action, ids[0], transaction_id)


async def send_duplicate_disambiguation_prompt(payload: dict, chat_id: int) -> None:
    """Send the decision keyboard for a deferred SMS or email duplicate.

    Args:
        payload: The ``sms_id`` or the ``email_id``, the transaction fields,
            the deferral reason and the ids of the candidate transactions.
        chat_id: The chat to send to.
    """
    app = tg_app
    if not app:
        return

    channel: Literal["sms", "email"] = "email" if "email_id" in payload else "sms"
    prefix = _DUPLICATE_CALLBACK_PREFIXES[channel]
    source_id = int(payload[f"{channel}_id"])
    candidate_ids = [
        int(value) for value in payload["resolution_candidate_ids"] if int(value) > 0
    ]
    bank = html.escape(str(payload.get("bank", "")).upper())
    direction = html.escape(str(payload.get("direction", "")).upper())
    money = format_money(
        Decimal(str(payload.get("amount", 0))), payload.get("currency")
    )
    counterparty = html.escape(str(payload.get("counterparty") or ""))
    transaction_date = html.escape(str(payload.get("transaction_date") or ""))
    lines = [
        f"⚠️ <b>{bank}</b> {direction} {channel.upper()} #{source_id}",
        money + (f" · {counterparty}" if counterparty else ""),
    ]
    if transaction_date:
        lines.append(transaction_date)

    buttons = [
        [
            InlineKeyboardButton(
                f"Merge into #{transaction_id}",
                callback_data=f"{prefix}:v1:m:{source_id}:{transaction_id}",
            )
        ]
        for transaction_id in candidate_ids
    ]
    reason = str(payload.get("reason") or "")
    # A reference mismatch cannot create a second row: the unique reference
    # index forbids it. Offer no Create-new button for those reasons.
    ref_conflict = reason.startswith("reference_") or reason == (
        "multiple_reference_candidates"
    )
    if not ref_conflict:
        buttons.append(
            [
                InlineKeyboardButton(
                    "Create new", callback_data=f"{prefix}:v1:n:{source_id}"
                )
            ]
        )
    if buttons:
        lines.append("Possible duplicate. Choose an action below.")
    else:
        lines.append("Possible duplicate. Resolve it on the web.")
    # TODO: Persist duplicate prompts in a transactional outbox before dispatch.
    await _send_with_retry(
        app,
        chat_id=chat_id,
        text="\n".join(lines),
        reply_markup=InlineKeyboardMarkup(buttons) if buttons else None,
    )


async def _answer_after_commit(query: CallbackQuery) -> None:
    """Answer a tap whose work is already committed.

    Telegram rejects an answer to an old tap, for example one replayed after a
    restart. The follow-up work must still run, so log the error and continue.
    """
    try:
        await query.answer()
    except TelegramError as exc:
        logger.info("Late callback answer failed: %s", exc)


async def _handle_duplicate_callback(update: Update) -> None:
    """Resolve an authorized deferred SMS or email duplicate callback.

    Args:
        update: The Telegram update that carries the tap.
    """
    query = update.callback_query
    if not query or not query.data:
        return
    if not query.message:
        await query.answer("Message no longer available")
        return
    if query.message.chat.id != get_telegram_chat_id():
        await query.answer("Unauthorized")
        return

    parsed = _parse_duplicate_callback(query.data)
    if parsed is None:
        await query.answer("Invalid callback")
        return
    if parsed.channel == "email":
        await _resolve_email_duplicate_tap(query, parsed)
    else:
        await _resolve_sms_duplicate_tap(query, parsed)


async def _resolve_sms_duplicate_tap(
    query: CallbackQuery, parsed: DuplicateCallback
) -> None:
    """Apply a duplicate-SMS choice and report the result in the chat.

    Args:
        query: The callback query of the tap.
        parsed: The choice that the button carries.
    """
    _channel, action, sms_id, transaction_id = parsed

    from financial_dashboard.services.sms_duplicate_resolution import (
        SmsDuplicateResolutionError,
        resolve_sms_duplicate,
    )

    try:
        async with async_session() as session:
            result = await resolve_sms_duplicate(
                session, sms_id, action, transaction_id
            )
    except SmsDuplicateResolutionError as exc:
        await query.answer(str(exc))
        return
    except OperationalError:
        # A rival tap holds the SMS write lock past the busy timeout.
        await query.answer("Busy, try again")
        return

    await _answer_after_commit(query)
    if result.status == "already_resolved":
        text = f"Already resolved as #{result.transaction_id}"
    elif result.status == "merged":
        text = f"SMS #{sms_id} merged into #{result.transaction_id}"
    else:
        text = f"SMS #{sms_id} created transaction #{result.transaction_id}"
    try:
        await query.edit_message_text(text)
    except Exception as exc:
        logger.warning("SMS duplicate callback edit failed: %s", exc)

    # A new row gets the notification a new SMS gets, so its note and
    # category can be set.
    if result.notification is not None and should_notify_transactions():
        try:
            await send_transaction_notification(
                result.transaction_id,
                result.notification,
                get_telegram_chat_id(),
                source="sms",
            )
        except Exception as exc:
            logger.warning("SMS duplicate notification failed: %s", exc)

    if result.pending_payment_check is not None:
        from financial_dashboard.services.reminders import check_payment_received

        try:
            await check_payment_received(*result.pending_payment_check)
        except Exception as exc:
            logger.warning("SMS duplicate payment check failed: %s", exc)
    if result.pending_disambiguation is not None:
        try:
            await send_disambiguation_prompt(
                result.pending_disambiguation, get_telegram_chat_id()
            )
        except Exception as exc:
            logger.warning("SMS duplicate account picker failed: %s", exc)


async def _email_resolved_text(email_id: int) -> str | None:
    """Describe an email that is no longer held as a possible duplicate.

    Args:
        email_id: The id of the email.

    Returns:
        The text for the chat, or None when the email is still held.
    """
    from financial_dashboard.db import Email
    from financial_dashboard.services.txn_merge import DUP_DEFER_PREFIX

    async with async_session() as session:
        email = await session.get(Email, email_id)
        if email is None:
            return "Email not found"
        if email.status == "skipped" and (email.error or "").startswith(
            DUP_DEFER_PREFIX
        ):
            return None
        attached = await session.scalar(
            select(Transaction.id).where(Transaction.email_id == email_id).limit(1)
        )
    if attached is None:
        return "Email is no longer a possible duplicate"
    return f"Already resolved as #{attached}"


async def _apply_email_duplicate_choice(parsed: DuplicateCallback) -> str:
    """Merge or create through the services that the email API routes use.

    Merge runs a preview and then applies it with the preview token. Create
    new runs a reparse with ``force_new``. Both services lock the email, so a
    second tap attaches nothing new.

    Args:
        parsed: The choice that the button carries.

    Returns:
        The text for the chat.
    """
    from financial_dashboard.schemas.emails import DuplicateResolutionRequest
    from financial_dashboard.services.duplicate_resolution import (
        resolve_email_duplicate,
    )
    from financial_dashboard.web.emails import reparse_email

    email_id = parsed.source_id
    if resolved := await _email_resolved_text(email_id):
        return resolved
    if parsed.action == "merge":
        assert parsed.transaction_id is not None
        async with async_session() as session:
            preview = await resolve_email_duplicate(
                session,
                email_id,
                DuplicateResolutionRequest(transaction_id=parsed.transaction_id),
            )
        async with async_session() as session:
            applied = await resolve_email_duplicate(
                session,
                email_id,
                DuplicateResolutionRequest(
                    transaction_id=parsed.transaction_id,
                    apply=True,
                    preview_token=preview.preview_token,
                ),
            )
        return f"Email #{email_id} merged into #{applied.transaction_id}"
    async with async_session() as session:
        result = await reparse_email(email_id, True, session)
    if result.txn_id is None:
        return result.message
    return f"Email #{email_id} created transaction #{result.txn_id}"


async def _resolve_email_duplicate_tap(
    query: CallbackQuery, parsed: DuplicateCallback
) -> None:
    """Apply a duplicate-email choice and report the result in the chat.

    The services send the transaction and enrichment notifications.

    Args:
        query: The callback query of the tap.
        parsed: The choice that the button carries.
    """
    from fastapi import HTTPException

    from financial_dashboard.services.duplicate_resolution import (
        DuplicateResolutionError,
    )

    try:
        text = await _apply_email_duplicate_choice(parsed)
    except DuplicateResolutionError as exc:
        await query.answer(str(exc)[:_CALLBACK_ANSWER_LIMIT])
        return
    except HTTPException as exc:
        await query.answer(str(exc.detail)[:_CALLBACK_ANSWER_LIMIT])
        return
    except OperationalError:
        # A rival tap holds the email write lock past the busy timeout.
        await query.answer("Busy, try again")
        return

    await _answer_after_commit(query)
    try:
        await query.edit_message_text(text)
    except Exception as exc:
        logger.warning("Email duplicate callback edit failed: %s", exc)


async def _handle_receivable_match_callback(query: CallbackQuery) -> None:
    """Link or dismiss a receivable match prompt from an authorized tap."""
    if not query.message or query.message.chat.id != get_telegram_chat_id():
        await query.answer("Unauthorized")
        return
    match (query.data or "").split(":"):
        case ["rcv", "v1", "l", prompt, receivable] if (
            prompt.isdigit() and receivable.isdigit()
        ):
            prompt_id, receivable_id = int(prompt), int(receivable)
        case ["rcv", "v1", "x", prompt] if prompt.isdigit():
            prompt_id, receivable_id = int(prompt), None
        case _:
            await query.answer("Invalid callback")
            return

    from financial_dashboard.services.receivable_matches import resolve_match_tap

    try:
        async with async_session() as session:
            tap = await resolve_match_tap(
                session,
                prompt_id,
                receivable_id,
                chat_id=query.message.chat.id,
                message_id=query.message.message_id,
            )
    except OperationalError:
        await query.answer("Busy, try again")
        return
    if not tap.resolved:
        await query.answer(tap.text)
        return
    await _answer_after_commit(query)
    try:
        await query.edit_message_text(tap.text)
    except Exception as exc:
        logger.warning("Receivable match callback edit failed: %s", exc)


def _parse_settlement_callback(data: str) -> SettlementCallback | None:
    """Parses settlement callback data into upload ID, row index, digest, and target ID.

    Returns ``None`` if the callback format is invalid.
    """
    parts = data.split(":")
    if len(parts) != 6 or parts[:2] != ["st", "m"]:
        return None

    try:
        upload_id, stmt_idx, target = int(parts[2]), int(parts[3]), int(parts[5])
    except ValueError:
        return None
    return SettlementCallback(upload_id, stmt_idx, parts[4], target)


async def send_settlement_prompt(payload: SettlementPrompt, chat_id: int) -> None:
    """Sends a Telegram prompt asking the user to resolve a held statement row.

    Includes row details and inline buttons for each candidate stored transaction.

    Args:
        payload: The held statement row and its candidate transactions.
        chat_id: The chat to send to.
    """
    if not tg_app:
        return

    upload_id = payload["upload_id"]
    stmt_idx = payload["stmt_idx"]
    digest = payload["digest"]
    bank = html.escape(payload["bank"].upper())

    lines = [
        f"⚠️ <b>{bank}</b> statement",
        f"₹{html.escape(payload['amount'])}"
        f" · {html.escape(payload['narration'] or '')}"
        f" · {html.escape(payload['date'])}",
        "",
        "Stored:",
    ]

    buttons = []
    for candidate in payload["candidates"]:
        described = " · ".join(
            html.escape(str(value))
            for value in (
                f"#{candidate['id']}",
                f"₹{candidate['amount']}",
                candidate.get("counterparty"),
                candidate.get("date"),
                candidate.get("card_mask"),
            )
            if value
        )
        lines.append(described)
        buttons.append(
            [
                InlineKeyboardButton(
                    f"Merge into #{candidate['id']}",
                    callback_data=(
                        f"st:m:{upload_id}:{stmt_idx}:{digest}:{candidate['id']}"
                    ),
                )
            ]
        )

    lines.append("")
    lines.append("The statement row is in the ledger as its own purchase.")
    lines.append("Merge folds it into the stored row, which takes the billed amount.")

    await _send_with_retry(
        tg_app,
        chat_id=chat_id,
        text="\n".join(lines),
        reply_markup=InlineKeyboardMarkup(buttons),
    )


async def _handle_settlement_callback(
    update: Update, context: ContextTypes.DEFAULT_TYPE
) -> None:
    """Applies a user settlement choice from a Telegram callback query.

    Verifies authorization, merges the transaction, and edits the message text.
    """
    query = update.callback_query
    if not query or not query.data:
        return
    if not query.message:
        await query.answer("Message no longer available")
        return
    if query.message.chat.id != get_telegram_chat_id():
        await query.answer("Unauthorized")
        return

    parsed = _parse_settlement_callback(query.data)
    if parsed is None:
        await query.answer("Invalid callback")
        return

    upload_id, stmt_idx, digest, target = parsed

    from financial_dashboard.services.statement_settlement import (
        SettlementError,
        answer,
    )

    try:
        async with async_session() as session:
            result = await answer(session, upload_id, stmt_idx, digest, target)
    except SettlementError as exc:
        await query.answer(str(exc))
        return
    except OperationalError:
        await query.answer("Busy, try again")
        return

    await _answer_after_commit(query)

    if result.outcome == "merged":
        text = f"Folded into #{result.transaction_id}"
    else:
        text = "This row was answered already"

    try:
        await query.edit_message_text(text)
    except Exception as exc:
        logger.warning("Settlement callback edit failed: %s", exc)


async def send_disambiguation_prompt(payload: dict, chat_id: int) -> None:
    """Telegram inline-keyboard prompt for CC payment account picker.

    payload shape (built by sms_pipeline._build_disambiguation):
      {txn_id, candidate_account_ids, candidate_labels, amount, bank}

    Args:
        payload: The transaction and the candidate accounts.
        chat_id: The chat to send to.
    """
    app = tg_app
    if not app:
        return
    txn_id = payload["txn_id"]
    amount = payload["amount"]
    bank = payload["bank"]
    text = (
        f"\U0001f4b3 #{txn_id} — couldn't auto-match this payment to a card\n"
        f"+₹{Decimal(str(amount)):,.2f} · {html.escape(bank)}\n"
        f"Which card did you pay?"
    )
    buttons = []
    for acct_id in payload["candidate_account_ids"]:
        label = payload["candidate_labels"].get(acct_id, f"Account #{acct_id}")
        buttons.append(
            [
                InlineKeyboardButton(
                    label, callback_data=f"cc_pay_pick:{txn_id}:{acct_id}"
                )
            ]
        )
    buttons.append(
        [InlineKeyboardButton("Skip", callback_data=f"cc_pay_pick:{txn_id}:skip")]
    )
    await _send_with_retry(
        app,
        chat_id=chat_id,
        text=text,
        reply_markup=InlineKeyboardMarkup(buttons),
    )


async def _handle_cc_pay_pick_callback(
    update: Update, context: ContextTypes.DEFAULT_TYPE
) -> None:
    """User picked which CC account a maskless payment-received SMS hit.

    The pick must come from the configured chat. The row must still be an
    unlinked card payment credit, and the account must be one of the cards
    that the prompt offered. The write lock makes a second tap see the first.
    """
    query = update.callback_query
    if not query or not query.data:
        return
    if not query.message or query.message.chat.id != get_telegram_chat_id():
        await query.answer("Unauthorized")
        return
    # Format: cc_pay_pick:{txn_id}:{account_id|skip}
    match query.data.split(":", 2):
        case [_, txn_id_str, "skip"] if txn_id_str.isdigit():
            await query.answer()
            await query.edit_message_text(
                f"#{txn_id_str}: skipped (no statement marked paid)"
            )
            return
        case [_, txn_id_str, choice] if txn_id_str.isdigit() and choice.isdigit():
            txn_id, account_id = int(txn_id_str), int(choice)
        case _:
            await query.answer("Invalid callback")
            return

    try:
        outcome = await _apply_cc_pay_pick(txn_id, account_id)
    except OperationalError:
        await query.answer("Busy, try again")
        return
    await query.answer()
    await query.edit_message_text(f"#{txn_id}: {outcome}")


async def _apply_cc_pay_pick(txn_id: int, account_id: int) -> str:
    """Link a card payment credit to the picked card, under the write lock.

    Args:
        txn_id: The unlinked card payment credit.
        account_id: The card account that the user picked.

    Returns:
        The result text for the prompt message.
    """
    from financial_dashboard.db import Account
    from financial_dashboard.services.cc_disambiguation import (
        is_cc_payment_received_email,
    )
    from financial_dashboard.services.transactions import relink_transaction

    async with async_session() as session:
        if session.get_bind().dialect.name == "sqlite":
            await session.execute(text("BEGIN IMMEDIATE"))
        txn = await session.scalar(
            select(Transaction).where(Transaction.id == txn_id).with_for_update()
        )
        if txn is None:
            return "transaction not found"
        if txn.account_id is not None:
            return f"already linked to account #{txn.account_id}"
        if txn.direction != "credit" or not is_cc_payment_received_email(
            txn.email_type
        ):
            return "not a card payment"
        account = await session.get(Account, account_id)
        if account is None or (account.type, account.bank.strip().lower()) != (
            "credit_card",
            txn.bank.strip().lower(),
        ):
            return "that card was not offered"
        await relink_transaction(session, txn_id, account_id=account_id, card_id=None)
    return f"applied to account #{account_id}"
