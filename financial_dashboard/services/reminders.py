"""Payment reminder logic: scheduling, mark-as-paid, and auto-detection.

Payment tracking fields live on StatementUpload directly:
- payment_status: PaymentStatus enum (NULL = no due date)
- payment_sent_offsets: JSON list of reminder day-offsets already sent
- payment_paid_amount: recomputed sum of qualifying bill-payment credits
- payment_paid_at: when fully paid

Provides:
- init_payment_tracking(): sets payment_status on a StatementUpload with a due date
- check_and_send_reminders(): poll-loop hook that sends due-date reminders
- handle_mark_paid_callback(): Telegram inline button handler
- mark_statement_paid() / mark_statement_unpaid(): the manual status change
  that the web page, the API, MCP and the Telegram button share
- check_payment_received(): auto-marks statements paid on incoming credits
"""

import html
import json
import logging
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from telegram import InlineKeyboardButton, InlineKeyboardMarkup
from telegram.ext import ContextTypes

from financial_dashboard.db.active_statement import no_statement_since
from financial_dashboard.db import (
    Account,
    PaymentStatus,
    StatementUpload,
    Transaction,
    async_session,
)
from financial_dashboard.services.cc_cycle import (
    cc_cycle_window,
    transactions_in_cycle,
)
from financial_dashboard.services.cc_disambiguation import (
    is_cc_payment_received_email,
)
from financial_dashboard.services.snapshots import emit_cc_snapshot
from financial_dashboard.services import telegram as telegram_service
from financial_dashboard.services.settings import (
    get_setting_bool,
    get_setting_json,
    get_telegram_chat_id,
    is_telegram_configured,
)
from financial_dashboard.services.statements.cc import (
    parse_cc_amount,
    parse_cc_date,
    reconciliation_from_json,
)

logger = logging.getLogger(__name__)

ACTIVE_STATUSES = (
    PaymentStatus.UNPAID,
    PaymentStatus.PARTIALLY_PAID,
    PaymentStatus.LATE,
)
STALE_DAYS = 7  # stop reminding after this many days past due


async def init_payment_tracking(statement_upload_id: int) -> bool:
    """Set payment_status on a StatementUpload if it has a valid due date.

    Skips if: no due_date, unparseable, already tracked, not the active
    statement for its account, or the bank skipped a cycle after it
    (no_statement_since). The last rule keeps an old backfilled cycle
    untracked. A bill that is due at the end of a month and arrives after
    the month ends is still tracked.
    Never raises — logs errors internally.

    Args:
        statement_upload_id: The CC statement upload to track.

    Returns:
        True when tracking started, else False.
    """
    try:
        async with async_session() as session:
            if not (upload := await session.get(StatementUpload, statement_upload_id)):
                return False
            if (
                not upload.due_date
                or not upload.total_amount_due
                or upload.payment_status is not None
            ):
                return False

            try:
                due = parse_cc_date(upload.due_date)
                amount_due = parse_cc_amount(upload.total_amount_due)
            except ValueError, InvalidOperation:
                return False

            if not upload.is_active or no_statement_since(upload, date.today()):
                return False

            if amount_due <= 0:
                upload.payment_status = PaymentStatus.PAID
                upload.payment_paid_at = datetime.now(timezone.utc)
                upload.payment_paid_amount = amount_due
                await emit_cc_snapshot(session, upload)
            else:
                # A bill can be paid BEFORE its statement is ingested (early
                # payment, or a slow poll). At that moment the payment credit
                # found no open cycle to attach to, so it applied to nothing.
                # Recompute from the cycle's qualifying credits now, so an
                # already-paid statement is not born UNPAID and does not remind.
                # (recompute emits the snapshot itself.)
                await recompute_cc_payment_state(session, upload, unpaid_when_zero=True)
            await session.commit()
            logger.info(
                "Payment tracking initialized for statement #%s: due=%s status=%s",
                upload.id,
                due,
                upload.payment_status,
            )
            return True
    except Exception:
        logger.exception(
            "Failed to init payment tracking for statement %s", statement_upload_id
        )
        return False


async def track_or_resync_payment(statement_upload_id: int) -> None:
    """Start payment tracking on a statement, or re-derive its paid state.

    A reparse changes which credits the statement lists, so an already-tracked
    statement must recompute. A PAID statement stays as it is, so a manual
    mark survives.

    Args:
        statement_upload_id: The CC statement upload to track.
    """
    if await init_payment_tracking(statement_upload_id):
        return
    async with async_session() as session:
        if (
            upload := await session.get(StatementUpload, statement_upload_id)
        ) is not None and await resync_tracked_cc_payment_state(session, upload):
            await session.commit()


async def check_and_send_reminders() -> int:
    """Check all active statements and send Telegram reminder notifications.

    Called from the poll loop after poll_all(). Returns count of messages sent.

    Returns:
        The number of reminder messages sent. 0 when Telegram or the reminders
        are not enabled.
    """
    if not is_telegram_configured() or not get_setting_bool(
        "telegram.notify_reminders"
    ):
        return 0

    offsets = get_setting_json("telegram.reminder_days_before", [7, 3, 1, 0])
    if not offsets:
        return 0

    chat_id = get_telegram_chat_id()
    today = date.today()
    sent_count = 0

    async with async_session() as session:
        uploads = (
            (
                await session.execute(
                    select(StatementUpload).where(
                        StatementUpload.is_active.is_(True),
                        StatementUpload.payment_status.in_(ACTIVE_STATUSES),
                    )
                )
            )
            .scalars()
            .all()
        )

        for upload in uploads:
            if not upload.due_date or no_statement_since(upload, today):
                continue
            try:
                due = parse_cc_date(upload.due_date)
            except ValueError, InvalidOperation, AttributeError:
                continue

            days_past = (today - due).days

            # Auto-transition to late (before stale check so status is persisted)
            if (
                upload.payment_status
                in (PaymentStatus.UNPAID, PaymentStatus.PARTIALLY_PAID)
                and today > due
            ):
                upload.payment_status = PaymentStatus.LATE

            if days_past > STALE_DAYS:
                continue

            already_sent = set(json.loads(upload.payment_sent_offsets or "[]"))

            if upload.total_amount_due is None:
                continue
            try:
                amount_due = parse_cc_amount(upload.total_amount_due)
            except ValueError, InvalidOperation:
                continue

            # Nothing owed — auto-mark as paid and skip
            if amount_due <= 0:
                upload.payment_status = PaymentStatus.PAID
                await emit_cc_snapshot(session, upload)
                continue

            days_until_due = (due - today).days  # positive = future, negative = overdue
            changed = False
            sent_this_cycle = False

            for offset in offsets:
                if offset in already_sent:
                    continue
                # Skip advance reminders for already-overdue statements
                if upload.payment_status == PaymentStatus.LATE and offset > 0:
                    already_sent.add(offset)
                    changed = True
                    continue
                trigger_date = due - timedelta(days=offset)
                if today >= trigger_date:
                    already_sent.add(offset)
                    changed = True
                    # Send at most one notification per statement per poll cycle
                    if not sent_this_cycle:
                        await _send_reminder_notification(
                            upload,
                            due,
                            amount_due,
                            days_until_due,
                            chat_id,
                        )
                        upload.payment_last_reminded_at = datetime.now(timezone.utc)
                        sent_count += 1
                        sent_this_cycle = True

            if changed:
                upload.payment_sent_offsets = json.dumps(sorted(already_sent))

        await session.commit()

    return sent_count


async def _send_reminder_notification(
    upload: StatementUpload,
    due: date,
    amount_due: Decimal,
    days_until_due: int,
    chat_id: int,
) -> None:
    """Send a single reminder notification with a Mark as Paid button.

    days_until_due: positive = days remaining, 0 = today, negative = overdue.
    """
    app = telegram_service.tg_app
    if not app:
        return

    try:
        account_label = html.escape(
            upload.account.label if upload.account else "Unknown"
        )
        bank = html.escape((upload.account.bank if upload.account else "").upper())
        amount_str = f"{amount_due:,.2f}"
        due_str = due.strftime("%d %b %Y")

        if days_until_due > 0:
            time_str = f"in {days_until_due} day{'s' if days_until_due != 1 else ''}"
        elif days_until_due == 0:
            time_str = "today"
        else:
            days_late = abs(days_until_due)
            time_str = f"{days_late} day{'s' if days_late != 1 else ''} overdue"

        if days_until_due < 0:
            emoji = "\U0001f534"
            header = "Payment Overdue"
            date_line = f"\u20b9{amount_str} was due {due_str} ({time_str})"
        else:
            emoji = "\u23f0"
            header = "Payment Due"
            date_line = f"\u20b9{amount_str} due {due_str} ({time_str})"

        if bank and account_label.upper().startswith(f"{bank} "):
            title_suffix = account_label
        else:
            title_suffix = f"{bank} {account_label}".strip()

        lines = [
            f"{emoji} <b>{header}</b> \u2014 {title_suffix}",
            date_line,
        ]

        if upload.payment_paid_amount and upload.payment_paid_amount > 0:
            paid = f"{Decimal(str(upload.payment_paid_amount)):,.2f}"
            remaining = f"{amount_due - Decimal(str(upload.payment_paid_amount)):,.2f}"
            lines.append(f"\u20b9{paid} paid so far \u2014 \u20b9{remaining} remaining")

        text = "\n".join(lines)
        keyboard = InlineKeyboardMarkup(
            [[InlineKeyboardButton("Mark as Paid", callback_data=f"paid:{upload.id}")]]
        )
        await telegram_service._send_with_retry(
            app, chat_id=chat_id, text=text, reply_markup=keyboard
        )
    except Exception as e:
        logger.warning("Failed to send reminder for statement #%s: %s", upload.id, e)


async def handle_mark_paid_callback(update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle the 'Mark as Paid' inline button callback.

    Args:
        update: The Telegram update that carries the button press.
        context: The handler context of the Telegram library.
    """
    query = update.callback_query
    if not query or not query.data:
        return

    if not query.message:
        await query.answer("Message no longer available")
        return

    if query.message.chat_id != get_telegram_chat_id():
        await query.answer("Unauthorized")
        return

    try:
        upload_id = int(query.data.split(":")[1])
    except IndexError, ValueError:
        await query.answer("Invalid callback")
        return

    async with async_session() as session:
        if not (upload := await session.get(StatementUpload, upload_id)):
            await query.answer("Statement not found")
            return

        if not upload.is_active:
            await query.answer("A newer statement replaced this one")
            return

        if not await mark_statement_paid(session, upload):
            await query.answer("Already marked as paid")
            return
        await session.commit()

    await query.answer("Marked as paid!")

    try:
        original_text = query.message.text or ""
        await query.edit_message_text(
            text=original_text + "\n\n\u2705 Marked as paid",
        )
    except Exception:
        pass


async def _qualifying_payment_credit_sum(
    session: AsyncSession, upload: StatementUpload
) -> Decimal:
    """Sum the CC bill-payment credits that belong to ``upload``'s cycle.

    The cycle window is due-date anchored — see ``cc_cycle_window``. A payment
    made after the statement closed but before the dashboard ingested it still
    counts here, which the old ``created_at`` anchor missed.

    ``is_cc_payment_received_email`` is a Python suffix check that can't be
    expressed cleanly in SQL, so we fetch the candidate credit rows for the
    account+cycle in one query and apply the exact predicate in Python. This
    deliberately EXCLUDES refunds/reversals/cashback (those don't satisfy a
    bill), matching the canonical classification in cc_disambiguation.

    A credit that a statement of this cycle lists is skipped. The bank already
    netted it into ``total_amount_due``, so it does not pay that amount. The
    check reads every upload that shares this due date, because an email
    summary carries no reconciliation of its own.
    """
    window = await cc_cycle_window(session, upload)

    try:
        this_due = parse_cc_date(upload.due_date) if upload.due_date else None
    except ValueError, InvalidOperation:
        this_due = None
    listed_ids: set[int] = set()
    siblings = await session.execute(
        select(
            StatementUpload.id,
            StatementUpload.due_date,
            StatementUpload.reconciliation_data,
        ).where(
            StatementUpload.account_id == upload.account_id,
            StatementUpload.reconciliation_data.is_not(None),
        )
    )
    for sibling in siblings:
        if sibling.id != upload.id:
            try:
                same_cycle = (
                    this_due is not None
                    and sibling.due_date is not None
                    and parse_cc_date(sibling.due_date) == this_due
                )
            except ValueError, InvalidOperation:
                same_cycle = False
            if not same_cycle:
                continue
        recon = reconciliation_from_json(sibling.reconciliation_data)
        listed_ids.update(
            txn_id
            for entry in [*recon["matched"], *recon["missing"]]
            if (txn_id := entry.get("db_txn_id") or entry.get("imported_txn_id"))
            is not None
        )

    rows = (
        (
            await session.execute(
                select(Transaction).where(
                    Transaction.account_id == upload.account_id,
                    Transaction.direction == "credit",
                    transactions_in_cycle(window),
                    Transaction.id.not_in(listed_ids),
                )
            )
        )
        .scalars()
        .all()
    )

    total = Decimal("0")
    for row in rows:
        if is_cc_payment_received_email(row.email_type):
            total += Decimal(str(row.amount))
    return total.quantize(Decimal("0.01"))


async def mark_statement_paid(session: AsyncSession, upload: StatementUpload) -> bool:
    """Mark a statement paid by hand, with its full amount due.

    A statement that is already paid keeps its paid time. The caller commits.

    Args:
        session: The database session.
        upload: The credit card statement.

    Returns:
        True when the status changed. False when it was paid already.
    """
    if upload.payment_status == PaymentStatus.PAID:
        return False
    upload.payment_status = PaymentStatus.PAID
    upload.payment_paid_at = datetime.now(timezone.utc)
    if upload.total_amount_due:
        try:
            upload.payment_paid_amount = parse_cc_amount(upload.total_amount_due)
        except ValueError, InvalidOperation:
            pass
    await emit_cc_snapshot(session, upload)
    return True


async def mark_statement_unpaid(session: AsyncSession, upload: StatementUpload) -> bool:
    """Undo a manual paid mark and start the reminders again.

    A paid statement loses its manual full amount. A partly paid or late
    statement keeps the amount that bank credits paid, and stays partly paid
    when that amount is above zero. The caller commits.

    Args:
        session: The database session.
        upload: The credit card statement.

    Returns:
        True when the status changed. False when the statement has no
        payment tracking.
    """
    if upload.payment_status is None:
        return False
    if upload.payment_status == PaymentStatus.PAID:
        upload.payment_paid_amount = Decimal(0)
    upload.payment_status = (
        PaymentStatus.PARTIALLY_PAID
        if upload.payment_status == PaymentStatus.PARTIALLY_PAID
        or (upload.payment_paid_amount or 0) > 0
        else PaymentStatus.UNPAID
    )
    upload.payment_paid_at = None
    upload.payment_sent_offsets = "[]"
    upload.payment_last_reminded_at = None
    await emit_cc_snapshot(session, upload)
    return True


async def recompute_cc_payment_state(
    session: AsyncSession, upload: StatementUpload, *, unpaid_when_zero: bool = False
) -> Decimal:
    """Recompute ``payment_paid_amount`` + status for ``upload`` from scratch,
    then emit its cc-outstanding snapshot. Returns the recomputed paid sum.

    This is the self-healing core: ``payment_paid_amount`` is set to the SUM
    of qualifying bill-payment credits in the cycle (not an accumulator), so
    calling it repeatedly is idempotent and deleting a payment txn unwinds
    cleanly when the caller re-invokes it. The caller owns the session/commit.

    ``unpaid_when_zero``: a zero sum reads as UNPAID rather than PARTIALLY_PAID.
    Used at first ingestion and on reparse, where "nothing paid yet" is UNPAID.
    The delete/credit-arrival paths leave it False so a reopened cycle stays
    PARTIALLY_PAID.

    Precondition: ``upload.total_amount_due`` is set and parseable — callers
    must check this first (all in-tree callers do).

    Args:
        session: The database session. The caller commits.
        upload: The credit card statement to recompute.
        unpaid_when_zero: True to read a zero sum as unpaid. False reads it as partially
            paid.

    Returns:
        The recomputed sum of the payment credits.

    Raises:
        ValueError: The statement has no total amount due.
    """
    if upload.total_amount_due is None:
        raise ValueError("recompute_cc_payment_state requires a total_amount_due")

    recomputed = await _qualifying_payment_credit_sum(session, upload)
    upload.payment_paid_amount = recomputed

    amount_due = parse_cc_amount(upload.total_amount_due)
    if recomputed >= amount_due:
        # Stamp paid-at only on the transition into PAID; a later recompute
        # that stays PAID must preserve the original timestamp.
        if upload.payment_status != PaymentStatus.PAID:
            upload.payment_paid_at = datetime.now(timezone.utc)
        upload.payment_status = PaymentStatus.PAID
    else:
        if recomputed > 0 or not unpaid_when_zero:
            upload.payment_status = PaymentStatus.PARTIALLY_PAID
        else:
            upload.payment_status = PaymentStatus.UNPAID
        # A recompute that drops below the total (e.g. a payment txn was
        # deleted) reopens a previously-paid cycle; clear the stale paid-at.
        upload.payment_paid_at = None

    await emit_cc_snapshot(session, upload)
    return recomputed


async def _latest_active_cycle(
    session: AsyncSession, account_id: int, *, include_paid: bool = False
) -> StatementUpload | None:
    """Return the active CC statement for ``account_id`` if its payment is open.

    Open means UNPAID / PARTIALLY_PAID / LATE. ``include_paid=True`` also
    accepts PAID — needed on the delete path, where removing an over-payment
    that had pushed the cycle to PAID must be able to reopen it.
    """
    statuses = (
        (*ACTIVE_STATUSES, PaymentStatus.PAID) if include_paid else ACTIVE_STATUSES
    )
    return (
        await session.execute(
            select(StatementUpload).where(
                StatementUpload.account_id == account_id,
                StatementUpload.is_active.is_(True),
                StatementUpload.payment_status.in_(statuses),
            )
        )
    ).scalar_one_or_none()


async def resync_tracked_cc_payment_state(
    session: AsyncSession, upload: StatementUpload
) -> bool:
    """Re-derive an ALREADY-TRACKED statement's paid state from current credits.

    For the reparse self-heal. Recomputes only an ACTIVE cycle (unpaid /
    partially_paid / late). A PAID statement is left untouched, so a manual
    "Mark as Paid" — which sets PAID with no backing credit — is never silently
    reverted to unpaid by a recompute that finds zero qualifying credits.
    Returns True if it recomputed. The caller owns the commit.

    Args:
        session: The database session. The caller commits.
        upload: The credit card statement to bring up to date.

    Returns:
        True when the state was recomputed. False when the statement is paid,
        is not the active one, or has no amount due that can be read.
    """
    if upload.payment_status not in ACTIVE_STATUSES:
        return False
    if not upload.is_active:
        return False
    if upload.total_amount_due is None:
        return False
    try:
        parse_cc_amount(upload.total_amount_due)
    except ValueError, InvalidOperation:
        return False
    await recompute_cc_payment_state(session, upload, unpaid_when_zero=True)
    return True


async def check_payment_received(txn_id: int, account_id: int, amount: Decimal) -> bool:
    """Check if a credit transaction satisfies a pending statement payment.

    Called after a credit transaction is committed. Recomputes the latest
    active cycle's ``payment_paid_amount`` from the SUM of qualifying
    bill-payment credits (idempotent — NOT an accumulator), updates payment
    status, and sends a Telegram notification if enabled.

    ``txn_id`` identifies the just-created credit (kept for the signature /
    caller compatibility). ``amount`` is the just-received credit and is used
    ONLY for the notification text — it is no longer added to the running
    total, so double-taps / two-channel / force-parse-dup re-fires can't
    inflate the paid amount.

    Args:
        txn_id: The id of the new credit transaction.
        account_id: The account that received the credit.
        amount: The amount of the credit, for the notification text.

    Returns:
        True when the statement is now fully paid.
    """
    amount = Decimal(str(amount))

    async with async_session() as session:
        if (
            not (account := await session.get(Account, account_id))
            or account.type != "credit_card"
        ):
            return False

        upload = await _latest_active_cycle(session, account_id)
        if upload is None:
            return False

        if upload.total_amount_due is None:
            return False
        try:
            amount_due = parse_cc_amount(upload.total_amount_due)
        except ValueError, InvalidOperation:
            return False

        new_paid = await recompute_cc_payment_state(session, upload)
        fully_paid = new_paid >= amount_due

        logger.info(
            "Statement #%s %s: received=%s recomputed_total_paid=%s due=%s",
            upload.id,
            "fully paid" if fully_paid else "partially paid",
            amount,
            new_paid,
            amount_due,
        )

        notify = is_telegram_configured() and get_setting_bool(
            "telegram.notify_payment_received"
        )
        # Capture the primitives the notification needs BEFORE commit so the
        # send can run after a successful commit without relying on ORM state.
        notify_args = (
            account.label,
            account.bank,
            amount,
            new_paid,
            amount_due,
            get_telegram_chat_id(),
        )

        await session.commit()

    # Telegram send only AFTER a successful commit — a failed commit must not
    # produce a false "payment received" message.
    if notify:
        await _send_payment_received_notification(*notify_args)

    return fully_paid


async def _send_payment_received_notification(
    account_label_raw: str,
    account_bank_raw: str,
    credit_amount: Decimal,
    total_paid: Decimal,
    amount_due: Decimal,
    chat_id: int,
) -> None:
    """Send a Telegram notification about a detected payment."""
    app = telegram_service.tg_app
    if not app:
        return

    try:
        account_label = html.escape(account_label_raw)
        bank = html.escape(account_bank_raw.upper())
        credit_str = f"{credit_amount:,.2f}"

        if total_paid >= amount_due:
            lines = [
                f"\u2705 <b>Payment Received</b> \u2014 {bank} {account_label}",
                f"\u20b9{credit_str} received \u2014 fully paid",
            ]
        else:
            remaining = f"{amount_due - total_paid:,.2f}"
            due_str = f"{amount_due:,.2f}"
            lines = [
                f"\U0001f4b3 <b>Partial Payment</b> \u2014 {bank} {account_label}",
                f"\u20b9{credit_str} received (\u20b9{remaining} remaining of \u20b9{due_str} due)",
            ]

        text = "\n".join(lines)
        await telegram_service._send_with_retry(app, chat_id=chat_id, text=text)
    except Exception as e:
        logger.warning("Failed to send payment-received notification: %s", e)
