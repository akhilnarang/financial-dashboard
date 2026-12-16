"""Tests for Telegram notifications, prompts, callbacks, and send retries."""

import asyncio
import warnings
from contextlib import contextmanager
from datetime import date, time
from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from telegram.error import BadRequest, NetworkError, RetryAfter, TimedOut
from telegram.warnings import PTBDeprecationWarning

from financial_dashboard.db import Account, Base, TelegramMessageContext, Transaction
from financial_dashboard.services.sms_duplicate_resolution import (
    SmsDuplicateResolutionResult,
)
from financial_dashboard.services import telegram
from financial_dashboard.services.telegram import (
    _handle_callback,
    _SendPacer,
    _parse_duplicate_callback,
    _send_with_retry,
    send_bulk_summary,
    send_disambiguation_prompt,
    send_duplicate_disambiguation_prompt,
    send_transaction_notification,
)
from financial_dashboard.services.txn_merge import EnrichmentDiff


@contextmanager
def _capture_text():
    """Capture the text that each Telegram send receives."""
    captured = {}

    async def fake_send(app, *, chat_id, text):
        captured["text"] = text

    with (
        patch("financial_dashboard.services.telegram.tg_app", new=object()),
        patch(
            "financial_dashboard.services.telegram._send_with_retry",
            new=AsyncMock(side_effect=fake_send),
        ),
    ):
        yield captured


@pytest.mark.anyio
async def test_notify_only_notification_names_no_transaction():
    """A notify-only role has no transaction row, so the text has no #txn_id."""
    with _capture_text() as captured:
        await send_transaction_notification(
            0,
            {
                "_ledger_role": "provisional",
                "direction": "credit",
                "amount": Decimal("50000"),
                "bank": "hdfc",
                "card_mask": "9710",
            },
            chat_id=12345,
            source="sms",
        )
    text = captured["text"]
    assert "not yet settled" in text.lower()
    assert "#" not in text
    assert "50,000.00" in text


@pytest.mark.anyio
async def test_enrichment_notification_records_reply_context(session, monkeypatch):
    from financial_dashboard.services import telegram

    maker = async_sessionmaker(
        session.bind, class_=AsyncSession, expire_on_commit=False
    )
    monkeypatch.setattr(telegram, "async_session", maker)
    monkeypatch.setattr(telegram, "tg_app", object())

    async def fake_send(app, *, chat_id, text):
        assert text.splitlines()[0].endswith("#42")
        return SimpleNamespace(message_id=700)

    monkeypatch.setattr(telegram, "_send_with_retry", fake_send)

    await telegram.send_enrichment_notification(
        42,
        EnrichmentDiff(filled={"channel": "upi"}),
        12345,
        source="email",
    )

    async with maker() as verification:
        mapping = await verification.scalar(
            select(TelegramMessageContext).where(
                TelegramMessageContext.chat_id == 12345,
                TelegramMessageContext.message_id == 700,
            )
        )
    assert mapping.transaction_id == 42
    assert mapping.context_kind == "enrichment"


@pytest.mark.anyio
async def test_foreign_currency_amount_is_not_shown_in_rupees():
    """A USD charge must carry its currency code, never the rupee sign."""
    with _capture_text() as captured:
        await send_transaction_notification(
            7,
            {
                "bank": "onecard",
                "direction": "debit",
                "amount": Decimal("12.34"),
                "currency": "usd",
                "counterparty": "CLOUDFLARE",
                "transaction_date": date(2026, 9, 3),
                "transaction_time": time(18, 41),
                "card_mask": "x1234",
                "account_label": "OneCard CC",
                "channel": "card",
            },
            chat_id=12345,
            source="email",
        )
    assert "-USD 12.34" in captured["text"]
    assert "₹" not in captured["text"]
    assert "via Email" in captured["text"]


@pytest.mark.anyio
async def test_bulk_summary_totals_each_currency_apart():
    txns = [
        (1, {"direction": "debit", "amount": Decimal("100.00"), "currency": "INR"}),
        (2, {"direction": "debit", "amount": Decimal("50.00"), "currency": None}),
        (3, {"direction": "debit", "amount": Decimal("12.34"), "currency": "USD"}),
    ]
    with _capture_text() as captured:
        await send_bulk_summary(3, 12345, source="email", txns=txns)
    assert "3 debits (₹150.00 + USD 12.34)" in captured["text"]


def _mock_app(send_side_effect):
    app = MagicMock()
    app.bot.send_message = AsyncMock(side_effect=send_side_effect)
    return app


@pytest.mark.anyio
async def test_concurrent_sends_start_one_second_apart_with_retries(monkeypatch):
    clock = [0.0]
    real_sleep = asyncio.sleep

    async def advancing_sleep(delay):
        clock[0] += delay
        await real_sleep(0)

    monkeypatch.setattr("asyncio.sleep", advancing_sleep)
    monkeypatch.setattr(telegram, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    monkeypatch.setattr(telegram, "_send_pacer", _SendPacer(interval_s=1.0))
    starts = []

    async def send_message(**kwargs):
        starts.append((clock[0], kwargs["text"]))
        if kwargs["text"] == "b" and sum(t == "b" for _, t in starts) == 1:
            raise TimedOut()

    app = MagicMock()
    app.bot.send_message = send_message
    await asyncio.gather(
        *(_send_with_retry(app, chat_id=1, text=t) for t in ("a", "b", "c"))
    )

    times = [t for t, _ in starts]
    assert [t for _, t in starts][:3] == ["a", "b", "c"]
    assert sorted(t for _, t in starts) == ["a", "b", "b", "c"]
    assert all(later - earlier >= 1.0 for earlier, later in zip(times, times[1:]))


@pytest.mark.anyio
async def test_send_retry_after_does_not_consume_attempts(monkeypatch):
    sleep_mock = AsyncMock()
    monkeypatch.setattr("asyncio.sleep", sleep_mock)

    # PTB's own RetryAfter constructor warns about the int retry_after.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", PTBDeprecationWarning)
        flood_waits = [RetryAfter(2), RetryAfter(1)]
    # Two RetryAfters do not count. One TimedOut uses one attempt.
    app = _mock_app([*flood_waits, TimedOut(), None])
    await _send_with_retry(app, chat_id=1, text="hi")

    assert app.bot.send_message.await_count == 4
    assert sleep_mock.await_args_list == [((2.5,),), ((1.5,),), ((1,),)]


@pytest.mark.anyio
async def test_send_exhausts_retries_and_reraises(monkeypatch):
    monkeypatch.setattr("asyncio.sleep", AsyncMock())

    app = _mock_app([TimedOut(), TimedOut(), TimedOut()])
    with pytest.raises(NetworkError):
        await _send_with_retry(app, chat_id=1, text="hi")

    assert app.bot.send_message.await_count == 3


@pytest.mark.anyio
async def test_send_disambiguation_prompt_builds_keyboard():
    fake_app = MagicMock()
    fake_app.bot.send_message = AsyncMock()

    with patch("financial_dashboard.services.telegram.tg_app", new=fake_app):
        await send_disambiguation_prompt(
            {
                "txn_id": 42,
                "candidate_account_ids": [10, 20],
                "candidate_labels": {10: "Card-1234", 20: "Card-5678"},
                "amount": Decimal("2500"),
                "bank": "slice",
            },
            chat_id=12345,
        )

    markup = fake_app.bot.send_message.await_args.kwargs["reply_markup"]
    cb_data = [b.callback_data for row in markup.inline_keyboard for b in row]
    assert any(d.startswith("cc_pay_pick:42:10") for d in cb_data)
    assert any(d.startswith("cc_pay_pick:42:20") for d in cb_data)
    assert any(d.startswith("cc_pay_pick:42:skip") for d in cb_data)


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("chat_id", "pick", "linked", "email_type", "outcome"),
    [
        (12345, 1, None, None, "applied to account #1"),
        (12345, 2, None, None, "that card was not offered"),
        (12345, 4, None, None, "that card was not offered"),
        (12345, 1, 3, None, "already linked to account #3"),
        (12345, 1, None, "samplebank_upi_credit_alert", "not a card payment"),
        (999, 1, None, None, None),
    ],
    ids=["offered", "other_bank", "not_a_card", "stale", "not_payment", "wrong_chat"],
)
async def test_cc_pay_pick_links_only_an_offered_card(
    session, monkeypatch, chat_id, pick, linked, email_type, outcome
):
    session.add_all(
        [
            Account(id=1, bank="SampleBank", label="Card A", type="credit_card"),
            Account(id=2, bank="otherbank", label="Card B", type="credit_card"),
            Account(id=3, bank="samplebank", label="Card C", type="credit_card"),
            Account(id=4, bank="samplebank", label="Savings", type="savings"),
            Transaction(
                id=42,
                bank="samplebank",
                email_type=email_type or "samplebank_cc_payment_received_alert",
                direction="credit",
                amount=Decimal("2500"),
                currency="INR",
                account_id=linked,
            ),
        ]
    )
    await session.commit()
    maker = async_sessionmaker(session.bind, expire_on_commit=False)
    payment_check = AsyncMock(return_value=True)
    monkeypatch.setattr(telegram, "async_session", maker)
    monkeypatch.setattr(telegram, "get_telegram_chat_id", lambda: 12345)
    monkeypatch.setattr(
        "financial_dashboard.services.reminders.check_payment_received",
        payment_check,
    )
    query = MagicMock()
    query.data = f"cc_pay_pick:42:{pick}"
    query.message.chat.id = chat_id
    query.answer = AsyncMock()
    query.edit_message_text = AsyncMock()

    await _handle_callback(SimpleNamespace(callback_query=query), MagicMock())

    session.expire_all()
    txn = await session.get(Transaction, 42)
    if outcome is None:
        query.answer.assert_awaited_once_with("Unauthorized")
        query.edit_message_text.assert_not_awaited()
    else:
        query.edit_message_text.assert_awaited_once_with(f"#42: {outcome}")
    applied = outcome == "applied to account #1"
    assert txn.account_id == (1 if applied else linked)
    assert payment_check.await_count == applied


@pytest.mark.anyio
async def test_cc_pay_pick_double_tap_links_one_card(tmp_path, monkeypatch):
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'pick.db'}")
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
    maker = async_sessionmaker(engine, expire_on_commit=False)
    async with maker() as seed:
        seed.add_all(
            [
                Account(id=1, bank="samplebank", label="Card A", type="credit_card"),
                Account(id=3, bank="samplebank", label="Card C", type="credit_card"),
                Transaction(
                    id=42,
                    bank="samplebank",
                    email_type="samplebank_cc_payment_received_alert",
                    direction="credit",
                    amount=Decimal("2500"),
                    currency="INR",
                ),
            ]
        )
        await seed.commit()
    payment_check = AsyncMock(return_value=True)
    monkeypatch.setattr(telegram, "async_session", maker)
    monkeypatch.setattr(
        "financial_dashboard.services.reminders.check_payment_received",
        payment_check,
    )

    outcomes = await asyncio.gather(
        telegram._apply_cc_pay_pick(42, 1),
        telegram._apply_cc_pay_pick(42, 3),
        return_exceptions=True,
    )

    async with maker() as check:
        linked = (await check.get(Transaction, 42)).account_id
    await engine.dispose()
    assert f"applied to account #{linked}" in outcomes
    assert payment_check.await_count == 1


@pytest.mark.anyio
async def test_duplicate_prompt_offers_only_safe_actions():
    fake_app = MagicMock()
    fake_app.bot.send_message = AsyncMock()
    payload = {
        "sms_id": 17,
        "reason": "balance_ambiguous",
        "resolution_candidate_ids": [29],
        "amount": Decimal("246.80"),
        "bank": "<sample&bank>",
        "direction": "debit",
        "counterparty": "<synthetic shop>",
        "transaction_date": "2026-08-12",
    }

    with patch("financial_dashboard.services.telegram.tg_app", new=fake_app):
        await send_duplicate_disambiguation_prompt(payload, chat_id=12345)
        kwargs = fake_app.bot.send_message.await_args.kwargs
        callbacks = [
            button.callback_data
            for row in kwargs["reply_markup"].inline_keyboard
            for button in row
        ]
        assert callbacks == ["smsdup:v1:m:17:29", "smsdup:v1:n:17"]
        assert "&lt;SAMPLE&amp;BANK&gt;" in kwargs["text"]
        assert "<synthetic shop>" not in kwargs["text"]

        # A reference mismatch never offers "Create new".
        await send_duplicate_disambiguation_prompt(
            {
                **payload,
                "reason": "reference_balance_mismatch",
                "resolution_candidate_ids": [],
            },
            chat_id=12345,
        )
        assert fake_app.bot.send_message.await_args.kwargs.get("reply_markup") is None

        # An email payload gets its own header and callback prefix.
        email_payload = {k: v for k, v in payload.items() if k != "sms_id"}
        await send_duplicate_disambiguation_prompt(
            {**email_payload, "email_id": 18}, chat_id=12345
        )
        kwargs = fake_app.bot.send_message.await_args.kwargs
        callbacks = [
            button.callback_data
            for row in kwargs["reply_markup"].inline_keyboard
            for button in row
        ]
        assert callbacks == ["emaildup:v1:m:18:29", "emaildup:v1:n:18"]
        assert kwargs["text"].splitlines()[0].endswith("DEBIT EMAIL #18")


def test_duplicate_callback_parser_contract():
    parse = _parse_duplicate_callback
    assert parse("smsdup:v1:m:17:29") == ("sms", "merge", 17, 29)
    assert parse("smsdup:v1:n:17") == ("sms", "create_new", 17, None)
    assert parse("emaildup:v1:m:17:29") == ("email", "merge", 17, 29)
    assert parse("emaildup:v1:n:17") == ("email", "create_new", 17, None)
    for data in (
        "otherdup:v1:n:17",
        "emaildup:v2:n:17",
        "smsdup:v1:m:0:2",
        "smsdup:v1:n:1:2",
        "smsdup:v1:n:not-an-int",
        "smsdup:v1:n:" + "1" * 65,
    ):
        assert _parse_duplicate_callback(data) is None


@pytest.mark.anyio
async def test_sms_duplicate_callback_rejects_wrong_chat(monkeypatch):
    query = MagicMock()
    query.data = "smsdup:v1:m:17:29"
    query.message.chat.id = 999
    query.answer = AsyncMock()
    query.edit_message_text = AsyncMock()
    update = MagicMock()
    update.callback_query = query
    monkeypatch.setattr(
        "financial_dashboard.services.telegram.get_telegram_chat_id", lambda: 12345
    )

    await _handle_callback(update, MagicMock())

    query.answer.assert_awaited_once_with("Unauthorized")
    query.edit_message_text.assert_not_awaited()


@pytest.mark.anyio
@pytest.mark.parametrize("late_tap", [False, True])
async def test_sms_duplicate_double_tap_loser_sees_already_resolved(
    monkeypatch, late_tap
):
    query = MagicMock()
    query.data = "smsdup:v1:n:17"
    query.message.chat.id = 12345
    # Telegram rejects the answer to a tap replayed after a restart. The
    # committed result must still reach the chat.
    query.answer = AsyncMock(
        side_effect=BadRequest("Query is too old") if late_tap else None
    )
    query.edit_message_text = AsyncMock()
    update = MagicMock()
    update.callback_query = query

    class SessionContext:
        async def __aenter__(self):
            return MagicMock()

        async def __aexit__(self, exc_type, exc, traceback):
            return None

    resolver = AsyncMock(
        return_value=SmsDuplicateResolutionResult("already_resolved", 29)
    )
    monkeypatch.setattr(
        "financial_dashboard.services.telegram.get_telegram_chat_id", lambda: 12345
    )
    monkeypatch.setattr(
        "financial_dashboard.services.telegram.async_session",
        lambda: SessionContext(),
    )
    monkeypatch.setattr(
        "financial_dashboard.services.sms_duplicate_resolution.resolve_sms_duplicate",
        resolver,
    )

    await _handle_callback(update, MagicMock())

    resolver.assert_awaited_once()
    query.edit_message_text.assert_awaited_once_with("Already resolved as #29")
