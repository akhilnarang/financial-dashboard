"""Focused integration tests for the live email pipeline
(``services.emails.handle_polled_email``) and the email reparse route.

These cover the branches ``handle_polled_email`` owns that no other test
exercises directly:

- Declined and provisional-credit alerts are notify-only (no Transaction
  row), live and on reparse.
- The ``telegram.bulk_threshold`` boundary swaps per-row notifications for a
  single bulk summary.
- A created CC-payment credit reconciles its statement exactly once; a second
  source that enriches the same row must NOT re-fire ``check_payment_received``
  (``payment_paid_amount`` is cumulative).
- An enriched row re-links when the second source fills a mask the linker can
  now resolve.
- Reparsing an email with more than one attached transaction surfaces a 409
  (``MultipleResultsFound``) instead of silently picking one.

``handle_polled_email`` opens its own ``async_session()``; the tests install the
in-memory maker onto ``services.emails.async_session`` (the established pattern
used by ``test_reparse_*`` for ``core.deps``/``reminders``) and stub the parser
via ``_process_email_full`` so the scenarios don't depend on real bank email
corpora.
"""

import datetime
from decimal import Decimal
from email.message import EmailMessage
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

import financial_dashboard.core.deps as core_deps
import financial_dashboard.services.emails as emails_mod
import financial_dashboard.services.reminders as reminders_module
from financial_dashboard.core.deps import get_session
from financial_dashboard.db import (
    Account,
    Card,
    Email,
    FetchRule,
    Transaction,
)
from financial_dashboard.integrations.email.body import RawEmailResult
from financial_dashboard.services.emails import (
    EmailDispatchResult,
    ProcessedEmailParse,
    handle_polled_email,
)
from financial_dashboard.services.linker import build_link_context
from financial_dashboard.web import get_router as get_web_router
from tests.conftest import new_test_engine


@pytest.fixture
async def session_maker(monkeypatch):
    engine, holder = new_test_engine()
    maker = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    # handle_polled_email / check_payment_received open their own async_session();
    # install the in-memory maker so they see (and commit to) the test DB.
    monkeypatch.setattr(emails_mod, "async_session", maker)
    monkeypatch.setattr(reminders_module, "async_session", maker)
    monkeypatch.setattr(core_deps, "async_session", maker)
    yield maker
    await engine.dispose()
    holder.close()


def _build_web_app(maker):
    app = FastAPI()
    app.include_router(get_web_router())

    async def _override():
        async with maker() as s:
            yield s

    app.dependency_overrides[get_session] = _override
    return app


def _raw_email(subject: str = "Test", date_header: str | None = None) -> bytes:
    msg = EmailMessage()
    msg["Subject"] = subject
    msg["From"] = "alerts@example.bank.in"
    msg["Date"] = date_header or "Tue, 02 Jun 2026 09:45:11 +0000"
    msg.set_content("body")
    return msg.as_bytes()


def _txn_data(**overrides) -> dict:
    base = {
        "bank": "axis",
        "email_type": "axis_cc_transaction_alert",
        "direction": "debit",
        "amount": Decimal("500"),
        "currency": "INR",
        "transaction_date": datetime.date(2026, 6, 2),
        "transaction_time": datetime.time(10, 0, 0),
        "counterparty": "Zomato",
        "card_mask": None,
        "account_mask": None,
        "reference_number": None,
        "channel": None,
        "balance": None,
        "raw_description": None,
    }
    base.update(overrides)
    return base


async def _seed_rule(maker, *, bank="axis", email_kind="transaction") -> int:
    async with maker() as s:
        rule = FetchRule(
            provider="gmail",
            sender="alerts@example.bank.in",
            bank=bank,
            enabled=True,
            email_kind=email_kind,
            initial_backfill_done_at=datetime.datetime(2026, 1, 1, tzinfo=datetime.UTC),
        )
        s.add(rule)
        await s.commit()
        return rule.id


def _stub_parser(monkeypatch, txn_data):
    """Make services.emails._process_email_full return *txn_data*."""
    monkeypatch.setattr(
        emails_mod,
        "_process_email_full",
        lambda bank, raw: ProcessedEmailParse(None, txn_data, None, None),
    )


async def _run_handle_polled_email(
    maker,
    monkeypatch,
    *,
    rule_id,
    txn_data,
    msg_id,
    raw_bytes=None,
    should_notify=True,
    ledger_role=None,
):
    """Drive handle_polled_email with the parser stubbed to return *txn_data*.

    Only the parser is stubbed here; each test patches the Telegram senders /
    ``check_payment_received`` it needs to assert on (or passes
    ``should_notify=False`` to skip dispatch entirely).
    """
    if ledger_role is None:
        _stub_parser(monkeypatch, txn_data)
    else:
        _stub_parser_with_role(monkeypatch, txn_data, ledger_role=ledger_role)

    async with maker() as s:
        rule = await s.get(FetchRule, rule_id)
        link_ctx = await build_link_context(s)

    stats = {"parsed": 0, "skipped": 0, "failed": 0, "fetched": 0}
    await handle_polled_email(
        rule=rule,
        provider="gmail",
        source_id=1,
        msg_id=msg_id,
        # remote_id is unique per (source_id, remote_id); derive from msg_id so
        # two calls in one test don't collide on that constraint.
        remote_id=f"remote-{msg_id}",
        raw_bytes=raw_bytes or _raw_email(),
        should_notify=should_notify,
        link_context=link_ctx,
        stats=stats,
    )
    return stats


# ---------------------------------------------------------------------------
# SBI declined alerts are notify-only.
# ---------------------------------------------------------------------------


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("direction", "ledger_role", "flag"),
    [
        ("declined", "primary", ("_declined", True)),
        ("credit", "provisional", ("_ledger_role", "provisional")),
    ],
    ids=["declined", "provisional_credit"],
)
async def test_notify_only_email_opens_no_row_live_or_on_reparse(
    session_maker, monkeypatch, direction, ledger_role, flag
):
    """A declined charge or a provisional credit moves no money. The live poll
    sends a notice and opens no row. A single reparse and a bulk reparse of
    the same email open no row either."""
    rule_id = await _seed_rule(session_maker, bank="sbi")
    txn_data = _txn_data(
        bank="sbi",
        email_type="sbi_synthetic_alert",
        direction=direction,
        reference_number=None,
    )

    captured = []

    async def _capture_notification(txn_id, txn_info, chat_id, **kwargs):
        captured.append((txn_id, txn_info))

    monkeypatch.setattr(
        emails_mod, "send_transaction_notification", _capture_notification
    )
    monkeypatch.setattr(emails_mod, "send_bulk_summary", AsyncMock())
    monkeypatch.setattr(emails_mod, "send_enrichment_notification", AsyncMock())
    monkeypatch.setattr(emails_mod, "send_disambiguation_prompt", AsyncMock())

    stats = await _run_handle_polled_email(
        session_maker,
        monkeypatch,
        rule_id=rule_id,
        txn_data=txn_data,
        msg_id="sbi-notify-only-1",
        raw_bytes=_raw_email(subject="Synthetic notice"),
        ledger_role=ledger_role,
    )

    assert stats["parsed"] == 1
    assert len(captured) == 1
    assert captured[0][1].get(flag[0]) == flag[1]

    async def _assert_no_row_and_parsed() -> int:
        async with session_maker() as s:
            assert (await s.execute(select(Transaction))).scalars().all() == []
            em = (await s.execute(select(Email))).scalar_one()
            assert em.status == "parsed"
            assert em.error is None
            em.status = "failed"
            await s.commit()
            return em.id

    email_id = await _assert_no_row_and_parsed()
    r = await _post_reparse(session_maker, email_id)
    assert r.status_code == 200, r.text
    assert r.json()["txn_id"] is None
    await _assert_no_row_and_parsed()
    r = await _post_reparse(session_maker, None)
    assert r.json() == {"succeeded": 1, "skipped": 0, "failed": 0}
    await _assert_no_row_and_parsed()


# ---------------------------------------------------------------------------
# Bulk-threshold boundary: above the threshold, a single bulk summary replaces
# per-row notifications.
# ---------------------------------------------------------------------------


@pytest.mark.anyio
async def test_bulk_threshold_swaps_to_summary(session_maker, monkeypatch):
    """With ``telegram.bulk_threshold`` set below the number of primaries, the
    poll sends one bulk summary instead of per-row notifications."""
    from financial_dashboard.services import settings as settings_mod

    rule_id = await _seed_rule(session_maker, bank="axis")
    txn_data = _txn_data(reference_number="BULK-PRIMARY-1")

    settings_mod._cache["telegram.bulk_threshold"] = "0"

    primary = AsyncMock()
    bulk = AsyncMock()
    monkeypatch.setattr(emails_mod, "send_transaction_notification", primary)
    monkeypatch.setattr(emails_mod, "send_bulk_summary", bulk)
    monkeypatch.setattr(emails_mod, "send_enrichment_notification", AsyncMock())
    monkeypatch.setattr(emails_mod, "send_disambiguation_prompt", AsyncMock())

    await _run_handle_polled_email(
        session_maker,
        monkeypatch,
        rule_id=rule_id,
        txn_data=txn_data,
        msg_id="bulk-threshold-1",
        should_notify=True,
    )

    bulk.assert_awaited_once()
    primary.assert_not_awaited()


# ---------------------------------------------------------------------------
# CC-payment reconciliation fires on create only (never on enrich).
# ---------------------------------------------------------------------------


@pytest.mark.anyio
async def test_cc_payment_created_only_reconciles_enriched_does_not(
    session_maker, monkeypatch
):
    """A created CC bill-payment credit fires ``check_payment_received`` exactly
    once; a second source that enriches the same row must NOT re-fire it
    (payment_paid_amount is cumulative and would double-count)."""
    rule_id = await _seed_rule(session_maker, bank="axis")

    # One CC account so resolve_cc_payment_account auto-resolves (1 candidate).
    async with session_maker() as s:
        s.add(
            Account(
                bank="axis",
                type="credit_card",
                label="Axis CC",
                account_number="1234",
                active=True,
            )
        )
        await s.commit()

    check_calls = []

    async def _fake_check(txn_id, account_id, amount):
        check_calls.append((txn_id, account_id, amount))

    monkeypatch.setattr(emails_mod, "check_payment_received", _fake_check)

    ref = "CCPAY-CREATED-ONLY-1"
    txn_data = _txn_data(
        bank="axis",
        email_type="axis_cc_payment_received_alert",
        direction="credit",
        amount=Decimal("500"),
        reference_number=ref,
        card_mask=None,
    )

    # First email → created → reconciliation fires once, even when the
    # Telegram send fails after commit.
    monkeypatch.setattr(
        emails_mod,
        "send_transaction_notification",
        AsyncMock(side_effect=RuntimeError("telegram down")),
    )
    await _run_handle_polled_email(
        session_maker,
        monkeypatch,
        rule_id=rule_id,
        txn_data=txn_data,
        msg_id="ccpay-1",
    )
    assert len(check_calls) == 1

    # Second email (same event, different email row) → enriched → must NOT
    # re-fire. The matcher pairs them by the shared reference_number.
    await _run_handle_polled_email(
        session_maker,
        monkeypatch,
        rule_id=rule_id,
        txn_data=txn_data,
        msg_id="ccpay-2",
        should_notify=False,
    )
    assert len(check_calls) == 1  # still exactly one

    # Exactly one transaction row exists, linked to the CC account.
    async with session_maker() as s:
        rows = (await s.execute(select(Transaction))).scalars().all()
        assert len(rows) == 1
        assert rows[0].account_id is not None


# ---------------------------------------------------------------------------
# Enriched row re-links when the second source fills a mask.
# ---------------------------------------------------------------------------


@pytest.mark.anyio
async def test_email_enriched_relinks_when_mask_filled(session_maker, monkeypatch):
    """An IndusInd payment SMS names no card, so its row has no account. The
    email twin names the card. The row links to it, and the payment counts
    toward the bill of that card."""
    rule_id = await _seed_rule(session_maker, bank="indusind")
    day = datetime.date(2026, 6, 2)

    async with session_maker() as s:
        for last4 in ("1111", "2222"):
            acct = Account(
                bank="indusind",
                type="credit_card",
                label=f"IndusInd {last4}",
                account_number=last4,
            )
            s.add(acct)
            await s.flush()
            s.add(Card(account_id=acct.id, card_mask=last4, label=last4))
        s.add(
            Transaction(
                bank="indusind",
                email_type="indusind_cc_payment_received_alert",
                direction="credit",
                amount=Decimal("500"),
                currency="INR",
                transaction_date=day,
                counterparty="Payment received",
                source="sms",
            )
        )
        await s.commit()
        txn_id = (await s.execute(select(Transaction))).scalar_one().id

    check = AsyncMock()
    monkeypatch.setattr(emails_mod, "check_payment_received", check)

    await _run_handle_polled_email(
        session_maker,
        monkeypatch,
        rule_id=rule_id,
        txn_data=_txn_data(
            bank="indusind",
            email_type="indusind_cc_payment_alert",
            direction="credit",
            transaction_date=day,
            transaction_time=None,
            counterparty="Payment received",
            card_mask="1111",
            channel="card",
            identifies_by="none",
        ),
        msg_id="relink-email-1",
        should_notify=False,
    )

    async with session_maker() as s:
        row = (await s.execute(select(Transaction))).scalar_one()
        assert row.id == txn_id
        assert row.card_mask == "1111"
        card = await s.get(Card, row.card_id)
        assert (card.card_mask, card.account_id) == ("1111", row.account_id)
    check.assert_awaited_once_with(txn_id, row.account_id, Decimal("500"))


@pytest.mark.anyio
async def test_processing_error_keeps_the_email_as_failed(session_maker, monkeypatch):
    """An error while one email is processed must not block the source. The
    Email row stays, marked failed, so the next poll does not fetch it again.
    The half-written transaction goes."""
    rule_id = await _seed_rule(session_maker)
    send = AsyncMock()
    monkeypatch.setattr(emails_mod, "send_transaction_notification", send)
    # The error comes after the row is made and counted as parsed.
    monkeypatch.setattr(
        emails_mod,
        "resolve_cc_payment_account",
        AsyncMock(side_effect=RuntimeError("synthetic failure")),
    )

    stats = await _run_handle_polled_email(
        session_maker,
        monkeypatch,
        rule_id=rule_id,
        txn_data=_txn_data(),
        msg_id="broken-1",
    )

    assert (stats["parsed"], stats["failed"]) == (0, 1)
    async with session_maker() as s:
        em = (await s.execute(select(Email))).scalar_one()
        assert (em.status, em.error) == ("failed", "Processing failed: RuntimeError")
        assert (await s.execute(select(Transaction))).scalars().all() == []
    send.assert_not_awaited()


@pytest.mark.anyio
@pytest.mark.parametrize("should_notify", [True, False])
async def test_deferred_email_sends_one_duplicate_prompt_after_commit(
    session_maker, monkeypatch, should_notify
):
    """An email held as a possible duplicate opens no row. When notifications
    are on, one prompt goes out after the commit. The only candidate already
    holds another email, so the prompt offers Create new and no Merge."""
    from financial_dashboard.services import telegram

    rule_id = await _seed_rule(session_maker)
    sent = []
    fake_app = MagicMock()
    fake_app.bot.send_message = AsyncMock()
    monkeypatch.setattr(telegram, "tg_app", fake_app)

    async def capture_prompt(payload, chat_id):
        async with session_maker() as s:
            held = (await s.execute(select(Email))).scalars().all()[-1]
            sent.append((payload, held.status))
        await telegram.send_duplicate_disambiguation_prompt(payload, chat_id)

    monkeypatch.setattr(
        emails_mod, "send_duplicate_disambiguation_prompt", capture_prompt
    )
    monkeypatch.setattr(emails_mod, "send_transaction_notification", AsyncMock())
    monkeypatch.setattr(emails_mod, "send_disambiguation_prompt", AsyncMock())
    await _run_handle_polled_email(
        session_maker,
        monkeypatch,
        rule_id=rule_id,
        txn_data=_txn_data(),
        msg_id="held-first",
        should_notify=False,
    )

    stats = await _run_handle_polled_email(
        session_maker,
        monkeypatch,
        rule_id=rule_id,
        txn_data=_txn_data(transaction_time=datetime.time(10, 1, 0)),
        msg_id="held-second",
        should_notify=should_notify,
    )

    assert stats["skipped"] == 1
    async with session_maker() as s:
        held = (
            await s.execute(select(Email).where(Email.message_id == "held-second"))
        ).scalar_one()
    assert held.error.startswith("[dup-defer]")
    if not should_notify:
        assert sent == []
        return
    [(payload, status_at_send)] = sent
    assert status_at_send == "skipped"
    assert payload["email_id"] == held.id
    markup = fake_app.bot.send_message.await_args.kwargs["reply_markup"]
    callbacks = [
        button.callback_data for row in markup.inline_keyboard for button in row
    ]
    assert callbacks == [f"emaildup:v1:n:{held.id}"]


# ---------------------------------------------------------------------------
# Reparse with >1 attached transaction → 409 (MultipleResultsFound).
# ---------------------------------------------------------------------------


@pytest.mark.anyio
async def test_reparse_multiple_transactions_returns_409(session_maker, monkeypatch):
    """A historical quirk that left two transactions attached to one email must
    surface loudly as 409 on reparse — the operator resolves the duplicates
    before the reparse can proceed, rather than the handler silently picking
    one."""
    rule_id = await _seed_rule(session_maker, bank="axis")
    async with session_maker() as s:
        em = Email(
            provider="gmail",
            message_id="multi-1",
            sender="alerts@example.bank.in",
            subject="Test",
            received_at=datetime.datetime(2026, 6, 2, 9, 45, 11, tzinfo=datetime.UTC),
            status="failed",
            error="prior",
            rule_id=rule_id,
        )
        s.add(em)
        await s.flush()
        for _ in range(2):
            s.add(
                Transaction(
                    bank="axis",
                    email_type="axis_cc_transaction_alert",
                    direction="debit",
                    amount=Decimal("500"),
                    currency="INR",
                    email_id=em.id,
                )
            )
        await s.commit()
        email_id = em.id

    txn_data = _txn_data(reference_number="MULTI-REPARSE-1")
    # Stub the parser so reparse produces a txn_data without needing a real
    # bank-email corpus (and without writing to data/failed/).
    monkeypatch.setattr(
        "financial_dashboard.web.emails.parse_email_by_kind",
        AsyncMock(
            return_value=EmailDispatchResult(
                error=None,
                txn_data=txn_data,
                password_hint=None,
                stmt_result=None,
                recognized_non_transaction=False,
            )
        ),
    )

    r = await _post_reparse(session_maker, email_id)

    assert r.status_code == 409
    assert "more than one" in r.json()["detail"].lower()


def _stub_parser_with_role(monkeypatch, txn_data, *, ledger_role):
    """Stub the parser so it returns *txn_data* AND a ledger_role.

    ``_stub_parser`` returns ``parsed_email=None``, which the pipeline reads
    as ``ledger_role="primary"``. A completion leg needs the real field.
    """
    from bank_email_parser.models import Money, ParsedEmail, TransactionAlert

    parsed = ParsedEmail(
        email_type=txn_data["email_type"],
        bank=txn_data["bank"],
        ledger_role=ledger_role,
        transaction=TransactionAlert(
            direction=txn_data["direction"],
            amount=Money(amount=txn_data["amount"], currency=txn_data["currency"]),
            transaction_date=txn_data["transaction_date"],
            reference_number=txn_data["reference_number"],
            channel=txn_data["channel"],
        ),
    )
    monkeypatch.setattr(
        emails_mod,
        "_process_email_full",
        lambda bank, raw: ProcessedEmailParse(None, txn_data, None, parsed),
    )


_RTGS_UTR = "SAMPLER00000000000000"


def _rtgs_submission_row(**overrides) -> Transaction:
    """The row that the RTGS submission leg opens.

    It names the source account. It carries no reference. Its time comes from
    the arrival of the message, which is what makes the fuzzy matcher refuse
    the settlement leg minutes later.
    """
    base = dict(
        bank="hdfc",
        email_type="hdfc_account_rtgs_debit_alert",
        direction="debit",
        amount=Decimal("99999.99"),
        currency="INR",
        transaction_date=datetime.date(2026, 6, 2),
        transaction_time=datetime.time(10, 4, 11),
        transaction_time_is_received_time=True,
        account_mask="XX0000",
        channel="rtgs",
        source="email",
    )
    base.update(overrides)
    return Transaction(**base)


def _rtgs_completion_txn_data(**overrides) -> dict:
    return _txn_data(
        bank="hdfc",
        email_type="hdfc_account_rtgs_completed_alert",
        direction="debit",
        amount=Decimal("99999.99"),
        currency="INR",
        transaction_date=datetime.date(2026, 6, 2),
        # Two and a half minutes after the submission: outside the
        # one-minute arrival-time window that the submission row carries.
        transaction_time=datetime.time(10, 6, 46),
        **{
            "counterparty": None,
            "account_mask": None,
            "reference_number": _RTGS_UTR,
            "channel": "rtgs",
            **overrides,
        },
    )


@pytest.mark.anyio
async def test_rtgs_completion_email_stamps_the_reference_and_makes_no_row(
    session_maker, monkeypatch
):
    """The settlement email completes the submission row.

    The two legs arrive minutes apart, so the fuzzy matcher cannot pair them.
    The completion path matches on the reference and the amount instead. The
    ledger must end with ONE debit that carries the reference.
    """
    rule_id = await _seed_rule(session_maker, bank="hdfc")
    async with session_maker() as s:
        # The submission email names the payee by the label the user saved.
        s.add(
            _rtgs_submission_row(
                counterparty="My Saved Payee", counterparty_source="user_alias"
            )
        )
        await s.commit()

    txn_data = _rtgs_completion_txn_data(counterparty="SAMPLE BENEFICIARY")
    monkeypatch.setattr(emails_mod, "send_transaction_notification", AsyncMock())
    monkeypatch.setattr(emails_mod, "send_bulk_summary", AsyncMock())
    monkeypatch.setattr(emails_mod, "send_enrichment_notification", AsyncMock())
    monkeypatch.setattr(emails_mod, "send_disambiguation_prompt", AsyncMock())

    await _run_handle_polled_email(
        session_maker,
        monkeypatch,
        rule_id=rule_id,
        txn_data=txn_data,
        msg_id="rtgs-completed-1",
        raw_bytes=_raw_email(subject="RTGS transfer completed"),
        should_notify=False,
        ledger_role="completion",
    )

    async with session_maker() as s:
        rows = (await s.execute(select(Transaction))).scalars().all()
        assert len(rows) == 1, "the settlement leg must not open a second debit"
        assert rows[0].reference_number == _RTGS_UTR
        assert rows[0].account_mask == "XX0000", "the source account stays"
        # The bank's own name replaces the saved label.
        assert (rows[0].counterparty, rows[0].counterparty_source) == (
            "SAMPLE BENEFICIARY",
            "bank",
        )
        em = (await s.execute(select(Email))).scalar_one()
        assert em.status == "parsed"
        # The email claims the row it completed, because no other email held
        # it. An email links through Transaction.email_id.
        assert rows[0].email_id == em.id


async def _post_reparse(session_maker, email_id):
    """POST /emails/{id}/reparse with the raw loader stubbed.

    With ``email_id=None``, POST the bulk reparse of failed emails instead.
    """
    with (
        patch(
            "financial_dashboard.web.emails.load_or_fetch_raw_email",
            new=AsyncMock(return_value=RawEmailResult(_raw_email(), None, "provider")),
        ),
        patch(
            "financial_dashboard.web.emails.should_notify_transactions",
            return_value=False,
        ),
    ):
        app = _build_web_app(session_maker)
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as client:
            if email_id is None:
                return await client.post("/emails/reparse-all-failed")
            return await client.post(f"/emails/{email_id}/reparse")


async def _reparse_completion_email(session_maker, monkeypatch, *, email_id, txn_data):
    """POST /emails/{id}/reparse with the parser stubbed to a completion leg."""
    monkeypatch.setattr(
        "financial_dashboard.web.emails.parse_email_by_kind",
        AsyncMock(
            return_value=EmailDispatchResult(
                error=None,
                txn_data=txn_data,
                password_hint=None,
                stmt_result=None,
                recognized_non_transaction=False,
                ledger_role="completion",
            )
        ),
    )
    return await _post_reparse(session_maker, email_id)


async def _seed_completion_email(session_maker, rule_id) -> int:
    async with session_maker() as s:
        em = Email(
            provider="gmail",
            message_id="rtgs-reparse-1",
            sender="alerts@example.bank.in",
            subject="RTGS transfer completed",
            received_at=datetime.datetime(2026, 6, 2, 10, 6, 46, tzinfo=datetime.UTC),
            status="skipped",
            error="completion leg: no unique primary row to complete (found 0)",
            rule_id=rule_id,
        )
        s.add(em)
        await s.commit()
        return em.id


@pytest.mark.anyio
async def test_reparse_completion_is_fail_closed_and_idempotent(
    session_maker, monkeypatch
):
    """With no row to complete, a reparse opens no phantom debit. Once the
    submission row exists, a reparse stamps it, and a second reparse adds no
    row."""
    rule_id = await _seed_rule(session_maker, bank="hdfc")
    email_id = await _seed_completion_email(session_maker, rule_id)

    r = await _reparse_completion_email(
        session_maker,
        monkeypatch,
        email_id=email_id,
        txn_data=_rtgs_completion_txn_data(),
    )
    assert r.status_code in (200, 303)
    async with session_maker() as s:
        assert (await s.execute(select(Transaction))).scalars().all() == []
        em = await s.get(Email, email_id)
        assert em.status == "skipped"
        # The response reports what was stored, not a blanket "parsed".
        assert r.json()["new_status"] == em.status

    async with session_maker() as s:
        s.add(_rtgs_submission_row())
        await s.commit()
    for _ in range(2):
        r = await _reparse_completion_email(
            session_maker,
            monkeypatch,
            email_id=email_id,
            txn_data=_rtgs_completion_txn_data(),
        )
        assert r.status_code in (200, 303)

    async with session_maker() as s:
        rows = (await s.execute(select(Transaction))).scalars().all()
        assert len(rows) == 1
        assert rows[0].reference_number == _RTGS_UTR
        em = await s.get(Email, email_id)
        assert em.status == "parsed"


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("stored_name", "expected"),
    [
        ("SAMPLE BENEFICIARY", ("SAMPLE BENEFICIARY", "bank")),
        (None, ("My Saved Payee", "user_alias")),
    ],
    ids=["keeps_bank_name", "fills_empty_name"],
)
async def test_reparse_applies_the_name_rule(
    session_maker, monkeypatch, stored_name, expected
) -> None:
    """A reparse must apply the same name rule as the matcher.

    A label must not replace the name the bank states. A label that fills an
    empty name must also store its source, so a later bank name can replace it.
    """
    rule_id = await _seed_rule(session_maker, bank="hdfc")
    async with session_maker() as s:
        em = Email(
            provider="gmail",
            message_id="reparse-alias-1",
            sender="alerts@example.bank.in",
            subject="Account update",
            received_at=datetime.datetime(2026, 6, 2, 10, 0, tzinfo=datetime.UTC),
            status="parsed",
            rule_id=rule_id,
        )
        s.add(em)
        await s.flush()
        s.add(
            Transaction(
                bank="hdfc",
                email_type="hdfc_account_neft_debit_alert",
                direction="debit",
                amount=Decimal("500"),
                currency="INR",
                transaction_date=datetime.date(2026, 6, 2),
                counterparty=stored_name,
                counterparty_source="bank",
                email_id=em.id,
                source="email",
            )
        )
        await s.commit()
        email_id = em.id

    txn_data = _txn_data(
        bank="hdfc",
        email_type="hdfc_account_neft_debit_alert",
        transaction_date=datetime.date(2026, 6, 2),
        transaction_time=None,
        counterparty="My Saved Payee",
        counterparty_source="user_alias",
    )
    _stub_parser_with_role(monkeypatch, txn_data, ledger_role="primary")
    r = await _post_reparse(session_maker, email_id)
    assert r.status_code == 200, r.text

    async with session_maker() as s:
        row = (await s.execute(select(Transaction))).scalars().one()
        assert (row.counterparty, row.counterparty_source) == expected


def test_populate_imports_only_the_leg_that_owns_the_row():
    """scripts/populate.py inserts rows with no matcher. A completion leg must
    not reach that insert, or both legs of one transfer record two debits."""
    from scripts.populate import _process_eml

    def _eml(text: str) -> bytes:
        msg = EmailMessage()
        msg.set_content(text)
        return msg.as_bytes()

    settlement = (
        "Your RTGS transfer has been completed successfully. Transaction Details: "
        "Amount: INR 99,999.99 Credited to beneficiary A/c ending: XX1111 "
        "Date & Time: 15-01-2026 at 10:30:00 Reference Number: SAMPLER00000000000000"
    )
    assert _process_eml("hdfc", _eml(settlement)) == (None, None)

    submission = (
        "You have successfully initiated a RTGS transaction of Rs. 99,999.99 from "
        "your HDFC Bank A/c XX0000 for a transfer to payee Sample Payee using "
        "HDFC Bank Online Banking."
    )
    error, data = _process_eml("hdfc", _eml(submission))
    assert error is None
    assert data["direction"] == "debit"
    assert data["account_mask"] == "XX0000"
    assert data["counterparty"] == "Sample Payee"
    assert data["counterparty_source"] == "user_alias"
