"""Explicit resolution of deferred email duplicates."""

import asyncio
import datetime
from decimal import Decimal
from types import SimpleNamespace
from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import HTTPException
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from financial_dashboard.db import Account, Base, Email, FetchRule, Transaction
from financial_dashboard.integrations.email.body import RawEmailResult
from financial_dashboard.schemas.emails import DuplicateResolutionRequest
from financial_dashboard.services.emails import (
    EmailDispatchResult,
    ProcessedEmailParse,
)
from financial_dashboard.services.txn_merge import DUP_DEFER_NOTE, EnrichmentDiff


RAW_EMAIL = b"synthetic-rfc822-message"


def _parsed_txn(**changes) -> dict:
    values = {
        "bank": "testbank",
        "email_type": "testbank_debit_alert",
        "direction": "debit",
        "amount": Decimal("42.15"),
        "currency": "inr",
        "transaction_date": datetime.date(2030, 1, 2),
        "transaction_time": datetime.time(10, 4),
        "counterparty": "Synthetic Shop",
        "card_mask": None,
        "account_mask": "XX0123",
        "reference_number": "FULLREF0123",
        "channel": "online",
        "balance": Decimal("900.00"),
        "raw_description": "Synthetic purchase description",
    }
    values.update(changes)
    return values


async def _seed_deferred(session, *, target_email_id=None) -> tuple[Email, Transaction]:
    rule = FetchRule(
        provider="gmail",
        sender="alerts@example.invalid",
        bank="testbank",
        email_kind="transaction",
        enabled=True,
    )
    session.add(rule)
    await session.flush()
    email = Email(
        provider="gmail",
        message_id="synthetic-deferred-message",
        sender="alerts@example.invalid",
        subject="Synthetic debit alert",
        status="skipped",
        error=DUP_DEFER_NOTE,
        rule_id=rule.id,
    )
    session.add(email)
    await session.flush()
    target = Transaction(
        email_id=target_email_id,
        bank="testbank",
        email_type="testbank_sms_debit_alert",
        direction="debit",
        amount=Decimal("42.15"),
        currency="INR",
        transaction_date=datetime.date(2030, 1, 2),
        transaction_time=datetime.time(10, 5),
        counterparty=None,
        account_mask=None,
        reference_number="0123",
        channel="upi",
        balance=None,
        raw_description=None,
        source="sms",
        notified_channel="sms",
        category="synthetic_category",
        category_method="manual",
        note="keep this note",
    )
    session.add(target)
    await session.commit()
    return email, target


def _patch_current_parse(monkeypatch, txn_data: dict | None = None) -> AsyncMock:
    from financial_dashboard.services import duplicate_resolution as service

    loader = AsyncMock(return_value=RawEmailResult(RAW_EMAIL, None, "provider"))
    monkeypatch.setattr(service, "load_or_fetch_raw_email", loader)
    result = ProcessedEmailParse(
        None if txn_data is not None else "synthetic parse failure",
        txn_data,
        None,
        None,
    )
    monkeypatch.setattr(service, "_process_email_full", lambda _bank, _raw: result)
    return loader


@pytest.mark.anyio
async def test_apply_without_preview_token_is_rejected_before_service(
    client, session, monkeypatch
):
    email, target = await _seed_deferred(session)
    email_id, target_id = email.id, target.id
    import financial_dashboard.api.emails as emails_api

    resolver = AsyncMock()
    monkeypatch.setattr(emails_api, "resolve_email_duplicate", resolver)

    response = await client.post(
        f"/api/emails/{email_id}/resolve-duplicate",
        json={"transaction_id": target_id, "apply": True},
    )

    assert response.status_code == 422, response.text
    resolver.assert_not_awaited()
    session.expire_all()
    assert (await session.get(Email, email_id)).status == "skipped"
    assert (await session.get(Transaction, target_id)).email_id is None


@pytest.mark.anyio
async def test_preview_is_default_and_has_no_side_effects(client, session, monkeypatch):
    email, target = await _seed_deferred(session)
    email_id, target_id = email.id, target.id
    _patch_current_parse(monkeypatch, _parsed_txn())
    from financial_dashboard.services import duplicate_resolution as service

    enrichment_notification = AsyncMock()
    monkeypatch.setattr(service, "should_notify_transactions", lambda: True)
    monkeypatch.setattr(
        service, "send_enrichment_notification", enrichment_notification
    )
    original_fetched_at = email.fetched_at
    original_created_at = target.created_at
    assert original_fetched_at is not None
    assert original_created_at is not None

    response = await client.post(
        f"/api/emails/{email_id}/resolve-duplicate",
        json={"transaction_id": target_id},
    )

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["mode"] == "preview"
    assert body["email_status"] == "skipped"
    assert body["preview_token"].startswith("v1.")
    assert set(body["diff"]["changed_fields"]) == {
        "transaction_time",
        "counterparty",
        "account_mask",
        "reference_number",
        "channel",
        "balance",
        "raw_description",
    }
    assert body["before"]["email_id"] is None
    assert body["after"]["email_id"] == email_id
    assert body["after"]["source"] == "sms+email"
    assert body["after"]["reference_number"] == "FULLREF0123"

    session.expire_all()
    stored_email = await session.get(Email, email_id)
    stored_target = await session.get(Transaction, target_id)
    assert stored_email.status == "skipped"
    assert stored_email.error == DUP_DEFER_NOTE
    assert stored_email.fetched_at == original_fetched_at.replace(tzinfo=None)
    assert stored_target.email_id is None
    assert stored_target.source == "sms"
    assert stored_target.enriched_at is None
    assert stored_target.created_at == original_created_at.replace(tzinfo=None)
    assert stored_target.counterparty is None
    enrichment_notification.assert_not_awaited()


@pytest.mark.anyio
async def test_apply_enriches_existing_row_atomically_without_payment_or_duplicate(
    client, session, monkeypatch
):
    email, target = await _seed_deferred(session)
    account = Account(
        bank="testbank",
        label="Synthetic checking",
        type="bank_account",
        account_number="000000000123",
    )
    session.add(account)
    await session.commit()
    email_id, target_id, account_id = email.id, target.id, account.id
    _patch_current_parse(monkeypatch, _parsed_txn())

    from financial_dashboard.services import duplicate_resolution as service
    from financial_dashboard.services import reminders, telegram

    payment_check = AsyncMock()
    created_notification = AsyncMock()
    notification_args = None

    async def capture_enrichment_notification(*args, **kwargs):
        nonlocal notification_args
        # The send must happen after the transaction context has committed.
        assert not session.in_transaction()
        stored_email = await session.get(Email, email_id)
        stored_target = await session.get(Transaction, target_id)
        assert stored_email is not None and stored_email.status == "parsed"
        assert stored_target is not None and stored_target.email_id == email_id
        notification_args = (args, kwargs)

    enrichment_notification = AsyncMock(side_effect=capture_enrichment_notification)
    monkeypatch.setattr(reminders, "check_payment_received", payment_check)
    monkeypatch.setattr(telegram, "send_transaction_notification", created_notification)
    monkeypatch.setattr(service, "should_notify_transactions", lambda: True)
    monkeypatch.setattr(service, "get_telegram_chat_id", lambda: 987654)
    monkeypatch.setattr(
        service, "send_enrichment_notification", enrichment_notification
    )

    preview = await client.post(
        f"/api/emails/{email_id}/resolve-duplicate",
        json={"transaction_id": target_id},
    )
    token = preview.json()["preview_token"]
    applied = await client.post(
        f"/api/emails/{email_id}/resolve-duplicate",
        json={
            "transaction_id": target_id,
            "apply": True,
            "preview_token": token,
        },
    )

    assert applied.status_code == 200, applied.text
    assert applied.json()["mode"] == "applied"
    assert applied.json()["after"]["reference_number"] == "FULLREF0123"
    session.expire_all()
    stored_email = await session.get(Email, email_id)
    stored_target = await session.get(Transaction, target_id)
    txn_count = await session.scalar(select(func.count()).select_from(Transaction))
    assert txn_count == 1
    assert stored_email.status == "parsed"
    assert stored_email.error is None
    assert stored_target.email_id == email_id
    assert stored_target.source == "sms+email"
    assert stored_target.reference_number == "FULLREF0123"
    assert stored_target.counterparty == "Synthetic Shop"
    assert stored_target.account_id == account_id
    assert stored_target.enriched_at is not None
    assert stored_target.category == "synthetic_category"
    assert stored_target.category_method == "manual"
    assert stored_target.note == "keep this note"
    payment_check.assert_not_awaited()
    created_notification.assert_not_awaited()
    expected_diff = EnrichmentDiff(
        filled={
            "counterparty": "Synthetic Shop",
            "account_mask": "XX0123",
            "balance": Decimal("900.00"),
            "raw_description": "Synthetic purchase description",
        },
        overwritten={
            "transaction_time": (
                datetime.time(10, 5),
                datetime.time(10, 4),
            ),
            "reference_number": ("0123", "FULLREF0123"),
            "channel": ("upi", "online"),
        },
    )
    assert notification_args == (
        (target_id, expected_diff, 987654),
        {
            "source": "email",
            "txn_info": {
                "bank": "testbank",
                "direction": "debit",
                "amount": Decimal("42.15"),
                "currency": "INR",
                "counterparty": "Synthetic Shop",
                "transaction_date": datetime.date(2030, 1, 2),
                "transaction_time": datetime.time(10, 4),
                "card_mask": None,
                "account_label": "Synthetic checking",
                "channel": "online",
            },
        },
    )


@pytest.mark.anyio
async def test_noop_apply_does_not_send_enrichment_notification(
    client, session, monkeypatch
):
    email, target = await _seed_deferred(session)
    parsed = _parsed_txn()
    for field in (
        "transaction_date",
        "transaction_time",
        "counterparty",
        "card_mask",
        "account_mask",
        "reference_number",
        "channel",
        "balance",
        "raw_description",
    ):
        setattr(target, field, parsed[field])
    await session.commit()
    email_id, target_id = email.id, target.id
    _patch_current_parse(monkeypatch, parsed)

    from financial_dashboard.services import duplicate_resolution as service

    enrichment_notification = AsyncMock()
    monkeypatch.setattr(service, "should_notify_transactions", lambda: True)
    monkeypatch.setattr(
        service, "send_enrichment_notification", enrichment_notification
    )

    preview = await client.post(
        f"/api/emails/{email_id}/resolve-duplicate",
        json={"transaction_id": target_id},
    )
    assert preview.status_code == 200, preview.text
    assert preview.json()["diff"]["changed_fields"] == []

    applied = await client.post(
        f"/api/emails/{email_id}/resolve-duplicate",
        json={
            "transaction_id": target_id,
            "apply": True,
            "preview_token": preview.json()["preview_token"],
        },
    )

    assert applied.status_code == 200, applied.text
    assert applied.json()["diff"]["changed_fields"] == []
    session.expire_all()
    assert (await session.get(Email, email_id)).status == "parsed"
    assert (await session.get(Transaction, target_id)).email_id == email_id
    enrichment_notification.assert_not_awaited()


@pytest.mark.anyio
async def test_apply_relinks_after_richer_mask_overwrites_unusable_mask(
    client, session, monkeypatch
):
    email, target = await _seed_deferred(session)
    target.account_mask = "XX23"
    account = Account(
        bank="testbank",
        label="Synthetic checking",
        type="bank_account",
        account_number="000000000123",
    )
    session.add(account)
    await session.commit()
    email_id, target_id, account_id = email.id, target.id, account.id
    _patch_current_parse(monkeypatch, _parsed_txn(account_mask="XX0123"))

    preview = await client.post(
        f"/api/emails/{email_id}/resolve-duplicate",
        json={"transaction_id": target_id},
    )
    assert preview.status_code == 200, preview.text
    assert preview.json()["diff"]["overwritten"] == [
        "transaction_time",
        "account_mask",
        "reference_number",
        "channel",
    ]
    applied = await client.post(
        f"/api/emails/{email_id}/resolve-duplicate",
        json={
            "transaction_id": target_id,
            "apply": True,
            "preview_token": preview.json()["preview_token"],
        },
    )

    assert applied.status_code == 200, applied.text
    session.expire_all()
    stored = await session.get(Transaction, target_id)
    assert stored.account_mask == "XX0123"
    assert stored.account_id == account_id


@pytest.mark.anyio
async def test_apply_rejects_stale_preview_token(client, session, monkeypatch):
    email, target = await _seed_deferred(session)
    email_id, target_id = email.id, target.id
    _patch_current_parse(monkeypatch, _parsed_txn())
    from financial_dashboard.services import duplicate_resolution as service

    enrichment_notification = AsyncMock()
    monkeypatch.setattr(service, "should_notify_transactions", lambda: True)
    monkeypatch.setattr(
        service, "send_enrichment_notification", enrichment_notification
    )
    preview = await client.post(
        f"/api/emails/{email_id}/resolve-duplicate",
        json={"transaction_id": target_id},
    )
    token = preview.json()["preview_token"]

    stored_target = await session.get(Transaction, target_id)
    stored_target.counterparty = "Changed after preview"
    await session.commit()
    response = await client.post(
        f"/api/emails/{email_id}/resolve-duplicate",
        json={
            "transaction_id": target_id,
            "apply": True,
            "preview_token": token,
        },
    )

    assert response.status_code == 409
    session.expire_all()
    assert (await session.get(Email, email_id)).status == "skipped"
    assert (await session.get(Transaction, target_id)).email_id is None
    enrichment_notification.assert_not_awaited()


@pytest.mark.anyio
async def test_incompatible_target_is_rejected(client, session, monkeypatch):
    email, target = await _seed_deferred(session)
    target.balance = Decimal("850.00")
    await session.commit()
    email_id, target_id = email.id, target.id

    for parsed in (
        _parsed_txn(amount=Decimal("43.15"), balance=Decimal("850.00")),
        # A different known balance proves a different event.
        _parsed_txn(balance=Decimal("900.00")),
    ):
        _patch_current_parse(monkeypatch, parsed)
        response = await client.post(
            f"/api/emails/{email_id}/resolve-duplicate",
            json={"transaction_id": target_id},
        )
        assert response.status_code == 409

    session.expire_all()
    assert (await session.get(Transaction, target_id)).email_id is None


@pytest.mark.anyio
async def test_target_with_occupied_email_slot_is_rejected(
    client, session, monkeypatch
):
    occupied = Email(
        provider="gmail",
        message_id="synthetic-occupied-message",
        status="parsed",
    )
    session.add(occupied)
    await session.flush()
    email, target = await _seed_deferred(session, target_email_id=occupied.id)
    loader = _patch_current_parse(monkeypatch, _parsed_txn())

    response = await client.post(
        f"/api/emails/{email.id}/resolve-duplicate",
        json={"transaction_id": target.id},
    )

    assert response.status_code == 409
    assert "already has an email" in response.json()["detail"]
    loader.assert_not_awaited()


@pytest.mark.anyio
async def test_ineligible_source_email_is_rejected_before_loading(
    client, session, monkeypatch
):
    """Only a deferred email of a transaction rule with no row can resolve."""
    email, target = await _seed_deferred(session)
    email_id, target_id, rule_id = email.id, target.id, email.rule_id
    loader = _patch_current_parse(monkeypatch, _parsed_txn())

    async def resolve_status() -> int:
        response = await client.post(
            f"/api/emails/{email_id}/resolve-duplicate",
            json={"transaction_id": target_id},
        )
        return response.status_code

    email.status = "failed"
    await session.commit()
    assert await resolve_status() == 409
    (await session.get(Email, email_id)).status = "skipped"

    (await session.get(FetchRule, rule_id)).email_kind = "cc_statement"
    await session.commit()
    assert await resolve_status() == 422
    (await session.get(FetchRule, rule_id)).email_kind = "transaction"

    session.add(
        Transaction(
            email_id=email_id,
            bank="other-test-bank",
            email_type="synthetic_attached_alert",
            direction="credit",
            amount=Decimal("7.25"),
        )
    )
    await session.commit()
    assert await resolve_status() == 409

    loader.assert_not_awaited()


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("parsed_email", "email_kind", "detail"),
    [
        (None, "transaction", "Current parser did not produce a transaction"),
        (
            SimpleNamespace(ledger_role="completion", statement=None),
            "transaction",
            "Current parser does not open a transaction",
        ),
        (
            SimpleNamespace(ledger_role="primary", statement=object()),
            None,
            "Current parser does not open a transaction",
        ),
    ],
    ids=["no_transaction", "completion_leg", "statement_summary"],
)
async def test_current_parse_without_a_ledger_row_is_422_and_keeps_defer(
    client, session, monkeypatch, parsed_email, email_kind, detail
):
    """A merge needs a parse that the live poll would book as a transaction.
    A completion leg opens no row. A statement summary in the body goes to
    the statement route first on an untyped rule."""
    from financial_dashboard.services import duplicate_resolution as service

    email, target = await _seed_deferred(session)
    email_id, target_id = email.id, target.id
    (await session.get(FetchRule, email.rule_id)).email_kind = email_kind
    await session.commit()
    _patch_current_parse(monkeypatch, None)
    if parsed_email is not None:
        result = ProcessedEmailParse(None, _parsed_txn(), None, parsed_email)
        monkeypatch.setattr(service, "_process_email_full", lambda _b, _r: result)

    response = await client.post(
        f"/api/emails/{email_id}/resolve-duplicate",
        json={"transaction_id": target_id},
    )

    assert response.status_code == 422
    assert response.json()["detail"] == detail
    session.expire_all()
    assert (await session.get(Email, email_id)).status == "skipped"


@pytest.mark.anyio
async def test_missing_email_transaction_and_raw_source_return_404(
    client, session, monkeypatch
):
    email, target = await _seed_deferred(session)
    email_id, target_id = email.id, target.id
    loader = _patch_current_parse(monkeypatch, _parsed_txn())

    missing_email = await client.post(
        "/api/emails/999999/resolve-duplicate",
        json={"transaction_id": target_id},
    )
    missing_txn = await client.post(
        f"/api/emails/{email_id}/resolve-duplicate",
        json={"transaction_id": 999999},
    )
    loader.assert_not_awaited()
    from financial_dashboard.services import duplicate_resolution as service

    monkeypatch.setattr(
        service,
        "load_or_fetch_raw_email",
        AsyncMock(return_value=RawEmailResult(None, "secret provider detail", None)),
    )
    missing_raw = await client.post(
        f"/api/emails/{email_id}/resolve-duplicate",
        json={"transaction_id": target_id},
    )

    assert missing_email.status_code == 404
    assert missing_txn.status_code == 404
    assert missing_raw.status_code == 404
    # The provider error must not reach the client.
    assert "secret" not in missing_raw.text


@pytest.mark.anyio
async def test_single_reparse_parse_failure_refreshes_error_without_race(
    client, session, monkeypatch
):
    email, _target = await _seed_deferred(session)
    email.status = "failed"
    email.error = "stale parser detail"
    await session.commit()
    email_id = email.id

    from financial_dashboard.web import emails as emails_web

    loader = AsyncMock(return_value=RawEmailResult(RAW_EMAIL, None, "provider"))
    parser = AsyncMock(
        return_value=EmailDispatchResult(
            "current parser detail", None, None, None, False
        )
    )
    monkeypatch.setattr(emails_web, "load_or_fetch_raw_email", loader)
    monkeypatch.setattr(emails_web, "parse_email_by_kind", parser)
    monkeypatch.setattr(emails_web, "_save_failed_email", lambda *_args: None)

    response = await client.post(f"/emails/{email_id}/reparse")

    assert response.status_code == 422
    assert response.json()["detail"] == "current parser detail"
    loader.assert_awaited_once()
    parser.assert_awaited_once()
    session.expire_all()
    stored = await session.get(Email, email_id)
    assert stored is not None
    assert stored.status == "failed"
    assert stored.error == "current parser detail"


@pytest.mark.anyio
async def test_reparse_parse_failure_does_not_overwrite_concurrent_explicit_apply(
    tmp_path, monkeypatch
):
    """A stale parser result must not restore an error after explicit apply."""
    from financial_dashboard.services import duplicate_resolution as service
    from financial_dashboard.web import emails as emails_web

    engine = create_async_engine(
        f"sqlite+aiosqlite:///{tmp_path / 'reparse-parse-failure-race.sqlite'}",
        connect_args={"timeout": 5},
    )
    maker = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    try:
        async with engine.begin() as connection:
            await connection.run_sync(Base.metadata.create_all)
        async with maker() as seed_session:
            email, target = await _seed_deferred(seed_session)
            email_id = email.id
            target_id = target.id

        _patch_current_parse(monkeypatch, _parsed_txn())
        async with maker() as preview_session:
            preview = await service.resolve_email_duplicate(
                preview_session,
                email_id,
                DuplicateResolutionRequest(transaction_id=target_id),
            )

        parse_started = asyncio.Event()
        release_parse = asyncio.Event()

        async def failing_parse(**_kwargs):
            parse_started.set()
            await release_parse.wait()
            return EmailDispatchResult("stale parser detail", None, None, None, False)

        monkeypatch.setattr(
            emails_web,
            "load_or_fetch_raw_email",
            AsyncMock(return_value=RawEmailResult(RAW_EMAIL, None, "provider")),
        )
        monkeypatch.setattr(emails_web, "parse_email_by_kind", failing_parse)
        monkeypatch.setattr(emails_web, "_save_failed_email", lambda *_args: None)

        async def run_reparse():
            async with maker() as reparse_session:
                return await emails_web.reparse_email(
                    email_id, force_new=False, session=reparse_session
                )

        reparse_task = asyncio.create_task(run_reparse())
        await asyncio.wait_for(parse_started.wait(), timeout=2)

        async with maker() as apply_session:
            applied = await service.resolve_email_duplicate(
                apply_session,
                email_id,
                DuplicateResolutionRequest(
                    transaction_id=target_id,
                    apply=True,
                    preview_token=preview.preview_token,
                ),
            )
        assert applied.mode == "applied"

        release_parse.set()
        with pytest.raises(HTTPException) as parse_failure:
            await asyncio.wait_for(reparse_task, timeout=2)
        assert parse_failure.value.status_code == 422
        assert parse_failure.value.detail == "stale parser detail"

        async with maker() as check_session:
            stored_email = await check_session.get(Email, email_id)
            stored_target = await check_session.get(Transaction, target_id)
            assert stored_email is not None
            assert stored_email.status == "parsed"
            assert stored_email.error is None
            assert stored_target is not None
            assert stored_target.email_id == email_id
    finally:
        await engine.dispose()


@pytest.mark.anyio
async def test_timed_email_accepts_untimed_target_on_date_touched_across_midnight(
    client, session, monkeypatch
):
    email, target = await _seed_deferred(session)
    target.transaction_date = datetime.date(2030, 1, 1)
    target.transaction_time = None
    target.counterparty = "Synthetic Shop"
    target.reference_number = None
    await session.commit()
    _patch_current_parse(
        monkeypatch,
        _parsed_txn(
            transaction_date=datetime.date(2030, 1, 2),
            transaction_time=datetime.time(0, 5),
            reference_number=None,
            currency="INR",
        ),
    )

    preview = await client.post(
        f"/api/emails/{email.id}/resolve-duplicate",
        json={"transaction_id": target.id},
    )

    assert preview.status_code == 200, preview.text
    assert preview.json()["before"]["transaction_date"] == "2030-01-01"


@pytest.mark.anyio
async def test_no_reference_accepts_formatting_only_currency_difference(
    client, session, monkeypatch
):
    email, target = await _seed_deferred(session)
    target.reference_number = None
    await session.commit()
    _patch_current_parse(
        monkeypatch,
        _parsed_txn(reference_number=None, currency="  inr  "),
    )

    preview = await client.post(
        f"/api/emails/{email.id}/resolve-duplicate",
        json={"transaction_id": target.id},
    )

    assert preview.status_code == 200, preview.text
    assert preview.json()["before"]["reference_number"] is None
    assert preview.json()["after"]["email_id"] == email.id


@pytest.mark.anyio
async def test_full_email_reference_enriches_short_sms_reference(
    client, session, monkeypatch
):
    email, target = await _seed_deferred(session)
    # Counterparty deliberately disagrees: qualification comes from exact event
    # identity plus the shortened/full reference relationship, not ref equality.
    target.transaction_time = None
    target.counterparty = "Earlier SMS label"
    await session.commit()
    email_id, target_id = email.id, target.id
    _patch_current_parse(
        monkeypatch,
        _parsed_txn(
            transaction_time=None,
            counterparty="Current email label",
            reference_number="BANKPREFIX00000123",
        ),
    )

    preview = await client.post(
        f"/api/emails/{email_id}/resolve-duplicate",
        json={"transaction_id": target_id},
    )
    assert preview.status_code == 200, preview.text
    applied = await client.post(
        f"/api/emails/{email_id}/resolve-duplicate",
        json={
            "transaction_id": target_id,
            "apply": True,
            "preview_token": preview.json()["preview_token"],
        },
    )

    assert applied.status_code == 200, applied.text
    session.expire_all()
    stored = await session.get(Transaction, target_id)
    assert stored.reference_number == "BANKPREFIX00000123"
    assert await session.scalar(select(func.count()).select_from(Transaction)) == 1


@pytest.mark.anyio
async def test_concurrent_sqlite_applies_attach_email_only_once(tmp_path, monkeypatch):
    """A SQLite write lock must serialize applies aimed at different rows."""
    from financial_dashboard.services import duplicate_resolution as service

    engine = create_async_engine(
        f"sqlite+aiosqlite:///{tmp_path / 'duplicate-resolution.sqlite'}",
        connect_args={"timeout": 5},
    )
    maker = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    try:
        async with engine.begin() as connection:
            await connection.run_sync(Base.metadata.create_all)
        async with maker() as seed_session:
            email, first_target = await _seed_deferred(seed_session)
            second_target = Transaction(
                bank="testbank",
                email_type="testbank_sms_debit_alert",
                direction="debit",
                amount=Decimal("42.15"),
                currency="INR",
                transaction_date=datetime.date(2030, 1, 2),
                transaction_time=datetime.time(10, 5),
                reference_number="SYNTHPREFIX",
                source="sms",
            )
            seed_session.add(second_target)
            await seed_session.commit()
            email_id = email.id
            first_id = first_target.id
            second_id = second_target.id

        _patch_current_parse(
            monkeypatch,
            _parsed_txn(reference_number="SYNTHPREFIX0123"),
        )

        async def preview(target_id: int) -> str:
            async with maker() as preview_session:
                response = await service.resolve_email_duplicate(
                    preview_session,
                    email_id,
                    DuplicateResolutionRequest(transaction_id=target_id),
                )
                return response.preview_token

        first_token, second_token = await asyncio.gather(
            preview(first_id), preview(second_id)
        )

        first_inside_mutation = asyncio.Event()
        release_first = asyncio.Event()
        original_apply = service.apply_transaction_enrichment

        async def blocking_apply(*args, **kwargs):
            if not first_inside_mutation.is_set():
                first_inside_mutation.set()
                await release_first.wait()
            return await original_apply(*args, **kwargs)

        monkeypatch.setattr(service, "apply_transaction_enrichment", blocking_apply)

        async def apply(target_id: int, token: str):
            async with maker() as apply_session:
                return await service.resolve_email_duplicate(
                    apply_session,
                    email_id,
                    DuplicateResolutionRequest(
                        transaction_id=target_id,
                        apply=True,
                        preview_token=token,
                    ),
                )

        first_apply = asyncio.create_task(apply(first_id, first_token))
        await asyncio.wait_for(first_inside_mutation.wait(), timeout=2)
        second_apply = asyncio.create_task(apply(second_id, second_token))
        await asyncio.sleep(0.1)
        assert not second_apply.done()

        release_first.set()
        first_result = await asyncio.wait_for(first_apply, timeout=2)
        assert first_result.mode == "applied"
        with pytest.raises(service.DuplicateResolutionError) as conflict:
            await asyncio.wait_for(second_apply, timeout=2)
        assert conflict.value.status_code == 409

        async with maker() as check_session:
            attached_ids = list(
                await check_session.scalars(
                    select(Transaction.id).where(Transaction.email_id == email_id)
                )
            )
            assert attached_ids == [first_id]
            assert (await check_session.get(Email, email_id)).status == "parsed"
    finally:
        await engine.dispose()


@pytest.mark.anyio
async def test_concurrent_different_emails_cannot_claim_same_target(
    tmp_path, monkeypatch
):
    """A destination claim is exclusive even when source-row locks differ."""
    from financial_dashboard.services import duplicate_resolution as service

    engine = create_async_engine(
        f"sqlite+aiosqlite:///{tmp_path / 'different-email-race.sqlite'}",
        connect_args={"timeout": 5},
    )
    maker = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    try:
        async with engine.begin() as connection:
            await connection.run_sync(Base.metadata.create_all)
        async with maker() as seed_session:
            first_email, target = await _seed_deferred(seed_session)
            second_email = Email(
                provider="gmail",
                message_id="synthetic-deferred-message-2",
                sender=first_email.sender,
                subject=first_email.subject,
                status="skipped",
                error=DUP_DEFER_NOTE,
                rule_id=first_email.rule_id,
            )
            seed_session.add(second_email)
            await seed_session.commit()
            first_email_id = first_email.id
            second_email_id = second_email.id
            target_id = target.id

        _patch_current_parse(monkeypatch, _parsed_txn())

        async def preview(email_id: int) -> str:
            async with maker() as preview_session:
                response = await service.resolve_email_duplicate(
                    preview_session,
                    email_id,
                    DuplicateResolutionRequest(transaction_id=target_id),
                )
                return response.preview_token

        first_token, second_token = await asyncio.gather(
            preview(first_email_id), preview(second_email_id)
        )

        first_inside_mutation = asyncio.Event()
        release_first = asyncio.Event()
        original_apply = service.apply_transaction_enrichment

        async def blocking_apply(*args, **kwargs):
            if not first_inside_mutation.is_set():
                first_inside_mutation.set()
                await release_first.wait()
            return await original_apply(*args, **kwargs)

        monkeypatch.setattr(service, "apply_transaction_enrichment", blocking_apply)

        async def apply(email_id: int, token: str):
            async with maker() as apply_session:
                return await service.resolve_email_duplicate(
                    apply_session,
                    email_id,
                    DuplicateResolutionRequest(
                        transaction_id=target_id,
                        apply=True,
                        preview_token=token,
                    ),
                )

        first_apply = asyncio.create_task(apply(first_email_id, first_token))
        await asyncio.wait_for(first_inside_mutation.wait(), timeout=2)
        second_apply = asyncio.create_task(apply(second_email_id, second_token))
        await asyncio.sleep(0.1)
        assert not second_apply.done()

        release_first.set()
        first_result = await asyncio.wait_for(first_apply, timeout=2)
        assert first_result.mode == "applied"
        with pytest.raises(service.DuplicateResolutionError) as conflict:
            await asyncio.wait_for(second_apply, timeout=2)
        assert conflict.value.status_code == 409

        async with maker() as check_session:
            stored_target = await check_session.get(Transaction, target_id)
            stored_first = await check_session.get(Email, first_email_id)
            stored_second = await check_session.get(Email, second_email_id)
            assert stored_target is not None
            assert stored_target.email_id == first_email_id
            assert stored_first is not None and stored_first.status == "parsed"
            assert stored_second is not None and stored_second.status == "skipped"
            assert stored_second.error == DUP_DEFER_NOTE
    finally:
        await engine.dispose()


@asynccontextmanager
async def _tap_world(tmp_path, monkeypatch):
    """Seed a held email with two twin candidates on a file DB.

    Yield the session maker, a tap function and the ids of the email and the
    two candidates. The current parse leaves the matcher deferred between the
    two twins.
    """
    from financial_dashboard.services import duplicate_resolution as service
    from financial_dashboard.services import telegram

    engine = create_async_engine(
        f"sqlite+aiosqlite:///{tmp_path / 'telegram-taps.sqlite'}",
        connect_args={"timeout": 5},
    )
    maker = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    try:
        async with engine.begin() as connection:
            await connection.run_sync(Base.metadata.create_all)
        async with maker() as seed_session:
            email, target = await _seed_deferred(seed_session)
            twin = Transaction(
                bank="testbank",
                email_type="testbank_sms_debit_alert",
                direction="debit",
                amount=Decimal("42.15"),
                currency="INR",
                transaction_date=datetime.date(2030, 1, 2),
                transaction_time=datetime.time(10, 5),
                source="sms",
            )
            seed_session.add(twin)
            await seed_session.commit()
            ids = (email.id, target.id, twin.id)

        monkeypatch.setattr(
            service,
            "load_or_fetch_raw_email",
            AsyncMock(return_value=RawEmailResult(RAW_EMAIL, None, "provider")),
        )
        # The create path writes into txn_data, so each parse needs a new dict.
        monkeypatch.setattr(
            service,
            "_process_email_full",
            lambda _bank, _raw: ProcessedEmailParse(
                None,
                _parsed_txn(currency="INR", reference_number=None, balance=None),
                None,
                None,
            ),
        )
        monkeypatch.setattr(service, "should_notify_transactions", lambda: False)
        monkeypatch.setattr(telegram, "async_session", maker)
        monkeypatch.setattr(telegram, "get_telegram_chat_id", lambda: 12345)

        async def tap(data: str) -> MagicMock:
            query = MagicMock()
            query.data = data
            query.message.chat.id = 12345
            query.answer = AsyncMock()
            query.edit_message_text = AsyncMock()
            await telegram._handle_callback(
                MagicMock(callback_query=query), MagicMock()
            )
            return query

        yield maker, tap, ids
    finally:
        await engine.dispose()


@pytest.mark.anyio
@pytest.mark.parametrize("first", ["merge", "create_new"])
async def test_rival_telegram_taps_resolve_a_held_email_once(
    tmp_path, monkeypatch, first
):
    """Two rival taps on one held email make one outcome. The loser writes
    nothing and reads "Already resolved"."""
    async with _tap_world(tmp_path, monkeypatch) as (maker, tap, ids):
        email_id, target_id, _twin_id = ids
        merge = f"emaildup:v1:m:{email_id}:{target_id}"
        create = f"emaildup:v1:n:{email_id}"
        queries = await asyncio.gather(
            tap(merge if first == "merge" else create), tap(create)
        )

        async with maker() as check:
            rows = list(await check.scalars(select(Transaction)))
            stored_email = await check.get(Email, email_id)
        [attached] = [row.id for row in rows if row.email_id == email_id]
        assert stored_email.status == "parsed"
        assert len(rows) == (2 if attached == target_id else 3)
        texts = sorted(q.edit_message_text.await_args.args[0] for q in queries)
        assert texts[0] == f"Already resolved as #{attached}"
        assert texts[1].startswith(f"Email #{email_id} ")


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("change", "refusal"),
    [
        ("target_drift", "Selected transaction is no longer a compatible duplicate"),
        ("deferral_cleared", "Duplicate decision is no longer deferred"),
        ("hold_cleared", "Email is not a deferred possible duplicate"),
    ],
)
async def test_telegram_tap_refuses_a_choice_the_matcher_no_longer_allows(
    tmp_path, monkeypatch, change, refusal
):
    """A Merge into a row that the matcher no longer offers, or a Create new
    after the deferral clears, writes nothing and keeps the buttons. A tap on
    an email that is no longer held fails before the raw email loads."""
    from financial_dashboard.services import duplicate_resolution as service

    async with _tap_world(tmp_path, monkeypatch) as (maker, tap, ids):
        email_id, target_id, twin_id = ids
        async with maker() as edit:
            twin = await edit.get(Transaction, twin_id)
            if change == "hold_cleared":
                (await edit.get(Email, email_id)).error = "Synthetic other skip"
            elif change == "target_drift":
                # An exact reference now points the matcher at the twin.
                twin.reference_number = "SYNTHREF1"
            else:
                await edit.delete(twin)
            await edit.commit()
        if change == "target_drift":
            monkeypatch.setattr(
                "financial_dashboard.services.duplicate_resolution._process_email_full",
                lambda _bank, _raw: ProcessedEmailParse(
                    None,
                    _parsed_txn(currency="INR", reference_number="SYNTHREF1"),
                    None,
                    None,
                ),
            )
            query = await tap(f"emaildup:v1:m:{email_id}:{target_id}")
        else:
            query = await tap(f"emaildup:v1:n:{email_id}")

        query.answer.assert_awaited_once_with(refusal)
        query.edit_message_text.assert_not_awaited()
        if change == "hold_cleared":
            service.load_or_fetch_raw_email.assert_not_awaited()
        async with maker() as check:
            stored_email = await check.get(Email, email_id)
            attached = await check.scalar(
                select(func.count())
                .select_from(Transaction)
                .where(Transaction.email_id == email_id)
            )
        assert stored_email.status == "skipped"
        assert attached == 0
