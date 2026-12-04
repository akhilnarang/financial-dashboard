import datetime
from decimal import Decimal

import pytest
from bank_email_parser.models import (
    Money,
    ParsedEmail,
    StatementSummary,
    TransactionAlert,
)
from sqlalchemy import event

from financial_dashboard.db import Email, FetchRule, Transaction
from financial_dashboard.integrations.email.body import RawEmailResult
from financial_dashboard.services.emails import ProcessedEmailParse

pytestmark = pytest.mark.anyio


def _transaction_parse(
    *, direction: str = "debit", reference_number: str | None = None
) -> ProcessedEmailParse:
    parsed = ParsedEmail(
        bank="synthetic-bank",
        email_type="synthetic_transaction_alert",
        transaction=TransactionAlert(
            direction=direction,
            amount=Money(amount=Decimal("12.34"), currency="INR"),
            transaction_date=datetime.date(2030, 1, 2),
            transaction_time=datetime.time(10, 30),
            counterparty="Synthetic Merchant",
            card_mask="4111111111111234",
            reference_number=reference_number,
            channel="card",
        ),
    )
    return ProcessedEmailParse(
        None,
        {
            "bank": parsed.bank,
            "email_type": parsed.email_type,
            "direction": direction,
            "amount": Decimal("12.34"),
            "currency": "INR",
            "transaction_date": datetime.date(2030, 1, 2),
            "transaction_time": datetime.time(10, 30),
            "counterparty": "Synthetic Merchant",
            "card_mask": "4111111111111234",
            "account_mask": None,
            "reference_number": reference_number,
            "channel": "card",
            "balance": None,
            "raw_description": "Synthetic parser context",
        },
        None,
        parsed,
    )


async def _email(
    session,
    *,
    status="failed",
    error="Old parser error",
    email_kind="transaction",
) -> Email:
    rule = FetchRule(
        provider="synthetic",
        sender="synthetic@example.invalid",
        bank="synthetic-bank",
        email_kind=email_kind,
    )
    session.add(rule)
    await session.flush()
    row = Email(
        provider="synthetic",
        message_id=f"synthetic-{rule.id}@example.invalid",
        sender="synthetic@example.invalid",
        subject="Synthetic source",
        received_at=datetime.datetime(2030, 1, 2, 5, 0),
        status=status,
        error=error,
        rule_id=rule.id,
    )
    session.add(row)
    await session.flush()
    return row


def _patch_raw_and_parse(monkeypatch, result):
    async def raw(_email):
        return RawEmailResult(b"Synthetic email", None, "provider")

    monkeypatch.setattr(
        "financial_dashboard.services.parse_previews.load_or_fetch_raw_email",
        raw,
    )
    monkeypatch.setattr(
        "financial_dashboard.services.parse_previews._process_email_full",
        lambda *_args, **_kwargs: result,
    )


async def test_email_parse_preview_projects_insert_without_writes(
    client, session, monkeypatch
):
    email = await _email(session)
    await session.commit()
    _patch_raw_and_parse(monkeypatch, _transaction_parse())
    writes: list[str] = []
    bind = session.get_bind()

    def record_write(_conn, _cursor, statement, _parameters, _context, _many):
        if statement.strip().lower().startswith(("insert", "update", "delete")):
            writes.append(statement)

    event.listen(bind, "before_cursor_execute", record_write)
    try:
        response = await client.post(f"/api/emails/{email.id}/parse-preview")
    finally:
        event.remove(bind, "before_cursor_execute", record_write)

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["raw_provenance"] == "provider"
    assert body["current_transaction_ids_truncated"] is False
    assert body["parser"]["disposition"] == "transaction"
    assert body["parser"]["transaction"]["card_mask"] == "XXXX1234"
    assert "raw_description" not in body["parser"]["transaction"]
    assert body["merge"]["action"] == "insert"
    assert writes == []

    # An email the matcher already deferred stays deferred. The preview
    # expunges the session, so load the row again.
    stored = await session.get(Email, email.id)
    stored.status = "skipped"
    stored.error = "[dup-defer] synthetic deferred source"
    await session.commit()

    response = await client.post(f"/api/emails/{email.id}/parse-preview")

    assert response.status_code == 200
    assert response.json()["merge"] == {
        "action": "defer",
        "target_transaction_id": None,
        "match_kind": "existing_dup_defer",
        "changed_fields": [],
        "identity_conflicts": [],
        "linked_attribution_refresh": False,
        "match_evidence": None,
        "protection_reasons": [],
        "refresh_changed_fields": [],
    }

    # A declined charge opens no row on a reparse, so the preview says so.
    _patch_raw_and_parse(monkeypatch, _transaction_parse(direction="declined"))
    response = await client.post(f"/api/emails/{email.id}/parse-preview")
    assert response.json()["merge"]["action"] == "declined"


async def test_email_parse_preview_projects_linked_refresh(
    client, session, monkeypatch
):
    """A reparse refuses a saved label over a stored bank name, so the preview
    must not offer that change either. For a row that a manual edit touched,
    the preview names the reason and what "Refresh from email" would change."""
    email = await _email(session)
    transaction = Transaction(
        email_id=email.id,
        bank="synthetic-bank",
        email_type="synthetic_transaction_alert",
        direction="debit",
        amount=Decimal("99.00"),
        currency="INR",
        transaction_date=datetime.date(2030, 1, 2),
        transaction_time=datetime.time(10, 30),
        counterparty="SAMPLE BENEFICIARY",
        counterparty_source="bank",
    )
    session.add(transaction)
    await session.commit()
    parse = _transaction_parse()
    parse.txn_data["counterparty"] = "My Saved Payee"
    parse.txn_data["counterparty_source"] = "user_alias"
    _patch_raw_and_parse(monkeypatch, parse)

    response = await client.post(f"/api/emails/{email.id}/parse-preview")

    assert response.status_code == 200, response.text
    merge = response.json()["merge"]
    assert merge["action"] == "refresh_linked"
    assert merge["target_transaction_id"] == transaction.id
    assert merge["identity_conflicts"] == ["amount"]
    assert merge["linked_attribution_refresh"] is True
    assert set(merge["changed_fields"]) == {
        "amount",
        "card_mask",
        "channel",
        "raw_description",
    }
    assert merge["protection_reasons"] == []

    stored = await session.get(Transaction, transaction.id)
    stored.amount_source = "manual"
    await session.commit()

    merge = (await client.post(f"/api/emails/{email.id}/parse-preview")).json()["merge"]
    assert merge["protection_reasons"] == ["manual_amount"]
    assert "amount" not in merge["changed_fields"]
    assert "amount" in merge["refresh_changed_fields"]


async def test_email_parse_preview_projects_match_on_claimed_reference(
    client, session, monkeypatch
):
    """A reparse joins a reference hit that another email owns, as the live
    poll does. The preview must report that match, not an insert."""
    incoming = await _email(session)
    claimed_source = await _email(session)
    transaction = Transaction(
        email_id=claimed_source.id,
        bank="synthetic-bank",
        email_type="synthetic_transaction_alert",
        direction="debit",
        amount=Decimal("12.34"),
        currency="INR",
        transaction_date=datetime.date(2030, 1, 2),
        transaction_time=datetime.time(10, 30),
        reference_number="SYNTHETIC-REF",
    )
    session.add(transaction)
    await session.commit()
    _patch_raw_and_parse(
        monkeypatch, _transaction_parse(reference_number="SYNTHETIC-REF")
    )

    response = await client.post(f"/api/emails/{incoming.id}/parse-preview")

    assert response.status_code == 200
    assert response.json()["merge"]["action"] == "match"
    assert response.json()["merge"]["target_transaction_id"] == transaction.id


async def test_email_parse_preview_flags_truncated_linked_transactions(
    client, session, monkeypatch
):
    email = await _email(session)
    transactions = [
        Transaction(
            email_id=email.id,
            bank="synthetic-bank",
            email_type="synthetic_transaction_alert",
            direction="debit",
            amount=Decimal(index + 1),
            currency="INR",
            transaction_date=datetime.date(2030, 1, 2),
        )
        for index in range(11)
    ]
    session.add_all(transactions)
    await session.commit()
    _patch_raw_and_parse(monkeypatch, _transaction_parse())

    response = await client.post(f"/api/emails/{email.id}/parse-preview")

    assert response.status_code == 200
    assert response.json()["current_transaction_ids"] == [
        transaction.id for transaction in transactions[:10]
    ]
    assert response.json()["current_transaction_ids_truncated"] is True
    assert response.json()["merge"]["action"] == "multiple_linked"


async def test_email_parse_preview_routes_statements_and_cas_elsewhere(
    client, session, monkeypatch
):
    statement_email = await _email(session, email_kind="cc_statement")
    failed_email = await _email(session, email_kind="transaction")
    cas_email = await _email(session, email_kind="cas_statement")
    await session.commit()
    parsed = ParsedEmail(
        bank="synthetic-bank",
        email_type="synthetic_statement_summary",
        statement=StatementSummary(
            total_amount_due=Money(amount=Decimal("123.45"), currency="INR"),
            due_date=datetime.date(2030, 1, 20),
            card_mask="4111111111111234",
        ),
        password_hint="must-not-be-returned",
    )
    _patch_raw_and_parse(
        monkeypatch, ProcessedEmailParse(None, None, parsed.password_hint, parsed)
    )

    response = await client.post(f"/api/emails/{statement_email.id}/parse-preview")

    assert response.status_code == 200
    body = response.json()
    assert body["routing"] == "statement"
    assert body["parser"]["disposition"] == "statement_summary"
    assert body["parser"]["password_hint_present"] is True
    assert body["parser"]["statement"]["card_mask"] == "XXXX1234"
    assert "must-not-be-returned" not in response.text
    assert body["merge"]["action"] == "routed_statement_pipeline"
    assert body["merge"]["match_kind"] == "statement_rule"

    # A transaction rule whose parse fails falls back to the statement path.
    _patch_raw_and_parse(
        monkeypatch,
        ProcessedEmailParse("Synthetic HTML parser failure", None, None, None),
    )
    response = await client.post(f"/api/emails/{failed_email.id}/parse-preview")

    assert response.status_code == 200
    body = response.json()
    assert body["routing"] == "statement"
    assert body["parser"]["disposition"] == "error"
    assert body["merge"]["action"] == "routed_statement_pipeline"
    assert body["merge"]["match_kind"] == "transaction_parse_fallback"

    response = await client.post(f"/api/emails/{cas_email.id}/parse-preview")

    assert response.status_code == 200
    body = response.json()
    assert body["routing"] == "cas"
    assert body["parser"]["disposition"] == "routed_elsewhere"
    assert body["merge"]["action"] == "routed_cas_pipeline"


@pytest.mark.parametrize("raises", [True, False], ids=["raises", "returns_none"])
async def test_email_parse_preview_sanitizes_loader_exceptions(
    client, session, monkeypatch, caplog, raises
):
    email = await _email(session)
    await session.commit()

    async def unavailable(_email):
        if raises:
            raise OSError("Sensitive provider path")
        return RawEmailResult(None, "Sensitive loader details", None)

    monkeypatch.setattr(
        "financial_dashboard.services.parse_previews.load_or_fetch_raw_email",
        unavailable,
    )
    response = await client.post(f"/api/emails/{email.id}/parse-preview")

    assert response.status_code == 404
    assert response.json() == {"detail": "Raw email is unavailable"}
    assert "Sensitive" not in response.text
    assert "Sensitive" not in caplog.text


def _completion_parse(*, reference_number: str = "SAMPLER00000000000000"):
    """A settlement leg: it completes a row instead of opening one."""
    parsed = ParsedEmail(
        bank="synthetic-bank",
        email_type="synthetic_completed_alert",
        ledger_role="completion",
        transaction=TransactionAlert(
            direction="debit",
            amount=Money(amount=Decimal("12.34"), currency="INR"),
            transaction_date=datetime.date(2030, 1, 2),
            reference_number=reference_number,
            channel="rtgs",
        ),
    )
    return ProcessedEmailParse(
        None,
        {
            "bank": parsed.bank,
            "email_type": parsed.email_type,
            "direction": "debit",
            "amount": Decimal("12.34"),
            "currency": "INR",
            "transaction_date": datetime.date(2030, 1, 2),
            "transaction_time": None,
            "counterparty": None,
            "card_mask": None,
            "account_mask": None,
            "reference_number": reference_number,
            "channel": "rtgs",
            "balance": None,
            "raw_description": None,
        },
        None,
        parsed,
    )


async def test_email_parse_preview_projects_completion_not_insert(
    client, session, monkeypatch
):
    """A completion leg stamps a reference. It must not project an insert,
    which would tell the reader that a reparse opens a second row."""
    email = await _email(session)
    await session.commit()
    _patch_raw_and_parse(monkeypatch, _completion_parse())

    response = await client.post(f"/api/emails/{email.id}/parse-preview")

    assert response.status_code == 200, response.text
    assert response.json()["merge"]["action"] == "completion"
    assert response.json()["merge"]["target_transaction_id"] is None
    assert response.json()["merge"]["changed_fields"] == []

    submission = Transaction(
        bank="synthetic-bank",
        email_type="synthetic_submission_alert",
        direction="debit",
        amount=Decimal("12.34"),
        currency="INR",
        transaction_date=datetime.date(2030, 1, 2),
        account_mask="XX0000",
        channel="rtgs",
        source="email",
    )
    session.add(submission)
    await session.commit()

    response = await client.post(f"/api/emails/{email.id}/parse-preview")

    assert response.status_code == 200, response.text
    merge = response.json()["merge"]
    assert merge["action"] == "completion"
    assert merge["target_transaction_id"] == submission.id
    assert merge["changed_fields"] == ["reference_number"]
