import pytest

from financial_dashboard.db import BankStatementUpload, StatementUpload

pytestmark = pytest.mark.anyio


@pytest.mark.parametrize("kind", ["cc", "bank"])
async def test_api_statement_reparse_forwards_password_without_persisting(
    client, session, monkeypatch, kind
):
    if kind == "cc":
        statement = StatementUpload(
            account_id=77,
            bank="synthetic",
            filename="synthetic.pdf",
            file_path="/synthetic/statement.pdf",
            status="parsed",
        )
        operation_path = "financial_dashboard.api.statements.retry_cc_statement_upload"
    else:
        statement = BankStatementUpload(
            account_id=77,
            bank="synthetic",
            filename="synthetic.pdf",
            file_path="/synthetic/statement.pdf",
            status="parsed",
        )
        operation_path = (
            "financial_dashboard.api.statements.retry_bank_statement_upload"
        )
    session.add(statement)
    await session.commit()
    statement_id = statement.id
    expected_id = statement_id
    if kind == "cc":
        # A CC reparse can hand the PDF to the row that holds the cycle.
        holder = StatementUpload(
            account_id=77,
            bank="synthetic",
            filename="holder.pdf",
            file_path="/synthetic/holder.pdf",
            status="parsed",
        )
        session.add(holder)
        await session.commit()
        expected_id = holder.id
    calls = []

    async def fake_reparse(reparsed_statement_id, password, *, import_unreconciled):
        calls.append((reparsed_statement_id, password, import_unreconciled))
        return expected_id if kind == "cc" else True

    monkeypatch.setattr(operation_path, fake_reparse)

    response = await client.post(
        f"/api/statements/{kind}/{statement_id}/reparse",
        json={"password": "pw-123", "import_unreconciled": True},
    )

    assert response.status_code == 200, response.text
    assert response.json()["id"] == expected_id
    assert response.json()["status"] == "parsed"
    assert "pw-123" not in response.text
    assert response.headers["cache-control"] == "no-store"
    assert calls == [(statement_id, "pw-123", True)]


async def test_api_cc_statement_reparse_rejects_summary_without_calling_operation(
    client, session, monkeypatch
):
    statement = StatementUpload(
        account_id=77,
        bank="synthetic",
        filename="synthetic-summary",
        file_path="",
        source_kind="email_summary",
        status="parsed",
    )
    session.add(statement)
    await session.commit()
    calls = []

    async def fake_reparse(statement_id, password):
        calls.append((statement_id, password))
        return statement_id

    monkeypatch.setattr(
        "financial_dashboard.api.statements.retry_cc_statement_upload",
        fake_reparse,
    )

    response = await client.post(
        f"/api/statements/cc/{statement.id}/reparse",
        json={"password": "synthetic"},
    )

    assert response.status_code == 409
    assert response.json() == {
        "detail": "Email-summary statements have no PDF to reparse"
    }
    assert calls == []


async def test_api_bank_statement_reparse_failure_is_sanitized(
    client, session, monkeypatch
):
    statement = BankStatementUpload(
        account_id=77,
        bank="synthetic",
        filename="synthetic.pdf",
        file_path="/synthetic/statement.pdf",
        status="password_required",
        error="Existing synthetic error",
    )
    session.add(statement)
    await session.commit()

    async def fake_reparse(_statement_id, _password, *, import_unreconciled):
        return False

    monkeypatch.setattr(
        "financial_dashboard.api.statements.retry_bank_statement_upload",
        fake_reparse,
    )

    response = await client.post(
        f"/api/statements/bank/{statement.id}/reparse",
        json={"password": "wrong-pass"},
    )

    assert response.status_code == 422
    assert response.json() == {"detail": "Bank statement reparse failed"}
    assert "wrong-pass" not in response.text
