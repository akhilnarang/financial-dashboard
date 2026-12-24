import pytest

import financial_dashboard.services.statements.reprocess_failed as reprocess_module
from financial_dashboard.db import Email, FetchRule, StatementUpload
from financial_dashboard.integrations.email.body import RawEmailResult

pytestmark = pytest.mark.anyio


class _FakeFetchService:
    """A fetch service that runs one poll at a time."""

    def __init__(self) -> None:
        self.running = False

    async def trigger_poll(self) -> bool:
        """Start a poll unless one runs.

        Returns:
            True when this call started the poll.
        """
        if self.running:
            return False
        self.running = True
        return True


async def test_api_poll_starts_one_poll_at_a_time(client):
    idle = await client.post("/api/poll")
    assert idle.status_code == 200
    assert idle.json() == {"started": False}
    assert idle.headers["cache-control"] == "no-store"

    client._transport.app.state.fetch_service = _FakeFetchService()
    first = await client.post("/api/poll")
    second = await client.post("/api/poll")

    assert first.json() == {"started": True}
    assert second.json() == {"started": False}


async def test_api_reprocess_failed_links_the_statement_email(
    client, session, monkeypatch
):
    rule = FetchRule(provider="gmail", sender="bank@example.invalid", bank="synthetic")
    upload = StatementUpload(
        account_id=1,
        bank="synthetic",
        filename="bill.pdf",
        file_path="bill.pdf",
        status="parsed",
    )
    session.add_all([rule, upload])
    await session.flush()
    with_pdf, without_pdf = (
        Email(
            provider="gmail",
            message_id=f"{name}@example.invalid",
            sender="bank@example.invalid",
            subject=name,
            status="failed",
            error="synthetic failure",
            rule_id=rule.id,
        )
        for name in ("with-pdf", "without-pdf")
    )
    session.add_all([with_pdf, without_pdf])
    await session.commit()

    async def fake_load(email_row):
        return RawEmailResult(email_row.subject.encode(), None, "provider")

    async def fake_cc(bank, raw_bytes, subject, *, source_id):
        return {"statement_upload_id": upload.id}

    monkeypatch.setattr(reprocess_module, "load_or_fetch_raw_email", fake_load)
    monkeypatch.setattr(
        reprocess_module,
        "extract_pdf_from_email",
        lambda raw: [b"%PDF"] if raw == b"with-pdf" else [],
    )
    monkeypatch.setattr(reprocess_module, "process_statement_email", fake_cc)

    response = await client.post("/api/statements/reprocess-failed")

    assert response.status_code == 200, response.text
    assert response.json() == {"processed": 1}
    assert response.headers["cache-control"] == "no-store"
    for row in (with_pdf, without_pdf, upload):
        await session.refresh(row)
    assert (with_pdf.status, with_pdf.error) == ("parsed", None)
    assert without_pdf.status == "failed"
    assert upload.email_id == with_pdf.id
