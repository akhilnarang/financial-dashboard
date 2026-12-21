"""Integration tests for the manual statement upload + payment routes.

Covers the production hardening: manual CC and bank uploads now use the same
per-row SAVEPOINT / duplicate-tolerant import helper as the email path, so one
bad row cannot abort the whole upload. Also covers mark-paid / mark-unpaid
(partial preservation) and reprocess payment-tracking reset.
"""

import datetime
import io
import json
import re
from decimal import Decimal
from types import SimpleNamespace

import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy import select

from financial_dashboard.db import (
    BalanceSnapshot,
    BankStatementUpload,
    StatementUpload,
    Transaction,
)
from financial_dashboard.db.enums import PaymentStatus

from . import _helpers as h


def _visible_text(html: str) -> str:
    """Return the words a reader sees on a page, without markup, styles or scripts."""
    return " ".join(
        re.sub(r"<(style|script).*?</\1>|<[^>]+>", " ", html, flags=re.S).split()
    )


def _file_bytes(name="statement.pdf"):
    return (name, io.BytesIO(b"%PDF fake"), "application/pdf")


# ---------------------------------------------------------------------------
# Manual CC upload
# ---------------------------------------------------------------------------


@pytest.mark.anyio
async def test_manual_cc_upload_imports_missing(maker, monkeypatch, statements_dir):
    """The account bank reaches both statement parsers in lower case. A bank
    without its own cc-parser profile is refused, not parsed with the generic
    profile."""
    import financial_dashboard.integrations.parsers as parser_adapters

    acc_id = await h.add_cc_account(maker, bank="HDFC")
    kotak_id = await h.add_cc_account(maker, bank="Kotak", label="Kotak CC")
    savings_id = await h.add_bank_account(maker, bank="HDFC")
    parsed = h.cc_parsed(
        transactions=[
            h.cc_txn(date="01/07/2026", amount="1,000.00", narration="AMAZON")
        ]
    )
    choices: list[str] = []

    def _get_parser(choice, raw_data):
        choices.append(choice)
        return SimpleNamespace(parse=lambda raw: parsed)

    def _get_bank_parser(bank):
        choices.append(bank)
        return SimpleNamespace(parse=lambda raw: h.bank_parsed())

    monkeypatch.setattr(parser_adapters, "_extract_cc_pdf", lambda *a, **kw: {})
    monkeypatch.setattr(parser_adapters, "_get_cc_parser", _get_parser)
    monkeypatch.setattr(parser_adapters, "_extract_bank_pdf", lambda *a, **kw: {})
    monkeypatch.setattr(parser_adapters, "_get_bank_statement_parser", _get_bank_parser)

    app = h.build_app(maker)
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as client:
        resp = await client.post(
            "/statements/upload",
            data={"account_id": acc_id, "password": ""},
            files={"file": _file_bytes()},
        )
        refused = await client.post(
            "/statements/upload",
            data={"account_id": kotak_id, "password": ""},
            files={"file": _file_bytes()},
        )
        await client.post(
            "/statements/upload-bank",
            data={"account_id": savings_id, "password": ""},
            files={"file": _file_bytes()},
        )
    assert resp.status_code == 303
    assert resp.headers["location"].startswith("/statements/")
    assert refused.status_code == 303
    assert choices == ["hdfc", "hdfc"]

    async with maker() as session:
        uploads = {
            u.account_id: u
            for u in (await session.execute(select(StatementUpload))).scalars()
        }
        assert uploads[acc_id].status == "imported"
        assert uploads[acc_id].imported_count == 1
        assert uploads[kotak_id].status == "parse_error"
        assert "Kotak" in (uploads[kotak_id].error or "")
        txn = (await session.execute(select(Transaction))).scalars().one()
        assert txn.counterparty == "AMAZON"
        upload = uploads[acc_id]
        upload.payment_status = PaymentStatus.PAID
        first_id = upload.id
        await session.commit()

    # A re-upload of the same cycle reuses the row and keeps a manual PAID.
    parsed = h.cc_parsed(
        due_date="15/08/2026",
        transactions=[
            h.cc_txn(date="01/07/2026", amount="1,000.00", narration="AMAZON")
        ],
    )
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as client:
        resp = await client.post(
            "/statements/upload",
            data={"account_id": acc_id, "password": ""},
            files={"file": _file_bytes()},
        )
    assert resp.headers["location"] == f"/statements/{first_id}"
    async with maker() as session:
        upload = (
            (
                await session.execute(
                    select(StatementUpload).where(StatementUpload.account_id == acc_id)
                )
            )
            .scalars()
            .one()
        )
        assert upload.payment_status == PaymentStatus.PAID
        assert len((await session.execute(select(Transaction))).scalars().all()) == 1


# ---------------------------------------------------------------------------
# Manual bank upload — the key hardening target
# ---------------------------------------------------------------------------


@pytest.mark.anyio
async def test_manual_bank_upload_imports_clean_rows_only(
    maker, monkeypatch, statements_dir
):
    """Manual upload holds back same-reference contenders and tolerates an
    unexpected per-row error. The clean row still commits."""
    import financial_dashboard.services.statements.bank as bank_module

    acc_id = await h.add_bank_account(maker)
    async with maker() as session:
        session.add(
            Transaction(
                account_id=acc_id,
                bank="hdfc",
                email_type="bank_statement",
                direction="debit",
                amount=Decimal("500.00"),
                transaction_date=datetime.date(2026, 7, 2),
                reference_number="MANUALDUP",
            )
        )
        await session.commit()

    # The statement does not tally, so the held rows reach Telegram.
    parsed = h.bank_parsed(
        account_number="1234567890",
        statement_period_start="01/07/2026",
        statement_period_end="31/07/2026",
        opening_balance="10,000.00",
        closing_balance="5,000.00",
        transactions=[
            h.bank_txn(
                date="02/07/2026",
                amount="500.00",
                reference_number="MANUALDUP",
                narration="matched",
            ),
            h.bank_txn(
                date="03/07/2026",
                amount="500.00",
                reference_number="MANUALDUP",
                narration="dup",
            ),
            h.bank_txn(
                date="04/07/2026",
                amount="700.00",
                reference_number="CLEANREF",
                narration="clean",
            ),
            h.bank_txn(date="05/07/2026", amount="200.00", narration="BOOM"),
        ],
    )
    monkeypatch.setattr(bank_module, "parse_bank_statement", lambda *a, **kw: parsed)

    real_link = bank_module.link_transaction

    def _flaky(ctx, txn):
        if txn.counterparty == "BOOM":
            raise RuntimeError("kaboom")
        real_link(ctx, txn)

    monkeypatch.setattr(bank_module, "link_transaction", _flaky)
    notes = h.capture_balance_notes(monkeypatch)

    app = h.build_app(maker)
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as client:
        resp = await client.post(
            "/statements/upload-bank",
            data={"account_id": acc_id, "password": ""},
            files={"file": _file_bytes()},
        )
    assert resp.status_code == 303
    assert resp.headers["location"].startswith("/statements/bank/")

    async with maker() as session:
        upload = (await session.execute(select(BankStatementUpload))).scalars().one()
        assert upload.imported_count == 1
        assert "1 unexpected error" in (upload.error or "")
        recon = json.loads(upload.reconciliation_data)
        ambiguous = [entry for entry in recon["missing"] if entry.get("ambiguous")]
        assert len(ambiguous) == 2
        txns = (await session.execute(select(Transaction))).scalars().all()
        assert sorted(t.reference_number for t in txns) == ["CLEANREF", "MANUALDUP"]
    assert len(notes) == 1
    assert notes[0].count(": held") == 2


@pytest.mark.anyio
async def test_api_bank_upload_dry_run_writes_nothing_then_real_run_imports(
    maker, monkeypatch, tmp_path
):
    """A dry run reports the split and writes no file, upload, enrichment or
    import. The same request with dry_run=false does all four."""
    import financial_dashboard.core.uploads as uploads_module
    import financial_dashboard.services.statements.bank as bank_module

    monkeypatch.setattr(uploads_module, "STATEMENTS_DIR", tmp_path)
    acc_id = await h.add_bank_account(maker)
    async with maker() as session:
        session.add(
            Transaction(
                account_id=acc_id,
                bank="hdfc",
                email_type="sms_debit",
                direction="debit",
                amount=Decimal("500.00"),
                transaction_date=datetime.date(2026, 7, 2),
                reference_number="KNOWNREF",
            )
        )
        await session.commit()

    parsed = h.bank_parsed(
        transactions=[
            h.bank_txn(
                date="02/07/2026",
                amount="500.00",
                reference_number="KNOWNREF",
                counterparty="Sample Shop",
            ),
            h.bank_txn(date="04/07/2026", amount="700.00", reference_number="NEWREF"),
        ],
    )
    monkeypatch.setattr(bank_module, "parse_bank_statement", lambda *a, **kw: parsed)

    async def _post(**extra):
        async with AsyncClient(
            transport=ASGITransport(app=h.build_app(maker)), base_url="http://test"
        ) as client:
            return await client.post(
                "/api/statements/bank/upload",
                data={"account_id": acc_id, **extra},
                files={"file": _file_bytes()},
            )

    async def _state():
        async with maker() as session:
            uploads = (await session.execute(select(BankStatementUpload))).all()
            txns = (await session.execute(select(Transaction))).scalars().all()
            return len(uploads), {t.reference_number: t.counterparty for t in txns}

    preview = await _post()
    assert preview.status_code == 200, preview.text
    body = preview.json()
    assert body["dry_run"] is True
    assert body["upload_id"] is None
    assert [e["reference_number"] for e in body["matched"]] == ["KNOWNREF"]
    assert [e["reference_number"] for e in body["missing"]] == ["NEWREF"]
    assert body["missing"][0]["imported"] is False
    assert await _state() == (0, {"KNOWNREF": None})
    assert list(tmp_path.iterdir()) == []

    real = await _post(dry_run="false")
    assert real.status_code == 200, real.text
    body = real.json()
    assert body["upload_id"] is not None
    assert body["imported_count"] == 1
    assert body["missing"][0]["imported_transaction_id"] is not None
    assert await _state() == (
        1,
        {"KNOWNREF": "Sample Shop", "NEWREF": "UPI-Debit-MERCHANT"},
    )
    assert len(list(tmp_path.iterdir())) == 1

    # A delete keeps the rows and drops only their link and the PDF.
    async with AsyncClient(
        transport=ASGITransport(app=h.build_app(maker)), base_url="http://test"
    ) as client:
        path = f"/api/statements/bank/{body['upload_id']}"
        counted = (await client.delete(path)).json()["unlinked_transactions"]
        gone = await client.delete(path, params={"dry_run": "false"})
    assert counted > 0
    assert gone.json()["unlinked_transactions"] == counted
    assert await _state() == (
        0,
        {"KNOWNREF": "Sample Shop", "NEWREF": "UPI-Debit-MERCHANT"},
    )
    assert list(tmp_path.iterdir()) == []


@pytest.mark.anyio
async def test_api_cc_upload_dry_run_writes_nothing_then_real_run_imports(
    maker, monkeypatch, tmp_path
):
    """A card statement dry run reports the split and writes no file,
    statement, enrichment or import. dry_run=false does all four. A bank
    account is not a card account."""
    import financial_dashboard.core.uploads as uploads_module
    import financial_dashboard.integrations.parsers as parser_adapters

    monkeypatch.setattr(uploads_module, "STATEMENTS_DIR", tmp_path)
    acc_id = await h.add_cc_account(maker)
    bank_id = await h.add_bank_account(maker)
    async with maker() as session:
        session.add(
            Transaction(
                account_id=acc_id,
                bank="hdfc",
                email_type="hdfc_cc_transaction_alert",
                direction="debit",
                amount=Decimal("500.00"),
                transaction_date=datetime.date(2026, 7, 2),
                counterparty="Card purchase",
            )
        )
        await session.commit()
    parsed = h.cc_parsed(
        card_number="5555 66XX XXXX 1234",
        transactions=[
            h.cc_txn(date="02/07/2026", amount="500.00", narration="SAMPLE SHOP"),
            h.cc_txn(date="04/07/2026", amount="700.00", narration="OTHER SHOP"),
        ],
    )
    files_seen: list[str] = []

    def _extract(path, **kwargs):
        files_seen.append(path.name)
        return {}

    monkeypatch.setattr(parser_adapters, "_extract_cc_pdf", _extract)
    monkeypatch.setattr(
        parser_adapters,
        "_get_cc_parser",
        lambda choice, raw: SimpleNamespace(parse=lambda raw: parsed),
    )

    async def _post(account_id=acc_id, **extra):
        async with AsyncClient(
            transport=ASGITransport(app=h.build_app(maker)), base_url="http://test"
        ) as client:
            return await client.post(
                "/api/statements/cc/upload",
                data={"account_id": account_id, **extra},
                files={"file": _file_bytes("card_1234.pdf")},
            )

    async def _state():
        async with maker() as session:
            uploads = (await session.execute(select(StatementUpload))).all()
            txns = (await session.execute(select(Transaction))).scalars().all()
            return len(uploads), sorted(
                (str(t.amount), t.counterparty or "") for t in txns
            )

    preview = await _post()
    assert preview.status_code == 200, preview.text
    body = preview.json()
    assert (body["dry_run"], body["upload_id"], body["card_mask"]) == (
        True,
        None,
        "XXXX1234",
    )
    assert (body["matched_count"], body["missing_count"]) == (1, 1)
    assert await _state() == (0, [("500.00", "Card purchase")])
    assert list(tmp_path.iterdir()) == []

    real = await _post(dry_run="false")
    assert real.status_code == 200, real.text
    assert real.json()["imported_count"] == 1
    count, rows = await _state()
    assert count == 1
    assert [amount for amount, _ in rows] == ["500.00", "700.00"]
    assert len(list(tmp_path.iterdir())) == 1
    # Both runs parse a file that keeps the upload name.
    assert [name.endswith("card_1234.pdf") for name in files_seen] == [True, True]

    assert (await _post(account_id=bank_id)).status_code == 404


# ---------------------------------------------------------------------------
# Mark paid / mark unpaid
# ---------------------------------------------------------------------------


async def _seed_cc_upload_with_status(
    maker, *, payment_status, paid_amount=Decimal("0"), total="5,000.00"
):
    acc_id = await h.add_cc_account(maker)
    async with maker() as session:
        upload = StatementUpload(
            account_id=acc_id,
            bank="hdfc",
            filename="cc.pdf",
            file_path="/tmp/cc.pdf",
            status="imported",
            due_date="15/08/2026",
            total_amount_due=total,
            reconciliation_data=json.dumps({"matched": [], "missing": []}),
            payment_status=payment_status,
            payment_paid_amount=paid_amount,
            payment_paid_at=(
                datetime.datetime.now(datetime.UTC)
                if payment_status == PaymentStatus.PAID
                else None
            ),
        )
        session.add(upload)
        await session.commit()
        return upload.id, acc_id


@pytest.mark.anyio
async def test_mark_paid_then_unpaid_round_trip(maker):
    """Mark paid stamps the full amount once; mark unpaid clears it."""
    upload_id, _ = await _seed_cc_upload_with_status(
        maker, payment_status=PaymentStatus.UNPAID
    )
    app = h.build_app(maker)
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as client:
        resp = await client.post(
            f"/statements/{upload_id}/payment", data={"action": "mark_paid"}
        )
        assert resp.status_code == 303
        async with maker() as session:
            upload = await session.get(StatementUpload, upload_id)
            assert upload.payment_status == PaymentStatus.PAID
            assert upload.payment_paid_amount == Decimal("5000.00")
            first_paid_at = upload.payment_paid_at
        assert first_paid_at is not None
        page = await client.get(f"/statements/{upload_id}")
        assert "Status paid" in _visible_text(page.text)

        # A second mark_paid must not stamp a new paid_at.
        await client.post(
            f"/statements/{upload_id}/payment", data={"action": "mark_paid"}
        )
        async with maker() as session:
            upload = await session.get(StatementUpload, upload_id)
            assert upload.payment_paid_at == first_paid_at

        # The JSON API takes the same actions.
        resp = await client.post(
            f"/api/statements/cc/{upload_id}/payment", json={"action": "mark_unpaid"}
        )
        assert resp.status_code == 200
        assert resp.json()["payment_status"] == "unpaid"

    async with maker() as session:
        upload = await session.get(StatementUpload, upload_id)
        assert upload.payment_status == PaymentStatus.UNPAID
        assert upload.payment_paid_amount == Decimal("0")
        assert upload.payment_paid_at is None
        assert upload.payment_sent_offsets == "[]"


@pytest.mark.anyio
async def test_mark_unpaid_preserves_partial(maker):
    """Marking unpaid from LATE must keep the real partial amount (from bank
    auto-detection) so history isn't lost; the status becomes PARTIALLY_PAID."""
    upload_id, _ = await _seed_cc_upload_with_status(
        maker,
        payment_status=PaymentStatus.LATE,
        paid_amount=Decimal("2000.00"),
    )
    app = h.build_app(maker)
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as client:
        resp = await client.post(
            f"/statements/{upload_id}/payment", data={"action": "mark_unpaid"}
        )
    assert resp.status_code == 303

    async with maker() as session:
        upload = await session.get(StatementUpload, upload_id)
        assert upload.payment_status == PaymentStatus.PARTIALLY_PAID
        assert upload.payment_paid_amount == Decimal("2000.00")
        assert upload.payment_paid_at is None


@pytest.mark.anyio
async def test_delete_duplicate_statement_restores_active_liability(
    maker, statements_dir
):
    """A re-sent copy of a bill loads later and becomes active. Deleting it
    drops its snapshot, and the original bill writes the card liability."""
    acc_id = await h.add_cc_account(maker)
    pdf_path = statements_dir / "copy.pdf"
    pdf_path.write_bytes(b"%PDF fake")
    async with maker() as session:
        session.add_all(
            [
                StatementUpload(
                    account_id=acc_id,
                    bank="hdfc",
                    filename="cc.pdf",
                    file_path="",
                    status="imported",
                    due_date="15/07/2026",
                    total_amount_due="5,000.00",
                    payment_paid_amount=Decimal("2000.00"),
                    created_at=datetime.datetime(2026, 7, 1, tzinfo=datetime.UTC),
                ),
                StatementUpload(
                    account_id=acc_id,
                    bank="hdfc",
                    filename="copy.pdf",
                    file_path=str(pdf_path),
                    status="imported",
                    due_date="15/07/2026",
                    total_amount_due="5,000.00",
                    created_at=datetime.datetime(2026, 7, 3, tzinfo=datetime.UTC),
                ),
            ]
        )
        await session.flush()
        for day in (1, 3):
            session.add(
                BalanceSnapshot(
                    account_id=acc_id,
                    kind="liability",
                    category="cc_outstanding",
                    as_of_date=datetime.date(2026, 7, day),
                    value=Decimal("5000.00"),
                    source="cc_statement",
                )
            )
        await session.commit()
        original_id, copy_id = (await session.scalars(select(StatementUpload.id))).all()

    async with AsyncClient(
        transport=ASGITransport(app=h.build_app(maker)), base_url="http://test"
    ) as client:
        # The API delete is a dry run by default and changes nothing.
        preview = await client.delete(f"/api/statements/cc/{copy_id}")
        assert preview.status_code == 200, preview.text
        assert preview.json()["deleted"] is False
        assert pdf_path.exists()
        missing = await client.delete("/api/statements/bank/999999")
        assert missing.status_code == 404

        resp = await client.post(f"/statements/{copy_id}/delete")
        assert resp.status_code == 303
        async with maker() as session:
            snapshots = (await session.scalars(select(BalanceSnapshot))).all()
            assert [(s.as_of_date, s.value) for s in snapshots] == [
                (datetime.date(2026, 7, 1), Decimal("3000.00"))
            ]
        assert not pdf_path.exists()

        # The last statement goes, so its liability goes too.
        gone = await client.delete(
            f"/api/statements/cc/{original_id}", params={"dry_run": "false"}
        )
        assert gone.json()["deleted"] is True
        assert gone.headers["cache-control"] == "no-store"
    async with maker() as session:
        assert (await session.scalars(select(BalanceSnapshot))).all() == []


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("due_date", "total_due", "kept", "offsets"),
    [
        ("15/08/2026", "6,000.00", False, "[]"),
        ("15/08/2026", "5000.00", True, '["7"]'),
        ("20/08/2026", "5,000.00", True, "[]"),
    ],
    ids=["total-changed", "format-only", "due-changed"],
)
async def test_reprocess_resets_tracking_only_when_total_changes(
    maker, monkeypatch, tmp_path, statements_dir, due_date, total_due, kept, offsets
):
    """Reprocess clears a manual PAID when the parsed total changes. A change
    of format only keeps it. A new due date keeps it but clears the sent
    reminders. A second reprocess must not import the same rows again."""
    import financial_dashboard.web.statements as cc_routes

    acc_id = await h.add_cc_account(maker)
    pdf_path = tmp_path / "cc.pdf"
    pdf_path.write_bytes(b"%PDF fake")
    async with maker() as session:
        upload = StatementUpload(
            account_id=acc_id,
            bank="hdfc",
            filename="cc.pdf",
            file_path=str(pdf_path),
            status="imported",
            card_number="XXXX XXXX XXXX 1234",
            due_date="15/08/2026",
            total_amount_due="5,000.00",
            payment_status=PaymentStatus.PAID,
            payment_paid_amount=Decimal("5000.00"),
            payment_sent_offsets='["7"]',
        )
        session.add(upload)
        await session.commit()
        upload_id = upload.id

    parsed = h.cc_parsed(
        card_number="XXXX XXXX XXXX 1234",
        due_date=due_date,
        total_due=total_due,
        transactions=[
            h.cc_txn(date="01/08/2026", amount="500.00", narration="NEW"),
        ],
    )
    monkeypatch.setattr(cc_routes, "parse_statement", lambda *a, **kw: parsed)

    app = h.build_app(maker)
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as client:
        resp = await client.post(f"/statements/{upload_id}/reprocess")
        assert resp.status_code == 303
        # The second run matches the imported row and imports nothing. Its
        # unreadable new line stays missing, so the upload is not "imported".
        parsed.transactions.append(
            h.cc_txn(amount="700.00", narration="UNREADABLE").model_copy(
                update={"date": "99/99/2026"}
            )
        )
        await client.post(f"/statements/{upload_id}/reprocess")

    async with maker() as session:
        txns = (await session.execute(select(Transaction))).scalars().all()
        assert [t.counterparty for t in txns] == ["NEW"]
        upload = await session.get(StatementUpload, upload_id)
        assert upload.status == "partial_import"
        assert (upload.imported_count, upload.matched_count) == (1, 0)
        assert upload.missing_count == 1
        assert upload.total_amount_due == total_due
        assert upload.payment_sent_offsets == offsets
        if kept:
            assert upload.payment_status == PaymentStatus.PAID
            assert upload.payment_paid_amount == Decimal("5000.00")
        else:
            assert upload.payment_status is None
            assert upload.payment_paid_amount == Decimal("0")


@pytest.mark.anyio
async def test_reprocess_of_a_locked_upload_reuses_the_cycle_row(
    maker, monkeypatch, statements_dir
):
    """Reprocess of a locked re-send of a held cycle must not add a second
    row. The holder keeps its own PDF and its manual PAID."""
    import financial_dashboard.web.statements as cc_routes

    acc_id = await h.add_cc_account(maker)
    holder_pdf = statements_dir / "holder.pdf"
    locked_pdf = statements_dir / "locked.pdf"
    holder_pdf.write_bytes(b"%PDF fake")
    locked_pdf.write_bytes(b"%PDF fake")
    async with maker() as session:
        holder = StatementUpload(
            account_id=acc_id,
            bank="hdfc",
            filename="holder.pdf",
            file_path=str(holder_pdf),
            status="imported",
            due_date="15/08/2026",
            total_amount_due="5,000.00",
            payment_status=PaymentStatus.PAID,
            payment_paid_amount=Decimal("5000.00"),
            error="Statement does not reconcile.",
        )
        locked = StatementUpload(
            account_id=acc_id,
            bank="hdfc",
            filename="locked.pdf",
            file_path=str(locked_pdf),
            status="password_required",
        )
        session.add_all([holder, locked])
        await session.commit()
        holder_id, locked_id = holder.id, locked.id

    parsed = h.cc_parsed(due_date="15/08/2026")
    monkeypatch.setattr(cc_routes, "parse_statement", lambda *a, **kw: parsed)
    app = h.build_app(maker)
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as client:
        resp = await client.post(f"/statements/{locked_id}/reprocess")
    assert resp.headers["location"] == f"/statements/{holder_id}"

    async with maker() as session:
        rows = (await session.execute(select(StatementUpload))).scalars().all()
        assert [(r.id, r.file_path) for r in rows] == [(holder_id, str(holder_pdf))]
        assert rows[0].payment_status == PaymentStatus.PAID
        # A clean reparse clears the error of the last one.
        assert rows[0].error is None
    assert holder_pdf.exists()
    assert not locked_pdf.exists()
