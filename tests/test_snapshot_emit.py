import datetime as dt
from decimal import Decimal

import pytest
from sqlalchemy import select

from financial_dashboard.db import PaymentStatus
from financial_dashboard.db.enums import SnapshotCategory
from financial_dashboard.db.models import (
    Account,
    BalanceSnapshot,
    BankStatementUpload,
    StatementUpload,
)
from financial_dashboard.services.networth import current_networth, monthly_trend
from financial_dashboard.services.snapshots import emit_bank_snapshot, emit_cc_snapshot

pytestmark = pytest.mark.anyio


async def _account(session, account_type: str):
    account = Account(
        bank="Example Bank",
        label=account_type,
        type=account_type,
        active=True,
    )
    session.add(account)
    await session.flush()
    return account


async def test_emit_bank_snapshot_from_upload(session):
    account = await _account(session, "bank_account")
    upload = BankStatementUpload(
        account_id=account.id,
        bank=account.bank,
        filename="bank.pdf",
        file_path="/tmp/bank.pdf",
        status="parsed",
        closing_balance="12,345.67",
        statement_period_end="30/04/2026",
    )
    session.add(upload)

    assert await emit_bank_snapshot(session, upload) is True
    snapshot = (await session.execute(select(BalanceSnapshot))).scalar_one()
    assert snapshot.category == SnapshotCategory.bank_balance.value
    assert snapshot.as_of_date == dt.date(2026, 4, 30)
    assert snapshot.value == Decimal("12345.67")


async def test_emit_cc_snapshot_matches_dashboard_outstanding_logic(session):
    account = await _account(session, "credit_card")
    upload = StatementUpload(
        account_id=account.id,
        bank=account.bank,
        filename="cc.pdf",
        file_path="/tmp/cc.pdf",
        status="parsed",
        due_date="25/06/2026",
        total_amount_due="10,000.00",
        payment_paid_amount=Decimal("2500.00"),
        reconciliation_data='{"matched": [{"date": "30/04/2026"}], "missing": []}',
        created_at=dt.datetime(2026, 5, 10, tzinfo=dt.UTC),
    )
    session.add(upload)

    assert await emit_cc_snapshot(session, upload) is True
    snapshot = (await session.execute(select(BalanceSnapshot))).scalar_one()
    assert snapshot.category == SnapshotCategory.cc_outstanding.value
    # Dated by statement generation (created_at), not latest txn (30/04).
    assert snapshot.as_of_date == dt.date(2026, 5, 10)
    assert snapshot.value == Decimal("7500.00")
    # No newer statement within 32 days of the bill: nothing is due from the
    # 33rd day on. No snapshot row is dated after the statement.
    for today, owed in (
        (dt.date(2026, 6, 11), Decimal("7500.00")),
        (dt.date(2026, 6, 12), Decimal("0.00")),
    ):
        summary = await current_networth(session, today=today)
        assert summary.total_liabilities == owed
    dates = (await session.scalars(select(BalanceSnapshot.as_of_date))).all()
    assert max(dates) == dt.date(2026, 5, 10)
    trend = await monthly_trend(session, today=dt.date(2026, 6, 30))
    assert [(p.month, p.value) for p in trend] == [
        ("2026-05", Decimal("-7500.00")),
        ("2026-06", Decimal("0.00")),
    ]

    # A backfilled older bill loads later but is not active. It writes no
    # liability, and a stale later snapshot of the account goes.
    session.add(
        BalanceSnapshot(
            account_id=account.id,
            kind="liability",
            category=SnapshotCategory.cc_outstanding.value,
            as_of_date=dt.date(2026, 5, 20),
            value=Decimal("99999.00"),
            source="cc_statement",
        )
    )
    backfill = StatementUpload(
        account_id=account.id,
        bank=account.bank,
        filename="old.pdf",
        file_path="/tmp/old.pdf",
        status="parsed",
        due_date="25/05/2026",
        total_amount_due="40,000.00",
        created_at=dt.datetime(2026, 6, 1, tzinfo=dt.UTC),
    )
    session.add(backfill)
    assert await emit_cc_snapshot(session, backfill) is True
    snapshots = (await session.execute(select(BalanceSnapshot))).scalars().all()
    assert [(s.as_of_date, s.value) for s in snapshots] == [
        (dt.date(2026, 5, 10), Decimal("7500.00"))
    ]


async def test_a_statement_without_a_due_date_sets_no_window(session):
    """A locked upload of the same load day must not move the window of an
    older bill. The bill was due before it was loaded, so it ends earlier."""
    account = await _account(session, "credit_card")
    loaded = dt.datetime(2026, 5, 10, tzinfo=dt.UTC)
    session.add_all(
        [
            StatementUpload(
                account_id=account.id,
                bank=account.bank,
                filename=name,
                file_path=f"/tmp/{name}",
                status=status,
                due_date=due_date,
                total_amount_due="10,000.00" if due_date else None,
                created_at=created,
            )
            for name, status, due_date, created in (
                ("late.pdf", "parsed", "08/05/2026", loaded),
                ("locked.pdf", "password_required", None, loaded),
                ("next.pdf", "parsed", "08/07/2026", loaded + dt.timedelta(days=60)),
            )
        ]
    )
    session.add(
        BalanceSnapshot(
            account_id=account.id,
            kind="liability",
            category=SnapshotCategory.cc_outstanding.value,
            as_of_date=loaded.date(),
            value=Decimal("10000.00"),
            source="cc_statement",
        )
    )
    await session.flush()

    summary = await current_networth(session, today=dt.date(2026, 6, 10))
    assert summary.total_liabilities == Decimal("0.00")


async def test_emit_cc_snapshot_paid_or_non_positive_is_zero(session):
    account = await _account(session, "credit_card")
    upload = StatementUpload(
        account_id=account.id,
        bank=account.bank,
        filename="cc.pdf",
        file_path="/tmp/cc.pdf",
        status="parsed",
        due_date="25/06/2026",
        total_amount_due="100.00",
        payment_paid_amount=None,
        payment_status=PaymentStatus.PAID,
        created_at=dt.datetime(2026, 5, 10, tzinfo=dt.UTC),
    )
    session.add(upload)

    assert await emit_cc_snapshot(session, upload) is True
    snapshot = (await session.execute(select(BalanceSnapshot))).scalar_one()
    assert snapshot.value == Decimal("0.00")
    assert snapshot.as_of_date == dt.date(2026, 5, 10)


async def test_emit_skips_null_or_unparseable_values(session):
    bank_account = await _account(session, "bank_account")
    cc_account = await _account(session, "credit_card")
    bank_upload = BankStatementUpload(
        account_id=bank_account.id,
        bank=bank_account.bank,
        filename="bank.pdf",
        file_path="/tmp/bank.pdf",
        closing_balance=None,
        statement_period_end="30/04/2026",
    )
    cc_upload = StatementUpload(
        account_id=cc_account.id,
        bank=cc_account.bank,
        filename="cc.pdf",
        file_path="/tmp/cc.pdf",
        due_date="25/06/2026",
        total_amount_due="not money",
    )
    session.add_all([bank_upload, cc_upload])

    assert await emit_bank_snapshot(session, bank_upload) is False
    assert await emit_cc_snapshot(session, cc_upload) is False
    assert (await session.execute(select(BalanceSnapshot))).scalars().all() == []


async def test_emit_replaces_same_source_date(session):
    account = await _account(session, "bank_account")
    first = BankStatementUpload(
        account_id=account.id,
        bank=account.bank,
        filename="bank.pdf",
        file_path="/tmp/bank.pdf",
        closing_balance="100.00",
        statement_period_end="30/04/2026",
    )
    second = BankStatementUpload(
        account_id=account.id,
        bank=account.bank,
        filename="bank2.pdf",
        file_path="/tmp/bank2.pdf",
        closing_balance="200.00",
        statement_period_end="30/04/2026",
    )
    session.add_all([first, second])

    await emit_bank_snapshot(session, first)
    await emit_bank_snapshot(session, second)
    snapshots = (await session.execute(select(BalanceSnapshot))).scalars().all()
    assert len(snapshots) == 1
    assert snapshots[0].value == Decimal("200.00")
