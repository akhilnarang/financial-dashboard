"""Balance snapshot helpers.

The `on_conflict_do_update` calls below use the SQLite dialect's INSERT ...
ON CONFLICT syntax targeting partial unique indexes via `index_where`. This
is SQLite-specific (the dashboard is SQLite-only via aiosqlite); porting to
another backend would require a dialect-aware upsert.
"""

import datetime
from decimal import Decimal
from enum import StrEnum

from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.dialects.sqlite import insert as sqlite_insert

from financial_dashboard.db.active_statement import nothing_due_from
from financial_dashboard.db.models import BalanceSnapshot, StatementUpload
from financial_dashboard.db.enums import SnapshotCategory, SnapshotKind, SnapshotSource


def _enum_value(value: str | StrEnum) -> str:
    return value.value if isinstance(value, StrEnum) else str(value)


async def upsert_account_snapshot(
    session: AsyncSession,
    *,
    account_id: int,
    kind: str | StrEnum,
    category: str | StrEnum,
    as_of_date: datetime.date,
    value: Decimal,
    source: str | StrEnum,
    currency: str = "INR",
) -> None:
    category_value = _enum_value(category)
    stmt = sqlite_insert(BalanceSnapshot).values(
        account_id=account_id,
        kind=_enum_value(kind),
        category=category_value,
        as_of_date=as_of_date,
        value=value,
        source=_enum_value(source),
        currency=currency,
    )
    stmt = stmt.on_conflict_do_update(
        index_elements=["account_id", "category", "as_of_date"],
        index_where=BalanceSnapshot.account_id.isnot(None),
        set_={
            "kind": _enum_value(kind),
            "value": value,
            "source": _enum_value(source),
            "currency": currency,
        },
    )
    await session.execute(stmt)


async def upsert_manual_snapshot(
    session: AsyncSession,
    *,
    manual_item_id: int,
    kind: str | StrEnum,
    category: str | StrEnum,
    as_of_date: datetime.date,
    value: Decimal,
    source: str | StrEnum,
    currency: str = "INR",
) -> None:
    stmt = sqlite_insert(BalanceSnapshot).values(
        manual_item_id=manual_item_id,
        kind=_enum_value(kind),
        category=_enum_value(category),
        as_of_date=as_of_date,
        value=value,
        source=_enum_value(source),
        currency=currency,
    )
    stmt = stmt.on_conflict_do_update(
        index_elements=["manual_item_id", "as_of_date"],
        index_where=BalanceSnapshot.manual_item_id.isnot(None),
        set_={
            "kind": _enum_value(kind),
            "category": _enum_value(category),
            "value": value,
            "source": _enum_value(source),
            "currency": currency,
        },
    )
    await session.execute(stmt)


async def emit_bank_snapshot(session: AsyncSession, upload) -> bool:
    from financial_dashboard.services.statements.bank import _parse_amount, _parse_date

    if not upload.closing_balance or not upload.statement_period_end:
        return False
    try:
        value = _parse_amount(upload.closing_balance)
        as_of_date = _parse_date(upload.statement_period_end)
    except Exception:
        return False

    await upsert_account_snapshot(
        session,
        account_id=upload.account_id,
        kind=SnapshotKind.asset,
        category=SnapshotCategory.bank_balance,
        as_of_date=as_of_date,
        value=value,
        source=SnapshotSource.bank_statement,
    )
    return True


async def emit_cc_snapshot(session: AsyncSession, upload: StatementUpload) -> bool:
    """Refresh the card liability snapshot of the account of ``upload``.

    Net worth reads the newest snapshot of the account. Thus only the active
    statement writes one, whichever statement of the account changed.

    Args:
        session: The session that holds ``upload``.
        upload: A card statement that the caller added or changed.

    Returns:
        True when the active statement wrote a snapshot.
    """
    await session.flush()
    return await refresh_cc_snapshot(session, upload.account_id)


async def refresh_cc_snapshot(session: AsyncSession, account_id: int) -> bool:
    """Write the card liability snapshot of the active statement of the account.

    The snapshot is dated by the load date of the active statement. A snapshot
    with a later date came from a statement that is not active, so it goes.
    An account without an active statement keeps its snapshots.

    A bank that sends no newer statement within NOTHING_DUE_AFTER_DAYS of
    the bill skipped a cycle, and the card has nothing due. Thus a bill with
    a balance also writes a zero snapshot on the first day after that
    window. A newer statement prunes it.

    Args:
        session: A session with the statement changes flushed.
        account_id: The card account to refresh.

    Returns:
        True when the active statement wrote a snapshot.
    """
    from financial_dashboard.db.enums import PaymentStatus
    from financial_dashboard.services.statements.cc import parse_cc_amount

    upload = await session.scalar(
        select(StatementUpload).where(
            StatementUpload.account_id == account_id,
            StatementUpload.is_active.is_(True),
        )
    )
    if upload is None:
        return False
    created_at = upload.created_at or datetime.datetime.now(datetime.UTC)
    await session.execute(
        delete(BalanceSnapshot).where(
            BalanceSnapshot.account_id == account_id,
            BalanceSnapshot.category == SnapshotCategory.cc_outstanding.value,
            BalanceSnapshot.as_of_date > created_at.date(),
        )
    )
    if not upload.total_amount_due:
        return False
    try:
        amount_due = parse_cc_amount(upload.total_amount_due)
    except Exception:
        return False

    paid_amount = upload.payment_paid_amount or Decimal("0.00")
    status_value = str(upload.payment_status) if upload.payment_status else None
    if status_value == PaymentStatus.PAID.value or amount_due <= 0:
        value = Decimal("0.00")
    else:
        value = max(amount_due - paid_amount, Decimal("0.00"))

    await upsert_account_snapshot(
        session,
        account_id=account_id,
        kind=SnapshotKind.liability,
        category=SnapshotCategory.cc_outstanding,
        as_of_date=created_at.date(),
        value=value,
        source=SnapshotSource.cc_statement,
    )
    if value > 0 and (zero_on := nothing_due_from(upload)) is not None:
        await upsert_account_snapshot(
            session,
            account_id=account_id,
            kind=SnapshotKind.liability,
            category=SnapshotCategory.cc_outstanding,
            as_of_date=zero_on,
            value=Decimal("0.00"),
            source=SnapshotSource.cc_statement,
        )
    return True
