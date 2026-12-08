"""Net-worth aggregation over balance snapshots."""

import datetime
from collections import defaultdict
from decimal import Decimal

from sqlalchemy import or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from financial_dashboard.core.dates import month_end
from financial_dashboard.db.active_statement import nothing_due_from, parse_due_date
from financial_dashboard.db.enums import SnapshotCategory, SnapshotKind
from financial_dashboard.db.models import (
    Account,
    BalanceSnapshot,
    CasUpload,
    ManualItem,
    SnapshotHolding,
    StatementUpload,
)
from financial_dashboard.schemas.networth import (
    CategoryGroup,
    HoldingBreakdown,
    NetWorthSummary,
    SourceBalance,
    TrendPoint,
)

STALE_DAYS = {
    SnapshotCategory.bank_balance.value: 45,
    SnapshotCategory.cc_outstanding.value: 35,
    SnapshotCategory.investment.value: 90,
    SnapshotCategory.manual_asset.value: 180,
    SnapshotCategory.manual_liability.value: 180,
}


def _source_key(snapshot: BalanceSnapshot) -> tuple:
    if snapshot.account_id is not None:
        return ("acct", snapshot.account_id, snapshot.category)
    if snapshot.portfolio_key is not None:
        return ("inv", snapshot.portfolio_key, snapshot.category)
    return ("man", snapshot.manual_item_id)


def _latest_per_source(
    snapshots: list[BalanceSnapshot], as_of: datetime.date
) -> list[BalanceSnapshot]:
    best: dict[tuple, BalanceSnapshot] = {}
    for snapshot in snapshots:
        if snapshot.as_of_date > as_of:
            continue
        key = _source_key(snapshot)
        current = best.get(key)
        if current is None or (snapshot.as_of_date, snapshot.id) > (
            current.as_of_date,
            current.id,
        ):
            best[key] = snapshot
    return list(best.values())


async def _card_nothing_due_from(
    session: AsyncSession, snapshots: list[BalanceSnapshot]
) -> dict[int, datetime.date]:
    """Map each card liability snapshot to the day its bill stops being due.

    A card snapshot is dated by the load date of its statement. The bank
    skipped a cycle when no newer statement came within the window of that
    bill, so the card has nothing due from the returned day on.

    Args:
        session: Open session.
        snapshots: The snapshots that the caller reads.

    Returns:
        Per snapshot id, the first day with nothing due. A snapshot without
        a statement of that load date is absent.
    """
    cards = [
        s
        for s in snapshots
        if s.category == SnapshotCategory.cc_outstanding.value
        and s.account_id is not None
    ]
    if not cards:
        return {}
    by_load_date: dict[tuple[int, datetime.date], datetime.date] = {}
    for upload in await session.scalars(
        select(StatementUpload)
        .where(StatementUpload.account_id.in_({s.account_id for s in cards}))
        .order_by(StatementUpload.is_active, StatementUpload.id)
    ):
        # A statement without a due date wrote no snapshot.
        if (
            upload.created_at is not None
            and parse_due_date(upload.due_date) is not None
            and (zero_on := nothing_due_from(upload))
        ):
            by_load_date[(upload.account_id, upload.created_at.date())] = zero_on
    return {
        s.id: zero_on
        for s in cards
        if (zero_on := by_load_date.get((s.account_id, s.as_of_date))) is not None
    }


def _value_on(
    snapshot: BalanceSnapshot,
    day: datetime.date,
    nothing_due: dict[int, datetime.date],
) -> Decimal:
    """Return the value of a snapshot on ``day``. A skipped card cycle is 0."""
    if (zero_on := nothing_due.get(snapshot.id)) is not None and day >= zero_on:
        return Decimal("0.00")
    return Decimal(snapshot.value)


def _label(snapshot: BalanceSnapshot) -> str:
    if snapshot.account is not None:
        return snapshot.account.label
    if snapshot.manual_item is not None:
        return snapshot.manual_item.name
    if snapshot.cas_upload is not None:
        return snapshot.cas_upload.investor_name or snapshot.portfolio_key or "CAS"
    return snapshot.portfolio_key or "Snapshot"


async def current_networth(
    session: AsyncSession, *, today: datetime.date | None = None
) -> NetWorthSummary:
    """Compute the net worth as of a date.

    Take the latest snapshot of each source on or before the date, and add the
    assets and subtract the liabilities. Snapshots of inactive accounts and
    inactive manual items do not count.

    Args:
        session: The database session to read from.
        today: The date to compute for. None means the system date.

    Returns:
        The totals of assets and liabilities, the net worth, and the lines
        that make them up.
    """
    as_of = today or datetime.date.today()
    snapshots = (
        (
            await session.execute(
                select(BalanceSnapshot)
                .outerjoin(Account, BalanceSnapshot.account_id == Account.id)
                .outerjoin(CasUpload, BalanceSnapshot.cas_upload_id == CasUpload.id)
                .outerjoin(ManualItem, BalanceSnapshot.manual_item_id == ManualItem.id)
                .where(
                    or_(
                        BalanceSnapshot.account_id.is_(None),
                        Account.active.is_not(False),
                    ),
                    or_(
                        BalanceSnapshot.manual_item_id.is_(None),
                        ManualItem.active.is_not(False),
                    ),
                )
                .order_by(BalanceSnapshot.as_of_date, BalanceSnapshot.id)
            )
        )
        .unique()
        .scalars()
        .all()
    )

    current = _latest_per_source(list(snapshots), as_of)
    nothing_due = await _card_nothing_due_from(session, current)
    total_assets = Decimal("0.00")
    total_liabilities = Decimal("0.00")
    grouped: dict[tuple[str, str], list[SourceBalance]] = defaultdict(list)
    investment_snapshot_ids: list[int] = []

    for snapshot in current:
        if snapshot.currency != "INR":
            continue
        value = _value_on(snapshot, as_of, nothing_due)
        if snapshot.kind == SnapshotKind.asset.value:
            total_assets += value
        elif snapshot.kind == SnapshotKind.liability.value:
            total_liabilities += value

        stale = (as_of - snapshot.as_of_date).days > STALE_DAYS.get(
            snapshot.category, 9999
        )
        row = SourceBalance(
            label=_label(snapshot),
            category=snapshot.category,
            kind=snapshot.kind,
            value=value,
            as_of_date=snapshot.as_of_date,
            stale=stale,
            unreconciled=(
                snapshot.cas_upload is not None and not snapshot.cas_upload.portfolio_ok
            ),
        )
        grouped[(snapshot.category, snapshot.kind)].append(row)
        if snapshot.category == SnapshotCategory.investment.value:
            investment_snapshot_ids.append(snapshot.id)

    groups: list[CategoryGroup] = []
    for category, kind in sorted(grouped):
        rows = grouped[(category, kind)]
        groups.append(
            CategoryGroup(
                category=category,
                kind=kind,
                total=sum((row.value for row in rows), Decimal("0.00")),
                rows=sorted(
                    rows,
                    key=lambda row: row.label.lower(),
                ),
            )
        )

    investment_breakdown: list[HoldingBreakdown] = []
    if investment_snapshot_ids:
        holdings = (
            (
                await session.execute(
                    select(SnapshotHolding).where(
                        SnapshotHolding.snapshot_id.in_(investment_snapshot_ids)
                    )
                )
            )
            .scalars()
            .all()
        )
        breakdown_totals: dict[tuple[str, str], Decimal] = defaultdict(
            lambda: Decimal("0.00")
        )
        for holding in holdings:
            breakdown_totals[(holding.asset_class, holding.label)] += Decimal(
                holding.value
            )
        investment_breakdown = [
            HoldingBreakdown(asset_class=asset_class, label=label, value=value)
            for (asset_class, label), value in sorted(breakdown_totals.items())
        ]

    return NetWorthSummary(
        net_worth=total_assets - total_liabilities,
        total_assets=total_assets,
        total_liabilities=total_liabilities,
        groups=groups,
        investment_breakdown=investment_breakdown,
        has_stale=any(row.stale for group in groups for row in group.rows),
        as_of=as_of,
    )


async def monthly_trend(
    session: AsyncSession, *, today: datetime.date | None = None
) -> list[TrendPoint]:
    """Month-end net-worth spine from the earliest snapshot to the current month.

    The series is **intentionally uncapped**: it spans the full history from the
    earliest (non-excluded) snapshot's month through the current month, with one
    forward-filled point per calendar month. Net-worth snapshots grow at most
    monthly (bank/CAS statements are monthly), so the series is bounded by the
    user's real history, not unbounded growth, and an operator sees complete
    long-term growth rather than a silently truncated window.

    A cap is deliberately NOT applied here: the ``/api/networth/trend`` route
    exposes no ``months`` parameter, so capping would be a breaking change that
    drops the earliest points without the caller opting in. ``DEFAULT_TREND_MONTHS``
    exists only for clients that want a trailing window; the server returns the
    whole history and leaves windowing to the caller.

    Args:
        session: The database session to read from.
        today: The date to use as today. None means the system date.

    Returns:
        One point per calendar month with the net worth at the month end,
        oldest first.
    """
    as_of_today = today or datetime.date.today()

    snapshots = list(
        (
            (
                await session.execute(
                    select(BalanceSnapshot)
                    .outerjoin(Account, BalanceSnapshot.account_id == Account.id)
                    .outerjoin(
                        ManualItem, BalanceSnapshot.manual_item_id == ManualItem.id
                    )
                    .where(
                        or_(
                            BalanceSnapshot.account_id.is_(None),
                            Account.active.is_not(False),
                        ),
                        or_(
                            BalanceSnapshot.manual_item_id.is_(None),
                            ManualItem.active.is_not(False),
                        ),
                    )
                    .order_by(BalanceSnapshot.as_of_date, BalanceSnapshot.id)
                )
            )
            .scalars()
            .all()
        )
    )

    if not snapshots:
        return []
    # Earliest from the filtered set, not the global table — otherwise
    # snapshots that belong only to deactivated accounts produce phantom
    # leading zero months.
    earliest = snapshots[0].as_of_date
    # Future-only snapshots (e.g. a manual item dated next year) would
    # otherwise produce a single misleading zero-valued point at the
    # current month. Treat that as "no history yet".
    if earliest > as_of_today:
        return []

    # Single-pass bucketing: snapshots are sorted by (as_of_date, id) ASC, so
    # we walk a pointer forward through the list and maintain `best` per source
    # across month boundaries — last write wins per key, matching the
    # `_latest_per_source` semantics but O(snapshots + months) instead of
    # O(snapshots * months).
    nothing_due = await _card_nothing_due_from(session, snapshots)
    best: dict[tuple, BalanceSnapshot] = {}
    snap_idx = 0
    points: list[TrendPoint] = []
    year, month = earliest.year, earliest.month
    while True:
        last_day = month_end(datetime.date(year, month, 1))
        cutoff = min(last_day, as_of_today)
        while snap_idx < len(snapshots) and snapshots[snap_idx].as_of_date <= cutoff:
            snapshot = snapshots[snap_idx]
            best[_source_key(snapshot)] = snapshot
            snap_idx += 1
        assets = Decimal("0.00")
        liabilities = Decimal("0.00")
        for snapshot in best.values():
            if snapshot.currency != "INR":
                continue
            value = _value_on(snapshot, cutoff, nothing_due)
            if snapshot.kind == SnapshotKind.asset.value:
                assets += value
            elif snapshot.kind == SnapshotKind.liability.value:
                liabilities += value
        points.append(
            TrendPoint(month=cutoff.strftime("%Y-%m"), value=assets - liabilities)
        )
        if last_day >= as_of_today:
            break
        if month == 12:
            year += 1
            month = 1
        else:
            month += 1
    return points
