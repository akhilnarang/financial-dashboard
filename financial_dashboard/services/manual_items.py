"""Manual asset and liability service."""

import datetime
from decimal import Decimal
from enum import StrEnum

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from financial_dashboard.db.enums import (
    ManualCategory,
    ManualKind,
    SnapshotCategory,
    SnapshotKind,
    SnapshotSource,
)
from financial_dashboard.db.models import BalanceSnapshot, ManualItem
from financial_dashboard.schemas.networth import ManualItemRead, ManualValueRead
from financial_dashboard.services.snapshots import upsert_manual_snapshot


def _value(value: str | StrEnum) -> str:
    return value.value if isinstance(value, StrEnum) else str(value)


def _snapshot_category(kind: str) -> str:
    return (
        SnapshotCategory.manual_asset.value
        if kind == ManualKind.asset.value
        else SnapshotCategory.manual_liability.value
    )


async def create_item(
    session: AsyncSession,
    *,
    name: str,
    kind: str | ManualKind,
    category: str | ManualCategory,
    value: Decimal,
    as_of_date: datetime.date,
    notes: str | None = None,
) -> ManualItem:
    """Create a manual asset or liability with its first value.

    Args:
        session: The database session. The caller commits.
        name: The display name of the item.
        kind: Whether the item is an asset or a liability.
        category: The category of the item.
        value: The value of the item on the given date.
        as_of_date: The date of the value.
        notes: Free text about the item, or None.

    Returns:
        The new active item. Its first snapshot is stored with it.
    """
    kind_value = _value(kind)
    item = ManualItem(
        name=name,
        kind=kind_value,
        category=_value(category),
        notes=notes or None,
        active=True,
    )
    session.add(item)
    await session.flush()
    await upsert_manual_snapshot(
        session,
        manual_item_id=item.id,
        kind=SnapshotKind(kind_value),
        category=_snapshot_category(kind_value),
        as_of_date=as_of_date,
        value=value,
        source=SnapshotSource.manual,
    )
    return item


async def update_value(
    session: AsyncSession,
    *,
    item_id: int,
    value: Decimal,
    as_of_date: datetime.date,
) -> ManualItem:
    """Record the value of a manual item on a date.

    A value for a date that already has a snapshot replaces that snapshot.

    Args:
        session: The database session. The caller commits.
        item_id: The id of the manual item.
        value: The value of the item on the given date.
        as_of_date: The date of the value.

    Returns:
        The manual item.

    Raises:
        ValueError: The item does not exist.
    """
    item = await session.get(ManualItem, item_id)
    if item is None:
        raise ValueError(f"Manual item {item_id} not found")
    await upsert_manual_snapshot(
        session,
        manual_item_id=item.id,
        kind=SnapshotKind(item.kind),
        category=_snapshot_category(item.kind),
        as_of_date=as_of_date,
        value=value,
        source=SnapshotSource.manual,
    )
    return item


async def edit_snapshot(
    session: AsyncSession,
    *,
    snapshot_id: int,
    value: Decimal,
    as_of_date: datetime.date,
) -> BalanceSnapshot:
    """Update a manual snapshot's value and date in place.

    Raises ValueError if the snapshot is missing/not manual, or if moving it to
    a new date would collide with another snapshot of the same item (the date is
    that item's natural key, so the move is rejected rather than overwriting).

    Args:
        session: The database session. The caller commits.
        snapshot_id: The id of the snapshot to change.
        value: The new value.
        as_of_date: The new date.

    Returns:
        The changed snapshot.
    """
    snapshot = await session.get(BalanceSnapshot, snapshot_id)
    if snapshot is None or snapshot.manual_item_id is None:
        raise ValueError(f"Manual snapshot {snapshot_id} not found")

    if as_of_date != snapshot.as_of_date:
        clash = (
            await session.execute(
                select(BalanceSnapshot.id).where(
                    BalanceSnapshot.manual_item_id == snapshot.manual_item_id,
                    BalanceSnapshot.as_of_date == as_of_date,
                    BalanceSnapshot.id != snapshot.id,
                )
            )
        ).first()
        if clash is not None:
            raise ValueError("An entry already exists for that date")

    snapshot.value = value
    snapshot.as_of_date = as_of_date
    await session.flush()
    return snapshot


async def delete_snapshot(session: AsyncSession, *, snapshot_id: int) -> None:
    """Delete one value entry of a manual item.

    Args:
        session: The database session. The caller commits.
        snapshot_id: The id of the snapshot to delete.

    Raises:
        ValueError: The snapshot does not exist or does not belong to a manual
            item.
    """
    snapshot = await session.get(BalanceSnapshot, snapshot_id)
    if snapshot is None or snapshot.manual_item_id is None:
        raise ValueError(f"Manual snapshot {snapshot_id} not found")

    await session.delete(snapshot)
    await session.flush()


async def deactivate(session: AsyncSession, *, item_id: int) -> bool:
    """Hide a manual item from the net worth without deleting its history.

    Args:
        session: The database session. The caller commits.
        item_id: The id of the manual item.

    Returns:
        True when the item is now inactive. False when it does not exist.
    """
    item = await session.get(ManualItem, item_id)
    if item is None:
        return False
    item.active = False
    await session.flush()
    return True


async def list_item_views(
    session: AsyncSession, item_id: int | None = None
) -> list[ManualItemRead]:
    """Read the manual items with their values, newest value first.

    Args:
        session: The database session.
        item_id: Read only this item. None reads every item.

    Returns:
        The active items first, then by name.
    """
    item_query = select(ManualItem).order_by(ManualItem.active.desc(), ManualItem.name)
    value_query = (
        select(BalanceSnapshot)
        .where(BalanceSnapshot.manual_item_id.is_not(None))
        .order_by(BalanceSnapshot.as_of_date.desc(), BalanceSnapshot.id.desc())
    )
    if item_id is not None:
        item_query = item_query.where(ManualItem.id == item_id)
        value_query = value_query.where(BalanceSnapshot.manual_item_id == item_id)
    values: dict[int, list[ManualValueRead]] = {}
    for snapshot in await session.scalars(value_query):
        values.setdefault(snapshot.manual_item_id or 0, []).append(
            ManualValueRead(
                snapshot_id=snapshot.id,
                as_of_date=snapshot.as_of_date,
                value=snapshot.value,
            )
        )
    return [
        ManualItemRead(
            id=item.id,
            name=item.name,
            kind=item.kind,
            category=item.category,
            notes=item.notes,
            active=item.active is not False,
            values=values.get(item.id, []),
        )
        for item in await session.scalars(item_query)
    ]


async def is_manual_snapshot(session: AsyncSession, snapshot_id: int) -> bool:
    """Tell if a snapshot is a value of a manual item.

    Args:
        session: The database session.
        snapshot_id: The ID of the snapshot.

    Returns:
        True when the snapshot exists and belongs to a manual item.
    """
    snapshot = await session.get(BalanceSnapshot, snapshot_id)
    return snapshot is not None and snapshot.manual_item_id is not None
