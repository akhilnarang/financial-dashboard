"""Net-worth JSON endpoints."""

from typing import Annotated

from fastapi import APIRouter, Depends, Path, Query, Response
from sqlalchemy.ext.asyncio import AsyncSession

from financial_dashboard.core.deps import AsyncSessionDep, get_session
from financial_dashboard.exceptions import ConflictException, NotFoundException
from financial_dashboard.schemas.common import DatabaseId
from financial_dashboard.schemas.networth import (
    ManualItemCreate,
    ManualItemRead,
    ManualValueDeleteResponse,
    ManualValueWrite,
    NetWorthSummary,
    TrendPoint,
)
from financial_dashboard.services import manual_items
from financial_dashboard.services.networth import current_networth, monthly_trend

router = APIRouter()


@router.get("/networth/summary", response_model=NetWorthSummary)
async def get_summary(session: AsyncSession = Depends(get_session)) -> NetWorthSummary:
    """Return the current net worth with its assets and liabilities.

    Args:
        session: The database session of the request.

    Returns:
        The net-worth summary from the latest balance snapshots.
    """
    return await current_networth(session)


@router.get("/networth/trend", response_model=list[TrendPoint])
async def get_trend(session: AsyncSession = Depends(get_session)) -> list[TrendPoint]:
    """Return the net worth at the end of each month.

    Args:
        session: The database session of the request.

    Returns:
        One point per month, oldest first.
    """
    return await monthly_trend(session)


@router.get("/networth/manual")
async def manual_item_list(session: AsyncSessionDep) -> list[ManualItemRead]:
    """List the manual assets and liabilities with their values.

    Args:
        session: The database session of the request.

    Returns:
        The active items first, each with its values newest first.
    """
    return await manual_items.list_item_views(session)


@router.post("/networth/manual", status_code=201)
async def manual_item_create(
    payload: ManualItemCreate, response: Response, session: AsyncSessionDep
) -> ManualItemRead:
    """Create a manual asset or liability with its first value, as the form does.

    Args:
        payload: The name, kind, category, notes and first value.
        response: The outgoing response. The route sets its cache headers.
        session: The database session of the request.

    Returns:
        The new item.
    """
    response.headers["Cache-Control"] = "no-store"
    item = await manual_items.create_item(
        session,
        name=payload.name,
        kind=payload.kind,
        category=payload.category,
        value=payload.value,
        as_of_date=payload.as_of_date,
        notes=payload.notes,
    )
    await session.commit()
    return await _item(session, item.id)


@router.post("/networth/manual/{item_id}/values")
async def manual_value_record(
    item_id: Annotated[DatabaseId, Path()],
    payload: ManualValueWrite,
    response: Response,
    session: AsyncSessionDep,
) -> ManualItemRead:
    """Record the value of an item on a date. It replaces a value on that date.

    Args:
        item_id: The ID of the item.
        payload: The value and its date.
        response: The outgoing response. The route sets its cache headers.
        session: The database session of the request.

    Returns:
        The item with its values.

    Raises:
        NotFoundException: No item has the ID.
    """
    response.headers["Cache-Control"] = "no-store"
    try:
        await manual_items.update_value(
            session, item_id=item_id, value=payload.value, as_of_date=payload.as_of_date
        )
    except ValueError as exc:
        raise NotFoundException(detail="Manual item not found") from exc
    await session.commit()
    return await _item(session, item_id)


@router.post("/networth/manual/{item_id}/deactivate")
async def manual_item_deactivate(
    item_id: Annotated[DatabaseId, Path()],
    response: Response,
    session: AsyncSessionDep,
) -> ManualItemRead:
    """Hide an item from the net worth. Its values stay.

    Args:
        item_id: The ID of the item.
        response: The outgoing response. The route sets its cache headers.
        session: The database session of the request.

    Returns:
        The inactive item.

    Raises:
        NotFoundException: No item has the ID.
    """
    response.headers["Cache-Control"] = "no-store"
    if not await manual_items.deactivate(session, item_id=item_id):
        raise NotFoundException(detail="Manual item not found")
    await session.commit()
    return await _item(session, item_id)


@router.put("/networth/manual/values/{snapshot_id}")
async def manual_value_edit(
    snapshot_id: Annotated[DatabaseId, Path()],
    payload: ManualValueWrite,
    response: Response,
    session: AsyncSessionDep,
) -> ManualItemRead:
    """Change the value and the date of one recorded value.

    Args:
        snapshot_id: The ID of the value, from ``values[].snapshot_id``.
        payload: The new value and date.
        response: The outgoing response. The route sets its cache headers.
        session: The database session of the request.

    Returns:
        The item with its values.

    Raises:
        NotFoundException: No manual value has the ID.
        ConflictException: The item already has a value on the new date.
    """
    response.headers["Cache-Control"] = "no-store"
    if not await manual_items.is_manual_snapshot(session, snapshot_id):
        raise NotFoundException(detail="Manual value not found")
    try:
        snapshot = await manual_items.edit_snapshot(
            session,
            snapshot_id=snapshot_id,
            value=payload.value,
            as_of_date=payload.as_of_date,
        )
    except ValueError as exc:
        await session.rollback()
        raise ConflictException(detail=str(exc)) from exc
    item_id = snapshot.manual_item_id or 0
    await session.commit()
    return await _item(session, item_id)


@router.delete("/networth/manual/values/{snapshot_id}")
async def manual_value_delete(
    snapshot_id: Annotated[DatabaseId, Path()],
    response: Response,
    session: AsyncSessionDep,
    dry_run: Annotated[bool, Query()] = True,
) -> ManualValueDeleteResponse:
    """Delete one recorded value.

    Args:
        snapshot_id: The ID of the value.
        response: The outgoing response. The route sets its cache headers.
        session: The database session of the request.
        dry_run: Check only. Set false to delete.

    Returns:
        Whether the value is gone.

    Raises:
        NotFoundException: No manual value has the ID.
    """
    response.headers["Cache-Control"] = "no-store"
    if not await manual_items.is_manual_snapshot(session, snapshot_id):
        raise NotFoundException(detail="Manual value not found")
    if not dry_run:
        await manual_items.delete_snapshot(session, snapshot_id=snapshot_id)
        await session.commit()
    return ManualValueDeleteResponse(dry_run=dry_run, deleted=not dry_run)


async def _item(session: AsyncSessionDep, item_id: int) -> ManualItemRead:
    """Read one item after a write.

    Args:
        session: The database session of the request.
        item_id: The ID of the item.

    Returns:
        The item with its values.

    Raises:
        NotFoundException: The item is gone.
    """
    items = await manual_items.list_item_views(session, item_id)
    if not items:
        raise NotFoundException(detail="Manual item not found")
    return items[0]
