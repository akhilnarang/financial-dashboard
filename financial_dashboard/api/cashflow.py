"""Cashflow JSON endpoints.

Thin passthrough over ``services.cashflow.report``: the service owns every
number and the date-range normalization, so these routes only hand the query
string to it and return what it builds.
"""

from fastapi import APIRouter, Depends
from sqlalchemy.ext.asyncio import AsyncSession

from financial_dashboard.core.dates import DEFAULT_TREND_MONTHS
from financial_dashboard.core.deps import get_session
from financial_dashboard.schemas.cashflow import CashBridge, CashflowSummary, TrendPoint
from financial_dashboard.services.cashflow.bridge import cash_bridge
from financial_dashboard.services.cashflow.report import (
    MAX_TREND_MONTHS,
    cashflow_summary,
    cashflow_trend,
    resolve_range,
)

router = APIRouter()


@router.get("/cashflow/summary", response_model=CashflowSummary)
async def get_summary(
    date_from: str | None = None,
    date_to: str | None = None,
    session: AsyncSession = Depends(get_session),
) -> CashflowSummary:
    """Every cashflow figure for one inclusive ``transaction_date`` range.

    Both bounds are ISO ``YYYY-MM-DD`` and both are optional: a missing or
    unparseable bound is defaulted rather than rejected, so the response always
    describes a concrete range and echoes back the one it actually used. The
    range it echoes is authoritative — a caller that typed a bad bound should
    read its range from the response, not from what it sent.

    Args:
        date_from: The first day of the range, as ``YYYY-MM-DD``.
        date_to: The last day of the range, as ``YYYY-MM-DD``.
        session: The database session of the request.

    Returns:
        The cashflow figures and the range that they cover.
    """
    start, end = resolve_range(date_from, date_to)
    return await cashflow_summary(session, start, end)


@router.get("/cashflow/bridge", response_model=CashBridge)
async def get_bridge(
    date_from: str | None = None,
    date_to: str | None = None,
    session: AsyncSession = Depends(get_session),
) -> CashBridge:
    """Bank balance at the start of the range, the flows, and the balance at its end.

    The bounds resolve as for ``/cashflow/summary``. The flow terms are the
    summary's figures for the same range.

    Args:
        date_from: The first day of the range, as ``YYYY-MM-DD``.
        date_to: The last day of the range, as ``YYYY-MM-DD``.
        session: The database session of the request.

    Returns:
        The opening balance, the flow terms and the closing balance.
    """
    start, end = resolve_range(date_from, date_to)
    return await cash_bridge(session, await cashflow_summary(session, start, end))


@router.get("/cashflow/trend", response_model=list[TrendPoint])
async def get_trend(
    months: int = DEFAULT_TREND_MONTHS,
    session: AsyncSession = Depends(get_session),
) -> list[TrendPoint]:
    """Month-by-month income, expense and net-invested over a trailing window.

    The window ends with the current (partial) month and is pre-seeded, so a
    month with no transactions comes back as a zero point rather than as a gap:
    the series always has exactly ``months`` entries, oldest first.

    ``months`` is clamped to 1..``MAX_TREND_MONTHS`` rather than rejected, so an
    out-of-range widget value still renders a chart instead of a 422.

    Args:
        months: The number of months in the window.
        session: The database session of the request.

    Returns:
        One point per month, oldest first.
    """
    months = max(1, min(months, MAX_TREND_MONTHS))
    return await cashflow_trend(session, months)
