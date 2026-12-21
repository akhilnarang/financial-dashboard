"""Approximate INR values for foreign-currency rows.

The rates are the ECB reference rates from Frankfurter. Only the currency
code and the dates go out. A failed fetch leaves the rows without a value.
"""

import asyncio
import datetime
import logging
import time
from collections import defaultdict
from collections.abc import Iterable
from decimal import Decimal, InvalidOperation
from typing import NamedTuple

import httpx
from sqlalchemy import select, tuple_
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession

from financial_dashboard.core.dates import IST
from financial_dashboard.db.models import FxRate, Transaction

logger = logging.getLogger(__name__)

FRANKFURTER_URL = "https://api.frankfurter.dev/v1"
FETCH_TIMEOUT_SECONDS = 2.0
# After a failed fetch, do not ask again for this currency for this long.
FAILURE_COOLDOWN_SECONDS = 600.0
# A long holiday has no rate for some days. Look back this far for one.
LOOKBACK_DAYS = 7
# fx_rates.inr holds a rate below this.
MAX_RATE = Decimal("1e12")
# Frankfurter can still add the rate of a day this many days after it.
SETTLE_DAYS = 2
# Reuse a rate that can still change for this long before asking again.
RECENT_SECONDS = 900.0
# Tests swap in a mock transport. None sends real requests.
transport: httpx.AsyncBaseTransport | None = None
# The monotonic time of the last failed fetch of each currency.
failed_at: dict[str, float] = {}
# Rates that can still change, with the monotonic time of their fetch.
recent: dict[tuple[str, datetime.date], tuple[Decimal, float]] = {}


class DayRate(NamedTuple):
    """The rate for one day.

    Attributes:
        rate: The INR value of one unit.
        final: True when the rate cannot change, so it can be kept.
    """

    rate: Decimal
    final: bool


async def _fetch_rates(
    client: httpx.AsyncClient,
    currency: str,
    days: set[datetime.date],
) -> dict[datetime.date, DayRate]:
    """Fetch the INR rate of one currency for each day.

    A day without a published rate takes the last rate before it. That rate
    is final only when the day is old enough that no rate can still come.

    Args:
        client: The HTTP client.
        currency: The ISO currency code.
        days: The days to rate.

    Returns:
        The rate of each day that has one on or before it. Empty when the
        fetch fails.
    """
    start = min(days) - datetime.timedelta(days=LOOKBACK_DAYS)
    try:
        response = await client.get(
            f"{FRANKFURTER_URL}/{start.isoformat()}..{max(days).isoformat()}",
            params={"base": currency, "symbols": "INR"},
        )
        response.raise_for_status()
        published = sorted(
            (datetime.date.fromisoformat(day), Decimal(str(rates["INR"])))
            for day, rates in response.json()["rates"].items()
        )
        if not published or not all(
            rate.is_finite() and 0 < rate < MAX_RATE for _, rate in published
        ):
            raise ValueError("a rate is missing or out of range")
    except (
        httpx.HTTPError,
        ValueError,
        KeyError,
        TypeError,
        AttributeError,
        InvalidOperation,
    ) as exc:
        logger.warning("No %s rate from Frankfurter: %s", currency, exc)
        failed_at[currency] = time.monotonic()
        return {}
    settled = datetime.datetime.now(datetime.UTC).date() - datetime.timedelta(
        days=SETTLE_DAYS
    )
    rates = {}
    for day in days:
        oldest = day - datetime.timedelta(days=LOOKBACK_DAYS)
        before = [(seen, rate) for seen, rate in published if oldest <= seen <= day]
        if before:
            seen, rate = before[-1]
            rates[day] = DayRate(rate=rate, final=seen == day or day <= settled)
    return rates


async def _keep(session: AsyncSession, rows: list[dict[str, object]]) -> None:
    """Keep fetched rates in their own session.

    A failed write only logs, so the page still shows.

    Args:
        session: The request session. Only its engine is used.
        rows: The fx_rates rows to add.
    """
    try:
        async with AsyncSession(session.bind) as cache:
            await cache.execute(
                sqlite_insert(FxRate).values(rows).on_conflict_do_nothing()
            )
            await cache.commit()
    except SQLAlchemyError as exc:
        logger.warning("Could not keep FX rates: %s", exc)


async def inr_values(
    session: AsyncSession,
    transactions: Iterable[Transaction],
) -> dict[int, Decimal]:
    """Return the approximate INR value of each foreign-currency row.

    Args:
        session: The open database session. It only reads.
        transactions: The rows to value. INR rows get no value.

    Returns:
        The INR value of each row by its id, to the paisa. A row without a
        rate is left out.
    """
    # Frankfurter refuses a range that starts after today, so a future row
    # gets no value.
    today = datetime.datetime.now(IST).date()
    rows: dict[int, tuple[tuple[str, datetime.date], Decimal]] = {}
    for txn in transactions:
        currency = (txn.currency or "").strip().upper()
        day = txn.transaction_date
        if currency not in ("", "INR") and day is not None and day <= today:
            rows[txn.id] = ((currency, day), txn.amount)
    if not rows:
        return {}
    keys = {key for key, _ in rows.values()}
    rates: dict[tuple[str, datetime.date], Decimal] = {
        (row.currency, row.day): row.inr
        for row in await session.scalars(
            select(FxRate).where(tuple_(FxRate.currency, FxRate.day).in_(keys))
        )
    }
    missing: defaultdict[str, set[datetime.date]] = defaultdict(set)
    now = time.monotonic()
    for key in keys - rates.keys():
        if (seen := recent.get(key)) and now - seen[1] < RECENT_SECONDS:
            rates[key] = seen[0]
    for currency, day in keys - rates.keys():
        last_failure = failed_at.get(currency)
        if last_failure is None or now - last_failure >= FAILURE_COOLDOWN_SECONDS:
            missing[currency].add(day)
    if missing:
        async with httpx.AsyncClient(
            timeout=FETCH_TIMEOUT_SECONDS, transport=transport
        ) as http:
            fetched = await asyncio.gather(
                *(_fetch_rates(http, code, days) for code, days in missing.items())
            )
        new_rows: list[dict[str, object]] = []
        for currency, found in zip(missing, fetched, strict=True):
            for day, day_rate in found.items():
                rates[currency, day] = day_rate.rate
                if day_rate.final:
                    new_rows.append(
                        {"currency": currency, "day": day, "inr": day_rate.rate}
                    )
                else:
                    recent[currency, day] = (day_rate.rate, now)
        if new_rows:
            await _keep(session, new_rows)
    return {
        txn_id: (amount * rates[key]).quantize(Decimal("0.01"))
        for txn_id, (key, amount) in rows.items()
        if key in rates
    }
