"""Approximate INR values for foreign-currency rows.

The rates are the ECB reference rates from Frankfurter. Only the currency
code and the dates go out. A failed fetch leaves the rows without a value.
"""

import asyncio
import datetime
import logging
from collections import defaultdict
from collections.abc import Iterable
from decimal import Decimal

import httpx
from sqlalchemy import select, tuple_
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.ext.asyncio import AsyncSession

from financial_dashboard.db.models import FxRate, Transaction

logger = logging.getLogger(__name__)

FRANKFURTER_URL = "https://api.frankfurter.dev/v1"
FETCH_TIMEOUT_SECONDS = 5.0
# A long holiday has no rate for some days. Look back this far for one.
LOOKBACK_DAYS = 7
# Tests swap in a mock transport. None sends real requests.
transport: httpx.AsyncBaseTransport | None = None


async def _fetch_rates(
    client: httpx.AsyncClient,
    currency: str,
    days: set[datetime.date],
) -> dict[datetime.date, Decimal]:
    """Fetch the INR rate of one currency for each day.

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
    except (httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
        logger.warning("No %s rate from Frankfurter: %s", currency, exc)
        return {}
    rates = {}
    for day in days:
        before = [rate for published_day, rate in published if published_day <= day]
        if before:
            rates[day] = before[-1]
    return rates


async def inr_values(
    session: AsyncSession,
    transactions: Iterable[Transaction],
) -> dict[int, Decimal]:
    """Return the approximate INR value of each foreign-currency row.

    Args:
        session: The open database session. It keeps the fetched past rates.
        transactions: The rows to value. INR rows get no value.

    Returns:
        The INR value of each row by its id, to the paisa. A row without a
        rate is left out.
    """
    rows: dict[int, tuple[tuple[str, datetime.date], Decimal]] = {}
    for txn in transactions:
        currency = (txn.currency or "").strip().upper()
        if currency not in ("", "INR") and txn.transaction_date is not None:
            rows[txn.id] = ((currency, txn.transaction_date), txn.amount)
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
    for currency, day in keys - rates.keys():
        missing[currency].add(day)
    if missing:
        async with httpx.AsyncClient(
            timeout=FETCH_TIMEOUT_SECONDS, transport=transport
        ) as http:
            fetched = await asyncio.gather(
                *(_fetch_rates(http, code, days) for code, days in missing.items())
            )
        today = datetime.date.today()
        new_rows = []
        for currency, found in zip(missing, fetched, strict=True):
            for day, rate in found.items():
                rates[currency, day] = rate
                if day < today:
                    new_rows.append({"currency": currency, "day": day, "inr": rate})
        if new_rows:
            await session.execute(
                sqlite_insert(FxRate).values(new_rows).on_conflict_do_nothing()
            )
            await session.commit()
    return {
        txn_id: (amount * rates[key]).quantize(Decimal("0.01"))
        for txn_id, (key, amount) in rows.items()
        if key in rates
    }
