import datetime
import html
import re
from decimal import Decimal
from urllib.parse import parse_qs, urlsplit

import httpx
import pytest

from financial_dashboard.db import Account, Transaction
from financial_dashboard.web.transactions import _date_presets

pytestmark = pytest.mark.anyio


def _totals_card(page: str) -> str:
    match = re.search(
        r'<section aria-label="Filtered transaction totals".*?</section>',
        page,
        flags=re.DOTALL,
    )
    assert match is not None
    return match.group(0)


def _summary_total(summary: str, key: str) -> str:
    match = re.search(
        rf'<dd[^>]+data-total="{re.escape(key)}"[^>]*>(.*?)</dd>',
        summary,
        flags=re.DOTALL,
    )
    assert match is not None
    return "".join(html.unescape(re.sub(r"<[^>]+>", "", match.group(1))).split())


async def test_filtered_transaction_totals_cover_all_pages(client, session):
    account = Account(
        bank="synthetic-bank",
        type="credit_card",
        label="Synthetic card",
        active=True,
    )
    session.add(account)
    await session.flush()
    session.add_all(
        [
            Transaction(
                account_id=account.id,
                bank=account.bank,
                email_type="synthetic_alert",
                direction="debit",
                amount=Decimal("1.00"),
                currency="INR",
                transaction_date=datetime.date(2030, 4, 10),
            )
            for _ in range(51)
        ]
        + [
            Transaction(
                account_id=account.id,
                bank=account.bank,
                email_type="synthetic_alert",
                direction="credit",
                amount=Decimal("5.00"),
                counterparty="Synthetic Travel Shop",
                currency="INR",
                transaction_date=datetime.date(2030, 4, 11),
            ),
            Transaction(
                account_id=account.id,
                bank=account.bank,
                email_type="synthetic_alert",
                direction="credit",
                amount=Decimal("10.00"),
                currency="EUR",
                transaction_date=datetime.date(2030, 4, 12),
            ),
            Transaction(
                account_id=account.id,
                bank=account.bank,
                email_type="synthetic_alert",
                direction="debit",
                amount=Decimal("2.00"),
                currency=" eur ",
                transaction_date=datetime.date(2030, 4, 13),
            ),
            Transaction(
                account_id=account.id,
                bank=account.bank,
                email_type="synthetic_alert",
                direction="debit",
                amount=Decimal("7.00"),
                currency="INR",
                transaction_date=datetime.date(2030, 4, 14),
                voided=True,
            ),
            Transaction(
                account_id=account.id,
                bank=account.bank,
                email_type="synthetic_alert",
                direction="debit",
                amount=Decimal("999.00"),
                currency="INR",
                transaction_date=datetime.date(2030, 5, 1),
            ),
        ]
    )
    await session.commit()

    response = await client.get(
        "/transactions",
        params={
            "account_id": account.id,
            "date_from": "2030-04-01",
            "date_to": "2030-04-30",
        },
    )

    assert response.status_code == 200
    summary = _totals_card(response.text)
    assert _summary_total(summary, "credits") == "+₹5.00"
    assert _summary_total(summary, "debits") == "−₹51.00"
    assert _summary_total(summary, "net") == "−₹46.00"
    assert "2 foreign-currency rows not counted." in summary
    # The voided row stays listed and labelled, but no total counts it.
    assert "55 results" in response.text
    assert "Showing 1&ndash;50 of 55" in response.text
    assert "Voided" in response.text
    assert "999.00" not in summary

    # Rows in one other currency sum in that currency.
    euro = await client.get(
        "/transactions",
        params={
            "account_id": account.id,
            "date_from": "2030-04-01",
            "date_to": "2030-04-30",
            "currency": "EUR",
        },
    )
    euro_summary = _totals_card(euro.text)
    assert _summary_total(euro_summary, "credits") == "+EUR10.00"
    assert _summary_total(euro_summary, "debits") == "−EUR2.00"
    assert _summary_total(euro_summary, "net") == "+EUR8.00"
    assert "not counted" not in euro_summary

    searched = await client.get(
        "/transactions",
        params={
            "account_id": account.id,
            "date_from": "2030-04-01",
            "date_to": "2030-04-30",
            "counterparty_search": "TRAVEL",
        },
    )
    searched_summary = _totals_card(searched.text)
    assert _summary_total(searched_summary, "credits") == "+₹5.00"
    assert _summary_total(searched_summary, "debits") == "−₹0.00"
    assert "1 result" in searched.text


async def test_foreign_rows_show_an_approximate_inr_value(client, session, monkeypatch):
    from financial_dashboard.core.dates import IST
    from financial_dashboard.services import fx_rates

    requests = []
    today = datetime.datetime.now(IST).date()
    yesterday = (today - datetime.timedelta(days=1)).isoformat()

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if request.url.params["base"] != "SGD":
            return httpx.Response(404)
        rates = {"2026-11-13": {"INR": 70.5}, yesterday: {"INR": 70.5}}
        return httpx.Response(200, json={"rates": rates})

    monkeypatch.setattr(fx_rates, "transport", httpx.MockTransport(handler))
    account = Account(bank="synthetic-bank", type="credit_card", label="Card")
    session.add(account)
    await session.flush()
    session.add_all(
        [
            Transaction(
                account_id=account.id,
                bank=account.bank,
                email_type="synthetic_alert",
                direction=direction,
                amount=amount,
                currency=currency,
                transaction_date=day,
            )
            for direction, amount, currency, day in (
                ("debit", Decimal("4.00"), "SGD", datetime.date(2026, 11, 13)),
                # A Sunday has no rate and takes the rate of the Friday.
                ("credit", Decimal("2.00"), "sgd", datetime.date(2026, 11, 15)),
                ("debit", Decimal("3.00"), "EUR", datetime.date(2026, 11, 13)),
                ("debit", Decimal("5.00"), "INR", datetime.date(2026, 11, 13)),
                # Today's rate can still change, so only memory keeps it.
                ("debit", Decimal("1.00"), "SGD", today),
            )
        ]
    )
    await session.commit()

    for _ in range(2):
        response = await client.get("/transactions", params={"account_id": account.id})
        assert response.status_code == 200
        assert response.text.count("&asymp; ₹") == 3
        assert "&asymp; ₹282.00" in response.text
        assert "&asymp; ₹141.00" in response.text

    # The totals add the rows that have a rate, and count the row without one.
    summary = _totals_card(response.text)
    assert _summary_total(summary, "credits") == "≈+₹141.00"
    assert _summary_total(summary, "debits") == "≈−₹357.50"
    assert _summary_total(summary, "net") == "≈−₹216.50"
    assert "Approximate. 3 foreign-currency rows" in summary
    assert "1 foreign-currency row not counted." in summary

    # The second page load takes the kept rates, and does not ask again for a
    # currency that just failed.
    assert sorted(r.url.params["base"] for r in requests) == ["EUR", "SGD"]


async def test_overflowing_query_day_redirects_to_month_end(client):
    response = await client.get(
        "/transactions?account_id=30&date_from=2026-04-01&date_to=2026-04-31",
        follow_redirects=False,
    )

    assert response.status_code == 307
    location = response.headers["location"]
    query = parse_qs(urlsplit(location).query)
    assert query["account_id"] == ["30"]
    assert query["date_from"] == ["2026-04-01"]
    assert query["date_to"] == ["2026-04-30"]

    corrected = await client.get(location)
    assert corrected.status_code == 200
    assert 'value="30-04-2026"' in corrected.text


async def test_unrecoverable_query_date_returns_validation_error(client):
    response = await client.get("/transactions?date_from=2026-13-01")

    assert response.status_code == 422


async def test_date_presets_preserve_active_non_date_filters(client):
    response = await client.get(
        "/transactions",
        params={
            "bank": "synthetic-bank",
            "account_id": "30",
            "direction": "debit",
            "counterparty": "",
            "scope": "bank",
            "sort": "amount",
            "order": "asc",
            "date_from": "2020-01-01",
            "date_to": "2020-01-31",
        },
    )

    assert response.status_code == 200
    preset = re.search(
        r'<a href="([^"]+)" class="date-preset[^>]*>Current month</a>',
        response.text,
    )
    assert preset is not None
    href = html.unescape(preset.group(1))
    query = parse_qs(urlsplit(href).query, keep_blank_values=True)
    assert query["bank"] == ["synthetic-bank"]
    assert query["account_id"] == ["30"]
    assert query["direction"] == ["debit"]
    assert query["counterparty"] == [""]
    assert query["scope"] == ["bank"]
    assert query["sort"] == ["amount"]
    assert query["order"] == ["asc"]
    assert query["date_from"] != ["2020-01-01"]
    assert query["date_to"] != ["2020-01-31"]


async def test_financial_year_presets_use_april_to_march():
    presets = {
        item["label"]: item for item in _date_presets(datetime.date(2026, 7, 21))
    }

    assert presets["Current financial year"] == {
        "label": "Current financial year",
        "date_from": "2026-04-01",
        "date_to": "2027-03-31",
    }
    assert presets["Previous financial year"] == {
        "label": "Previous financial year",
        "date_from": "2025-04-01",
        "date_to": "2026-03-31",
    }
    assert presets["Previous month"]["date_from"] == "2026-06-01"
    assert presets["Previous month"]["date_to"] == "2026-06-30"
