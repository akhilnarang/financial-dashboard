"""Dashboard regression tests for credit-card outstanding grouping."""

import datetime
from decimal import Decimal
from types import SimpleNamespace
from typing import Any

import pytest
from sqlalchemy import select
from starlette.requests import Request

from financial_dashboard.core.templating import get_templates
from financial_dashboard.db import Account, StatementUpload
from financial_dashboard.web import dashboard as dashboard_module


class CapturingTemplates:
    def __init__(self):
        self.context: dict[str, Any] | None = None

    def TemplateResponse(self, request, template_name, context):
        self.context = context
        return SimpleNamespace(
            request=request, template_name=template_name, context=context
        )


def _request() -> Request:
    return Request(
        {
            "type": "http",
            "method": "GET",
            "path": "/",
            "headers": [],
            "app": SimpleNamespace(state=SimpleNamespace()),
        }
    )


def _captured_context(templates: CapturingTemplates) -> dict[str, Any]:
    assert templates.context is not None
    return templates.context


def _days_ago(days: int) -> datetime.datetime:
    return datetime.datetime.now() - datetime.timedelta(days=days)


def _due_in(days: int) -> str:
    return (datetime.date.today() + datetime.timedelta(days=days)).strftime("%d/%m/%Y")


@pytest.mark.anyio
async def test_cc_outstanding_shows_the_current_bill_of_each_card(session, monkeypatch):
    """Each card shows its current bill: the latest statement with a real due
    date. A newer locked upload or a newer due-less row does not hide it. A
    bill with no newer statement for over 32 days shows nothing due."""
    templates = CapturingTemplates()
    monkeypatch.setattr(dashboard_module, "templates", templates)

    labels = [
        "Current CC",
        "No Payment Required CC",
        "Skipped Cycle CC",
        "Zero Due Only CC",
    ]
    accounts = [
        Account(bank="hdfc", label=label, type="credit_card", active=True)
        for label in labels
    ]
    session.add_all(accounts)
    await session.flush()
    current, npr, skipped, zero_only = (a.id for a in accounts)

    def _upload(account_id, created_days_ago, **fields) -> StatementUpload:
        return StatementUpload(
            account_id=account_id,
            bank="hdfc",
            filename="",
            file_path="",
            created_at=_days_ago(created_days_ago),
            **fields,
        )

    session.add_all(
        [
            _upload(
                current,
                10,
                status="parsed",
                due_date=_due_in(10),
                total_amount_due="1,000.00",
                payment_status="unpaid",
            ),
            _upload(current, 1, status="password_required"),
            _upload(
                npr,
                5,
                status="parsed",
                due_date=_due_in(15),
                total_amount_due="500.00",
                payment_status="unpaid",
            ),
            _upload(
                npr,
                0,
                status="parsed",
                due_date="NO PAYMENT REQUIRED",
                total_amount_due="0.00",
            ),
            _upload(
                skipped,
                40,
                status="parsed",
                due_date=_due_in(-20),
                total_amount_due="2,000.00",
                payment_status="late",
            ),
            _upload(
                zero_only,
                3,
                status="parsed",
                due_date="NO PAYMENT REQUIRED",
                total_amount_due="0.00",
            ),
        ]
    )
    await session.commit()

    await dashboard_module.dashboard(_request(), session)

    cc_outstanding = _captured_context(templates)["cc_outstanding"]
    skipped_since = (datetime.date.today() - datetime.timedelta(days=40)).strftime(
        "%d %b %Y"
    )
    assert [
        (row["account"].label, row["outstanding"], row["note"])
        for row in cc_outstanding["outstanding_rows"]
    ] == [
        ("Current CC", Decimal("1000.00"), None),
        ("No Payment Required CC", Decimal("500.00"), None),
        ("Skipped Cycle CC", Decimal("0"), f"No statement since {skipped_since}"),
        ("Zero Due Only CC", Decimal("0"), "No payment due"),
    ]
    assert cc_outstanding["summary"]["grand_total"] == Decimal("1500.00")
    assert cc_outstanding["summary"]["cards_with_outstanding"] == 2

    # With no balance on any listed card, the header says so.
    for upload in (await session.execute(select(StatementUpload))).scalars():
        if upload.account_id in (current, npr):
            await session.delete(upload)
    await session.commit()
    await dashboard_module.dashboard(_request(), session)
    html = (
        get_templates()
        .get_template("dashboard.html")
        .render(**_captured_context(templates), request=_request())
    )
    assert "No card has a balance due." in html
    assert "cards paid." not in html
