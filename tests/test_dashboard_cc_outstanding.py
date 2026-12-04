"""Dashboard regression tests for credit-card outstanding grouping."""

import datetime
from decimal import Decimal
from types import SimpleNamespace
from typing import Any

import pytest
from starlette.requests import Request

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


@pytest.mark.anyio
async def test_cc_outstanding_groups_zero_due_and_skips_locked_uploads(
    session, monkeypatch
):
    """Zero-due statements read as paid. A newer password-locked upload does
    not hide the statement before it."""
    templates = CapturingTemplates()
    monkeypatch.setattr(dashboard_module, "templates", templates)

    no_due_account = Account(
        bank="hdfc",
        label="No Due CC",
        type="credit_card",
        active=True,
    )
    no_payment_required_account = Account(
        bank="sbi",
        label="No Payment Required CC",
        type="credit_card",
        active=True,
    )
    locked_account = Account(
        bank="axis",
        label="Locked Upload CC",
        type="credit_card",
        active=True,
    )
    session.add_all([no_due_account, no_payment_required_account, locked_account])
    await session.flush()
    session.add_all(
        [
            StatementUpload(
                account_id=no_due_account.id,
                bank="hdfc",
                filename="",
                file_path="",
                status="parsed",
                due_date=None,
                total_amount_due="0.00",
                payment_status=None,
            ),
            StatementUpload(
                account_id=no_payment_required_account.id,
                bank="sbi",
                filename="",
                file_path="",
                status="parsed",
                due_date="NO PAYMENT REQUIRED",
                total_amount_due="0.00",
                payment_status="unpaid",
            ),
            StatementUpload(
                account_id=locked_account.id,
                bank="axis",
                filename="",
                file_path="",
                status="parsed",
                due_date="15/11/2026",
                total_amount_due="1,000.00",
                payment_status="unpaid",
                created_at=datetime.datetime(2026, 10, 25),
            ),
            StatementUpload(
                account_id=locked_account.id,
                bank="axis",
                filename="",
                file_path="",
                status="password_required",
                created_at=datetime.datetime(2026, 11, 25),
            ),
        ]
    )
    await session.commit()

    await dashboard_module.dashboard(_request(), session)

    cc_outstanding = _captured_context(templates)["cc_outstanding"]
    assert [
        (row["account"].label, row["outstanding"])
        for row in cc_outstanding["outstanding_rows"]
    ] == [("Locked Upload CC", Decimal("1000.00"))]
    assert [row["account"].label for row in cc_outstanding["paid_rows"]] == [
        "No Due CC",
        "No Payment Required CC",
    ]
    assert cc_outstanding["summary"]["cards_paid"] == 2
    assert cc_outstanding["summary"]["cards_with_outstanding"] == 1
