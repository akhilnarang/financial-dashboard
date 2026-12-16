"""Dashboard HTML routes."""

import logging
from datetime import date
from decimal import Decimal

from fastapi import APIRouter, Depends, Request as FastAPIRequest
from fastapi.responses import HTMLResponse
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from financial_dashboard.core.deps import get_session
from financial_dashboard.core.templating import get_templates
from financial_dashboard.db import (
    Account,
    Email,
    FetchRule,
    PaymentStatus,
    StatementUpload,
    Transaction,
)
from financial_dashboard.services.networth import current_networth
from financial_dashboard.db.active_statement import no_statement_since, parse_due_date
from financial_dashboard.services.statements.cc import parse_cc_amount

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("telegram").setLevel(logging.WARNING)
logger = logging.getLogger(__name__)

templates = get_templates()
router = APIRouter()


def _amount_due(upload: StatementUpload) -> Decimal | None:
    """Return a statement's parsed total due, or None when it has none."""
    if not upload.total_amount_due:
        return None
    try:
        return parse_cc_amount(upload.total_amount_due)
    except Exception:
        return None


@router.get("/", response_class=HTMLResponse)
async def dashboard(
    request: FastAPIRequest,
    session: AsyncSession = Depends(get_session),
) -> HTMLResponse:
    """Show the home page.

    The page shows the email and rule counts, the latest transactions, the net worth and
    the bill of each active credit card. Each card shows its current bill. The page
    splits the bills into paid and outstanding, and totals the outstanding amounts. An
    overpaid bill counts as zero in the total.

    Args:
        request: The incoming request.
        session: The database session of the request.

    Returns:
        The home page.
    """
    fetch_service = getattr(request.app.state, "fetch_service", None)
    today = date.today()

    total_emails = (await session.execute(select(func.count(Email.id)))).scalar() or 0
    active_rules = (
        await session.execute(
            select(func.count(FetchRule.id)).where(FetchRule.enabled.is_(True))
        )
    ).scalar() or 0

    result = await session.execute(
        select(Transaction)
        .order_by(
            Transaction.transaction_date.desc().nullslast(), Transaction.id.desc()
        )
        .limit(20)
    )
    transactions = result.scalars().all()

    credit_card_accounts = (
        (
            await session.execute(
                select(Account)
                .where(
                    Account.type == "credit_card",
                    Account.active.is_not(False),
                )
                .order_by(Account.label)
            )
        )
        .scalars()
        .all()
    )

    uploads = (
        (
            await session.execute(
                select(StatementUpload)
                .where(
                    StatementUpload.account_id.in_(
                        [account.id for account in credit_card_accounts]
                    ),
                    StatementUpload.total_amount_due.is_not(None),
                )
                .order_by(StatementUpload.created_at, StatementUpload.id)
            )
        )
        .scalars()
        .all()
    )
    # The current bill wins. A card with no dated bill shows its latest row.
    shown_bills = {upload.account_id: upload for upload in uploads}
    shown_bills |= {upload.account_id: upload for upload in uploads if upload.is_active}

    outstanding_rows: list[dict] = []
    paid_rows: list[dict] = []
    grand_total = Decimal(0)
    cards_with_outstanding = 0
    cards_paid = 0

    for account in credit_card_accounts:
        if (upload := shown_bills.get(account.id)) is None or (
            amount_due := _amount_due(upload)
        ) is None:
            continue

        payment_status = upload.payment_status
        paid_amount = upload.payment_paid_amount or Decimal(0)
        row: dict = {
            "account": account,
            "statement_url": f"/statements/{upload.id}",
            "amount_due": amount_due,
            "paid_amount": paid_amount if paid_amount else None,
            "outstanding": None,
            "due_date_display": None,
            "overdue": False,
            "status": "unpaid",
            "status_label": "unpaid",
            "note": None,
        }

        if not upload.is_active:
            row["note"] = "No payment due"
        elif (skipped_since := no_statement_since(upload, today)) is not None:
            row["note"] = f"No statement since {skipped_since:%d %b %Y}"
        if row["note"]:
            row["outstanding"] = Decimal(0)
            row["status"] = "nothing_due"
            row["status_label"] = "nothing due"
            outstanding_rows.append(row)
            continue

        if (parsed_due := parse_due_date(upload.due_date)) is not None:
            row["due_date_display"] = parsed_due.strftime("%d %b %Y")
            row["overdue"] = parsed_due < today and payment_status != PaymentStatus.PAID

        if payment_status == PaymentStatus.PAID or amount_due <= 0:
            cards_paid += 1
            row["status"] = "paid"
            row["status_label"] = "paid"
            row["paid_amount"] = paid_amount
            row["outstanding"] = Decimal(0)
            row["overdue"] = False
            paid_rows.append(row)
            continue

        # Why: clamp negative outstanding (overpayment credit balance) to 0 so it doesn't reduce the grand total.
        outstanding = max(amount_due - paid_amount, Decimal(0))
        # Why: column is stored as String, so loaded rows give back a str, not a PaymentStatus instance.
        status_value = (
            str(payment_status) if payment_status else PaymentStatus.UNPAID.value
        )
        row["status"] = status_value
        row["status_label"] = status_value.replace("_", " ")
        row["outstanding"] = outstanding
        outstanding_rows.append(row)
        if outstanding > 0:
            cards_with_outstanding += 1
            grand_total += outstanding

    cc_outstanding = {
        "outstanding_rows": outstanding_rows,
        "paid_rows": paid_rows,
        "summary": {
            "grand_total": grand_total,
            "cards_with_outstanding": cards_with_outstanding,
            "cards_paid": cards_paid,
            "has_any": bool(outstanding_rows or paid_rows),
        },
    }

    networth_summary = await current_networth(session, today=today)

    return templates.TemplateResponse(
        request,
        "dashboard.html",
        {
            "active_page": "dashboard",
            "networth_summary": networth_summary,
            "poll_status": (
                fetch_service.get_poll_status()
                if fetch_service
                else {
                    "state": "idle",
                    "started_at": None,
                    "finished_at": None,
                    "last_stats": None,
                    "last_error": None,
                    "progress": None,
                }
            ),
            "ops_stats": {
                "total_emails": total_emails,
                "active_rules": active_rules,
            },
            "transactions": transactions,
            "cc_outstanding": cc_outstanding,
        },
    )
