"""Rule HTML routes."""

import logging
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, Form, Query, Request as FastAPIRequest
from fastapi.responses import HTMLResponse, RedirectResponse, Response
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from financial_dashboard.core.deps import get_session
from financial_dashboard.core.templating import get_templates
from financial_dashboard.db import (
    EmailKind,
    EmailSource,
    FetchRule,
)
from bank_email_parser import SUPPORTED_BANKS

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("telegram").setLevel(logging.WARNING)
logger = logging.getLogger(__name__)

templates = get_templates()
router = APIRouter()

EMAIL_KIND_LABELS = {
    EmailKind.TRANSACTION: "Transaction",
    EmailKind.CC_STATEMENT: "Card statement",
    EmailKind.BANK_STATEMENT: "Bank statement",
    EmailKind.CAS_STATEMENT: "CAS statement",
    EmailKind.STATEMENT: "Any statement (old)",
}

# FastAPI reads an empty form value as absent, so "auto" stands for NULL.
EmailKindForm = Annotated[EmailKind | Literal["auto"] | None, Form()]


@router.get("/rules", response_class=HTMLResponse)
async def rule_list(
    request: FastAPIRequest,
    bank: Annotated[str | None, Query(description="Filter by bank")] = None,
    source_id: Annotated[
        str | None, Query(description="Filter by email source ID")
    ] = None,
    enabled: Annotated[
        str | None, Query(description="Filter by enabled status: true or false")
    ] = None,
    session: AsyncSession = Depends(get_session),
) -> HTMLResponse:
    """Show the fetch rules with optional filters.

    Args:
        request: The incoming request.
        bank: Keep only the rules of this bank.
        source_id: Keep only the rules of this email source. The route ignores a value
            that is not a number.
        enabled: The text ``true`` keeps enabled rules. The text ``false`` keeps
            disabled rules.
        session: The database session of the request.

    Returns:
        The rules page.
    """
    stmt = select(FetchRule)
    if bank:
        stmt = stmt.where(FetchRule.bank == bank)
    if source_id:
        try:
            stmt = stmt.where(FetchRule.source_id == int(source_id))
        except ValueError:
            pass
    if enabled == "true":
        stmt = stmt.where(FetchRule.enabled.is_(True))
    elif enabled == "false":
        stmt = stmt.where(FetchRule.enabled.is_(False))
    stmt = stmt.order_by(FetchRule.id)
    rules = (await session.execute(stmt)).scalars().all()

    bank_result = await session.execute(select(FetchRule.bank).distinct())
    banks = sorted([row[0] for row in bank_result.all() if row[0]])

    source_result = await session.execute(
        select(EmailSource).where(EmailSource.active.is_(True)).order_by(EmailSource.id)
    )
    sources = source_result.scalars().all()

    filters = {"bank": bank, "source_id": source_id, "enabled": enabled}

    return templates.TemplateResponse(
        request,
        "rules.html",
        {
            "active_page": "rules",
            "rules": rules,
            "sources": sources,
            "banks": banks,
            "supported_banks": SUPPORTED_BANKS,
            "email_kind_labels": EMAIL_KIND_LABELS,
            "filters": filters,
        },
    )


@router.post("/rules")
async def rule_create(
    request: FastAPIRequest,
    bank: str = Form(...),
    sender: str = Form(""),
    subject: str = Form(""),
    folder: str = Form(""),
    source_id: int = Form(None),
    provider: str = Form(""),
    email_kind: EmailKindForm = None,
    session: AsyncSession = Depends(get_session),
) -> RedirectResponse:
    """Create a fetch rule from the form.

    The rule takes its provider from the email source when a source is given.

    Args:
        request: The incoming request.
        bank: The bank that the rule fetches emails for.
        sender: Keep only emails from this sender. Empty means any sender.
        subject: Keep only emails with this subject text. Empty means any subject.
        folder: The mailbox folder to search. Empty means the default folder.
        source_id: The ID of the email source that the rule reads.
        provider: The mail provider. The route uses it only when no source is given.
        email_kind: The kind of email that the rule fetches. ``auto`` lets the pipeline
            detect the kind.
        session: The database session of the request.

    Returns:
        A redirect to the rules page.
    """
    resolved_provider = provider.strip()
    if source_id:
        source = await session.get(EmailSource, source_id)
        if source:
            resolved_provider = source.provider

    rule = FetchRule(
        provider=resolved_provider or "gmail",
        source_id=source_id if source_id else None,
        bank=bank.strip(),
        sender=sender.strip() or None,
        subject=subject.strip() or None,
        folder=folder.strip() or None,
        email_kind=None if email_kind == "auto" else email_kind,
    )
    session.add(rule)
    await session.commit()

    return RedirectResponse(url="/rules", status_code=303)


@router.get("/rules/{rule_id}/edit", response_class=HTMLResponse)
async def rule_edit_form(
    request: FastAPIRequest,
    rule_id: int,
    session: AsyncSession = Depends(get_session),
) -> Response:
    """Show the edit form of one fetch rule.

    Args:
        request: The incoming request.
        rule_id: The ID of the rule.
        session: The database session of the request.

    Returns:
        The edit page. A redirect to the rules page when the rule does not exist.
    """
    rule = await session.get(FetchRule, rule_id)
    if not rule:
        return RedirectResponse(url="/rules", status_code=303)

    source_result = await session.execute(
        select(EmailSource).where(EmailSource.active.is_(True)).order_by(EmailSource.id)
    )
    sources = source_result.scalars().all()

    return templates.TemplateResponse(
        request,
        "rule_edit.html",
        {
            "active_page": "rules",
            "rule": rule,
            "sources": sources,
            "supported_banks": SUPPORTED_BANKS,
            "email_kind_labels": EMAIL_KIND_LABELS,
        },
    )


@router.post("/rules/{rule_id}/edit")
async def rule_update(
    request: FastAPIRequest,
    rule_id: int,
    bank: str = Form(...),
    sender: str = Form(""),
    subject: str = Form(""),
    folder: str = Form(""),
    enabled: bool = Form(False),
    source_id: int = Form(None),
    provider: str = Form(""),
    email_kind: EmailKindForm = None,
    session: AsyncSession = Depends(get_session),
) -> RedirectResponse:
    """Save the edit form of one fetch rule.

    The rule takes its provider from the email source when a source is given.

    Args:
        request: The incoming request.
        rule_id: The ID of the rule.
        bank: The bank that the rule fetches emails for.
        sender: Keep only emails from this sender. Empty means any sender.
        subject: Keep only emails with this subject text. Empty means any subject.
        folder: The mailbox folder to search. Empty means the default folder.
        enabled: Tells if the poll uses the rule.
        source_id: The ID of the email source that the rule reads.
        provider: The mail provider. The route uses it only when no source is given.
        email_kind: The kind of email that the rule fetches. ``auto`` lets the pipeline
            detect the kind. No value keeps the stored kind.
        session: The database session of the request.

    Returns:
        A redirect to the rules page.
    """
    rule = await session.get(FetchRule, rule_id)
    if not rule:
        return RedirectResponse(url="/rules", status_code=303)

    resolved_provider = provider.strip()
    if source_id:
        source = await session.get(EmailSource, source_id)
        if source:
            resolved_provider = source.provider

    rule.provider = resolved_provider or rule.provider
    rule.source_id = source_id if source_id else None
    rule.bank = bank.strip()
    rule.sender = sender.strip() or None
    rule.subject = subject.strip() or None
    rule.folder = folder.strip() or None
    rule.enabled = enabled
    if email_kind is not None:
        rule.email_kind = None if email_kind == "auto" else email_kind
    await session.commit()

    return RedirectResponse(url="/rules", status_code=303)


@router.post("/rules/{rule_id}/delete")
async def rule_delete(
    rule_id: int,
    session: AsyncSession = Depends(get_session),
) -> RedirectResponse:
    """Delete one fetch rule.

    Args:
        rule_id: The ID of the rule.
        session: The database session of the request.

    Returns:
        A redirect to the rules page.
    """
    rule = await session.get(FetchRule, rule_id)
    if rule:
        await session.delete(rule)
        await session.commit()

    return RedirectResponse(url="/rules", status_code=303)


@router.post("/rules/{rule_id}/toggle")
async def rule_toggle(
    rule_id: int,
    session: AsyncSession = Depends(get_session),
) -> RedirectResponse:
    """Enable a disabled fetch rule, or disable an enabled one.

    Args:
        rule_id: The ID of the rule.
        session: The database session of the request.

    Returns:
        A redirect to the rules page.
    """
    rule = await session.get(FetchRule, rule_id)
    if rule:
        rule.enabled = not rule.enabled
        await session.commit()

    return RedirectResponse(url="/rules", status_code=303)
