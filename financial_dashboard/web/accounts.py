"""Account HTML routes."""

import logging
from typing import Annotated

from fastapi import APIRouter, Depends, Form, Query, Request as FastAPIRequest
from fastapi.responses import HTMLResponse, RedirectResponse, Response
from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from financial_dashboard.config import get_fernet
from financial_dashboard.core.deps import get_session
from financial_dashboard.core.templating import get_templates
from financial_dashboard.db import (
    Account,
    Card,
    Transaction,
)
from bank_email_parser import SUPPORTED_BANKS
from financial_dashboard.services.accounts import (
    auto_link_account,
    ensure_default_primary_card,
    retry_password_required_statements as accounts_retry_password_required_statements,
)
from financial_dashboard.services.statements.shared import decrypt_statement_password

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("telegram").setLevel(logging.WARNING)
logger = logging.getLogger(__name__)

templates = get_templates()
router = APIRouter()


@router.get("/accounts", response_class=HTMLResponse)
async def account_list(
    request: FastAPIRequest,
    bank: Annotated[str | None, Query(description="Filter by bank name")] = None,
    type: Annotated[
        str | None,
        Query(
            description="Filter by account type: bank_account, credit_card, debit_card"
        ),
    ] = None,
    active: Annotated[
        str | None, Query(description="Filter by active status: true or false")
    ] = None,
    session: AsyncSession = Depends(get_session),
) -> HTMLResponse:
    """Show the accounts page with optional filters.

    Args:
        request: The incoming request.
        bank: Keep only the accounts of this bank. The match is exact.
        type: Keep only the accounts of this type.
        active: The text ``true`` keeps active accounts. The text ``false`` keeps
            inactive accounts.
        session: The database session of the request.

    Returns:
        The accounts page.
    """
    stmt = select(Account)
    if bank:
        stmt = stmt.where(Account.bank == bank)
    if type:
        stmt = stmt.where(Account.type == type)
    if active == "true":
        stmt = stmt.where(Account.active.is_(True))
    elif active == "false":
        stmt = stmt.where(Account.active.is_(False))
    stmt = stmt.order_by(Account.id)
    accounts = (await session.execute(stmt)).scalars().all()

    acct_banks = await session.execute(select(Account.bank).distinct())
    txn_banks = await session.execute(select(Transaction.bank).distinct())
    all_banks = {row[0] for row in acct_banks.all() if row[0]} | {
        row[0] for row in txn_banks.all() if row[0]
    }
    if not all_banks:
        all_banks = {b.upper() for b in SUPPORTED_BANKS}
    banks = sorted(all_banks)

    filters = {"bank": bank, "type": type, "active": active}

    return templates.TemplateResponse(
        request,
        "accounts.html",
        {
            "active_page": "accounts",
            "accounts": accounts,
            "banks": banks,
            "filters": filters,
        },
    )


@router.post("/accounts")
async def account_create(
    request: FastAPIRequest,
    bank: str = Form(...),
    label: str = Form(...),
    type: str = Form(...),
    account_number: str = Form(""),
    session: AsyncSession = Depends(get_session),
) -> RedirectResponse:
    """Create an account from the form.

    The route also gives a credit-card account a default primary card from its account
    number, and links existing transactions that match the new account.

    Args:
        request: The incoming request.
        bank: The bank name.
        label: The display name of the account.
        type: The account type.
        account_number: The account number or its mask. Empty means unknown.
        session: The database session of the request.

    Returns:
        A redirect to the accounts page.
    """
    account = Account(
        bank=bank.strip(),
        label=label.strip(),
        type=type,
        account_number=account_number.strip() or None,
    )
    session.add(account)
    await session.commit()
    await session.refresh(account)
    if await ensure_default_primary_card(session, account):
        await session.commit()
    await auto_link_account(session, account)

    return RedirectResponse(url="/accounts", status_code=303)


@router.get("/accounts/{account_id}/edit", response_class=HTMLResponse)
async def account_edit_form(
    request: FastAPIRequest,
    account_id: int,
    session: AsyncSession = Depends(get_session),
) -> Response:
    """Show the edit form of one account.

    The form shows the saved statement password in clear text.

    Args:
        request: The incoming request.
        account_id: The ID of the account.
        session: The database session of the request.

    Returns:
        The edit page. A redirect to the accounts page when the account does not exist.
    """
    account = await session.get(Account, account_id)
    if not account:
        return RedirectResponse(url="/accounts", status_code=303)

    acct_bank_result = await session.execute(select(Account.bank).distinct())
    txn_bank_result = await session.execute(select(Transaction.bank).distinct())
    bank_set = {row[0] for row in acct_bank_result.all() if row[0]} | {
        row[0] for row in txn_bank_result.all() if row[0]
    }
    if account.bank:
        bank_set.add(account.bank)
    banks = sorted(bank_set)

    # Decrypt statement password for display
    statement_password_plain = decrypt_statement_password(account) or ""

    return templates.TemplateResponse(
        request,
        "account_edit.html",
        {
            "active_page": "accounts",
            "account": account,
            "banks": banks,
            "statement_password_plain": statement_password_plain,
        },
    )


@router.post("/accounts/{account_id}/edit")
async def account_update(
    request: FastAPIRequest,
    account_id: int,
    bank: str = Form(...),
    label: str = Form(...),
    type: str = Form(...),
    account_number: str = Form(""),
    statement_password: str = Form(""),
    statement_password_hint: str = Form(""),
    session: AsyncSession = Depends(get_session),
) -> RedirectResponse:
    """Save the edit form of one account.

    The route stores a new statement password encrypted. An empty password field clears
    the saved password. With a new password, the route also retries the statements of
    the account that wait for a password.

    Args:
        request: The incoming request.
        account_id: The ID of the account.
        bank: The bank name.
        label: The display name of the account.
        type: The account type.
        account_number: The account number or its mask. Empty means unknown.
        statement_password: The password of the statement PDFs.
        statement_password_hint: A hint that helps the user recall the password.
        session: The database session of the request.

    Returns:
        A redirect to the accounts page.
    """
    account = await session.get(Account, account_id)
    if not account:
        return RedirectResponse(url="/accounts", status_code=303)

    account.bank = bank.strip()
    account.label = label.strip()
    account.type = type
    account.account_number = account_number.strip() or None
    account.statement_password_hint = statement_password_hint.strip() or None

    if statement_password.strip():
        account.statement_password = (
            get_fernet().encrypt(statement_password.strip().encode()).decode()
        )
    elif not statement_password:
        account.statement_password = None

    await session.commit()
    await session.refresh(account)
    if await ensure_default_primary_card(session, account):
        await session.commit()
    await auto_link_account(session, account)

    # Automatically retry password-required statements when password is provided
    if statement_password.strip():
        try:
            retry_result = await accounts_retry_password_required_statements(
                session, account_id, statement_password.strip()
            )
            total_retried = retry_result["cc_retried"] + retry_result["bank_retried"]
            if total_retried > 0:
                logger.info(
                    "Automatically retried %d password-required statements for account %d",
                    total_retried,
                    account_id,
                )
        except Exception as e:
            logger.warning(
                "Failed to automatically retry password-required statements for account %d: %s",
                account_id,
                e,
            )

    return RedirectResponse(url="/accounts", status_code=303)


@router.post("/accounts/{account_id}/delete")
async def account_delete(
    account_id: int,
    session: AsyncSession = Depends(get_session),
) -> RedirectResponse:
    """Delete one account.

    The transactions of the account stay. They lose their link to the account.

    Args:
        account_id: The ID of the account.
        session: The database session of the request.

    Returns:
        A redirect to the accounts page.
    """
    account = await session.get(Account, account_id)
    if account:
        await session.execute(
            update(Transaction)
            .where(Transaction.account_id == account_id)
            .values(account_id=None)
        )
        await session.delete(account)
        await session.commit()

    return RedirectResponse(url="/accounts", status_code=303)


@router.post("/accounts/{account_id}/cards")
async def card_add(
    account_id: int,
    card_mask: str = Form(...),
    label: str = Form(""),
    is_primary: str = Form(""),
    is_family: str = Form(""),
    session: AsyncSession = Depends(get_session),
) -> RedirectResponse:
    """Add a card to an account.

    Args:
        account_id: The ID of the account.
        card_mask: The masked card number.
        label: The name of the card holder or card. Empty means ``self``.
        is_primary: The text ``1`` marks the card as the primary card.
        is_family: The text ``1`` marks the card as a family member's card.
        session: The database session of the request.

    Returns:
        A redirect to the edit page of the account.
    """
    account = await session.get(Account, account_id)
    if not account:
        return RedirectResponse(url="/accounts", status_code=303)
    card = Card(
        account_id=account_id,
        card_mask=card_mask.strip(),
        label=label.strip() or "self",
        is_primary=is_primary == "1",
        is_family=is_family == "1",
        active=True,
    )
    session.add(card)
    await session.commit()
    return RedirectResponse(url=f"/accounts/{account_id}/edit", status_code=303)


@router.post("/accounts/{account_id}/cards/{card_id}/edit")
async def card_edit(
    account_id: int,
    card_id: int,
    label: str = Form(...),
    is_primary: str = Form(""),
    is_family: str = Form(""),
    session: AsyncSession = Depends(get_session),
) -> RedirectResponse:
    """Change the label and the flags of one card.

    The route changes nothing when the card does not belong to the account.

    Args:
        account_id: The ID of the account.
        card_id: The ID of the card.
        label: The new label. A blank label keeps the old one.
        is_primary: The text ``1`` marks the card as the primary card.
        is_family: The text ``1`` marks the card as a family member's card.
        session: The database session of the request.

    Returns:
        A redirect to the edit page of the account.
    """
    card = await session.get(Card, card_id)
    if card and card.account_id == account_id:
        card.label = label.strip() or card.label
        card.is_primary = is_primary == "1"
        card.is_family = is_family == "1"
        await session.commit()
    return RedirectResponse(url=f"/accounts/{account_id}/edit", status_code=303)


@router.post("/accounts/{account_id}/cards/{card_id}/delete")
async def card_delete(
    account_id: int,
    card_id: int,
    session: AsyncSession = Depends(get_session),
) -> RedirectResponse:
    """Delete one card.

    The transactions of the card stay. They lose their link to the card. The route
    changes nothing when the card does not belong to the account.

    Args:
        account_id: The ID of the account.
        card_id: The ID of the card.
        session: The database session of the request.

    Returns:
        A redirect to the edit page of the account.
    """
    card = await session.get(Card, card_id)
    if card and card.account_id == account_id:
        await session.execute(
            update(Transaction)
            .where(Transaction.card_id == card_id)
            .values(card_id=None)
        )
        await session.delete(card)
        await session.commit()
    return RedirectResponse(url=f"/accounts/{account_id}/edit", status_code=303)
