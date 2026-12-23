"""JSON endpoints for financial accounts and their cards."""

from typing import Annotated, cast

from fastapi import APIRouter, Path, Query, Response
from sqlalchemy.exc import IntegrityError

from financial_dashboard.core.deps import AsyncSessionDep
from financial_dashboard.core.routing import SecretBodyRoute
from financial_dashboard.db import Account
from financial_dashboard.exceptions import (
    ConflictException,
    NotFoundException,
    UnprocessableEntityException,
)
from financial_dashboard.schemas import accounts as account_schemas
from financial_dashboard.schemas.common import DatabaseId
from financial_dashboard.services.account_reads import (
    get_account_detail,
    list_accounts,
)
from financial_dashboard.services.account_writes import (
    AccountChanges,
    CardChanges,
    add_card,
    create_account,
    delete_account,
    delete_card,
    update_account,
    update_card,
)

MAX_PASSWORD_LENGTH = 256

# The account PATCH takes a statement password.
router = APIRouter(route_class=SecretBodyRoute)


@router.get("/accounts")
async def accounts_list(
    session: AsyncSessionDep,
    limit: Annotated[int, Query(ge=1, le=100)] = 50,
    offset: Annotated[int, Query(ge=0, le=1_000_000)] = 0,
    bank: Annotated[str | None, Query(min_length=1, max_length=64)] = None,
    account_type: Annotated[str | None, Query(min_length=1, max_length=64)] = None,
    active: bool | None = None,
) -> account_schemas.AccountListResponse:
    """List a bounded page of accounts with redacted card identifiers.

    Args:
        session: The database session of the request.
        limit: The maximum number of rows in the page.
        offset: The number of rows to skip before the page starts.
        bank: Keep only the accounts of this bank. The match ignores case.
        account_type: Keep only the accounts of this type.
        active: Keep only active accounts when true, only inactive accounts when false.

    Returns:
        One page of accounts.
    """
    return await list_accounts(
        session,
        limit=limit,
        offset=offset,
        bank=bank,
        account_type=account_type,
        active=active,
    )


@router.get("/accounts/{account_id}")
async def account_detail(
    account_id: Annotated[DatabaseId, Path()],
    session: AsyncSessionDep,
) -> account_schemas.AccountDetailResponse:
    """Return one account with balances, cards, and related-row counts.

    Args:
        account_id: The ID of the account.
        session: The database session of the request.

    Returns:
        The account. The route answers 404 when the account does not exist.
    """
    if account := await get_account_detail(session, account_id):
        return account

    raise NotFoundException(detail="Account not found")


@router.post("/accounts", status_code=201)
async def account_create(
    payload: account_schemas.AccountCreate,
    response: Response,
    session: AsyncSessionDep,
) -> account_schemas.AccountDetailResponse:
    """Create an account, as the web form does.

    A credit card account with a number gets a primary card. Orphan
    transactions of the bank are linked to the new account.

    Args:
        payload: The bank, label, type and account number.
        response: The outgoing response. The route sets its cache headers.
        session: The database session of the request.

    Returns:
        The new account.
    """
    response.headers["Cache-Control"] = "no-store"
    account = await create_account(
        session,
        bank=payload.bank,
        label=payload.label,
        account_type=payload.type,
        account_number=payload.account_number,
    )
    return await _detail(session, account.id)


@router.patch("/accounts/{account_id}")
async def account_update(
    account_id: Annotated[DatabaseId, Path()],
    payload: account_schemas.AccountUpdate,
    response: Response,
    session: AsyncSessionDep,
) -> account_schemas.AccountDetailResponse:
    """Change the fields that the request sends. Other fields stay.

    A new statement password is stored encrypted, and the statements of the
    account that wait for a password are retried.

    Args:
        account_id: The ID of the account.
        payload: The fields to change.
        response: The outgoing response. The route sets its cache headers.
        session: The database session of the request.

    Returns:
        The account after the change.

    Raises:
        NotFoundException: No account has the ID.
    """
    response.headers["Cache-Control"] = "no-store"
    account = await session.get(Account, account_id)
    if account is None:
        raise NotFoundException(detail="Account not found")
    changes = cast(AccountChanges, payload.model_dump(exclude_unset=True))
    if payload.statement_password is not None:
        password = payload.statement_password.get_secret_value()
        if len(password) > MAX_PASSWORD_LENGTH:
            raise UnprocessableEntityException(
                detail=f"statement_password must have at most {MAX_PASSWORD_LENGTH} characters"
            )
        changes["statement_password"] = password
    await update_account(session, account, changes)
    return await _detail(session, account_id)


@router.delete("/accounts/{account_id}")
async def account_delete(
    account_id: Annotated[DatabaseId, Path()],
    response: Response,
    session: AsyncSessionDep,
    dry_run: Annotated[bool, Query()] = True,
) -> account_schemas.AccountDeleteResponse:
    """Delete an account. Its transactions stay and lose the link.

    Args:
        account_id: The ID of the account.
        response: The outgoing response. The route sets its cache headers.
        session: The database session of the request.
        dry_run: Count only. Set false to delete.

    Returns:
        Whether the account is gone and how many rows point at it.

    Raises:
        NotFoundException: No account has the ID.
        ConflictException: The account has a statement or a balance snapshot.
    """
    response.headers["Cache-Control"] = "no-store"
    links = await delete_account(session, account_id, dry_run=dry_run)
    if links is None:
        raise NotFoundException(detail="Account not found")
    if not dry_run and links.blocks_delete:
        raise ConflictException(
            detail="The account has statements or balance snapshots"
        )
    return account_schemas.AccountDeleteResponse(
        dry_run=dry_run, deleted=not dry_run, **links._asdict()
    )


@router.post("/accounts/{account_id}/cards", status_code=201)
async def card_create(
    account_id: Annotated[DatabaseId, Path()],
    payload: account_schemas.CardCreate,
    response: Response,
    session: AsyncSessionDep,
) -> account_schemas.AccountDetailResponse:
    """Add a card to an account, as the web form does.

    Args:
        account_id: The ID of the account.
        payload: The card mask, label and flags.
        response: The outgoing response. The route sets its cache headers.
        session: The database session of the request.

    Returns:
        The account with its cards.

    Raises:
        NotFoundException: No account has the ID.
        ConflictException: The account already has a card with that mask.
    """
    response.headers["Cache-Control"] = "no-store"
    try:
        card = await add_card(
            session,
            account_id,
            card_mask=payload.card_mask,
            label=payload.label,
            is_primary=payload.is_primary,
            is_family=payload.is_family,
        )
    except IntegrityError as exc:
        await session.rollback()
        raise ConflictException(
            detail="The account already has a card with that mask"
        ) from exc
    if card is None:
        raise NotFoundException(detail="Account not found")
    return await _detail(session, account_id)


@router.patch("/accounts/{account_id}/cards/{card_id}")
async def card_update(
    account_id: Annotated[DatabaseId, Path()],
    card_id: Annotated[DatabaseId, Path()],
    payload: account_schemas.CardUpdate,
    response: Response,
    session: AsyncSessionDep,
) -> account_schemas.AccountDetailResponse:
    """Change the fields of one card that the request sends.

    Args:
        account_id: The ID of the account.
        card_id: The ID of the card.
        payload: The fields to change.
        response: The outgoing response. The route sets its cache headers.
        session: The database session of the request.

    Returns:
        The account with its cards.

    Raises:
        NotFoundException: The account has no card with the ID.
    """
    response.headers["Cache-Control"] = "no-store"
    changes = cast(CardChanges, payload.model_dump(exclude_unset=True))
    if await update_card(session, account_id, card_id, changes) is None:
        raise NotFoundException(detail="Card not found")
    return await _detail(session, account_id)


@router.delete("/accounts/{account_id}/cards/{card_id}")
async def card_delete(
    account_id: Annotated[DatabaseId, Path()],
    card_id: Annotated[DatabaseId, Path()],
    response: Response,
    session: AsyncSessionDep,
    dry_run: Annotated[bool, Query()] = True,
) -> account_schemas.RowDeleteResponse:
    """Delete one card. Its transactions stay and lose the link.

    Args:
        account_id: The ID of the account.
        card_id: The ID of the card.
        response: The outgoing response. The route sets its cache headers.
        session: The database session of the request.
        dry_run: Count only. Set false to delete.

    Returns:
        Whether the card is gone and how many transactions lose the link.

    Raises:
        NotFoundException: The account has no card with the ID.
    """
    response.headers["Cache-Control"] = "no-store"
    unlinked = await delete_card(session, account_id, card_id, dry_run=dry_run)
    if unlinked is None:
        raise NotFoundException(detail="Card not found")
    return account_schemas.RowDeleteResponse(
        dry_run=dry_run, deleted=not dry_run, unlinked_transactions=unlinked
    )


async def _detail(
    session: AsyncSessionDep, account_id: int
) -> account_schemas.AccountDetailResponse:
    """Read the account after a write.

    Args:
        session: The database session of the request.
        account_id: The ID of the account.

    Returns:
        The account with its cards, counts and balances.

    Raises:
        NotFoundException: The account is gone.
    """
    if account := await get_account_detail(session, account_id):
        return account
    raise NotFoundException(detail="Account not found")
