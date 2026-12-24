"""Create, change and delete accounts and their cards.

The web forms, the JSON API and the MCP server call these functions, so each
path has the same side effects: a default primary card, the link of orphan
transactions, and the retry of statements that wait for a password.
"""

import logging
from typing import Literal, NamedTuple, TypedDict, cast

from sqlalchemy import CursorResult, delete, func, or_, select, update
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import InstrumentedAttribute

from financial_dashboard.config import get_fernet
from financial_dashboard.db import (
    Account,
    BalanceSnapshot,
    BankStatementUpload,
    Card,
    StatementUpload,
    Transaction,
)
from financial_dashboard.services.accounts import (
    auto_link_account,
    ensure_default_primary_card,
    retry_password_required_statements,
)

logger = logging.getLogger(__name__)


class AccountChanges(TypedDict, total=False):
    """The account fields to set. A missing key keeps the stored value.

    ``statement_password`` is the plain password. None clears it.
    """

    bank: str
    label: str
    type: str
    account_number: str | None
    statement_password: str | None
    statement_password_hint: str | None


class AccountLinks(NamedTuple):
    """The rows that point at an account.

    Attributes:
        unlinked_transactions: The transactions of the account or of its
            cards. A delete keeps them and removes the link.
        statements: The card statements of the account.
        bank_statements: The bank statements of the account.
        balance_snapshots: The balance snapshots of the account.
    """

    unlinked_transactions: int
    statements: int
    bank_statements: int
    balance_snapshots: int

    @property
    def blocks_delete(self) -> bool:
        """Tell if the account must stay.

        Returns:
            True when a statement or a balance snapshot points at the account.
        """
        return bool(self.statements or self.bank_statements or self.balance_snapshots)


class CardChanges(TypedDict, total=False):
    """The card fields to set. A missing key keeps the stored value."""

    label: str
    is_primary: bool
    is_family: bool


async def create_account(
    session: AsyncSession,
    *,
    bank: str,
    label: str,
    account_type: str,
    account_number: str | None,
) -> Account:
    """Create an account, seed its primary card and link its orphan rows.

    Args:
        session: The database session. The function commits it.
        bank: The bank name.
        label: The display name of the account.
        account_type: The account type, such as ``credit_card``.
        account_number: The account number or its mask, or None.

    Returns:
        The new account.
    """
    account = Account(
        bank=bank.strip(),
        label=label.strip(),
        type=account_type,
        account_number=(account_number or "").strip() or None,
    )
    session.add(account)
    await session.commit()
    await session.refresh(account)
    await _after_account_write(session, account)
    return account


async def update_account(
    session: AsyncSession, account: Account, changes: AccountChanges
) -> None:
    """Set the given fields of an account. A new password retries its statements.

    An empty or null password clears it. A password of only spaces keeps it.

    Args:
        session: The database session. The function commits it.
        account: The account to change.
        changes: The fields to set.
    """
    for field in ("bank", "label", "type"):
        if field in changes:
            setattr(account, field, str(changes[field]).strip())
    for field in ("account_number", "statement_password_hint"):
        if field in changes:
            setattr(account, field, (changes[field] or "").strip() or None)
    raw = changes.get("statement_password")
    password = (raw or "").strip() or None
    if "statement_password" in changes and (password or not raw):
        account.statement_password = (
            get_fernet().encrypt(password.encode()).decode() if password else None
        )
    await session.commit()
    await session.refresh(account)
    await _after_account_write(session, account)
    if password:
        await _retry_waiting_statements(session, account.id, password)


async def delete_account(
    session: AsyncSession, account_id: int, *, dry_run: bool = False
) -> AccountLinks | None:
    """Delete an account and its cards. Its transactions stay, without the link.

    An account with a statement or a balance snapshot stays. Those rows would
    keep a bill and a balance for an account that is gone.

    Args:
        session: The database session. A real delete commits it.
        account_id: The ID of the account.
        dry_run: Count the linked rows and change nothing.

    Returns:
        The rows that point at the account, or None when no account has the
        ID. Nothing changes when ``blocks_delete`` is true.
    """
    account = await session.get(Account, account_id)
    if account is None:
        return None
    card_ids = select(Card.id).where(Card.account_id == account_id)
    linked = await session.scalar(
        select(func.count())
        .select_from(Transaction)
        .where(
            or_(
                Transaction.account_id == account_id,
                Transaction.card_id.in_(card_ids),
            )
        )
    )
    statements, bank_statements, snapshots = [
        await session.scalar(
            select(func.count())
            .select_from(model)
            .where(model.account_id == account_id)
        )
        or 0
        for model in (StatementUpload, BankStatementUpload, BalanceSnapshot)
    ]
    links = AccountLinks(linked or 0, statements, bank_statements, snapshots)
    if dry_run or links.blocks_delete:
        return links
    # A card cannot exist without its account.
    await session.execute(
        update(Transaction)
        .where(Transaction.card_id.in_(card_ids))
        .values(card_id=None)
    )
    await session.execute(
        update(Transaction)
        .where(Transaction.account_id == account_id)
        .values(account_id=None)
    )
    await session.execute(delete(Card).where(Card.account_id == account_id))
    session.expire(account, ["cards"])
    await session.delete(account)
    await session.commit()
    return links


async def add_card(
    session: AsyncSession,
    account_id: int,
    *,
    card_mask: str,
    label: str,
    is_primary: bool,
    is_family: bool,
) -> Card | None:
    """Add a card to an account.

    Args:
        session: The database session. The function commits it.
        account_id: The ID of the account.
        card_mask: The masked card number.
        label: The card holder or card name. Empty means ``self``.
        is_primary: Mark the card as the primary card.
        is_family: Mark the card as a family member's card.

    Returns:
        The new card, or None when no account has the ID.

    Raises:
        IntegrityError: The account already has a card with that mask.
    """
    if await session.get(Account, account_id) is None:
        return None
    card = Card(
        account_id=account_id,
        card_mask=card_mask.strip(),
        label=label.strip() or "self",
        is_primary=is_primary,
        is_family=is_family,
        active=True,
    )
    session.add(card)
    await session.commit()
    return card


async def update_card(
    session: AsyncSession, account_id: int, card_id: int, changes: CardChanges
) -> Card | None:
    """Set the given fields of one card of an account.

    Args:
        session: The database session. The function commits it.
        account_id: The ID of the account.
        card_id: The ID of the card.
        changes: The fields to set. A blank label keeps the stored label.

    Returns:
        The card, or None when the account has no card with the ID.
    """
    card = await _account_card(session, account_id, card_id)
    if card is None:
        return None
    if "label" in changes:
        card.label = changes["label"].strip() or card.label
    if "is_primary" in changes:
        card.is_primary = changes["is_primary"]
    if "is_family" in changes:
        card.is_family = changes["is_family"]
    await session.commit()
    return card


async def delete_card(
    session: AsyncSession, account_id: int, card_id: int, *, dry_run: bool = False
) -> int | None:
    """Delete one card of an account. Its transactions stay, without the link.

    Args:
        session: The database session. A real delete commits it.
        account_id: The ID of the account.
        card_id: The ID of the card.
        dry_run: Count the linked transactions and change nothing.

    Returns:
        The number of transactions that lose the link, or None when the
        account has no card with the ID.
    """
    card = await _account_card(session, account_id, card_id)
    if card is None:
        return None
    return await _unlink_and_delete(
        session, card, Transaction.card_id, "card_id", dry_run
    )


async def _account_card(
    session: AsyncSession, account_id: int, card_id: int
) -> Card | None:
    """Read a card only when it belongs to the account.

    Args:
        session: The database session.
        account_id: The ID of the account.
        card_id: The ID of the card.

    Returns:
        The card, or None.
    """
    card = await session.get(Card, card_id)
    return card if card is not None and card.account_id == account_id else None


async def _unlink_and_delete(
    session: AsyncSession,
    row: Account | Card,
    link: InstrumentedAttribute[int | None],
    link_key: Literal["account_id", "card_id"],
    dry_run: bool,
) -> int:
    """Clear the link of the transactions to a row, then delete the row.

    Args:
        session: The database session. A real delete commits it.
        row: The account or card to delete.
        link: The transaction column that points at the row.
        link_key: The name of that column.
        dry_run: Count the linked transactions and change nothing.

    Returns:
        The number of linked transactions.
    """
    if dry_run:
        linked = await session.scalar(
            select(func.count()).select_from(Transaction).where(link == row.id)
        )
        return linked or 0
    unlinked = await session.execute(
        update(Transaction).where(link == row.id).values({link_key: None})
    )
    await session.delete(row)
    await session.commit()
    return cast(CursorResult, unlinked).rowcount or 0


async def _after_account_write(session: AsyncSession, account: Account) -> None:
    """Seed the default primary card and link the orphan rows of the account.

    Args:
        session: The database session. The function commits it.
        account: The account that was written.
    """
    if await ensure_default_primary_card(session, account):
        await session.commit()
    await auto_link_account(session, account)


async def _retry_waiting_statements(
    session: AsyncSession, account_id: int, password: str
) -> None:
    """Retry the statements of an account that wait for a password.

    A failed retry is logged. It does not fail the account write.

    Args:
        session: The database session.
        account_id: The ID of the account.
        password: The new plain password.
    """
    try:
        retry_result = await retry_password_required_statements(
            session, account_id, password
        )
    except Exception as e:
        logger.warning(
            "Failed to automatically retry password-required statements for account %d: %s",
            account_id,
            e,
        )
        return
    total_retried = retry_result["cc_retried"] + retry_result["bank_retried"]
    if total_retried > 0:
        logger.info(
            "Automatically retried %d password-required statements for account %d",
            total_retried,
            account_id,
        )
