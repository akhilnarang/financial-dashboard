"""Account service helpers."""

import logging

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from financial_dashboard.db import (
    Account,
    BankStatementUpload,
    Card,
    StatementUpload,
    Transaction,
)
from financial_dashboard.services.linker import build_link_context, link_transaction
from financial_dashboard.services.statements.shared import (
    retry_bank_statement_upload,
    retry_cc_statement_upload,
)

logger = logging.getLogger(__name__)


async def ensure_default_primary_card(
    session: AsyncSession, account: Account
) -> Card | None:
    """For credit_card accounts with no cards, seed a primary card from the account number.

    Returns the new Card if one was inserted, else None. Caller must commit.

    Args:
        session: The database session. The new card is added but not committed.
        account: The account to check.

    Returns:
        The new primary card, or None when the account is not a credit card,
        has no account number, or already has a card.
    """
    if account.type != "credit_card" or not account.account_number:
        return None
    has_card = await session.scalar(
        select(func.count(Card.id)).where(Card.account_id == account.id)
    )
    if has_card:
        return None
    card = Card(
        account_id=account.id,
        card_mask=account.account_number,
        label="self",
        is_primary=True,
        active=True,
    )
    session.add(card)
    return card


async def auto_link_account(session: AsyncSession, account: Account) -> None:
    """Link orphan transactions to a newly created or updated account.

    Args:
        session: The database session. The function commits it.
        account: The account that can now own transactions of its bank.
    """
    bank_lower = account.bank.strip().lower()
    ctx = await build_link_context(session)
    stmt = (
        select(Transaction)
        .where(func.lower(Transaction.bank) == bank_lower)
        .where(Transaction.account_id.is_(None))
    )
    result = await session.execute(stmt)
    for txn in result.scalars().all():
        link_transaction(ctx, txn)
    await session.commit()


async def retry_password_required_statements(
    session: AsyncSession,
    account_id: int,
    password: str,
) -> dict:
    """Retry each statement of an account that waits for a PDF password.

    A new or changed account password can unlock statements that failed
    earlier. One failed retry does not stop the others.

    Args:
        session: The database session used to find the waiting statements.
        account_id: The account whose statements must be retried.
        password: The PDF password to try.

    Returns:
        The counts of retried and failed uploads, under the keys
        ``cc_retried``, ``cc_failed``, ``bank_retried`` and ``bank_failed``.
    """
    result = {"cc_retried": 0, "bank_retried": 0, "cc_failed": 0, "bank_failed": 0}
    cc_ids = (
        (
            await session.execute(
                select(StatementUpload.id).where(
                    StatementUpload.account_id == account_id,
                    StatementUpload.status == "password_required",
                )
            )
        )
        .scalars()
        .all()
    )
    bank_ids = (
        (
            await session.execute(
                select(BankStatementUpload.id).where(
                    BankStatementUpload.account_id == account_id,
                    BankStatementUpload.status == "password_required",
                )
            )
        )
        .scalars()
        .all()
    )

    for upload_id in cc_ids:
        try:
            ok = await retry_cc_statement_upload(upload_id, password) is not None
        except Exception as exc:
            ok = False
            logger.warning(
                "Auto-retry raised for CC statement %d on account %d: %s",
                upload_id,
                account_id,
                exc,
            )
        result["cc_retried" if ok else "cc_failed"] += 1

    for upload_id in bank_ids:
        try:
            ok = await retry_bank_statement_upload(upload_id, password)
        except Exception as exc:
            ok = False
            logger.warning(
                "Auto-retry raised for bank statement %d on account %d: %s",
                upload_id,
                account_id,
                exc,
            )
        result["bank_retried" if ok else "bank_failed"] += 1

    return result
