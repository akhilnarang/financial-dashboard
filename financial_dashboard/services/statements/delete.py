"""Delete one stored statement and its PDF."""

from typing import cast

from sqlalchemy import CursorResult, delete, func, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from financial_dashboard.core.uploads import unlink_statement_pdf
from financial_dashboard.db import (
    BalanceSnapshot,
    BankStatementUpload,
    SnapshotCategory,
    StatementUpload,
    Transaction,
)
from financial_dashboard.services.snapshots import refresh_cc_snapshot
from financial_dashboard.services.statements.held_row_review import StatementKind


async def delete_statement(
    session: AsyncSession,
    kind: StatementKind,
    upload_id: int,
    *,
    dry_run: bool = False,
) -> int | None:
    """Delete one statement and its PDF. Its transactions stay, without the link.

    A CC delete also drops the card snapshot of that statement and refreshes
    the outstanding balance of the card. A real delete commits.

    Args:
        session: The database session.
        kind: The statement kind: credit card or bank.
        upload_id: The ID of the statement.
        dry_run: Count the linked transactions and change nothing.

    Returns:
        The number of transactions that lose the link, or None when no
        statement has that ID.
    """
    model = StatementUpload if kind == "cc" else BankStatementUpload
    link = (
        Transaction.statement_upload_id
        if kind == "cc"
        else Transaction.bank_statement_upload_id
    )
    upload = await session.get(model, upload_id)
    if upload is None:
        return None
    if dry_run:
        linked = await session.scalar(
            select(func.count()).select_from(Transaction).where(link == upload_id)
        )
        return linked or 0
    unlinked = await session.execute(
        update(Transaction).where(link == upload_id).values({link.key: None})
    )
    file_path = upload.file_path
    if isinstance(upload, StatementUpload):
        await _drop_cc_snapshot(session, upload)
    else:
        await session.delete(upload)
    await session.commit()
    unlink_statement_pdf(file_path)
    return cast(CursorResult, unlinked).rowcount or 0


async def _drop_cc_snapshot(session: AsyncSession, upload: StatementUpload) -> None:
    """Delete a CC statement with its snapshot, then refresh the card balance.

    Args:
        session: The database session.
        upload: The CC statement to delete.
    """
    if upload.created_at is not None:
        await session.execute(
            delete(BalanceSnapshot).where(
                BalanceSnapshot.account_id == upload.account_id,
                BalanceSnapshot.category == SnapshotCategory.cc_outstanding.value,
                BalanceSnapshot.as_of_date == upload.created_at.date(),
            )
        )
    await session.delete(upload)
    await session.flush()
    await refresh_cc_snapshot(session, upload.account_id)
