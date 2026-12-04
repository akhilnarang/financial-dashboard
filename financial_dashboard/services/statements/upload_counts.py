"""Derive the counts and the status of a statement upload from stored facts."""

import json

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from financial_dashboard.db.models import (
    BankStatementUpload,
    StatementUpload,
    Transaction,
)


async def refresh_upload_counts(
    session: AsyncSession, upload: StatementUpload | BankStatementUpload
) -> None:
    """Set the counts and the status of ``upload`` from its stored facts.

    The facts are the stored reconciliation and the transactions that link to
    the upload. Each count has one meaning on every path:

    - imported: the transactions that link to the upload.
    - matched: the statement lines that a transaction without the link holds.
    - missing: the statement lines that no transaction holds yet.

    The status is ``imported`` when no line is missing, ``partial_import``
    when some lines are missing and the upload links to a transaction, and
    ``parsed`` otherwise. An upload without reconciliation data keeps its
    counts and status.

    Args:
        session: The session that holds ``upload``.
        upload: The card or bank statement upload to refresh.
    """
    if not upload.reconciliation_data:
        return
    match upload:
        case StatementUpload():
            link = Transaction.statement_upload_id
        case BankStatementUpload():
            link = Transaction.bank_statement_upload_id
    linked = set(
        (await session.scalars(select(Transaction.id).where(link == upload.id))).all()
    )
    recon = json.loads(upload.reconciliation_data)
    upload.imported_count = len(linked)
    upload.matched_count = sum(
        1 for entry in recon.get("matched", []) if entry.get("db_txn_id") not in linked
    )
    upload.missing_count = sum(
        1 for entry in recon.get("missing", []) if not entry.get("imported")
    )
    if upload.missing_count == 0:
        upload.status = "imported"
    elif linked:
        upload.status = "partial_import"
    else:
        upload.status = "parsed"


async def refresh_linked_upload_counts(
    session: AsyncSession,
    statement_upload_id: int | None,
    bank_statement_upload_id: int | None,
) -> None:
    """Refresh the counts of the uploads that a removed or moved row linked to.

    Args:
        session: The session that changed the row.
        statement_upload_id: The card statement the row linked to, if any.
        bank_statement_upload_id: The bank statement the row linked to, if any.
    """
    for model, upload_id in (
        (StatementUpload, statement_upload_id),
        (BankStatementUpload, bank_statement_upload_id),
    ):
        if upload_id is not None and (upload := await session.get(model, upload_id)):
            await refresh_upload_counts(session, upload)
