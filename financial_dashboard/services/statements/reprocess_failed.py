"""Reprocess failed emails that carry a statement PDF."""

import logging

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from financial_dashboard.db import (
    BankStatementUpload,
    Email,
    FetchRule,
    StatementUpload,
)
from financial_dashboard.integrations.email.body import load_or_fetch_raw_email
from financial_dashboard.services.statements.bank import process_bank_statement_email
from financial_dashboard.services.statements.cc import (
    extract_pdf_from_email,
    process_statement_email,
)

logger = logging.getLogger(__name__)


async def reprocess_failed_statement_emails(session: AsyncSession) -> int:
    """Read each failed email with a PDF as a CC statement, then as a bank statement.

    An email that gives a statement is marked parsed and linked to the
    statement. Each email commits on its own.

    Args:
        session: The database session.

    Returns:
        The number of emails that gave a statement.
    """
    failed_emails = (
        await session.execute(
            select(Email, FetchRule)
            .join(FetchRule, Email.rule_id == FetchRule.id)
            .where(Email.status == "failed")
        )
    ).all()

    processed = 0
    for email_row, rule in failed_emails:
        raw_email_result = await load_or_fetch_raw_email(email_row)
        raw_bytes = raw_email_result.raw_bytes
        if raw_bytes is None or not extract_pdf_from_email(raw_bytes):
            continue
        result = await _statement_from_email(email_row, rule.bank, raw_bytes)
        if result:
            await _mark_parsed(session, email_row.id, result)
            processed += 1

    logger.info("Reprocessed %d failed emails as statements", processed)
    return processed


async def _statement_from_email(
    email_row: Email, bank: str, raw_bytes: bytes
) -> dict | None:
    """Process one email as a CC statement, then as a bank statement.

    Args:
        email_row: The failed email.
        bank: The bank of the fetch rule.
        raw_bytes: The raw email.

    Returns:
        The result of the first processor that gave a statement, or None.
    """
    subject = email_row.subject or ""
    for kind, process in (
        ("CC", process_statement_email),
        ("bank", process_bank_statement_email),
    ):
        try:
            result = await process(
                bank, raw_bytes, subject, source_id=email_row.source_id
            )
        except Exception as e:
            logger.warning(
                "Failed to reprocess email %s as %s statement: %s",
                email_row.id,
                kind,
                e,
            )
            continue
        if result:
            return result
    return None


async def _mark_parsed(session: AsyncSession, email_id: int, result: dict) -> None:
    """Mark the email parsed and link it to its statement, then commit.

    Args:
        session: The database session.
        email_id: The ID of the email.
        result: The processor result. It names the statement upload.
    """
    if em := await session.get(Email, email_id):
        em.status = "parsed"
        em.error = None
    if upload_id := result.get("statement_upload_id"):
        upload = await session.get(StatementUpload, upload_id)
    elif upload_id := result.get("bank_statement_upload_id"):
        upload = await session.get(BankStatementUpload, upload_id)
    else:
        upload = None
    if upload:
        upload.email_id = email_id
    await session.commit()
