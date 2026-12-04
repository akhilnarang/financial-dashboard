"""Statement retry helpers extracted from app routes."""

import asyncio
import logging
from datetime import timedelta
from pathlib import Path
from typing import NamedTuple

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from financial_dashboard.config import get_fernet
from financial_dashboard.core.uploads import unlink_statement_pdf
from financial_dashboard.db import (
    Account,
    BankStatementUpload,
    StatementUpload,
    Transaction,
    async_session,
)
from financial_dashboard.services.snapshots import emit_bank_snapshot, emit_cc_snapshot
from financial_dashboard.services.statements.dates import (
    bank_stmt_date_range,
    cc_stmt_date_range,
)
from financial_dashboard.services.statements.bank import (
    enrich_matched_transactions as enrich_bank_matched_transactions,
    import_missing_bank_txns,
    notify_balance_mismatches,
    parse_bank_statement,
    reconcile_bank_statement,
)
from financial_dashboard.services.statement_settlement import (
    ask_about_held_rows,
)
from financial_dashboard.services.statements.cc import (
    enrich_matched_transactions,
    find_cycle_upload,
    import_missing_cc_txns,
    load_account_card_masks,
    parse_statement,
    reconcile_statement,
    reconciliation_to_json,
)
from financial_dashboard.services.statements.cycle import apply_statement_facts
from financial_dashboard.services.statements.skip_summary import import_skip_summary

logger = logging.getLogger(__name__)

STMT_RECONCILE_DATE_BUFFER_DAYS = 7


class CycleRow(NamedTuple):
    """The statement row that takes a parse, and a PDF path it dropped."""

    upload: StatementUpload
    replaced_path: str | None


def decrypt_statement_password(account: Account | None) -> str | None:
    """Return the saved statement password of an account in plain text.

    Args:
        account: The account that owns the statement, or None.

    Returns:
        The decrypted password. None when the account has no saved password
        or the password does not decrypt.
    """
    if account is None or not (encrypted := account.statement_password):
        return None
    try:
        return get_fernet().decrypt(encrypted.encode()).decode()
    except Exception:
        logger.warning(
            "Could not decrypt statement password for account %d", account.id
        )
        return None


async def _hand_to_cycle_holder(
    session: AsyncSession, upload: StatementUpload, due_date: str | None
) -> CycleRow:
    """Give a first parse of an upload to the row that already holds its cycle.

    An upload with no due date yet, such as a password-locked one, can be a
    re-send of a cycle that another row holds. That row takes this PDF and
    this upload is deleted, so one cycle keeps one row.

    Args:
        session: The session that writes the parse.
        upload: The upload that was parsed.
        due_date: The parsed due date text.

    Returns:
        The row to write the parse to, and the PDF path it no longer uses.
    """
    if (
        upload.due_date is not None
        or (
            holder := await find_cycle_upload(
                session, upload.account_id, due_date, exclude_id=upload.id
            )
        )
        is None
    ):
        return CycleRow(upload, None)
    replaced_path = holder.file_path
    holder.filename = upload.filename
    holder.file_path = upload.file_path
    holder.source_kind = "pdf"
    await session.delete(upload)
    return CycleRow(holder, replaced_path)


async def retry_cc_statement_upload(
    upload_id: int,
    password: str,
) -> int | None:
    """Parse a stored CC statement PDF again and import what it adds.

    A first parse of a cycle that another row already holds goes to that row.

    Args:
        upload_id: The CC statement upload to parse.
        password: The PDF password. Empty uses the account's saved one.

    Returns:
        The id of the row that holds the parsed statement, or None when the
        parse failed or the row is gone.
    """
    async with async_session() as session:
        if not (upload := await session.get(StatementUpload, upload_id)):
            return False
        account_id = upload.account_id
        file_path = upload.file_path
        bank = upload.bank
        source_kind = upload.source_kind

    if source_kind == "email_summary":
        logger.info(
            "Skipping retry for CC statement #%s: email_summary has no PDF to reparse",
            upload_id,
        )
        return None

    if not file_path:
        logger.info(
            "Skipping retry for CC statement #%s: no file_path on disk",
            upload_id,
        )
        return None

    async with async_session() as session:
        password = (
            password
            or decrypt_statement_password(await session.get(Account, account_id))
            or ""
        )

    try:
        parsed = await asyncio.to_thread(
            parse_statement, Path(file_path), password, bank
        )
    except Exception as exc:
        async with async_session() as session:
            if upload := await session.get(StatementUpload, upload_id):
                upload.error = str(exc)
                await session.commit()
        return None

    async with async_session() as session:
        stmt = select(Transaction).where(Transaction.account_id == account_id)
        if date_range := cc_stmt_date_range(parsed):
            lo, hi = date_range
            stmt = stmt.where(
                Transaction.transaction_date.between(
                    lo - timedelta(days=STMT_RECONCILE_DATE_BUFFER_DAYS),
                    hi + timedelta(days=STMT_RECONCILE_DATE_BUFFER_DAYS),
                )
            )
        db_txns = list((await session.execute(stmt)).scalars().all())

        recon = reconcile_statement(
            parsed,
            db_txns,
            account_id,
            await load_account_card_masks(session, account_id),
        )
        await enrich_matched_transactions(recon)

        upload = await session.get(StatementUpload, upload_id)
        account = await session.get(Account, account_id)
        if upload is None or account is None:
            # The upload was deleted (or its account was) between the
            # first transaction and this one. Bail; nothing safe to
            # reconcile against.
            return None
        upload, replaced_path = await _hand_to_cycle_holder(
            session, upload, parsed.due_date
        )
        upload.status = "parsed"
        upload.bank = parsed.bank
        upload.card_number = parsed.card_number
        upload.statement_name = parsed.name
        apply_statement_facts(
            upload, parsed.due_date, parsed.statement_total_amount_due
        )
        upload.parsed_txn_count = len(recon["matched"]) + len(recon["missing"])
        upload.matched_count = len(recon["matched"])
        upload.missing_count = len(recon["missing"])
        upload.reconciliation_data = reconciliation_to_json(recon)
        upload.error = None

        imported = len(
            await import_missing_cc_txns(session, upload, parsed, account, recon)
        )

        upload.imported_count = imported
        upload.missing_count = sum(
            1 for entry in recon["missing"] if not entry.get("imported")
        )
        upload.reconciliation_data = reconciliation_to_json(recon)
        if upload.missing_count == 0:
            upload.status = "imported"
        elif imported > 0:
            upload.status = "partial_import"
        _dupes, _errs, skip_error = import_skip_summary(recon)
        upload.error = skip_error  # None clears a prior error when nothing skipped
        await emit_cc_snapshot(session, upload)
        await session.commit()
        upload_id = upload.id
    unlink_statement_pdf(replaced_path)

    await ask_about_held_rows(upload_id)

    # function-local: breaks cycle with services.reminders (reminders imports services.statements at top)
    from financial_dashboard.services.reminders import track_or_resync_payment

    await track_or_resync_payment(upload_id)
    return upload_id


async def retry_bank_statement_upload(
    upload_id: int,
    password: str,
) -> bool:
    async with async_session() as session:
        if not (upload := await session.get(BankStatementUpload, upload_id)):
            return False
        account_id = upload.account_id
        file_path = upload.file_path
        bank = upload.bank
        password = (
            password
            or decrypt_statement_password(await session.get(Account, account_id))
            or ""
        )

    try:
        parsed = await asyncio.to_thread(
            parse_bank_statement, Path(file_path), bank, password
        )
    except Exception as exc:
        message = str(exc)
        is_password_error = (
            "encrypt" in message.lower() or "password" in message.lower()
        )
        async with async_session() as session:
            if upload := await session.get(BankStatementUpload, upload_id):
                upload.error = message
                if not is_password_error:
                    upload.status = "parse_error"
                await session.commit()
        return False

    async with async_session() as session:
        stmt = select(Transaction).where(Transaction.account_id == account_id)
        if date_range := bank_stmt_date_range(parsed):
            lo, hi = date_range
            stmt = stmt.where(
                Transaction.transaction_date.between(
                    lo - timedelta(days=STMT_RECONCILE_DATE_BUFFER_DAYS),
                    hi + timedelta(days=STMT_RECONCILE_DATE_BUFFER_DAYS),
                )
            )
        db_txns = list((await session.execute(stmt)).scalars().all())

        recon = reconcile_bank_statement(parsed, db_txns, account_id)
        await enrich_bank_matched_transactions(recon)

        upload = await session.get(BankStatementUpload, upload_id)
        if upload is None:
            # The upload was deleted between the first txn and this one.
            return False
        upload.status = "parsed"
        upload.account_number = parsed.account_number
        upload.account_holder_name = parsed.account_holder_name
        upload.opening_balance = parsed.opening_balance
        upload.closing_balance = parsed.closing_balance
        upload.statement_period_start = parsed.statement_period_start
        upload.statement_period_end = parsed.statement_period_end
        upload.parsed_txn_count = len(recon["matched"]) + len(recon["missing"])
        upload.matched_count = len(recon["matched"])
        upload.missing_count = len(recon["missing"])
        upload.reconciliation_data = reconciliation_to_json(recon)
        upload.error = None

        account = await session.get(Account, account_id)
        if account is None:
            # The account was deleted between the first txn and this one.
            return False
        imported_rows = await import_missing_bank_txns(
            session, upload, parsed, account, recon
        )
        imported = len(imported_rows)

        upload.imported_count = imported
        upload.missing_count = sum(
            1 for entry in recon["missing"] if not entry.get("imported")
        )
        upload.reconciliation_data = reconciliation_to_json(recon)
        if upload.missing_count == 0:
            upload.status = "imported"
        elif imported > 0:
            upload.status = "partial_import"
        _dupes, _errs, skip_error = import_skip_summary(recon)
        if skip_error:
            upload.error = skip_error
        await emit_bank_snapshot(session, upload)
        await session.commit()

    await notify_balance_mismatches(upload, recon, account.label)
    return True
