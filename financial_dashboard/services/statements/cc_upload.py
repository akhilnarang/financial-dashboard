"""Manual upload of one credit card statement PDF.

The web upload form and the JSON API share this path. A real run saves the
PDF, records the upload, enriches the matched rows, imports the missing rows
and starts payment tracking. A dry run parses and reconciles only.
"""

import asyncio
import tempfile
from pathlib import Path
from typing import NamedTuple

from cc_parser.parsers.models import ParsedStatement
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from financial_dashboard.core.uploads import (
    safe_upload_filename,
    save_statement_pdf,
    unlink_statement_pdf,
)
from financial_dashboard.db import Account, StatementUpload, Transaction
from financial_dashboard.services.reminders import track_or_resync_payment
from financial_dashboard.services.snapshots import emit_cc_snapshot
from financial_dashboard.services.statement_settlement import ask_about_held_rows
from financial_dashboard.services.statements.cc import (
    enrich_matched_transactions,
    import_missing_cc_txns,
    load_account_card_masks,
    parse_statement,
    reconcile_statement,
    reconciliation_to_json,
)
from financial_dashboard.services.statements.cycle import (
    apply_statement_facts,
    find_cycle_upload,
)
from financial_dashboard.services.statements.skip_summary import import_skip_summary
from financial_dashboard.services.statements.upload_counts import refresh_upload_counts


class ManualCcUploadResult(NamedTuple):
    """Outcome of one manual credit card statement upload.

    Attributes:
        parsed: The parsed statement. None when the PDF does not parse.
        recon: The reconciliation. None when the PDF does not parse.
        upload: The stored statement. None in a dry run.
        error: The parse error text. None when the PDF parses.
    """

    parsed: ParsedStatement | None
    recon: dict | None
    upload: StatementUpload | None
    error: str | None


def _parse_named_pdf(
    content: bytes, name: str, password: str | None, bank: str
) -> ParsedStatement:
    """Parse PDF bytes from a temporary file that keeps the upload name.

    Some cc-parser profiles read the card number from the file name, so a
    dry run must parse a file of the same name as a stored upload.

    Args:
        content: Raw PDF bytes.
        name: The sanitized upload file name.
        password: PDF password, or None.
        bank: The bank of the account.

    Returns:
        The parsed statement.
    """
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / name
        path.write_bytes(content)
        return parse_statement(path, password, bank)


async def upload_cc_statement(
    session: AsyncSession,
    account: Account,
    filename: str | None,
    content: bytes,
    password: str | None,
    *,
    dry_run: bool = False,
) -> ManualCcUploadResult:
    """Parse, reconcile and import one manually uploaded CC statement PDF.

    A statement for a billing cycle that is already stored replaces the
    stored one. A PDF that does not parse is recorded with its error, so the
    user can retry it with a password. A dry run writes nothing.

    Args:
        session: Open async session. A real run commits it.
        account: The credit card account that the statement belongs to.
        filename: Client file name. It is sanitized before use.
        content: Raw PDF bytes.
        password: PDF password, or None.
        dry_run: Skip every write when True.

    Returns:
        The parsed statement, the reconciliation, the stored statement (None
        in a dry run) and the parse error text (None on success).
    """
    safe_name = safe_upload_filename(filename)
    file_path = None if dry_run else save_statement_pdf(content, safe_name)
    try:
        if file_path is None:
            parsed = await asyncio.to_thread(
                _parse_named_pdf, content, safe_name, password, account.bank
            )
        else:
            parsed = await asyncio.to_thread(
                parse_statement, file_path, password, account.bank
            )
    except Exception as e:
        error_msg = str(e)
        if file_path is None:
            return ManualCcUploadResult(None, None, None, error_msg)
        is_encrypted = "encrypt" in error_msg.lower() or "password" in error_msg.lower()
        upload = StatementUpload(
            account_id=account.id,
            bank=account.bank,
            filename=safe_name,
            file_path=str(file_path),
            status="password_required" if is_encrypted else "parse_error",
            error=error_msg,
        )
        session.add(upload)
        await emit_cc_snapshot(session, upload)
        await session.commit()
        return ManualCcUploadResult(None, None, upload, error_msg)

    db_txns = list(
        (
            await session.execute(
                select(Transaction).where(Transaction.account_id == account.id)
            )
        )
        .scalars()
        .all()
    )
    recon = reconcile_statement(
        parsed,
        db_txns,
        account.id,
        await load_account_card_masks(session, account.id),
    )
    if file_path is None:
        return ManualCcUploadResult(parsed, recon, None, None)

    await enrich_matched_transactions(recon)

    replaced_path = None
    if (
        upload := await find_cycle_upload(session, account.id, parsed.due_date)
    ) is None:
        upload = StatementUpload(account_id=account.id, filename="", file_path="")
        session.add(upload)
    else:
        replaced_path = upload.file_path
    upload.bank = parsed.bank
    upload.filename = safe_name
    upload.file_path = str(file_path)
    upload.source_kind = "pdf"
    upload.status = "parsed"
    upload.card_number = parsed.card_number
    upload.statement_name = parsed.name
    apply_statement_facts(upload, parsed.due_date, parsed.statement_total_amount_due)
    upload.parsed_txn_count = len(recon["matched"]) + len(recon["missing"])
    upload.matched_count = len(recon["matched"])
    await session.flush()

    await import_missing_cc_txns(session, upload, parsed, account, recon)

    upload.reconciliation_data = reconciliation_to_json(recon)
    await refresh_upload_counts(session, upload)
    _dupes, _errs, skip_error = import_skip_summary(recon)
    upload.error = skip_error
    await emit_cc_snapshot(session, upload)
    await session.commit()
    unlink_statement_pdf(replaced_path)

    await ask_about_held_rows(upload.id)
    await track_or_resync_payment(upload.id)
    return ManualCcUploadResult(parsed, recon, upload, None)
