"""Statement HTML routes."""

import asyncio
import builtins
import json
import logging
import tempfile
from datetime import date, datetime, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Annotated
from urllib.parse import urlencode

from cc_parser.cli import write_transactions_csv
from fastapi import (
    APIRouter,
    Depends,
    File,
    Form,
    Query,
    Request as FastAPIRequest,
    UploadFile,
)
from fastapi.responses import HTMLResponse, RedirectResponse, Response
from sqlalchemy import Select, delete, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from financial_dashboard.config import get_fernet
from financial_dashboard.core.crypto import decrypt_credentials
from financial_dashboard.core.deps import get_session
from financial_dashboard.core.templating import get_templates
from financial_dashboard.db import (
    Account,
    BalanceSnapshot,
    BankStatementUpload,
    Email,
    EmailSource,
    FetchRule,
    PaymentStatus,
    SmsMessage,
    SnapshotCategory,
    StatementUpload,
    Transaction,
)
from financial_dashboard.integrations.email.body import (
    load_or_fetch_raw_email,
)
from financial_dashboard.integrations.email.imap_gmail import _fetch_gmail_single_sync
from financial_dashboard.integrations.email.jmap_fastmail import (
    _fetch_fastmail_single_sync,
)
from financial_dashboard.services.accounts import (
    retry_password_required_statements as accounts_retry_password_required_statements,
)
from financial_dashboard.services.reminders import (
    track_or_resync_payment,
)
from financial_dashboard.services.settings import get_telegram_chat_id
from financial_dashboard.services.statement_payments import build_payments_view
from financial_dashboard.services.snapshots import emit_cc_snapshot, refresh_cc_snapshot
from financial_dashboard.services.statements.bank import process_bank_statement_email
from financial_dashboard.services.statement_settlement import (
    ask_about_held_rows,
)
from financial_dashboard.services.statements.cc import (
    _parse_pdf_bytes_sync,
    enrich_matched_transactions,
    extract_pdf_from_email,
    find_cycle_upload,
    group_recon_by_person,
    import_missing_cc_txns,
    load_account_card_masks,
    parse_cc_amount,
    parse_statement,
    process_statement_email,
    reconcile_statement,
    reconciliation_from_json as cc_reconciliation_from_json,
    reconciliation_to_json,
)
from financial_dashboard.services.statements.cycle import (
    apply_statement_facts,
    hand_to_cycle_holder,
)
from financial_dashboard.exceptions import ApiException
from financial_dashboard.services.statements.held_row_review import (
    HeldRowChoice,
    review_held_rows,
)
from financial_dashboard.services.statements.held_rows import HeldRowAction
from financial_dashboard.services.statements.shared import (
    decrypt_statement_password,
    retry_cc_statement_upload,
)
from financial_dashboard.services.statements.skip_summary import import_skip_summary
from financial_dashboard.services.statements.upload_counts import refresh_upload_counts
from financial_dashboard.core.uploads import (
    safe_upload_filename,
    save_statement_pdf,
    unlink_statement_pdf,
)
from financial_dashboard.web.transaction_display import (
    hydrate_reconciliation_transactions,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("telegram").setLevel(logging.WARNING)
logger = logging.getLogger(__name__)

templates = get_templates()
router = APIRouter()


@router.get("/statements", response_class=HTMLResponse)
async def statements_list(
    request: FastAPIRequest,
    type: Annotated[
        str | None, Query(description="Filter by statement type: cc or bank")
    ] = None,
    bank: Annotated[str | None, Query(description="Filter by bank name")] = None,
    account_id: Annotated[str | None, Query(description="Filter by account ID")] = None,
    status: Annotated[str | None, Query(description="Filter by upload status")] = None,
    date_from: Annotated[
        str | None, Query(description="Uploaded on/after (YYYY-MM-DD)")
    ] = None,
    date_to: Annotated[
        str | None, Query(description="Uploaded on/before (YYYY-MM-DD)")
    ] = None,
    session: AsyncSession = Depends(get_session),
) -> HTMLResponse:
    """Show the credit-card and bank statements with optional filters.

    The page lists both kinds together, newest first. It also holds the upload form.

    Args:
        request: The incoming request.
        type: ``cc`` keeps credit-card statements. ``bank`` keeps bank statements.
        bank: Keep only the statements of this bank.
        account_id: Keep only the statements of this account.
        status: Keep only the statements with this upload status.
        date_from: Keep the statements recorded on or after this day, as ``YYYY-MM-DD``.
        date_to: Keep the statements recorded on or before this day, as ``YYYY-MM-DD``.
        session: The database session of the request.

    Returns:
        The statements page.
    """

    def _apply_common_filters[T: (StatementUpload, BankStatementUpload)](
        stmt: Select[T], model: builtins.type[T]
    ) -> Select[T]:
        if bank:
            stmt = stmt.where(model.bank == bank)
        if account_id:
            try:
                stmt = stmt.where(model.account_id == int(account_id))
            except ValueError:
                pass
        if status:
            stmt = stmt.where(model.status == status)
        if date_from:
            try:
                stmt = stmt.where(model.created_at >= date.fromisoformat(date_from))
            except ValueError:
                pass
        if date_to:
            try:
                end_of_day = datetime.combine(
                    date.fromisoformat(date_to), datetime.max.time()
                )
                stmt = stmt.where(model.created_at <= end_of_day)
            except ValueError:
                pass
        return stmt

    if type == "bank":
        cc_uploads = []
    else:
        cc_stmt = _apply_common_filters(select(StatementUpload), StatementUpload)
        cc_stmt = cc_stmt.order_by(StatementUpload.created_at.desc())
        cc_uploads = (await session.execute(cc_stmt)).scalars().all()

    if type == "cc":
        bank_uploads = []
    else:
        bank_stmt = _apply_common_filters(
            select(BankStatementUpload), BankStatementUpload
        )
        bank_stmt = bank_stmt.order_by(BankStatementUpload.created_at.desc())
        bank_uploads = (await session.execute(bank_stmt)).scalars().all()

    cc_accounts = (
        (
            await session.execute(
                select(Account)
                .where(Account.type == "credit_card", Account.active.is_(True))
                .order_by(Account.bank, Account.label)
            )
        )
        .scalars()
        .all()
    )
    bank_accounts = (
        (
            await session.execute(
                select(Account)
                .where(Account.type == "bank_account", Account.active.is_(True))
                .order_by(Account.bank, Account.label)
            )
        )
        .scalars()
        .all()
    )

    cc_banks = list(
        (await session.execute(select(StatementUpload.bank).distinct())).all()
    )
    bank_banks = list(
        (await session.execute(select(BankStatementUpload.bank).distinct())).all()
    )
    banks = sorted({row[0] for row in cc_banks + bank_banks if row[0]})

    # Tag each upload with its type so templates can distinguish them
    for u in cc_uploads:
        u._statement_type = "cc"  # ty: ignore[invalid-assignment]
    for u in bank_uploads:
        u._statement_type = "bank"  # ty: ignore[invalid-assignment]
    uploads = sorted(
        [*cc_uploads, *bank_uploads],
        key=lambda u: u.created_at or datetime.min,
        reverse=True,
    )

    # Build JSON for cascading account dropdown (bank -> accounts)
    accounts_by_bank: dict[str, list] = {}
    for a in sorted(
        [*cc_accounts, *bank_accounts],
        key=lambda a: (a.bank, a.type != "credit_card", a.label),
    ):
        accounts_by_bank.setdefault(a.bank, []).append(
            {
                "id": a.id,
                "label": a.label,
                "type": a.type,
            }
        )

    # Map account id -> password hint, for inline display in the upload form
    account_hints = {
        a.id: a.statement_password_hint or "" for a in [*cc_accounts, *bank_accounts]
    }

    filters = {
        "type": type,
        "bank": bank,
        "account_id": account_id,
        "status": status,
        "date_from": date_from,
        "date_to": date_to,
    }

    return templates.TemplateResponse(
        request,
        "statements.html",
        {
            "active_page": "statements",
            "uploads": uploads,
            "cc_accounts": cc_accounts,
            "bank_accounts": bank_accounts,
            "banks": banks,
            "accounts_json": json.dumps(accounts_by_bank),
            "account_hints_json": json.dumps(account_hints),
            "filters": filters,
        },
    )


@router.post("/statements/upload")
async def statement_upload(
    request: FastAPIRequest,
    account_id: int = Form(...),
    password: str = Form(""),
    file: UploadFile = File(...),
    session: AsyncSession = Depends(get_session),
) -> RedirectResponse:
    """Parse and reconcile a credit-card statement PDF from the upload form.

    The route saves the PDF, matches its rows against the transactions of the account,
    enriches the matches and imports the missing rows. A statement for a billing cycle
    that is already stored replaces the stored one. A PDF that does not parse is
    recorded with its error, so the user can retry it with a password.

    Args:
        request: The incoming request.
        account_id: The ID of the credit-card account that the statement belongs to.
        password: The password of the PDF. Empty means no password.
        file: The statement PDF.
        session: The database session of the request.

    Returns:
        A redirect to the page of the statement. A redirect to the statements page when
        the account is not a credit card.
    """
    account = await session.get(Account, account_id)
    if not account or account.type != "credit_card":
        return RedirectResponse(url="/statements", status_code=303)

    # Save PDF to disk
    safe_name = safe_upload_filename(file.filename)
    content = await file.read()
    file_path = save_statement_pdf(content, safe_name)

    # Parse the PDF
    try:
        parsed = await asyncio.to_thread(
            parse_statement, file_path, password or None, account.bank
        )
    except Exception as e:
        error_msg = str(e)
        is_encrypted = "encrypt" in error_msg.lower() or "password" in error_msg.lower()
        upload = StatementUpload(
            account_id=account_id,
            bank=account.bank,
            filename=safe_name,
            file_path=str(file_path),
            status="password_required" if is_encrypted else "parse_error",
            error=error_msg,
        )
        session.add(upload)
        await emit_cc_snapshot(session, upload)
        await session.commit()
        upload_id = upload.id
        return RedirectResponse(url=f"/statements/{upload_id}", status_code=303)

    # Reconcile against DB transactions for this account
    db_txns = (
        (
            await session.execute(
                select(Transaction).where(Transaction.account_id == account_id)
            )
        )
        .scalars()
        .all()
    )

    db_txns = list(db_txns)
    recon = reconcile_statement(
        parsed,
        db_txns,
        account_id,
        await load_account_card_masks(session, account_id),
    )

    # Enrich matched DB transactions with statement narrations
    await enrich_matched_transactions(recon)

    replaced_path = None
    if (
        upload := await find_cycle_upload(session, account_id, parsed.due_date)
    ) is None:
        upload = StatementUpload(account_id=account_id, filename="", file_path="")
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
    upload_id = upload.id
    unlink_statement_pdf(replaced_path)

    await ask_about_held_rows(upload_id)

    await track_or_resync_payment(upload_id)

    return RedirectResponse(url=f"/statements/{upload_id}", status_code=303)


@router.get("/statements/{upload_id}", response_class=HTMLResponse)
async def statement_detail(
    upload_id: int,
    request: FastAPIRequest,
    session: AsyncSession = Depends(get_session),
) -> HTMLResponse:
    """Show one credit-card statement with its reconciliation result and its payments.

    Args:
        upload_id: The ID of the credit-card statement.
        request: The incoming request.
        session: The database session of the request.

    Returns:
        The statement page. A 404 fragment when the statement does not exist.
    """
    if not (upload := await session.get(StatementUpload, upload_id)):
        return HTMLResponse("<p>Statement not found.</p>", 404)

    recon = None
    person_groups = []
    card_summaries = []
    if upload.reconciliation_data:
        recon = cc_reconciliation_from_json(upload.reconciliation_data)
        await hydrate_reconciliation_transactions(session, recon)
        person_groups = group_recon_by_person(recon)
        card_summaries = recon.get("card_summaries", [])

    # Payments panel: paid/remaining, settled credits, and provisional SMS not
    # yet in the ledger. Only meaningful for CC statements with a due date.
    payments = None
    if upload.account_id is not None and upload.payment_status is not None:
        payments = await build_payments_view(session, upload)

    return templates.TemplateResponse(
        request,
        "statement_reconcile.html",
        {
            "active_page": "statements",
            "upload": upload,
            "recon": recon,
            "person_groups": person_groups,
            "card_summaries": card_summaries,
            "payments": payments,
            "error": request.query_params.get("error"),
        },
    )


@router.get("/statements/{upload_id}/csv")
async def statement_csv_download(
    upload_id: int,
    session: AsyncSession = Depends(get_session),
) -> Response:
    """Export the rows of a stored credit-card statement PDF as CSV.

    The route parses the PDF again for the export. It writes nothing to the database.

    Args:
        upload_id: The ID of the credit-card statement.
        session: The database session of the request.

    Returns:
        The CSV file. A redirect to the statement page with an error when the export is
        not possible. A 404 fragment when the statement does not exist.
    """
    upload = await session.get(StatementUpload, upload_id)
    if not upload:
        return HTMLResponse("<p>Statement not found.</p>", 404)

    def _csv_export_fail(msg: str) -> RedirectResponse:
        logger.warning("CSV export failed for statement %d: %s", upload_id, msg)
        return RedirectResponse(
            url=f"/statements/{upload_id}?{urlencode({'error': msg})}",
            status_code=303,
        )

    if upload.source_kind == "email_summary":
        return _csv_export_fail(
            "This statement was parsed from the email body — "
            "upload a PDF to export CSV."
        )

    if (
        not (file_path := upload.file_path)
        or not (pdf_path := Path(file_path)).exists()
    ):
        return _csv_export_fail(
            "PDF file missing; CSV export requires the saved statement PDF."
        )

    account = await session.get(Account, upload.account_id)
    password = decrypt_statement_password(account)
    bank = account.bank if account else upload.bank

    try:
        parsed = await asyncio.to_thread(parse_statement, pdf_path, password, bank)
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = Path(tmpdir) / f"statement-{upload_id}.csv"
            await asyncio.to_thread(write_transactions_csv, parsed, csv_path)
            csv_bytes = csv_path.read_bytes()
    except Exception as e:
        return _csv_export_fail(f"CSV export failed: {e}")

    return Response(
        content=csv_bytes,
        media_type="text/csv",
        headers={
            "Content-Disposition": f'attachment; filename="statement-{upload_id}.csv"'
        },
    )


@router.post("/statements/{upload_id}/retry")
async def statement_retry(
    upload_id: int,
    password: str = Form(...),
    save_password: str = Form(""),
    session: AsyncSession = Depends(get_session),
) -> RedirectResponse:
    """Parse a locked credit-card statement again with a password.

    When the retry succeeds and the user asks to save the password, the route stores it
    on the account. Then it retries the other statements of the account that wait for a
    password.

    Args:
        upload_id: The ID of the credit-card statement.
        password: The password of the PDF.
        save_password: The text ``1`` saves the password on the account.
        session: The database session of the request.

    Returns:
        A redirect to the page of the statement that holds the PDF after the retry.
    """
    if not (upload := await session.get(StatementUpload, upload_id)):
        return RedirectResponse(url="/statements", status_code=303)
    account_id = upload.account_id

    # Only persist the password to the account if the retry succeeded — a
    # wrong password shouldn't overwrite a previously-good one. Saving the
    # password also unlocks any other password_required statements on the
    # same account (the coordinator skips this upload since its status is
    # no longer password_required after the retry above).
    held_by = await retry_cc_statement_upload(upload_id, password)
    if held_by is not None and save_password == "1":
        encrypted = get_fernet().encrypt(password.encode()).decode()
        if account := await session.get(Account, account_id):
            account.statement_password = encrypted
            await session.commit()
            logger.info("Saved statement password for account %s", account.label)
        await accounts_retry_password_required_statements(
            session,
            account_id,
            password,
        )

    return RedirectResponse(url=f"/statements/{held_by or upload_id}", status_code=303)


@router.post("/statements/{upload_id}/import-held")
async def statement_import_held(upload_id: int) -> RedirectResponse:
    """Import the rows held because the statement does not reconcile.

    Args:
        upload_id: The CC statement upload to reparse.

    Returns:
        A redirect to the statement page, with an error when the reparse fails.
    """
    if held_by := await retry_cc_statement_upload(
        upload_id, "", import_unreconciled=True
    ):
        return RedirectResponse(url=f"/statements/{held_by}", status_code=303)
    return RedirectResponse(
        url=f"/statements/{upload_id}?{urlencode({'error': 'Reparse failed'})}",
        status_code=303,
    )


@router.post("/statements/{upload_id}/held-rows")
async def statement_decide_held_row(
    upload_id: int,
    key: Annotated[str, Form(max_length=64)],
    action: Annotated[HeldRowAction, Form()],
    session: AsyncSession = Depends(get_session),
) -> RedirectResponse:
    """Import, ignore or unhold one held row of the statement.

    Args:
        upload_id: The CC statement upload.
        key: The row key.
        action: ``import``, ``ignore`` or ``unhold``.
        session: Request session.

    Returns:
        A redirect to the statement page, with an error when the action fails.
    """
    url = f"/statements/{upload_id}"
    try:
        await review_held_rows(session, "cc", upload_id, [HeldRowChoice(key, action)])
    except ApiException as exc:
        url += "?" + urlencode({"error": str(exc.detail)})
    return RedirectResponse(url=url, status_code=303)


@router.post("/statements/{upload_id}/delete")
async def statement_delete(
    upload_id: int,
    session: AsyncSession = Depends(get_session),
) -> RedirectResponse:
    """Delete one credit-card statement and its PDF.

    The transactions of the statement stay. They lose their link to the statement. The
    route also refreshes the outstanding balance of the card.

    Args:
        upload_id: The ID of the credit-card statement.
        session: The database session of the request.

    Returns:
        A redirect to the statements page.
    """
    upload = await session.get(StatementUpload, upload_id)
    if not upload:
        return RedirectResponse(url="/statements", status_code=303)
    await session.execute(
        update(Transaction)
        .where(Transaction.statement_upload_id == upload_id)
        .values(statement_upload_id=None)
    )
    file_path = upload.file_path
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
    await session.commit()
    unlink_statement_pdf(file_path)

    return RedirectResponse(url="/statements", status_code=303)


@router.post("/statements/{upload_id}/payment")
async def statement_payment(
    upload_id: int,
    action: str = Form(...),
    session: AsyncSession = Depends(get_session),
) -> RedirectResponse:
    """Manually toggle a CC statement's payment status (mirrors the Telegram button).

    action=mark_paid   -> set PAID, stamp payment_paid_at, fill payment_paid_amount
                         from total_amount_due if parseable.
    action=mark_unpaid -> revert to UNPAID and replay reminders. A PARTIALLY_PAID
                         or LATE statement keeps its real paid amount (from
                         bank auto-detection) and becomes PARTIALLY_PAID when
                         that amount is above zero. A PAID statement loses its
                         manual full-pay amount. No-op if there is no due date
                         tracked.

    Args:
        upload_id: The ID of the credit-card statement.
        action: ``mark_paid`` or ``mark_unpaid``. The route ignores any other value.
        session: The database session of the request.

    Returns:
        A redirect to the statements page.
    """

    upload = await session.get(StatementUpload, upload_id)
    if not upload or not upload.is_active:
        return RedirectResponse(url="/statements", status_code=303)

    if action == "mark_paid":
        if upload.payment_status != PaymentStatus.PAID:
            upload.payment_status = PaymentStatus.PAID
            upload.payment_paid_at = datetime.now(timezone.utc)
            if upload.total_amount_due:
                try:
                    upload.payment_paid_amount = parse_cc_amount(
                        upload.total_amount_due
                    )
                except ValueError, InvalidOperation:
                    pass
            await emit_cc_snapshot(session, upload)
            await session.commit()
    elif action == "mark_unpaid":
        if upload.payment_status is not None:
            if upload.payment_status == PaymentStatus.PAID:
                upload.payment_paid_amount = Decimal(0)
            upload.payment_status = (
                PaymentStatus.PARTIALLY_PAID
                if upload.payment_status == PaymentStatus.PARTIALLY_PAID
                or (upload.payment_paid_amount or 0) > 0
                else PaymentStatus.UNPAID
            )
            upload.payment_paid_at = None
            upload.payment_sent_offsets = "[]"
            upload.payment_last_reminded_at = None
            await emit_cc_snapshot(session, upload)
            await session.commit()

    return RedirectResponse(url="/statements", status_code=303)


@router.post("/statements/{upload_id}/settle-sms/{sms_id}")
async def statement_settle_sms(
    upload_id: int,
    sms_id: int,
    session: AsyncSession = Depends(get_session),
) -> RedirectResponse:
    """Promote a provisional bill-payment SMS into a real credit transaction.

    HDFC (and others) send a "payment received" SMS the pipeline treats as
    notify-only: it makes no ledger row and waits for the bank's settlement
    message. When that settlement never arrives, the user settles the payment
    by hand here. The SMS flows through the normal create path (``process_sms_row``
    with ``settle_provisional=True``), which recomputes the cycle's paid amount.

    Args:
        upload_id: The ID of the credit-card statement.
        sms_id: The ID of the provisional payment SMS.
        session: The database session of the request.

    Returns:
        A redirect to the statement page. The redirect carries an error message when the
        SMS cannot be settled.
    """
    from financial_dashboard.services.linker import build_link_context
    from financial_dashboard.services.sms_pipeline import process_sms_row
    from financial_dashboard.services.statement_payments import (
        is_settleable_provisional,
    )

    def _fail(msg: str) -> RedirectResponse:
        return RedirectResponse(
            url=f"/statements/{upload_id}?{urlencode({'error': msg})}",
            status_code=303,
        )

    def _refresh() -> RedirectResponse:
        return RedirectResponse(url=f"/statements/{upload_id}", status_code=303)

    upload = await session.get(StatementUpload, upload_id)
    if not upload:
        return RedirectResponse(url="/statements", status_code=303)

    sms = await session.get(SmsMessage, sms_id)
    if sms is None:
        return _fail("Payment SMS not found.")
    if sms.transaction_id is not None:
        # Already settled (or the bank's own settlement landed first). The
        # pending panel derives from unlinked SMS, so this is a stale re-submit;
        # send the user back to the refreshed page without a second row.
        return _refresh()

    # Close the implicit read txn from the get() calls before the explicit
    # begin() below, mirroring reparse_sms.
    await session.rollback()

    async with session.begin():
        upload = await session.get(StatementUpload, upload_id)
        if upload is None:
            return RedirectResponse(url="/statements", status_code=303)
        # Inside the write transaction, so a newer statement cannot slip in.
        if not upload.is_active:
            return _fail("A newer statement replaced this one.")
        sms = await session.get(SmsMessage, sms_id)
        if sms is None:
            return _fail("Payment SMS not found.")
        # Re-check the link INSIDE the write transaction: a concurrent submit
        # may have settled this SMS between the pre-check and here. Bailing now
        # avoids a second credit row (and the defer path orphaning the link).
        if sms.transaction_id is not None:
            return _refresh()
        # The form supplies a raw SMS id. Confirm it is genuinely a provisional
        # CC-payment for this statement's card before promoting it, so a
        # restatement / non-payment / wrong-card / arbitrary id cannot create a
        # spurious credit.
        if not await is_settleable_provisional(session, sms, upload):
            return _fail("That SMS is not a settleable pending payment.")
        link_ctx = await build_link_context(session)
        outcome = await process_sms_row(session, sms, link_ctx, settle_provisional=True)

    if outcome.status == "error":
        return _fail(sms.parse_error or "Could not parse the payment SMS.")

    # Recompute the cycle's paid amount, same hook as a bank-sent settlement.
    if outcome.pending_payment_check is not None:
        from financial_dashboard.services.reminders import check_payment_received

        try:
            await check_payment_received(*outcome.pending_payment_check)
        except Exception as exc:
            logger.warning("Settle payment-received check failed: %s", exc)

    if outcome.pending_duplicate_disambiguation is not None:
        from financial_dashboard.services.telegram import (
            send_sms_duplicate_disambiguation_prompt,
        )

        try:
            await send_sms_duplicate_disambiguation_prompt(
                outcome.pending_duplicate_disambiguation, get_telegram_chat_id()
            )
        except Exception as exc:
            logger.warning("Settle duplicate prompt failed: %s", exc)

    return RedirectResponse(url=f"/statements/{upload_id}", status_code=303)


@router.post("/statements/{upload_id}/reprocess")
async def statement_reprocess(
    upload_id: int,
    session: AsyncSession = Depends(get_session),
) -> RedirectResponse:
    """Re-parse the saved CC statement PDF and rebuild reconciliation data.

    Args:
        upload_id: The ID of the credit-card statement.
        session: The database session of the request.

    Returns:
        A redirect to the page of the statement that holds the PDF. The redirect carries
        an error message when the reprocess fails.
    """
    upload = await session.get(StatementUpload, upload_id)
    if not upload:
        return RedirectResponse(url="/statements", status_code=303)
    if upload.source_kind == "email_summary":
        return RedirectResponse(
            url=f"/statements/{upload_id}?"
            + urlencode(
                {
                    "error": "This statement was parsed from the email body — "
                    "upload a PDF to reconcile transactions."
                }
            ),
            status_code=303,
        )
    account_id = upload.account_id
    file_path = upload.file_path
    email_id = upload.email_id

    # Try to get password if needed
    account = await session.get(Account, account_id)
    password = decrypt_statement_password(account)

    def _reprocess_fail(msg: str) -> RedirectResponse:
        logger.warning("Reprocess failed for statement %d: %s", upload_id, msg)
        return RedirectResponse(
            url=f"/statements/{upload_id}?{urlencode({'error': msg})}",
            status_code=303,
        )

    bank = account.bank if account else upload.bank
    pdf_path = Path(file_path) if file_path else None
    if pdf_path and pdf_path.exists():
        try:
            parsed = await asyncio.to_thread(parse_statement, pdf_path, password, bank)
        except Exception as e:
            return _reprocess_fail(f"Parse error: {e}")
    elif email_id:
        email_row = await session.get(Email, email_id)
        if not email_row or not email_row.source_id or not email_row.remote_id:
            return _reprocess_fail("Original email not available for re-fetch")
        source = await session.get(EmailSource, email_row.source_id)
        if not source:
            return _reprocess_fail("Email source not found")
        remote_id = email_row.remote_id
        provider = source.provider
        encrypted_creds = source.credentials

        try:
            creds = decrypt_credentials(encrypted_creds)
        except Exception:
            return _reprocess_fail("Email source credential decryption failed")

        if provider == "gmail":
            raw = await asyncio.to_thread(
                _fetch_gmail_single_sync,
                creds["user"],
                creds["app_password"],
                remote_id,
            )
        elif provider == "fastmail":
            raw = await asyncio.to_thread(
                _fetch_fastmail_single_sync, creds["token"], remote_id
            )
        else:
            raw = None

        if not raw:
            return _reprocess_fail("Could not fetch email from provider")

        pdfs = extract_pdf_from_email(raw)
        if not pdfs:
            return _reprocess_fail("No PDF attachment found in re-fetched email")

        try:
            parsed = await asyncio.to_thread(
                _parse_pdf_bytes_sync, pdfs[0][1], password, bank
            )
        except Exception as e:
            return _reprocess_fail(f"Parse error: {e}")
    else:
        return _reprocess_fail("PDF file missing and no linked email to re-fetch from")

    db_txns = (
        (
            await session.execute(
                select(Transaction).where(Transaction.account_id == account_id)
            )
        )
        .scalars()
        .all()
    )

    db_txns = list(db_txns)
    recon = reconcile_statement(
        parsed,
        db_txns,
        account_id,
        await load_account_card_masks(session, account_id),
    )
    await enrich_matched_transactions(recon)

    upload = await session.get(StatementUpload, upload_id)
    if upload is None:
        return RedirectResponse(url="/statements", status_code=303)
    upload, replaced_path = await hand_to_cycle_holder(session, upload, parsed.due_date)
    upload.bank = parsed.bank
    upload.card_number = parsed.card_number
    upload.statement_name = parsed.name
    apply_statement_facts(upload, parsed.due_date, parsed.statement_total_amount_due)

    await import_missing_cc_txns(session, upload, parsed, account, recon)

    upload.parsed_txn_count = len(recon["matched"]) + len(recon["missing"])
    upload.reconciliation_data = reconciliation_to_json(recon)
    await refresh_upload_counts(session, upload)
    _dupes, _errs, skip_error = import_skip_summary(recon)
    upload.error = skip_error
    await emit_cc_snapshot(session, upload)
    await session.commit()
    upload_id = upload.id
    unlink_statement_pdf(replaced_path)

    await ask_about_held_rows(upload_id)
    await track_or_resync_payment(upload_id)

    return RedirectResponse(url=f"/statements/{upload_id}", status_code=303)


@router.post("/statements/reprocess-failed")
async def statements_reprocess_failed(
    session: AsyncSession = Depends(get_session),
) -> RedirectResponse:
    """Reprocess failed emails that have PDF attachments as statements (CC or bank).

    Args:
        session: The database session of the request.

    Returns:
        A redirect to the statements page.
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
        if raw_email_result.raw_bytes is None:
            continue
        raw_bytes = raw_email_result.raw_bytes

        pdfs = extract_pdf_from_email(raw_bytes)
        if not pdfs:
            continue

        # Try CC statement first, then bank account statement
        result = None
        try:
            result = await process_statement_email(
                rule.bank,
                raw_bytes,
                email_row.subject or "",
                source_id=email_row.source_id,
            )
        except Exception as e:
            logger.warning(
                "Failed to reprocess email %s as CC statement: %s", email_row.id, e
            )

        if result is None:
            try:
                result = await process_bank_statement_email(
                    rule.bank,
                    raw_bytes,
                    email_row.subject or "",
                    source_id=email_row.source_id,
                )
            except Exception as e:
                logger.warning(
                    "Failed to reprocess email %s as bank statement: %s",
                    email_row.id,
                    e,
                )

        if result:
            em = await session.get(Email, email_row.id)
            if em:
                em.status = "parsed"
                em.error = None
            if result.get("statement_upload_id"):
                su = await session.get(StatementUpload, result["statement_upload_id"])
                if su:
                    su.email_id = email_row.id
            elif result.get("bank_statement_upload_id"):
                su = await session.get(
                    BankStatementUpload, result["bank_statement_upload_id"]
                )
                if su:
                    su.email_id = email_row.id
            await session.commit()
            processed += 1

    logger.info("Reprocessed %d failed emails as statements", processed)
    return RedirectResponse(url="/statements", status_code=303)
