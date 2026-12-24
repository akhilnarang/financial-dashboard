"""JSON endpoints for credit-card and bank statements."""

import datetime
from typing import Annotated, Literal

from fastapi import APIRouter, Body, File, Form, Path, Query, Response, UploadFile

from financial_dashboard.api.query import inclusive_datetime_bounds
from financial_dashboard.core.masks import display_mask
from financial_dashboard.core.uploads import read_bounded_pdf
from financial_dashboard.core.deps import AsyncSessionDep
from financial_dashboard.exceptions import (
    ApiException,
    ConflictException,
    NotFoundException,
    StatementPreviewError,
    UnprocessableEntityException,
)
from financial_dashboard.schemas import statements as statement_schemas
from financial_dashboard.db import Account
from financial_dashboard.schemas.common import DatabaseId
from financial_dashboard.services.statement_previews import (
    preview_statement_parse,
    preview_statement_reconciliation,
    reconciliation_lists,
)
from financial_dashboard.services.statement_payments import (
    set_statement_payment_status,
    settle_provisional_payment,
    statement_payments,
)
from financial_dashboard.services.statement_reads import (
    get_bank_statement_detail,
    get_bank_statements_by_ids,
    get_cc_statement_detail,
    get_cc_statements_by_ids,
    list_bank_statements,
    list_cc_statements,
)
from financial_dashboard.services.statements.bank import upload_bank_statement
from financial_dashboard.services.statements.cc_upload import upload_cc_statement
from financial_dashboard.services.statements.reprocess_failed import (
    reprocess_failed_statement_emails,
)
from financial_dashboard.services.statements.delete import delete_statement
from financial_dashboard.services.statements.held_row_review import (
    HeldRowChoice,
    StatementKind,
    held_row_state,
    review_held_rows,
    stored_reconciliation,
)
from financial_dashboard.services.statements.shared import (
    retry_bank_statement_upload,
    retry_cc_statement_upload,
)

router = APIRouter()


@router.post("/statements/reprocess-failed")
async def statements_reprocess_failed(
    response: Response, session: AsyncSessionDep
) -> statement_schemas.StatementReprocessFailedResponse:
    """Read each failed email with a PDF again as a CC or bank statement.

    Args:
        response: The outgoing response. The route sets its cache headers.
        session: The database session of the request.

    Returns:
        The number of emails that gave a statement.
    """
    response.headers["Cache-Control"] = "no-store"
    processed = await reprocess_failed_statement_emails(session)
    return statement_schemas.StatementReprocessFailedResponse(processed=processed)


@router.post("/statements/cc/upload")
async def cc_statement_upload(
    session: AsyncSessionDep,
    response: Response,
    account_id: Annotated[DatabaseId, Form()],
    file: Annotated[UploadFile, File()],
    password: Annotated[str, Form(max_length=128)] = "",
    dry_run_form: Annotated[Literal["true", "false"], Form(alias="dry_run")] = "true",
) -> statement_schemas.CcStatementUploadResponse:
    """Parse and reconcile one credit card statement PDF against the account's rows.

    ``dry_run`` defaults to true. A dry run writes nothing. A real run saves the
    PDF, records the statement, enriches matched rows, imports missing rows and
    starts payment tracking. A statement for a stored billing cycle replaces it.

    Args:
        session: The database session of the request.
        response: The outgoing response. The route sets its cache headers.
        account_id: The ID of the credit card account that the statement belongs to.
        file: The statement PDF.
        password: The password of the PDF. Leave it empty for an unprotected file.
        dry_run_form: The ``dry_run`` form field. Only the text ``false`` starts a real
            run.

    Returns:
        The parsed statement figures and the reconciliation lists. The route answers 404
        for an unknown credit card account and 422 when the PDF cannot be parsed. A
        real run of a PDF that does not parse records it and answers with its status.
    """
    dry_run = dry_run_form == "true"
    response.headers["Cache-Control"] = "no-store"
    account = await session.get(Account, account_id)
    if account is None or account.type != "credit_card":
        raise NotFoundException(detail="Credit card account not found")
    content = await read_bounded_pdf(file)

    result = await upload_cc_statement(
        session, account, file.filename, content, password or None, dry_run=dry_run
    )
    if result.error is not None and result.upload is None:
        raise UnprocessableEntityException(detail=f"Parse failed: {result.error}")

    parsed, upload = result.parsed, result.upload
    return statement_schemas.CcStatementUploadResponse(
        **reconciliation_lists(result.recon or {}).model_dump(),
        dry_run=dry_run,
        account_id=account.id,
        upload_id=upload.id if upload else None,
        status=upload.status if upload else "preview",
        error=upload.error if upload else None,
        bank=parsed.bank if parsed else None,
        card_mask=display_mask(parsed.card_number) if parsed else None,
        due_date=parsed.due_date if parsed else None,
        total_amount_due=parsed.statement_total_amount_due if parsed else None,
        imported_count=(upload.imported_count or 0) if upload else 0,
    )


@router.post("/statements/bank/upload")
async def bank_statement_upload(
    session: AsyncSessionDep,
    response: Response,
    account_id: Annotated[DatabaseId, Form()],
    file: Annotated[UploadFile, File()],
    password: Annotated[str, Form(max_length=128)] = "",
    dry_run_form: Annotated[Literal["true", "false"], Form(alias="dry_run")] = "true",
) -> statement_schemas.BankStatementUploadResponse:
    """Parse and reconcile one bank statement PDF against the account's rows.

    ``dry_run`` defaults to true. A dry run writes nothing. A real run saves the
    PDF, records the upload, enriches matched rows and imports missing rows.

    Args:
        session: The database session of the request.
        response: The outgoing response. The route sets its cache headers.
        account_id: The ID of the bank account that the statement belongs to.
        file: The statement PDF.
        password: The password of the PDF. Leave it empty for an unprotected file.
        dry_run_form: The ``dry_run`` form field. Only the text ``false`` starts a real
            run.

    Returns:
        The parsed statement figures and the reconciliation lists. The route answers 404
        for an unknown bank account and 422 when the PDF cannot be parsed.
    """
    dry_run = dry_run_form == "true"
    response.headers["Cache-Control"] = "no-store"
    account = await session.get(Account, account_id)
    if account is None or account.type != "bank_account":
        raise NotFoundException(detail="Bank account not found")
    content = await read_bounded_pdf(file)

    result = await upload_bank_statement(
        session, account, file.filename, content, password or None, dry_run=dry_run
    )
    if result.error is not None and result.upload is None:
        raise UnprocessableEntityException(detail=f"Parse failed: {result.error}")

    parsed, upload = result.parsed, result.upload
    return statement_schemas.BankStatementUploadResponse(
        **reconciliation_lists(result.recon or {}).model_dump(),
        dry_run=dry_run,
        account_id=account.id,
        upload_id=upload.id if upload else None,
        status=upload.status if upload else "preview",
        error=upload.error if upload else None,
        statement_period_start=parsed.statement_period_start if parsed else None,
        statement_period_end=parsed.statement_period_end if parsed else None,
        opening_balance=parsed.opening_balance if parsed else None,
        closing_balance=parsed.closing_balance if parsed else None,
        imported_count=(upload.imported_count or 0) if upload else 0,
    )


@router.get("/statements/cc")
async def cc_statement_list(
    response: Response,
    session: AsyncSessionDep,
    limit: Annotated[int, Query(ge=1, le=100)] = 50,
    offset: Annotated[int, Query(ge=0, le=1_000_000)] = 0,
    statement_id: Annotated[DatabaseId | None, Query()] = None,
    account_id: Annotated[DatabaseId | None, Query()] = None,
    email_id: Annotated[DatabaseId | None, Query()] = None,
    bank: Annotated[str | None, Query(min_length=1, max_length=64)] = None,
    status: Annotated[str | None, Query(min_length=1, max_length=64)] = None,
    date_from: datetime.date | None = None,
    date_to: datetime.date | None = None,
) -> statement_schemas.CcStatementListResponse:
    """List bounded credit-card statement metadata and payment state.

    Args:
        response: The outgoing response. The route sets its cache headers.
        session: The database session of the request.
        limit: The maximum number of rows in the page.
        offset: The number of rows to skip before the page starts.
        statement_id: Keep only the statement with this ID.
        account_id: Keep only the statements of this account.
        email_id: Keep only the statements that came from this email.
        bank: Keep only the statements of this bank.
        status: Keep only the statements with this processing status.
        date_from: The first day of the range. The range applies to the time the
            statement was recorded.
        date_to: The last day of the range.

    Returns:
        One page of credit-card statement summaries.
    """
    response.headers["Cache-Control"] = "no-store"
    date_bounds = inclusive_datetime_bounds(date_from, date_to)

    return await list_cc_statements(
        session,
        limit=limit,
        offset=offset,
        statement_id=statement_id,
        account_id=account_id,
        email_id=email_id,
        bank=bank,
        status=status,
        date_from=date_bounds.start,
        date_to=date_bounds.end,
    )


@router.post("/statements/cc/batch")
async def cc_statement_batch(
    payload: statement_schemas.StatementBatchRequest,
    response: Response,
    session: AsyncSessionDep,
) -> statement_schemas.CcStatementBatchResponse:
    """Return CC statement summaries for an ordered, explicit set of IDs.

    Args:
        payload: The IDs of the statements to load.
        response: The outgoing response. The route sets its cache headers.
        session: The database session of the request.

    Returns:
        The summaries of the requested statements.
    """
    response.headers["Cache-Control"] = "no-store"
    return await get_cc_statements_by_ids(session, payload.ids)


@router.get("/statements/cc/{statement_id}")
async def cc_statement_detail(
    statement_id: Annotated[DatabaseId, Path()],
    response: Response,
    session: AsyncSessionDep,
) -> statement_schemas.CcStatementDetailResponse:
    """Return one CC statement with bounded reconciliation evidence.

    Args:
        statement_id: The ID of the statement.
        response: The outgoing response. The route sets its cache headers.
        session: The database session of the request.

    Returns:
        The statement. The route answers 404 when the statement does not exist.
    """
    response.headers["Cache-Control"] = "no-store"
    if statement := await get_cc_statement_detail(session, statement_id):
        return statement

    raise NotFoundException(detail="CC statement not found")


@router.get("/statements/cc/{statement_id}/payments")
async def cc_statement_payments(
    statement_id: Annotated[DatabaseId, Path()],
    response: Response,
    session: AsyncSessionDep,
) -> statement_schemas.CcStatementPaymentsResponse:
    """Return the payment status, the paying credits and the pending SMS.

    Args:
        statement_id: The ID of the statement.
        response: The outgoing response. The route sets its cache headers.
        session: The database session of the request.

    Returns:
        The payment state. The route answers 404 when the statement does not exist.
    """
    response.headers["Cache-Control"] = "no-store"
    if payments := await statement_payments(session, statement_id):
        return payments
    raise NotFoundException(detail="CC statement not found")


@router.post("/statements/cc/{statement_id}/payment")
async def cc_statement_payment(
    statement_id: Annotated[DatabaseId, Path()],
    payload: statement_schemas.CcStatementPaymentUpdate,
    response: Response,
    session: AsyncSessionDep,
) -> statement_schemas.CcStatementPaymentsResponse:
    """Mark a CC statement paid or unpaid by hand.

    Mark paid sets the full amount due as paid. Mark unpaid starts the
    reminders again and keeps the amount that bank credits paid.

    Args:
        statement_id: The ID of the statement.
        payload: The action.
        response: The outgoing response. The route sets its cache headers.
        session: The database session of the request.

    Returns:
        The new payment state. The route answers 404 when the statement does not
        exist and 409 when a newer statement replaced it.
    """
    response.headers["Cache-Control"] = "no-store"
    match await set_statement_payment_status(session, statement_id, payload.action):
        case "not_found":
            raise NotFoundException(detail="CC statement not found")
        case "replaced":
            raise ConflictException(detail="A newer statement replaced this one")
    payments = await statement_payments(session, statement_id)
    if payments is None:
        raise NotFoundException(detail="CC statement not found")
    return payments


@router.post("/statements/cc/{statement_id}/settle-sms/{sms_id}")
async def cc_statement_settle_sms(
    statement_id: Annotated[DatabaseId, Path()],
    sms_id: Annotated[DatabaseId, Path()],
    response: Response,
    session: AsyncSessionDep,
) -> statement_schemas.CcStatementSettleResponse:
    """Make a pending provisional payment SMS a credit of the statement.

    Use it when the bank never sends the settlement message. ``pending`` of the
    payments route lists the SMS that can be settled. A repeated call adds no
    second credit.

    Args:
        statement_id: The ID of the statement.
        sms_id: The ID of the provisional payment SMS.
        response: The outgoing response. The route sets its cache headers.
        session: The database session of the request.

    Returns:
        The credit that pays the SMS. The route answers 404 when the statement or
        the SMS does not exist, 409 when a newer statement replaced it or a credit
        of the same amount waits for a Telegram answer, and 422 when the SMS is not
        a pending payment of the statement or does not parse.
    """
    response.headers["Cache-Control"] = "no-store"
    result = await settle_provisional_payment(session, statement_id, sms_id)
    match result.status:
        case "settled" | "already_settled":
            return statement_schemas.CcStatementSettleResponse(
                transaction_id=result.transaction_id,
                already_settled=result.status == "already_settled",
            )
        case "statement_not_found" | "sms_not_found":
            raise NotFoundException(detail=result.error)
        case "replaced" | "deferred":
            raise ConflictException(detail=result.error)
        case _:
            raise UnprocessableEntityException(detail=result.error)


@router.post("/statements/cc/{statement_id}/parse-preview")
async def cc_statement_parse_preview(
    statement_id: Annotated[DatabaseId, Path()],
    response: Response,
    session: AsyncSessionDep,
) -> statement_schemas.StatementParsePreviewResponse:
    """Reparse a stored CC statement PDF without imports or database writes.

    Args:
        statement_id: The ID of the statement.
        response: The outgoing response. The route sets its cache headers.
        session: The database session of the request.

    Returns:
        The result of the parse. The route answers 404 when the statement does not
        exist.
    """
    response.headers["Cache-Control"] = "no-store"
    try:
        if preview := await preview_statement_parse(session, "cc", statement_id):
            return preview
    except StatementPreviewError as exc:
        raise ApiException(status_code=exc.status_code, detail=str(exc)) from exc

    raise NotFoundException(detail="CC statement not found")


@router.post("/statements/cc/{statement_id}/reconcile-preview")
async def cc_statement_reconcile_preview(
    statement_id: Annotated[DatabaseId, Path()],
    response: Response,
    session: AsyncSessionDep,
) -> statement_schemas.StatementReconciliationPreviewResponse:
    """Project CC statement matches and misses without enrichment or imports.

    Args:
        statement_id: The ID of the statement.
        response: The outgoing response. The route sets its cache headers.
        session: The database session of the request.

    Returns:
        The projected matches and misses. The route answers 404 when the statement does
        not exist.
    """
    response.headers["Cache-Control"] = "no-store"
    try:
        if preview := await preview_statement_reconciliation(
            session, "cc", statement_id
        ):
            return preview
    except StatementPreviewError as exc:
        raise ApiException(status_code=exc.status_code, detail=str(exc)) from exc

    raise NotFoundException(detail="CC statement not found")


@router.post("/statements/cc/{statement_id}/reparse")
async def cc_statement_reparse(
    statement_id: Annotated[DatabaseId, Path()],
    payload: statement_schemas.StatementReparseRequest,
    response: Response,
    session: AsyncSessionDep,
) -> statement_schemas.CcStatementDetailResponse:
    """Reparse and reconcile one stored CC statement through the canonical path.

    The supplied password is used only for this operation and is never persisted.
    An empty password uses the saved password of the account.
    A successful reparse may enrich matches, import missing transactions, update
    statement payment tracking, and emit the corresponding balance snapshot.
    When a locked statement turns out to be a cycle that another row already
    holds, that row takes the PDF and the response describes it.
    New rows of a statement that does not reconcile are held unless
    ``import_unreconciled`` is true.

    Args:
        statement_id: The ID of the statement.
        payload: The PDF password and the reparse options.
        response: The outgoing response. The route sets its cache headers.
        session: The database session of the request.

    Returns:
        The statement that holds the PDF after the reparse. The route answers 409 for a
        statement without a PDF and 422 when the reparse fails.
    """
    response.headers["Cache-Control"] = "no-store"
    current_statement = await get_cc_statement_detail(session, statement_id)
    if current_statement is None:
        raise NotFoundException(detail="CC statement not found")
    if current_statement.source_kind == "email_summary":
        raise ConflictException(
            detail="Email-summary statements have no PDF to reparse"
        )

    session.expunge_all()
    await session.rollback()
    held_by = await retry_cc_statement_upload(
        statement_id,
        payload.password.get_secret_value(),
        import_unreconciled=payload.import_unreconciled,
    )
    if held_by is None:
        if await get_cc_statement_detail(session, statement_id) is None:
            raise NotFoundException(detail="CC statement not found")
        raise UnprocessableEntityException(detail="CC statement reparse failed")

    if statement := await get_cc_statement_detail(session, held_by):
        return statement
    raise NotFoundException(detail="CC statement not found")


@router.get("/statements/bank")
async def bank_statement_list(
    response: Response,
    session: AsyncSessionDep,
    limit: Annotated[int, Query(ge=1, le=100)] = 50,
    offset: Annotated[int, Query(ge=0, le=1_000_000)] = 0,
    statement_id: Annotated[DatabaseId | None, Query()] = None,
    account_id: Annotated[DatabaseId | None, Query()] = None,
    email_id: Annotated[DatabaseId | None, Query()] = None,
    bank: Annotated[str | None, Query(min_length=1, max_length=64)] = None,
    status: Annotated[str | None, Query(min_length=1, max_length=64)] = None,
    date_from: datetime.date | None = None,
    date_to: datetime.date | None = None,
) -> statement_schemas.BankStatementListResponse:
    """List bounded bank-statement metadata and reconciliation counts.

    Args:
        response: The outgoing response. The route sets its cache headers.
        session: The database session of the request.
        limit: The maximum number of rows in the page.
        offset: The number of rows to skip before the page starts.
        statement_id: Keep only the statement with this ID.
        account_id: Keep only the statements of this account.
        email_id: Keep only the statements that came from this email.
        bank: Keep only the statements of this bank.
        status: Keep only the statements with this processing status.
        date_from: The first day of the range. The range applies to the time the
            statement was recorded.
        date_to: The last day of the range.

    Returns:
        One page of bank statement summaries.
    """
    response.headers["Cache-Control"] = "no-store"
    date_bounds = inclusive_datetime_bounds(date_from, date_to)

    return await list_bank_statements(
        session,
        limit=limit,
        offset=offset,
        statement_id=statement_id,
        account_id=account_id,
        email_id=email_id,
        bank=bank,
        status=status,
        date_from=date_bounds.start,
        date_to=date_bounds.end,
    )


@router.post("/statements/bank/batch")
async def bank_statement_batch(
    payload: statement_schemas.StatementBatchRequest,
    response: Response,
    session: AsyncSessionDep,
) -> statement_schemas.BankStatementBatchResponse:
    """Return bank statement summaries for an ordered, explicit set of IDs.

    Args:
        payload: The IDs of the statements to load.
        response: The outgoing response. The route sets its cache headers.
        session: The database session of the request.

    Returns:
        The summaries of the requested statements.
    """
    response.headers["Cache-Control"] = "no-store"
    return await get_bank_statements_by_ids(session, payload.ids)


@router.post("/statements/bank/{statement_id}/parse-preview")
async def bank_statement_parse_preview(
    statement_id: Annotated[DatabaseId, Path()],
    response: Response,
    session: AsyncSessionDep,
) -> statement_schemas.StatementParsePreviewResponse:
    """Reparse a stored bank statement PDF without imports or database writes.

    Args:
        statement_id: The ID of the statement.
        response: The outgoing response. The route sets its cache headers.
        session: The database session of the request.

    Returns:
        The result of the parse. The route answers 404 when the statement does not
        exist.
    """
    response.headers["Cache-Control"] = "no-store"
    try:
        if preview := await preview_statement_parse(session, "bank", statement_id):
            return preview
    except StatementPreviewError as exc:
        raise ApiException(status_code=exc.status_code, detail=str(exc)) from exc

    raise NotFoundException(detail="Bank statement not found")


@router.post("/statements/bank/{statement_id}/reconcile-preview")
async def bank_statement_reconcile_preview(
    statement_id: Annotated[DatabaseId, Path()],
    response: Response,
    session: AsyncSessionDep,
) -> statement_schemas.StatementReconciliationPreviewResponse:
    """Project bank statement matches and misses without enrichment or imports.

    Args:
        statement_id: The ID of the statement.
        response: The outgoing response. The route sets its cache headers.
        session: The database session of the request.

    Returns:
        The projected matches and misses. The route answers 404 when the statement does
        not exist.
    """
    response.headers["Cache-Control"] = "no-store"
    try:
        if preview := await preview_statement_reconciliation(
            session, "bank", statement_id
        ):
            return preview
    except StatementPreviewError as exc:
        raise ApiException(status_code=exc.status_code, detail=str(exc)) from exc

    raise NotFoundException(detail="Bank statement not found")


@router.post("/statements/bank/{statement_id}/reparse")
async def bank_statement_reparse(
    statement_id: Annotated[DatabaseId, Path()],
    payload: statement_schemas.StatementReparseRequest,
    response: Response,
    session: AsyncSessionDep,
) -> statement_schemas.BankStatementDetailResponse:
    """Reparse and reconcile one stored bank statement through the canonical path.

    The supplied password is used only for this operation and is never persisted.
    An empty password uses the saved password of the account.
    A successful reparse may enrich matches, import missing transactions, and
    emit the corresponding account balance snapshot. New rows of a statement
    that does not reconcile are held unless ``import_unreconciled`` is true.

    Args:
        statement_id: The ID of the statement.
        payload: The PDF password and the reparse options.
        response: The outgoing response. The route sets its cache headers.
        session: The database session of the request.

    Returns:
        The statement after the reparse. The route answers 422 when the reparse fails.
    """
    response.headers["Cache-Control"] = "no-store"
    if await get_bank_statement_detail(session, statement_id) is None:
        raise NotFoundException(detail="Bank statement not found")

    session.expunge_all()
    await session.rollback()
    succeeded = await retry_bank_statement_upload(
        statement_id,
        payload.password.get_secret_value(),
        import_unreconciled=payload.import_unreconciled,
    )
    if not succeeded:
        if await get_bank_statement_detail(session, statement_id) is None:
            raise NotFoundException(detail="Bank statement not found")
        raise UnprocessableEntityException(detail="Bank statement reparse failed")

    if statement := await get_bank_statement_detail(session, statement_id):
        return statement
    raise NotFoundException(detail="Bank statement not found")


@router.get("/statements/bank/{statement_id}")
async def bank_statement_detail(
    statement_id: Annotated[DatabaseId, Path()],
    response: Response,
    session: AsyncSessionDep,
) -> statement_schemas.BankStatementDetailResponse:
    """Return one bank statement with bounded reconciliation evidence.

    Args:
        statement_id: The ID of the statement.
        response: The outgoing response. The route sets its cache headers.
        session: The database session of the request.

    Returns:
        The statement. The route answers 404 when the statement does not exist.
    """
    response.headers["Cache-Control"] = "no-store"
    if statement := await get_bank_statement_detail(session, statement_id):
        return statement

    raise NotFoundException(detail="Bank statement not found")


def _held_rows_response(
    kind: StatementKind, statement_id: int, recon: dict
) -> statement_schemas.HeldRowsResponse:
    """Build the review state of the new rows from a stored reconciliation."""
    rows = [
        statement_schemas.HeldRowRead(
            key=entry["row_key"],
            state=state,
            date=entry["date"],
            amount=entry["amount"],
            direction=entry["direction"],
            narration=entry.get("narration"),
            transaction_id=entry.get("imported_txn_id"),
        )
        for entry in recon["missing"]
        if "row_key" in entry and (state := held_row_state(entry)) is not None
    ]
    return statement_schemas.HeldRowsResponse(
        statement_id=statement_id,
        kind=kind,
        unreconciled=bool(recon.get("unreconciled")),
        held_count=sum(1 for row in rows if row.state == "held"),
        ignored_count=sum(1 for row in rows if row.state == "ignored"),
        rows=rows,
    )


@router.get("/statements/{kind}/{statement_id}/held-rows")
async def statement_held_rows(
    kind: Annotated[StatementKind, Path()],
    statement_id: Annotated[DatabaseId, Path()],
    response: Response,
    session: AsyncSessionDep,
) -> statement_schemas.HeldRowsResponse:
    """Return the held, ignored and imported new rows of one statement.

    Args:
        kind: The statement kind: credit card or bank.
        statement_id: The ID of the statement.
        response: The outgoing response. The route sets its cache headers.
        session: The database session of the request.

    Returns:
        The new rows of the statement, grouped by state.
    """
    response.headers["Cache-Control"] = "no-store"
    recon = await stored_reconciliation(session, kind, statement_id)
    return _held_rows_response(kind, statement_id, recon)


@router.delete("/statements/{kind}/{statement_id}")
async def statement_delete(
    kind: Annotated[StatementKind, Path()],
    statement_id: Annotated[DatabaseId, Path()],
    response: Response,
    session: AsyncSessionDep,
    dry_run: Annotated[bool, Query()] = True,
) -> statement_schemas.StatementDeleteResponse:
    """Delete one statement and its PDF, as the web delete button does.

    The transactions of the statement stay and lose the link. ``dry_run``
    defaults to true: it counts those transactions and changes nothing.

    Args:
        kind: The statement kind: credit card or bank.
        statement_id: The ID of the statement.
        response: The outgoing response. The route sets its cache headers.
        session: The database session of the request.
        dry_run: Count only. Set false to delete.

    Returns:
        Whether the statement is gone and how many transactions lose the link.

    Raises:
        NotFoundException: No statement of that kind has the ID.
    """
    response.headers["Cache-Control"] = "no-store"
    unlinked = await delete_statement(session, kind, statement_id, dry_run=dry_run)
    if unlinked is None:
        raise NotFoundException(detail="Statement not found")
    return statement_schemas.StatementDeleteResponse(
        dry_run=dry_run,
        kind=kind,
        statement_id=statement_id,
        deleted=not dry_run,
        unlinked_transactions=unlinked,
    )


@router.post("/statements/{kind}/{statement_id}/held-rows")
async def statement_decide_held_rows(
    kind: Annotated[StatementKind, Path()],
    statement_id: Annotated[DatabaseId, Path()],
    decisions: Annotated[
        list[statement_schemas.HeldRowDecision],
        Body(min_length=1, max_length=500),
    ],
    response: Response,
    session: AsyncSessionDep,
) -> statement_schemas.HeldRowsResponse:
    """Import, ignore or unhold the held rows of one statement.

    The decisions apply together or not at all. An unknown key gives 404. A
    row whose state does not allow the action gives 409. A decision already
    in effect does nothing, so a repeated import creates no second row.

    Args:
        kind: The statement kind: credit card or bank.
        statement_id: The ID of the statement.
        decisions: One decision per held row. Each decision names the row key and the
            action.
        response: The outgoing response. The route sets its cache headers.
        session: The database session of the request.

    Returns:
        The new rows of the statement after the decisions, grouped by state.
    """
    response.headers["Cache-Control"] = "no-store"
    review = await review_held_rows(
        session,
        kind,
        statement_id,
        [HeldRowChoice(d.key, d.action) for d in decisions],
    )
    return _held_rows_response(kind, statement_id, review.recon)
