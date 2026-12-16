"""JSON endpoints for reading and editing transactions."""

import datetime
from decimal import Decimal
from typing import Annotated

from fastapi import APIRouter, Path, Query, status
from fastapi.responses import FileResponse
from pydantic import Field

from financial_dashboard.api.query import validate_date_range
from financial_dashboard.core.deps import AsyncSessionDep
from financial_dashboard.exceptions import (
    BadRequestException,
    ConflictException,
    NotFoundException,
)
from financial_dashboard.schemas import transactions as transaction_schemas
from financial_dashboard.schemas.common import DatabaseId
from financial_dashboard.schemas.transactions import (
    TransactionCategoryResponse,
    TransactionCategoryUpdate,
    TransactionDeleteBatchRequest,
    TransactionDeleteResponse,
    TransactionExcludeResponse,
    TransactionExcludeUpdate,
    TransactionMergeBatchRequest,
    TransactionMergeResponse,
    TransactionNoteResponse,
    TransactionNoteUpdate,
    TransactionBulkTagRequest,
    TransactionBulkTagResponse,
    TransactionRelinkResponse,
    TransactionRelinkUpdate,
    TransactionTagsResponse,
    TransactionTagsUpdate,
    TransactionVoidResponse,
    TransactionVoidUpdate,
)
from financial_dashboard.services.duplicate_merge import (
    BatchRefused,
    merge_duplicates,
)
from financial_dashboard.services.categorization.vocabulary import (
    create_category,
    list_categories,
    refresh_vocab_cache,
)
from financial_dashboard.services.cashflow.buckets import label_for_slug
from financial_dashboard.services.phantom_delete import delete_phantoms
from financial_dashboard.services.transaction_reads import (
    get_transaction_detail,
    get_transactions_by_ids,
    list_transactions,
)
from financial_dashboard.services.transaction_tags import (
    bulk_add_tag,
    bulk_remove_tag,
    set_transaction_tags,
)
from financial_dashboard.services.transactions import (
    RelinkError,
    apply_transaction_changes,
    relink_transaction,
    set_transaction_excluded,
    set_transaction_voided,
    update_transaction_category,
    update_transaction_note,
)
from financial_dashboard.services.transaction_attachments import (
    AttachmentError,
    detect_attachment_type,
    resolve_attachment_path,
)

router = APIRouter()


@router.get("/transactions")
async def transactions_list(
    session: AsyncSessionDep,
    limit: Annotated[int, Query(ge=1, le=100)] = 50,
    offset: Annotated[int, Query(ge=0, le=1_000_000)] = 0,
    transaction_id: Annotated[DatabaseId | None, Query()] = None,
    account_id: Annotated[DatabaseId | None, Query()] = None,
    card_id: Annotated[DatabaseId | None, Query()] = None,
    email_id: Annotated[DatabaseId | None, Query()] = None,
    sms_message_id: Annotated[DatabaseId | None, Query()] = None,
    statement_upload_id: Annotated[DatabaseId | None, Query()] = None,
    bank_statement_upload_id: Annotated[DatabaseId | None, Query()] = None,
    date_from: datetime.date | None = None,
    date_to: datetime.date | None = None,
    direction: Annotated[str | None, Query(min_length=1, max_length=16)] = None,
    currency: Annotated[str | None, Query(min_length=1, max_length=8)] = None,
    amount: Annotated[Decimal | None, Query(ge=0, le=9_999_999_999.99)] = None,
    bank: Annotated[str | None, Query(min_length=1, max_length=64)] = None,
    email_type: Annotated[str | None, Query(min_length=1, max_length=128)] = None,
    source: Annotated[str | None, Query(min_length=1, max_length=32)] = None,
    category: Annotated[
        list[Annotated[str, Field(min_length=1, max_length=128)]] | None,
        Query(max_length=50),
    ] = None,
    q: Annotated[str | None, Query(min_length=1, max_length=256)] = None,
    counterparty_search: Annotated[
        str | None, Query(min_length=1, max_length=256)
    ] = None,
    exclude_from_cashflow: bool | None = None,
    review_status: Annotated[str | None, Query(min_length=1, max_length=32)] = None,
    reference_number: Annotated[str | None, Query(min_length=1, max_length=256)] = None,
    tag: Annotated[str | None, Query(min_length=1, max_length=65)] = None,
) -> transaction_schemas.TransactionListResponse:
    """List a bounded page of transactions matching optional filters.

    ``category`` repeats to match any of several slugs. ``q`` is a
    case-insensitive literal substring search over the row's text fields.

    Args:
        session: The database session of the request.
        limit: The maximum number of rows in the page.
        offset: The number of rows to skip before the page starts.
        transaction_id: Keep only the transaction with this ID.
        account_id: Keep only the transactions of this account.
        card_id: Keep only the transactions of this card.
        email_id: Keep only the transactions that came from this email.
        sms_message_id: Keep only the transactions that came from this SMS.
        statement_upload_id: Keep only the transactions of this credit-card statement.
        bank_statement_upload_id: Keep only the transactions of this bank statement.
        date_from: The first day of the transaction-date range.
        date_to: The last day of the transaction-date range.
        direction: Keep only debits or only credits.
        amount: Keep only the transactions with this exact amount.
        bank: Keep only the transactions of this bank.
        email_type: Keep only the transactions with this parser type.
        source: Keep only the transactions from this ingestion source.
        category: Keep only the transactions in one of these category slugs.
        q: Text to find in the text fields of the row.
        exclude_from_cashflow: Keep only the rows excluded from cashflow when true, only
            the included rows when false.
        review_status: Keep only the transactions with this review status.
        reference_number: Keep only the transactions with this reference number.
        tag: Keep only the transactions that carry this tag. A leading ``#`` is
            optional.

    Returns:
        One page of transaction summaries.
    """
    validate_date_range(date_from, date_to)

    return await list_transactions(
        session,
        limit=limit,
        offset=offset,
        transaction_id=transaction_id,
        account_id=account_id,
        card_id=card_id,
        email_id=email_id,
        sms_message_id=sms_message_id,
        statement_upload_id=statement_upload_id,
        bank_statement_upload_id=bank_statement_upload_id,
        date_from=date_from,
        date_to=date_to,
        direction=direction,
        currency=currency,
        amount=amount,
        bank=bank,
        email_type=email_type,
        source=source,
        categories=category,
        review_status=review_status,
        reference_number=reference_number,
        tag=tag,
        search=q,
        counterparty_search=counterparty_search,
        excluded=exclude_from_cashflow,
    )


@router.post("/transactions/batch")
async def transactions_batch(
    payload: transaction_schemas.TransactionBatchRequest,
    session: AsyncSessionDep,
) -> transaction_schemas.TransactionBatchResponse:
    """Return transaction summaries for an ordered, explicit set of IDs.

    Args:
        payload: The IDs of the transactions to load.
        session: The database session of the request.

    Returns:
        The summaries of the requested transactions.
    """
    return await get_transactions_by_ids(session, payload.ids)


@router.post("/transactions/merge-batch")
async def transactions_merge_batch(
    payload: TransactionMergeBatchRequest,
    session: AsyncSessionDep,
) -> TransactionMergeResponse:
    """Merge duplicate rows into their keepers, all or nothing.

    A dry run writes nothing. A refused pair refuses the whole batch.

    Args:
        payload: The duplicate and keeper pairs, and the dry-run flag.
        session: The database session of the request.

    Returns:
        The result of each merge. The route answers 409 with the refused pairs when a
        pair is refused.
    """
    try:
        return await merge_duplicates(session, payload.pairs, dry_run=payload.dry_run)
    except BatchRefused as exc:
        raise ConflictException(detail={"refused": exc.refusals}) from exc


@router.post("/transactions/delete-batch")
async def transactions_delete_batch(
    payload: TransactionDeleteBatchRequest,
    session: AsyncSessionDep,
) -> TransactionDeleteResponse:
    """Delete phantom statement rows, all or nothing.

    A dry run writes nothing. A refused row refuses the whole batch.

    Args:
        payload: The IDs of the rows to delete, the reason and the dry-run flag.
        session: The database session of the request.

    Returns:
        The result of the delete. The route answers 409 with the refused rows when a row
        is refused.
    """
    try:
        return await delete_phantoms(
            session, payload.ids, reason=payload.reason, dry_run=payload.dry_run
        )
    except BatchRefused as exc:
        raise ConflictException(detail={"refused": exc.refusals}) from exc


@router.post("/transactions/tags/bulk-add")
async def transactions_bulk_add_tag(
    payload: TransactionBulkTagRequest,
    session: AsyncSessionDep,
) -> TransactionBulkTagResponse:
    """Add one tag to an explicit set of transactions.

    Args:
        payload: The transaction IDs and the tag.
        session: The database session of the request.

    Returns:
        The tag and the count of changed transactions. The route answers 400 for
        an invalid tag.
    """
    try:
        result = await bulk_add_tag(session, payload.ids, payload.tag)
    except ValueError as exc:
        raise BadRequestException(detail=str(exc)) from exc
    return TransactionBulkTagResponse(
        ok=True, tag=result.tag, updated_count=result.updated_count
    )


@router.post("/transactions/tags/bulk-remove")
async def transactions_bulk_remove_tag(
    payload: TransactionBulkTagRequest,
    session: AsyncSessionDep,
) -> TransactionBulkTagResponse:
    """Remove one tag from an explicit set of transactions.

    Args:
        payload: The transaction IDs and the tag.
        session: The database session of the request.

    Returns:
        The tag and the count of changed transactions. The route answers 400 for
        an invalid tag.
    """
    try:
        result = await bulk_remove_tag(session, payload.ids, payload.tag)
    except ValueError as exc:
        raise BadRequestException(detail=str(exc)) from exc
    return TransactionBulkTagResponse(
        ok=True, tag=result.tag, updated_count=result.updated_count
    )


@router.post("/transactions/apply")
async def transactions_apply(
    payload: transaction_schemas.TransactionApplyRequest,
    session: AsyncSessionDep,
) -> transaction_schemas.TransactionApplyResponse:
    """Apply note, category, exclusion and void changes to many rows at once.

    ``dry_run`` defaults to true and writes nothing. One invalid change rejects
    the whole request with a 400 that lists each invalid change, and nothing is
    written. The response shows the before and after value of each field that
    changes, and the ids where nothing changes.

    Args:
        payload: The changes per transaction and the dry-run flag.
        session: The database session of the request.

    Returns:
        The changed fields per transaction and the IDs without a change.
    """
    try:
        result = await apply_transaction_changes(
            session, payload.changes, dry_run=payload.dry_run
        )
    except ValueError as exc:
        raise BadRequestException(detail={"errors": exc.args[0]}) from exc
    return transaction_schemas.TransactionApplyResponse(
        dry_run=payload.dry_run, changed=result.changed, unchanged=result.unchanged
    )


@router.get("/categories")
async def categories_list(
    session: AsyncSessionDep,
) -> transaction_schemas.CategoryListResponse:
    """List every category slug with its bank-scope cashflow bucket.

    Args:
        session: The database session of the request.

    Returns:
        The categories.
    """
    return await list_categories(session)


@router.post("/categories", status_code=status.HTTP_201_CREATED)
async def category_create(
    payload: transaction_schemas.CategoryCreate, session: AsyncSessionDep
) -> transaction_schemas.CategoryRead:
    """Create a user category that counts in its stored cashflow bucket.

    Args:
        payload: The category name and its bucket, ``expense`` or ``income``.
        session: Request session.

    Returns:
        The new category.

    Raises:
        UnprocessableEntityException: The name does not make a valid slug.
        ConflictException: The slug is a built-in or already has a bucket.
    """
    category = await create_category(session, payload.slug, payload.bucket)
    await session.commit()
    await refresh_vocab_cache(session)
    return transaction_schemas.CategoryRead(
        slug=category.slug,
        label=label_for_slug(category.slug),
        active=category.active,
        bucket=payload.bucket,
    )


@router.get("/transactions/{txn_id}")
async def transaction_detail(
    txn_id: Annotated[DatabaseId, Path()],
    session: AsyncSessionDep,
) -> transaction_schemas.TransactionDetailResponse:
    """Return one transaction with attribution and source provenance.

    Args:
        txn_id: The ID of the transaction.
        session: The database session of the request.

    Returns:
        The transaction. The route answers 404 when the transaction does not exist.
    """
    if transaction := await get_transaction_detail(session, txn_id):
        return transaction

    raise NotFoundException(detail="Transaction not found")


@router.get("/transactions/{txn_id}/attachment")
async def transaction_attachment(
    txn_id: Annotated[DatabaseId, Path()],
    session: AsyncSessionDep,
) -> FileResponse:
    """Serve one stored receipt through the API's normal auth dependency.

    Args:
        txn_id: The ID of the transaction.
        session: The database session of the request.

    Returns:
        The receipt file. An image shows inline and any other type downloads. The route
        answers 404 when the transaction has no readable receipt.
    """
    from financial_dashboard.db import Transaction

    transaction = await session.get(Transaction, txn_id)
    if transaction is None or transaction.attachment_path is None:
        raise NotFoundException(detail="Transaction attachment not found")
    try:
        target = resolve_attachment_path(transaction.attachment_path)
        with target.open("rb") as stored:
            media_type, suffix = detect_attachment_type(stored.read(16))
    except (AttachmentError, OSError) as exc:
        raise NotFoundException(detail="Transaction attachment not found") from exc
    disposition = "inline" if media_type.startswith("image/") else "attachment"
    filename = f"transaction-{txn_id}-receipt{suffix}"
    return FileResponse(
        target,
        media_type=media_type,
        filename=filename,
        content_disposition_type=disposition,
    )


@router.post("/transactions/{txn_id}/tags")
async def update_tags(
    txn_id: Annotated[DatabaseId, Path()],
    payload: TransactionTagsUpdate,
    session: AsyncSessionDep,
) -> TransactionTagsResponse:
    """Replace the tags on one transaction.

    Args:
        txn_id: The ID of the transaction.
        payload: The full new list of tags.
        session: The database session of the request.

    Returns:
        The stored tags. The route answers 400 for an invalid tag and 404 when the
        transaction does not exist.
    """
    try:
        result = await set_transaction_tags(session, txn_id, payload.tags)
    except ValueError as exc:
        raise BadRequestException(detail=str(exc)) from exc
    if not result.found:
        raise NotFoundException(detail="Transaction not found")
    return TransactionTagsResponse(ok=True, tags=result.tags)


@router.post("/transactions/{txn_id}/note")
async def update_note(
    txn_id: Annotated[DatabaseId, Path()],
    payload: TransactionNoteUpdate,
    session: AsyncSessionDep,
) -> TransactionNoteResponse:
    """Replace the operator note on one transaction.

    Args:
        txn_id: The ID of the transaction.
        payload: The new note.
        session: The database session of the request.

    Returns:
        The stored note. The route answers 404 when the transaction does not exist.
    """
    ok, note = await update_transaction_note(session, txn_id, payload.note)
    if ok:
        return TransactionNoteResponse(ok=True, note=note)

    raise NotFoundException(detail="Transaction not found")


@router.post("/transactions/{txn_id}/category")
async def update_category(
    txn_id: Annotated[DatabaseId, Path()],
    payload: TransactionCategoryUpdate,
    session: AsyncSessionDep,
) -> TransactionCategoryResponse:
    """Set or clear the manual category on one transaction.

    Args:
        txn_id: The ID of the transaction.
        payload: The category slug, or no slug to clear the manual category.
        session: The database session of the request.

    Returns:
        The stored category. The route answers 400 for an invalid category and 404 when
        the transaction does not exist.
    """
    try:
        ok, category = await update_transaction_category(
            session, txn_id, payload.category
        )
    except ValueError as exc:
        raise BadRequestException(detail=str(exc)) from exc

    if ok:
        return TransactionCategoryResponse(ok=True, category=category)

    raise NotFoundException(detail="Transaction not found")


@router.post("/transactions/{txn_id}/exclude")
async def update_exclude(
    txn_id: Annotated[DatabaseId, Path()],
    payload: TransactionExcludeUpdate,
    session: AsyncSessionDep,
) -> TransactionExcludeResponse:
    """Set whether one transaction is dropped from the cashflow report.

    Args:
        txn_id: The ID of the transaction.
        payload: The new exclusion state.
        session: The database session of the request.

    Returns:
        The stored exclusion state. The route answers 404 when the transaction does not
        exist.
    """
    ok, state = await set_transaction_excluded(
        session, txn_id, payload.exclude_from_cashflow
    )
    if ok:
        return TransactionExcludeResponse(ok=True, exclude_from_cashflow=state)

    raise NotFoundException(detail="Transaction not found")


@router.post("/transactions/{txn_id}/void")
async def update_void(
    txn_id: Annotated[DatabaseId, Path()],
    payload: TransactionVoidUpdate,
    session: AsyncSessionDep,
) -> TransactionVoidResponse:
    """Void a transaction, or undo the void.

    Args:
        txn_id: The ID of the transaction.
        payload: The new void state.
        session: The database session of the request.

    Returns:
        The stored void state. The route answers 400 when the change is not allowed and
        404 when the transaction does not exist.
    """
    try:
        ok, state = await set_transaction_voided(session, txn_id, payload.voided)
    except ValueError as exc:
        raise BadRequestException(detail=str(exc)) from exc
    if ok:
        return TransactionVoidResponse(ok=True, voided=state)

    raise NotFoundException(detail="Transaction not found")


@router.post("/transactions/{txn_id}/relink")
async def relink(
    txn_id: Annotated[DatabaseId, Path()],
    payload: TransactionRelinkUpdate,
    session: AsyncSessionDep,
) -> TransactionRelinkResponse:
    """Manually set or clear a transaction's account and card attribution.

    When only ``card_id`` is supplied, the service derives the account from the
    card. A newly linked CC payment may update statement payment tracking.

    Args:
        txn_id: The ID of the transaction.
        payload: The account and card to link, or empty values to clear the link.
        session: The database session of the request.

    Returns:
        The new account and card of the transaction. The route answers 400 for an
        invalid link and 404 when the transaction does not exist.
    """
    try:
        result = await relink_transaction(
            session,
            txn_id,
            account_id=payload.account_id,
            card_id=payload.card_id,
        )
    except RelinkError as exc:
        raise BadRequestException(detail=exc.message) from exc

    if result is None:
        raise NotFoundException(detail="Transaction not found")

    return TransactionRelinkResponse(
        ok=True,
        account_id=result.account_id,
        card_id=result.card_id,
        account_label=result.account_label,
        card_label=result.card_label,
        statement_marked_paid=result.statement_marked_paid,
    )
