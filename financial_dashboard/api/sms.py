"""Read and ingest endpoints for SMS source records.

SMS ingestion parses and commits synchronously. Telegram dispatch runs after
commit so notification failure cannot leave database state half-written.
"""

import datetime
import logging
from typing import Annotated

from fastapi import APIRouter, Path, Query, Response

from financial_dashboard.api.query import inclusive_datetime_bounds
from financial_dashboard.core.deps import AsyncSessionDep
from financial_dashboard.exceptions import NotFoundException
from financial_dashboard.schemas import sms as sms_schemas
from financial_dashboard.schemas.common import DatabaseId
from financial_dashboard.schemas.sms import SmsIngestRequest
from financial_dashboard.services.linker import build_link_context
from financial_dashboard.services.parse_previews import preview_sms_parse
from financial_dashboard.services.settings import (
    get_telegram_chat_id,
    should_notify_transactions,
)
from financial_dashboard.services.sms import _ingest_sms_no_commit
from financial_dashboard.services.sms_pipeline import process_sms_row
from financial_dashboard.services.sms_reads import (
    get_sms_by_ids,
    get_sms_detail,
    list_sms,
)
from financial_dashboard.services.telegram import (
    send_enrichment_notification,
    send_transaction_notification,
)
from financial_dashboard.web.sms import (
    ReparseAllSmsResponse,
    reparse_all_failed_sms,
    reparse_sms as reparse_sms_service,
)

logger = logging.getLogger(__name__)

router = APIRouter()


@router.get("/sms")
async def sms_list(
    session: AsyncSessionDep,
    limit: Annotated[int, Query(ge=1, le=100)] = 50,
    offset: Annotated[int, Query(ge=0, le=1_000_000)] = 0,
    sms_id: Annotated[DatabaseId | None, Query()] = None,
    bank: Annotated[str | None, Query(min_length=1, max_length=64)] = None,
    status: Annotated[str | None, Query(min_length=1, max_length=32)] = None,
    transaction_id: Annotated[DatabaseId | None, Query()] = None,
    parser_type: Annotated[str | None, Query(min_length=1, max_length=128)] = None,
    date_from: datetime.date | None = None,
    date_to: datetime.date | None = None,
) -> sms_schemas.SmsListResponse:
    """List a bounded page of SMS metadata without raw message bodies.

    Args:
        session: The database session of the request.
        limit: The maximum number of rows in the page.
        offset: The number of rows to skip before the page starts.
        sms_id: Keep only the SMS with this ID.
        bank: Keep only the SMS of this bank.
        status: Keep only the SMS with this processing status.
        transaction_id: Keep only the SMS that is linked to this transaction.
        parser_type: Keep only the SMS whose transaction has this parser type.
        date_from: The first day of the received-date range.
        date_to: The last day of the received-date range.

    Returns:
        One page of SMS summaries.
    """
    date_bounds = inclusive_datetime_bounds(date_from, date_to)

    return await list_sms(
        session,
        limit=limit,
        offset=offset,
        sms_id=sms_id,
        bank=bank,
        status=status,
        transaction_id=transaction_id,
        parser_type=parser_type,
        date_from=date_bounds.start,
        date_to=date_bounds.end,
    )


@router.post("/sms/batch")
async def sms_batch(
    payload: sms_schemas.SmsBatchRequest,
    session: AsyncSessionDep,
) -> sms_schemas.SmsBatchResponse:
    """Return SMS summaries for an ordered, explicit set of IDs.

    Args:
        payload: The IDs of the SMS to load.
        session: The database session of the request.

    Returns:
        The summaries of the requested SMS.
    """
    return await get_sms_by_ids(session, payload.ids)


@router.get("/sms/{sms_id}")
async def sms_detail(
    sms_id: Annotated[DatabaseId, Path()],
    response: Response,
    session: AsyncSessionDep,
) -> sms_schemas.SmsDetailResponse:
    """Return one SMS with a bounded raw body and linked transactions.

    Args:
        sms_id: The ID of the SMS.
        response: The outgoing response. The route sets its cache headers.
        session: The database session of the request.

    Returns:
        The SMS. The route answers 404 when the SMS does not exist.
    """
    response.headers["Cache-Control"] = "no-store"
    if sms := await get_sms_detail(session, sms_id):
        return sms

    raise NotFoundException(detail="SMS not found")


@router.post("/sms/{sms_id}/parse-preview")
async def sms_parse_preview(
    sms_id: Annotated[DatabaseId, Path()],
    response: Response,
    session: AsyncSessionDep,
) -> sms_schemas.SmsParsePreviewResponse:
    """Parse one stored SMS and project merge behavior without side effects.

    Args:
        sms_id: The ID of the SMS.
        response: The outgoing response. The route sets its cache headers.
        session: The database session of the request.

    Returns:
        The result of the parse. The route answers 404 when the SMS does not exist.
    """
    response.headers["Cache-Control"] = "no-store"
    if preview := await preview_sms_parse(session, sms_id):
        return preview

    raise NotFoundException(detail="SMS not found")


@router.post("/sms/reparse-all-failed")
async def sms_reparse_all_failed(
    response: Response, session: AsyncSessionDep
) -> ReparseAllSmsResponse:
    """Reparse every SMS that is pending or in error, as the web button does.

    Args:
        response: The outgoing response. The route sets its cache headers.
        session: The database session of the request.

    Returns:
        The counts of SMS that were processed, enriched, skipped or still fail.
    """
    response.headers["Cache-Control"] = "no-store"
    return await reparse_all_failed_sms(session)


@router.post("/sms/{sms_id}/reparse")
async def sms_reparse(
    sms_id: Annotated[DatabaseId, Path()],
    session: AsyncSessionDep,
    force_new: Annotated[bool, Query()] = False,
) -> sms_schemas.ReparseSmsResponse:
    """Run the canonical SMS reparse behavior through the JSON API.

    Args:
        sms_id: The ID of the SMS.
        session: The database session of the request.
        force_new: Create a new transaction even when the SMS looks like a duplicate of
            an existing one.

    Returns:
        The outcome of the reparse.
    """
    return await reparse_sms_service(sms_id, force_new, session)


@router.post(
    "/sms",
    status_code=201,
    response_class=Response,
    responses={
        201: {"description": "SMS stored and processed"},
        204: {"description": "Duplicate — existing row, no change"},
    },
)
async def post_sms(
    payload: SmsIngestRequest,
    session: AsyncSessionDep,
) -> Response:
    """Store, parse, and reconcile one forwarded SMS before notifying.

    Args:
        payload: The forwarded SMS.
        session: The database session of the request.

    Returns:
        An empty 201 response for a new SMS. An empty 204 response for an SMS that is
        already stored.
    """
    primary: dict | None = None
    enrichment: tuple[int, object, dict] | None = None
    outcome = None

    async with session.begin():
        sms_row, stored = await _ingest_sms_no_commit(session, payload)
        if not stored:
            return Response(status_code=204)
        sms_id = sms_row.id
        link_ctx = await build_link_context(session)
        # Keep the raw SMS when processing fails, so a reparse can retry it.
        try:
            async with session.begin_nested():
                outcome = await process_sms_row(session, sms_row, link_ctx)
        except Exception as exc:
            logger.exception("Processing failed for SMS %s", sms_id)
            sms_row.status = "error"
            sms_row.parse_error = f"Processing failed: {type(exc).__name__}"
            outcome = None
        else:
            primary = outcome.primary_notification
            enrichment = outcome.enrichment_notification

    if should_notify_transactions() and outcome is not None:
        chat_id = get_telegram_chat_id()
        if primary is not None:
            try:
                await send_transaction_notification(
                    outcome.transaction_id or 0, primary, chat_id, source="sms"
                )
            except Exception as exc:
                logger.warning("Telegram primary dispatch failed: %s", exc)
        if enrichment is not None:
            txn_id, diff, txn_info = enrichment
            try:
                await send_enrichment_notification(
                    txn_id, diff, chat_id, source="sms", txn_info=txn_info
                )
            except Exception as exc:
                logger.warning("Telegram enrichment dispatch failed: %s", exc)

    if outcome is not None and outcome.pending_payment_check is not None:
        from financial_dashboard.services.reminders import check_payment_received

        try:
            await check_payment_received(*outcome.pending_payment_check)
        except Exception as exc:
            logger.warning("Payment-received check failed for SMS-derived txn: %s", exc)

    if outcome is not None and outcome.pending_disambiguation is not None:
        from financial_dashboard.services.telegram import send_disambiguation_prompt

        try:
            await send_disambiguation_prompt(
                outcome.pending_disambiguation, get_telegram_chat_id()
            )
        except Exception as exc:
            logger.warning("Disambiguation prompt failed: %s", exc)

    if outcome is not None and outcome.pending_duplicate_disambiguation is not None:
        from financial_dashboard.services.telegram import (
            send_duplicate_disambiguation_prompt,
        )

        try:
            await send_duplicate_disambiguation_prompt(
                outcome.pending_duplicate_disambiguation, get_telegram_chat_id()
            )
        except Exception as exc:
            logger.warning("Duplicate disambiguation prompt failed: %s", exc)

    return Response(status_code=201)
