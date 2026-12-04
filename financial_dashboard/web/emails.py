"""Email HTML routes."""

import asyncio
import logging
from datetime import date, datetime
from decimal import Decimal
from typing import Annotated, Literal, NamedTuple
from urllib.parse import urlencode

from fastapi import APIRouter, Depends, Query, Request as FastAPIRequest
from fastapi.responses import HTMLResponse
from sqlalchemy import func, or_, select
from sqlalchemy.exc import IntegrityError, MultipleResultsFound
from sqlalchemy.ext.asyncio import AsyncSession

from financial_dashboard.core.crypto import decrypt_credentials
from financial_dashboard.core.deps import get_session
from financial_dashboard.core.templating import get_templates
from financial_dashboard.db import (
    Account,
    BankStatementUpload,
    Card,
    CasUpload,
    Email,
    EmailSource,
    FetchRule,
    StatementUpload,
    Transaction,
)
from financial_dashboard.exceptions import (
    BadRequestException,
    ConflictException,
    InternalServerException,
    NotFoundException,
    UnprocessableEntityException,
)
from financial_dashboard.integrations.email.body import (
    _extract_html_body,
    _extract_text_body,
    _save_failed_email,
    load_or_fetch_raw_email,
)
from financial_dashboard.integrations.email.imap_gmail import _fetch_gmail_single_sync
from financial_dashboard.integrations.email.jmap_fastmail import (
    _fetch_fastmail_single_sync,
)
from financial_dashboard.schemas.emails import (
    ReparseAllFailedResponse,
    ReparseEmailResponse,
)
from financial_dashboard.services.cc_disambiguation import (
    resolve_cc_payment_account,
    should_auto_reconcile_statement,
)
from financial_dashboard.services.categorization.self_transfer import (
    apply_reference_self_transfer_rule,
)
from financial_dashboard.services.email_attachments import (
    lock_email_for_attachment,
)
from financial_dashboard.services.emails import (
    _COMPLETION_ROLE,
    complete_email_reference,
    parse_email_by_kind,
)
from financial_dashboard.services.ledger_gate import non_ledger_kind
from financial_dashboard.services.linker import build_link_context, link_transaction
from financial_dashboard.services.reminders import check_payment_received
from financial_dashboard.services.txn_merge import (
    DUP_DEFER_NOTE,
    _alias_must_not_replace,
    DUP_DEFER_PREFIX,
    EnrichmentDiff,
    find_match,
    merge_transaction,
    sync_counterparty_source,
)
from financial_dashboard.services.settings import (
    get_telegram_chat_id,
    should_notify_transactions,
)
from financial_dashboard.services.telegram import (
    build_account_label,
    send_disambiguation_prompt,
    send_enrichment_notification,
    send_transaction_notification,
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


@router.get("/emails", response_class=HTMLResponse)
async def email_list(
    request: FastAPIRequest,
    page: Annotated[int, Query(ge=1)] = 1,
    page_size: Annotated[int, Query(ge=1, le=200)] = 50,
    bank: Annotated[str | None, Query(description="Filter by bank (via rule)")] = None,
    provider: Annotated[
        str | None, Query(description="Filter by email provider")
    ] = None,
    status: Annotated[
        str | None, Query(description="Filter by processing status")
    ] = None,
    date_from: Annotated[
        str | None, Query(description="Received on/after (YYYY-MM-DD)")
    ] = None,
    date_to: Annotated[
        str | None, Query(description="Received on/before (YYYY-MM-DD)")
    ] = None,
    q: Annotated[
        str | None, Query(description="Case-insensitive search over sender and subject")
    ] = None,
    session: AsyncSession = Depends(get_session),
):
    stmt = select(Email)
    needs_rule_join = bool(bank)
    if needs_rule_join:
        stmt = stmt.join(FetchRule, Email.rule_id == FetchRule.id).where(
            FetchRule.bank == bank
        )
    if provider:
        stmt = stmt.where(Email.provider == provider)
    if status:
        stmt = stmt.where(Email.status == status)
    if date_from:
        try:
            stmt = stmt.where(Email.received_at >= date.fromisoformat(date_from))
        except ValueError:
            pass
    if date_to:
        try:
            end_of_day = datetime.combine(
                date.fromisoformat(date_to), datetime.max.time()
            )
            stmt = stmt.where(Email.received_at <= end_of_day)
        except ValueError:
            pass
    if q:
        like = f"%{q}%"
        stmt = stmt.where(or_(Email.sender.ilike(like), Email.subject.ilike(like)))

    total_count = (
        await session.execute(select(func.count()).select_from(stmt.subquery()))
    ).scalar() or 0
    failed_count = (
        await session.execute(
            select(func.count(Email.id)).where(Email.status == "failed")
        )
    ).scalar() or 0
    total_pages = max(1, (total_count + page_size - 1) // page_size)
    page = max(1, min(page, total_pages))
    offset = (page - 1) * page_size
    page_window = sorted(
        set(
            [1]
            + list(range(max(1, page - 2), min(total_pages, page + 2) + 1))
            + [total_pages]
        )
    )

    stmt = stmt.order_by(Email.id.desc()).offset(offset).limit(page_size)
    emails = (await session.execute(stmt)).scalars().all()

    bank_result = await session.execute(select(FetchRule.bank).distinct())
    banks = sorted([row[0] for row in bank_result.all() if row[0]])
    provider_result = await session.execute(select(Email.provider).distinct())
    providers = sorted([row[0] for row in provider_result.all() if row[0]])

    filters = {
        "bank": bank,
        "provider": provider,
        "status": status,
        "date_from": date_from,
        "date_to": date_to,
        "q": q,
    }
    qs_items: dict[str, str] = {k: v for k, v in filters.items() if v}
    if page_size != 50:
        qs_items["page_size"] = str(page_size)
    base_qs = urlencode(qs_items)

    return templates.TemplateResponse(
        request,
        "emails.html",
        {
            "active_page": "emails",
            "emails": emails,
            "banks": banks,
            "providers": providers,
            "filters": filters,
            "page": page,
            "page_size": page_size,
            "total_count": total_count,
            "total_pages": total_pages,
            "page_window": page_window,
            "failed_count": failed_count,
            "base_qs": base_qs,
        },
    )


async def _load_email(
    session: AsyncSession, email_id: int
) -> tuple[Email, Transaction | None] | None:
    """Load an Email with its linked Transaction (if any), or None."""
    result = await session.execute(
        select(Email, Transaction)
        .outerjoin(Transaction, Transaction.email_id == Email.id)
        .where(Email.id == email_id)
    )
    row = result.first()
    if not row:
        return None
    return tuple(row)  # type: ignore[return-value]


@router.get("/emails/{email_id}/detail", response_class=HTMLResponse)
async def email_detail(
    email_id: int,
    request: FastAPIRequest,
    session: AsyncSession = Depends(get_session),
):
    loaded = await _load_email(session, email_id)
    if loaded is None:
        return HTMLResponse("<p>Email not found.</p>", 404)
    email_row, txn = loaded
    return templates.TemplateResponse(
        request,
        "partials/email_detail.html",
        {"email": email_row, "txn": txn},
    )


@router.get("/emails/{email_id}", response_class=HTMLResponse)
async def email_page(
    email_id: int,
    request: FastAPIRequest,
    session: AsyncSession = Depends(get_session),
):
    loaded = await _load_email(session, email_id)
    if loaded is None:
        return HTMLResponse("<p>Email not found.</p>", 404)
    email_row, txn = loaded
    return templates.TemplateResponse(
        request,
        "email_page.html",
        {
            "active_page": "emails",
            "email": email_row,
            "txn": txn,
        },
    )


@router.get("/emails/{email_id}/original", response_class=HTMLResponse)
async def view_original_email(
    email_id: int,
    session: AsyncSession = Depends(get_session),
):
    email_row = await session.get(Email, email_id)
    if not email_row or not email_row.source_id or not email_row.remote_id:
        return HTMLResponse("<p>Original email not available.</p>", 404)
    source = await session.get(EmailSource, email_row.source_id)
    if not source:
        return HTMLResponse("<p>Email source not found.</p>", 404)

    creds = decrypt_credentials(source.credentials)

    if source.provider == "gmail":
        raw = await asyncio.to_thread(
            _fetch_gmail_single_sync,
            creds["user"],
            creds["app_password"],
            email_row.remote_id,
        )
    elif source.provider == "fastmail":
        raw = await asyncio.to_thread(
            _fetch_fastmail_single_sync, creds["token"], email_row.remote_id
        )
    else:
        return HTMLResponse("<p>Unknown provider.</p>", 400)

    if not raw:
        return HTMLResponse("<p>Could not fetch original email from provider.</p>", 502)

    html_body = _extract_html_body(raw)
    if not html_body:
        # Fallback to plain text
        text_body = _extract_text_body(raw)
        import html

        html_body = (
            f"<pre>{html.escape(text_body)}</pre>"
            if text_body
            else "<p>No content.</p>"
        )

    # Return with restrictive headers
    return HTMLResponse(
        html_body,
        headers={
            "Content-Security-Policy": "default-src 'none'; style-src 'unsafe-inline'; img-src data: https:;",
            "X-Content-Type-Options": "nosniff",
            "Referrer-Policy": "no-referrer",
            "Cache-Control": "no-store",
        },
    )


class _ReparseTxnResult(NamedTuple):
    """Side-effects of upserting one reparsed email's transaction, surfaced to
    the caller so it can fire Telegram / payment-check / disambiguation
    outside the DB transaction boundary."""

    txn_id: int | None
    deferred_noop: bool
    pending_payment_check: tuple[int, int, Decimal] | None
    pending_disambiguation: dict | None
    enrichment_diff: object | None = None
    """Set when this email changed a row that already existed. The caller
    then sends an enrichment message."""
    joined_existing_row: bool = False
    """True when this email joined a row that already existed. The caller
    then sends no message about a new transaction."""


async def _mark_recognized_non_transaction_skipped(
    session: AsyncSession,
    email_id: int,
    *,
    expected_status: str | None,
    expected_error: str | None,
) -> Literal["updated", "ineligible", "missing", "stale"]:
    """Persist a recognized no-ledger parse result without clobbering races.

    Args:
        session: Request session whose prior read transaction has been closed.
        email_id: Stored email to mark as skipped.
        expected_status: Status observed before provider I/O and parsing.
        expected_error: Error observed before provider I/O and parsing.

    Returns:
        ``updated`` when the row was changed, ``ineligible`` when it is not a
        failed and unlinked email, ``missing`` when it disappeared, or ``stale``
        when its state changed during loading and parsing.
    """
    async with session.begin():
        email_row = await lock_email_for_attachment(session, email_id)
        if email_row is None:
            return "missing"
        if email_row.status != expected_status or email_row.error != expected_error:
            return "stale"
        if email_row.status != "failed":
            return "ineligible"

        has_ledger_link = await session.scalar(
            select(
                or_(
                    select(Transaction.id)
                    .where(Transaction.email_id == email_id)
                    .exists(),
                    select(StatementUpload.id)
                    .where(StatementUpload.email_id == email_id)
                    .exists(),
                    select(BankStatementUpload.id)
                    .where(BankStatementUpload.email_id == email_id)
                    .exists(),
                    select(CasUpload.id).where(CasUpload.email_id == email_id).exists(),
                )
            )
        )
        if has_ledger_link:
            return "ineligible"

        email_row.status = "skipped"
        email_row.error = None

    return "updated"


async def _apply_reparsed_transaction(
    session: AsyncSession,
    em: Email,
    txn_data: dict,
    *,
    was_dup_deferred: bool,
    force_new: bool,
) -> _ReparseTxnResult:
    """Shared upsert/merge for a reparsed email's transaction, used by both
    the single-email reparse and the bulk reparse-all-failed path so they
    dedup identically.

    Caller owns the surrounding ``session.begin()`` block and the
    ``IntegrityError`` / ``MultipleResultsFound`` handling; this opens a
    ``begin_nested()`` savepoint for the upsert. May mutate ``em.status`` /
    ``em.error`` (re-defer) and ``txn_data`` (account_label / channel).
    """
    txn_id = None
    deferred_noop = False
    # Set when this email changed a row that already existed. The caller then
    # sends an enrichment message and not a message about a new transaction.
    enrichment_diff = None
    # True when this email joined a row that already existed. The caller then
    # sends no message about a new transaction, even if nothing changed.
    joined_existing_row = False
    pending_payment_check: tuple[int, int, Decimal] | None = None
    pending_disambiguation: dict | None = None

    async with session.begin_nested():
        # Upsert: if a transaction is already attached to this email (the
        # common case when reparse is invoked to pick up a downstream fix
        # like the new CC disambiguation), update it in place rather than
        # inserting a duplicate. Account/card FKs are cleared so the linker
        # re-runs from scratch on the refreshed parser fields.
        existing = (
            await session.execute(
                select(Transaction).where(Transaction.email_id == em.id)
            )
        ).scalar_one_or_none()
        cross_channel = None
        match_deferred = False
        if existing is None and was_dup_deferred and not force_new:
            # A [dup-defer] email reparsed without explicit confirmation must
            # stay skipped — the dup-defer gate takes precedence over any
            # cross-channel match the matcher might now find. Otherwise a
            # deferred row silently flips to enriched/parsed on reparse,
            # robbing the user of the deliberate manual decision.
            em.status = "skipped"
            em.error = DUP_DEFER_NOTE
            txn_row = None
            deferred_noop = True
        elif existing is None:
            # No row attached to this email yet. The same event may already
            # exist from another channel (e.g. an SMS), so consult the
            # cross-channel matcher before inserting — otherwise a reparse
            # double-counts it. The live ingest path dedups via
            # merge_transaction; route the match through it so the email
            # enriches the existing row (fill-don't-clobber, guarded
            # email_id, source='sms+email') instead of a blind overwrite.
            # Only adopt rows not already claimed by another email, so we
            # never steal a link.
            decision = await find_match(session, txn_data, "email")
            if (
                decision.action == "match"
                and decision.transaction is not None
                and decision.transaction.email_id is None
            ):
                cross_channel = decision.transaction
            elif decision.action == "defer" and decision.kind == "ref_amount_mismatch":
                # A ref hit whose amount disagrees — the symptom of a
                # non-unique parsed reference_number. A blind insert here
                # would violate the (bank, reference_number, direction)
                # unique index; park the email for manual review instead.
                # Clicking Parse (force_new) overrides and inserts (below).
                # Other defers (fuzzy duplicate multiplicity) keep the
                # historical reparse contract: insert own row.
                match_deferred = True
        # `was_orphaned` distinguishes "fix a historical unlinked row"
        # (account_id was None → the original parse never fired
        # check_payment_received, so firing now is correct) from "re-apply an
        # already-processed payment" (account_id was set → the statement was
        # already credited, so firing again would double-count).
        was_orphaned = (
            (existing is None and cross_channel is None)
            or (existing is not None and existing.account_id is None)
            or (cross_channel is not None and cross_channel.account_id is None)
        )
        if cross_channel is not None:
            # Enrich the matched cross-channel row via the canonical merger:
            # it attaches the email (guarded email_id), sets source='sms+email',
            # and applies downgrade-safe field merges (so a richer SMS value
            # like an in-body time is not clobbered by the email's null). It
            # does NOT clear FKs, so an already-linked row keeps its account.
            merge_outcome, txn_row, merge_diff = await merge_transaction(
                session, "email", txn_data, email_id=em.id
            )
            if merge_outcome == "enriched":
                joined_existing_row = True
                if merge_diff.changed_fields:
                    enrichment_diff = merge_diff
            if merge_outcome == "deferred":
                # The destination email slot may have been claimed after the
                # initial match. Preserve the source for later review instead
                # of reporting success or enriching a row this email does not
                # own.
                em.status = "skipped"
                em.error = DUP_DEFER_NOTE
                deferred_noop = True
        elif existing is not None:
            # This email already owns a row. It refreshes that row, so it
            # makes nothing new.
            joined_existing_row = True
            # In-place refresh to pick up parser fixes. Skip None values so a
            # field already enriched from another source (e.g. an SMS-only
            # balance or a richer counterparty) is not clobbered by an email
            # whose txn_data carries that field as None — the email txn_data
            # always contains every key, including ones the email couldn't
            # provide. Non-None parser values still overwrite as before.
            # These two columns describe the stored transaction_time and the
            # parser that made the row. This loop must not write them. It
            # would set them from the email while the row keeps a time that
            # the SMS supplied, and the row would then claim a time source
            # that it does not have.
            _describes_the_stored_row = (
                "transaction_time_is_received_time",
                "identifies_by",
                "counterparty_source",
            )
            previous_transaction_time = existing.transaction_time
            refresh_diff = EnrichmentDiff()
            for key, value in txn_data.items():
                if value is not None and key not in _describes_the_stored_row:
                    previous_value = getattr(existing, key)
                    if (
                        key == "counterparty"
                        and previous_value is not None
                        and _alias_must_not_replace(existing, txn_data)
                    ):
                        # Same rule as the matcher, on a reparse too.
                        continue
                    if previous_value is None:
                        refresh_diff.filled[key] = value
                    elif previous_value != value:
                        refresh_diff.overwritten[key] = (previous_value, value)
                    setattr(existing, key, value)
            if {"amount", "currency"} & (
                refresh_diff.filled.keys() | refresh_diff.overwritten.keys()
            ):
                existing.amount_source = "bank"
            if existing.transaction_time != previous_transaction_time:
                # This column describes the stored time. If a refresh changes
                # the time, it must also change the time source. If it does
                # not, the matcher can use the unsafe 10-minute window for a
                # time that came from message arrival.
                existing.transaction_time_is_received_time = bool(
                    txn_data["transaction_time_is_received_time"]
                )
            # This column describes the stored name, so it must follow it. An
            # equal name changes no field, and still settles the source.
            sync_counterparty_source(existing, txn_data)
            if refresh_diff.changed_fields:
                enrichment_diff = refresh_diff
            existing.account_id = None
            existing.card_id = None
            txn_row = existing
        elif (was_dup_deferred or match_deferred) and not force_new:
            # Withheld duplicate, no manual confirmation: re-defer rather than
            # insert. Restore the skipped state and bail out of the txn block
            # without creating a row. Covers both a previously [dup-defer]'d
            # email and a fresh amount-mismatch ref defer raised by find_match
            # above.
            em.status = "skipped"
            em.error = DUP_DEFER_NOTE
            txn_row = None
            deferred_noop = True
        else:
            txn_row = Transaction(email_id=em.id, **txn_data)
            session.add(txn_row)
        if txn_row is None:
            # Deferred no-op (withheld duplicate, no force_new): skip all
            # post-insert linking / notification / payment-check plumbing. The
            # skipped status set above stands.
            pass
        else:
            await session.flush()
            await apply_reference_self_transfer_rule(session, txn_row)
            if txn_row.account_id is None:
                # Run the linker for fresh inserts, own-orphan upserts (FKs
                # just cleared), and cross-channel rows that arrived unlinked.
                # An already-linked cross-channel row is left untouched.
                _link_ctx = await build_link_context(session)
                link_transaction(_link_ctx, txn_row)
                await session.flush()
            # Maskless CC bill-payment: try amount-match against open
            # statements; else queue a Telegram prompt.
            pending_disambiguation = await resolve_cc_payment_account(session, txn_row)
            txn_id = txn_row.id
            account_obj = (
                await session.get(Account, txn_row.account_id)
                if txn_row.account_id
                else None
            )
            card_obj = (
                await session.get(Card, txn_row.card_id) if txn_row.card_id else None
            )
            txn_data["account_label"] = build_account_label(account_obj, card_obj)
            txn_data["channel"] = txn_row.channel
            # Only auto-reconcile when the original parse did NOT already
            # credit the statement. Two cases qualify:
            #   - Fresh insert (no prior txn for this email).
            #   - Upsert of a previously-orphaned txn (prior account_id was
            #     None, so check_payment_received never fired the first time
            #     round — this is the "fix a historical orphan via reparse"
            #     workflow).
            # If the prior row was already linked, the statement was already
            # credited; re-firing would double-count payment_paid_amount on a
            # PARTIALLY_PAID statement. The redundant `account_id is not None`
            # is for ty — should_auto_reconcile_statement already guarantees
            # it at runtime but ty can't narrow helper calls.
            if (
                was_orphaned
                and should_auto_reconcile_statement(txn_row)
                and txn_row.account_id is not None
            ):
                pending_payment_check = (
                    txn_row.id,
                    txn_row.account_id,
                    txn_row.amount,
                )

    return _ReparseTxnResult(
        txn_id,
        deferred_noop,
        pending_payment_check,
        pending_disambiguation,
        enrichment_diff,
        joined_existing_row,
    )


@router.post("/emails/{email_id}/reparse", response_model=ReparseEmailResponse)
async def reparse_email(
    email_id: int,
    force_new: Annotated[bool, Query()] = False,
    session: AsyncSession = Depends(get_session),
) -> ReparseEmailResponse:
    """Re-parse a failed email, loading raw bytes from the spool or re-fetching
    from the provider if the spool has aged out.

    ``force_new=true`` is the manual confirmation that a ``[dup-defer]`` email
    is a genuine separate transaction: without it, reparsing a deferred email
    does NOT insert a row (it would re-create the duplicate the matcher
    deliberately withheld). Returns JSON so the caller can update the UI
    without a full-page redirect.
    """
    email_row = await session.get(Email, email_id)
    if not email_row:
        raise NotFoundException(detail="Email not found")

    rule = (
        await session.get(FetchRule, email_row.rule_id) if email_row.rule_id else None
    )

    if not rule:
        raise BadRequestException(detail="No fetch rule associated with this email")

    # Raw loading and parsing can perform provider I/O and must not hold the
    # request session's implicit read transaction open. Preserve the state we
    # observed so a later parse-error write can be revalidated after taking the
    # same attachment lock used by successful reparse and explicit resolution.
    original_status = email_row.status
    original_error = email_row.error
    session.expunge_all()
    await session.rollback()

    raw_email_result = await load_or_fetch_raw_email(email_row)
    if raw_email_result.raw_bytes is None:
        raise NotFoundException(
            detail=raw_email_result.error or "Unable to load raw email"
        )
    raw_bytes = raw_email_result.raw_bytes

    dispatch_result = await parse_email_by_kind(
        bank=rule.bank,
        email_kind=rule.email_kind,
        raw_bytes=raw_bytes,
        subject=email_row.subject or "",
        source_id=email_row.source_id,
        log_ref=f"reparse:{email_id}",
    )
    error = dispatch_result.error
    txn_data = dispatch_result.txn_data
    stmt_result = dispatch_result.stmt_result

    if not txn_data and not stmt_result and dispatch_result.recognized_non_transaction:
        skip_outcome = await _mark_recognized_non_transaction_skipped(
            session,
            email_id,
            expected_status=original_status,
            expected_error=original_error,
        )
        if skip_outcome == "missing":
            raise InternalServerException(detail="Email disappeared")
        if skip_outcome == "stale":
            raise ConflictException(
                detail="Email changed while it was being reparsed; retry the request"
            )
        if skip_outcome == "ineligible":
            raise ConflictException(
                detail=(
                    "Only failed emails without existing ledger links can be marked "
                    "as non-transaction notices"
                )
            )
        return ReparseEmailResponse(
            message="Email contained no ledger event and was skipped",
            new_status="skipped",
            txn_id=None,
        )

    if not txn_data and not stmt_result:
        # Parsing still fails — update error message so it's fresh, but keep the
        # current status. Re-save the raw bytes to the spool so the next retry
        # doesn't have to hit the provider again until the cleanup cron evicts them.
        _save_failed_email(email_row.provider, email_row.message_id, raw_bytes)
        async with session.begin():
            # This is the first DB operation in a fresh transaction. Revalidate
            # the pre-I/O snapshot after locking: an explicit duplicate apply
            # may have parsed the row and cleared its error while parsing ran.
            em = await lock_email_for_attachment(session, email_id)
            if (
                em is not None
                and em.status == original_status
                and em.error == original_error
            ):
                em.error = error
        raise UnprocessableEntityException(detail=error)

    # Success — update the email row and create transaction if needed.
    async with session.begin():
        # Serialize every transaction attachment for this existing Email with
        # explicit duplicate resolution. This is the first DB operation in the
        # transaction so SQLite can safely acquire BEGIN IMMEDIATE; row-locking
        # databases use SELECT ... FOR UPDATE in the shared helper.
        em = await lock_email_for_attachment(session, email_id)
        if not em:
            raise InternalServerException(detail="Email disappeared")

        # Was this email withheld by the duplicate matcher (DEFER)? If so, a
        # plain reparse must NOT re-insert the row the matcher deliberately
        # skipped — only an explicit force_new (user clicked Parse) does.
        was_dup_deferred = bool(
            em.status == "skipped"
            and em.error
            and em.error.startswith(DUP_DEFER_PREFIX)
        )

        em.status = "parsed"
        em.error = None

        if stmt_result and stmt_result.get("statement_upload_id"):
            su_id = stmt_result["statement_upload_id"]
            su = await session.get(StatementUpload, su_id)
            if su:
                su.email_id = em.id
            else:
                logger.warning(
                    "StatementUpload %s disappeared during reparse of email %d",
                    su_id,
                    email_id,
                )
        elif stmt_result and stmt_result.get("bank_statement_upload_id"):
            su_id = stmt_result["bank_statement_upload_id"]
            su = await session.get(BankStatementUpload, su_id)
            if su:
                su.email_id = em.id
            else:
                logger.warning(
                    "BankStatementUpload %s disappeared during reparse of email %d",
                    su_id,
                    email_id,
                )

        txn_id = None
        duplicate_error: str | None = None
        deferred_noop = False
        completion_unpaired = False
        pending_payment_check: tuple[int, int, Decimal] | None = None
        pending_disambiguation: dict | None = None
        enrichment_diff = None
        joined_existing_row = False
        if txn_data and non_ledger_kind(
            dispatch_result.ledger_role, txn_data["direction"]
        ):
            # A declined or notify-only alert opens no row, on a reparse too.
            pass
        elif txn_data and dispatch_result.ledger_role == _COMPLETION_ROLE:
            # A completion leg opens no row of its own, on a reparse too.
            completion_unpaired = not await complete_email_reference(
                session, em, txn_data
            )
        elif txn_data:
            try:
                (
                    txn_id,
                    deferred_noop,
                    pending_payment_check,
                    pending_disambiguation,
                    enrichment_diff,
                    joined_existing_row,
                ) = await _apply_reparsed_transaction(
                    session,
                    em,
                    txn_data,
                    was_dup_deferred=was_dup_deferred,
                    force_new=force_new,
                )
            except IntegrityError:
                em.status = "skipped"
                em.error = "Duplicate transaction skipped because an identical transaction row already exists"
                duplicate_error = em.error
            except MultipleResultsFound:
                # The upsert lookup assumes 1:1 between Email and
                # Transaction. If a historical data quirk produced two
                # txns for one email, surface that loudly instead of
                # silently picking one — the operator needs to merge or
                # delete the duplicates first.
                raise ConflictException(
                    detail=(
                        f"Email {email_id} has more than one attached "
                        f"transaction; resolve the duplicates manually "
                        f"before reparsing."
                    ),
                )

    if duplicate_error:
        raise ConflictException(detail=duplicate_error)

    # Tell the user what happened. This email can make a row, or it can add
    # data to a row that the SMS for the same event already made. Send a
    # message about a new transaction only in the first case. Otherwise the
    # user gets two messages about one payment.
    if txn_id and txn_data and should_notify_transactions():
        chat_id = get_telegram_chat_id()
        try:
            if enrichment_diff is not None:
                await send_enrichment_notification(
                    txn_id,
                    enrichment_diff,
                    chat_id,
                    source="email",
                    txn_info=txn_data,
                )
            elif not joined_existing_row:
                # The email made this row, so tell the user about a new
                # transaction. Say nothing when the email joined a row that
                # already existed and changed none of its fields.
                await send_transaction_notification(txn_id, txn_data, chat_id)
        except Exception as tg_err:
            logger.warning(
                "Telegram notification failed for reparsed txn #%s: %s", txn_id, tg_err
            )

    # Mirror the polling pipeline (services/emails.py:513-522): credit
    # transactions against an account may satisfy a pending statement payment.
    # Runs after the Telegram notification so the user sees the txn first.
    if pending_payment_check:
        try:
            await check_payment_received(*pending_payment_check)
        except Exception as exc:
            logger.warning(
                "Payment-received check failed for reparsed txn %s: %s",
                pending_payment_check[0],
                exc,
            )

    if pending_disambiguation is not None:
        try:
            await send_disambiguation_prompt(
                pending_disambiguation, get_telegram_chat_id()
            )
        except Exception as exc:
            logger.warning(
                "CC disambiguation prompt failed for reparsed txn %s: %s",
                pending_disambiguation.get("txn_id"),
                exc,
            )

    if completion_unpaired:
        logger.info("Reparse of email %d left unpaired (completion leg)", email_id)
        return ReparseEmailResponse(
            message="Completion leg: no unique row to complete — left unpaired.",
            new_status="skipped",
            txn_id=None,
        )

    if deferred_noop:
        # Withheld duplicate re-deferred (no force_new). No row, still skipped.
        logger.info("Reparse of email %d re-deferred (possible duplicate)", email_id)
        return ReparseEmailResponse(
            message="Email looks like a duplicate — left skipped. "
            "Use Parse (force) to create a row if it's a real separate transaction.",
            new_status="skipped",
            txn_id=None,
        )

    msg = "Email re-parsed successfully"
    if stmt_result:
        stmt_kind = "Bank" if stmt_result.get("bank_statement_upload_id") else "CC"
        if stmt_result.get("summary_only"):
            msg = f"{stmt_kind} statement summary created from email body"
        else:
            msg = f"{stmt_kind} statement re-processed (matched={stmt_result.get('matched', 0)}, imported={stmt_result.get('imported', 0)})"
    logger.info("Reparse of email %d succeeded: %s", email_id, msg)
    return ReparseEmailResponse(message=msg, new_status="parsed", txn_id=txn_id)


@router.post("/emails/reparse-all-failed", response_model=ReparseAllFailedResponse)
async def reparse_all_failed(
    session: AsyncSession = Depends(get_session),
) -> ReparseAllFailedResponse:
    """Re-parse all emails with status='failed', loading raw bytes from the
    spool or re-fetching from the provider when the spool has aged out."""

    succeeded = 0
    skipped = 0
    still_failed = 0

    rows = (
        await session.execute(
            select(Email, FetchRule)
            .outerjoin(FetchRule, Email.rule_id == FetchRule.id)
            .where(Email.status == "failed")
        )
    ).all()

    # Detach the loaded rows before closing the read transaction. Without
    # this, the rollback expires the ORM attributes; the next access (e.g.
    # email_row.provider in load_or_fetch_raw_email) would trigger an async
    # lazy-load with no greenlet attached and raise MissingGreenlet.
    # Detached instances keep their already-loaded simple-column values,
    # which is all we need until session.get(Email, ...) re-attaches inside
    # the per-iteration begin block.
    session.expunge_all()
    await session.rollback()

    for email_row, rule in rows:
        if not rule:
            still_failed += 1
            continue

        raw_email_result = await load_or_fetch_raw_email(email_row)
        if raw_email_result.raw_bytes is None:
            logger.info(
                "Skipping bulk reparse for email %d: %s",
                email_row.id,
                raw_email_result.error,
            )
            still_failed += 1
            continue

        dispatch_result = await parse_email_by_kind(
            bank=rule.bank,
            email_kind=rule.email_kind,
            raw_bytes=raw_email_result.raw_bytes,
            subject=email_row.subject or "",
            source_id=email_row.source_id,
            log_ref=f"bulk-reparse:{email_row.id}",
        )
        txn_data = dispatch_result.txn_data
        stmt_result = dispatch_result.stmt_result
        opens_no_row = bool(txn_data) and (
            non_ledger_kind(dispatch_result.ledger_role, txn_data["direction"])
            is not None
        )

        if (
            txn_data
            and not opens_no_row
            and dispatch_result.ledger_role == _COMPLETION_ROLE
        ):
            # A completion leg opens no row of its own, on a reparse too.
            async with session.begin():
                email = await lock_email_for_attachment(session, email_row.id)
                if email is None:
                    still_failed += 1
                    continue
                if await complete_email_reference(session, email, txn_data):
                    succeeded += 1
                else:
                    skipped += 1
            continue

        if (
            not txn_data
            and not stmt_result
            and dispatch_result.recognized_non_transaction
        ):
            skip_outcome = await _mark_recognized_non_transaction_skipped(
                session,
                email_row.id,
                expected_status=email_row.status,
                expected_error=email_row.error,
            )
            if skip_outcome == "updated":
                skipped += 1
            else:
                logger.warning(
                    "Could not mark non-transaction email %d skipped: %s",
                    email_row.id,
                    skip_outcome,
                )
                still_failed += 1
            continue

        if not txn_data and not stmt_result:
            # Re-save to spool so the next retry doesn't re-fetch from the
            # provider (cleanup cron will evict after FAILED_SPOOL_MAX_AGE_DAYS).
            _save_failed_email(
                email_row.provider, email_row.message_id, raw_email_result.raw_bytes
            )
            still_failed += 1
            continue

        was_skipped = False
        pending_payment_check: tuple[int, int, Decimal] | None = None
        pending_disambiguation: dict | None = None
        async with session.begin():
            # Keep the bulk attachment writer on the same lock/check protocol
            # as single reparse and explicit duplicate resolution.
            em = await lock_email_for_attachment(session, email_row.id)
            if not em:
                continue
            em.status = "parsed"
            em.error = None

            if stmt_result and stmt_result.get("statement_upload_id"):
                su_id = stmt_result["statement_upload_id"]
                su = await session.get(StatementUpload, su_id)
                if su:
                    su.email_id = em.id
                else:
                    logger.warning(
                        "StatementUpload %s disappeared during bulk reparse of email %d",
                        su_id,
                        email_row.id,
                    )

            if txn_data and not opens_no_row:
                try:
                    # Route through the SAME upsert/merge the single-email
                    # reparse uses so the bulk path dedups identically (a
                    # failed email whose event already exists from another
                    # channel enriches that row instead of blind-inserting a
                    # duplicate). Bulk reparse only ever processes
                    # status='failed' rows, so a [dup-defer] (status='skipped')
                    # never reaches here — was_dup_deferred is False — and the
                    # batch retry has no per-row force confirmation.
                    (
                        _,
                        bulk_deferred_noop,
                        pending_payment_check,
                        pending_disambiguation,
                        # The bulk route sends one summary and no per-row
                        # message, so it uses neither of these.
                        _bulk_enrichment_diff,
                        _bulk_joined_existing_row,
                    ) = await _apply_reparsed_transaction(
                        session,
                        em,
                        txn_data,
                        was_dup_deferred=False,
                        force_new=False,
                    )
                    if bulk_deferred_noop:
                        # find_match withheld this as a possible duplicate
                        # (e.g. an amount-mismatch ref defer). The helper
                        # already restored the skipped state; count it skipped.
                        was_skipped = True
                except IntegrityError:
                    em.status = "skipped"
                    em.error = "Duplicate transaction skipped"
                    was_skipped = True
                except MultipleResultsFound:
                    # Skip this row but keep the batch going — the
                    # operator can deal with the duplicate manually.
                    em.status = "skipped"
                    em.error = (
                        "More than one attached transaction; resolve "
                        "manually before reparsing."
                    )
                    was_skipped = True

        if pending_payment_check:
            try:
                await check_payment_received(*pending_payment_check)
            except Exception as exc:
                logger.warning(
                    "Payment-received check failed for bulk-reparsed txn %s: %s",
                    pending_payment_check[0],
                    exc,
                )

        if pending_disambiguation is not None:
            try:
                await send_disambiguation_prompt(
                    pending_disambiguation, get_telegram_chat_id()
                )
            except Exception as exc:
                logger.warning(
                    "CC disambiguation prompt failed for bulk-reparsed txn %s: %s",
                    pending_disambiguation.get("txn_id"),
                    exc,
                )

        if was_skipped:
            skipped += 1
        else:
            succeeded += 1

    return ReparseAllFailedResponse(
        succeeded=succeeded,
        skipped=skipped,
        failed=still_failed,
    )
