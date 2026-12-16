"""Explicit, preview-gated resolution of deferred email duplicates."""

import datetime
import hashlib
import hmac
import json
import logging
from decimal import Decimal
from typing import Literal, NamedTuple, cast

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from financial_dashboard.db import Account, Card, Email, FetchRule, Transaction
from financial_dashboard.db.enums import EmailKind
from financial_dashboard.integrations.email.body import load_or_fetch_raw_email
from financial_dashboard.schemas.emails import (
    DuplicateEnrichmentDiff,
    DuplicateResolutionRequest,
    DuplicateResolutionResponse,
    EnrichmentFieldChange,
    EnrichmentValue,
    TransactionEnrichmentState,
)
from financial_dashboard.services.duplicate_resolution_types import (
    EligibleResolutionRows,
    ResolutionEvaluation,
)
from financial_dashboard.services.email_attachments import (
    TransactionSlotConflict,
    lock_email_for_attachment,
)
from financial_dashboard.services.emails import (
    _process_email_full,
    routes_as_summary_statement,
)
from financial_dashboard.services.ledger_gate import non_ledger_kind
from financial_dashboard.services.linker import build_link_context, link_transaction
from financial_dashboard.services.settings import (
    get_telegram_chat_id,
    should_notify_transactions,
)
from financial_dashboard.services.telegram import (
    build_account_label,
    send_enrichment_notification,
)
from financial_dashboard.services.txn_merge import (
    DUP_DEFER_PREFIX,
    EnrichmentDiff,
    apply_transaction_enrichment,
    compute_enrichment_diff,
    find_match,
    qualifies_as_explicit_match,
)
from financial_dashboard.web.emails import _apply_reparsed_transaction

logger = logging.getLogger(__name__)

EmailDuplicateAction = Literal["merge", "create_new"]
EnrichmentNotice = tuple[int, EnrichmentDiff, dict]

_COMPLETION_ROLE = "completion"
_REFERENCE_CONFLICT_REASONS = ("multiple_reference_candidates",)

_STATE_FIELDS = (
    "transaction_date",
    "transaction_time",
    "counterparty",
    "card_mask",
    "account_mask",
    "reference_number",
    "channel",
    "balance",
    "raw_description",
)
_TOKEN_TARGET_FIELDS = (
    "id",
    "email_id",
    "sms_message_id",
    "account_id",
    "card_id",
    "bank",
    "email_type",
    "direction",
    "amount",
    "currency",
    *_STATE_FIELDS,
    "source",
    "enriched_at",
    "category",
    "category_method",
    "category_confidence",
    "category_model",
    "category_input_hash",
    "category_vocab_version",
    "categorized_at",
    "review_status",
    "review_reason",
)


class AppliedMerge(NamedTuple):
    """The diff that a merge applied, and its enrichment notification."""

    diff: EnrichmentDiff
    notification: EnrichmentNotice | None


class EmailDuplicateTapResult(NamedTuple):
    """The outcome of a Telegram tap on a held email, and its follow-up work."""

    status: Literal["merged", "created", "already_resolved"]
    transaction_id: int
    pending_payment_check: tuple[int, int, Decimal] | None = None
    pending_disambiguation: dict | None = None
    notification: dict | None = None
    enrichment: EnrichmentNotice | None = None


class DuplicateResolutionError(Exception):
    def __init__(self, status_code: Literal[404, 409, 422], message: str) -> None:
        super().__init__(message)
        self.status_code = status_code


def _state(row: Transaction) -> TransactionEnrichmentState:
    return TransactionEnrichmentState(
        **{field: getattr(row, field) for field in _STATE_FIELDS},
        email_id=row.email_id,
        source=row.source,
    )


def _projected_state(
    row: Transaction, diff: EnrichmentDiff, email_id: int
) -> TransactionEnrichmentState:
    values = {field: getattr(row, field) for field in _STATE_FIELDS}
    values.update(diff.filled)
    values.update({field: new for field, (_old, new) in diff.overwritten.items()})
    source = row.source
    if source and source.startswith("screenshot"):
        if "email" not in source.split("+"):
            source += "+email"
    elif source != "email" and source is not None:
        source = "sms+email"
    return TransactionEnrichmentState(
        **values,
        email_id=email_id if row.email_id is None else row.email_id,
        source=source,
    )


def _response_diff(diff: EnrichmentDiff) -> DuplicateEnrichmentDiff:
    changes = {
        field: EnrichmentFieldChange(before=None, after=cast(EnrichmentValue, value))
        for field, value in diff.filled.items()
    }
    changes.update(
        {
            field: EnrichmentFieldChange(
                before=cast(EnrichmentValue, old),
                after=cast(EnrichmentValue, new),
            )
            for field, (old, new) in diff.overwritten.items()
        }
    )
    return DuplicateEnrichmentDiff(
        changed_fields=diff.changed_fields,
        filled=list(diff.filled),
        overwritten=list(diff.overwritten),
        changes=changes,
    )


def _jsonable(
    value: object,
) -> object:  # convention: allow object-annotation (converts any payload value)
    if isinstance(value, Decimal):
        return format(value, "f")
    if isinstance(value, datetime.datetime | datetime.date | datetime.time):
        return value.isoformat()
    if isinstance(value, dict):
        return {key: _jsonable(item) for key, item in sorted(value.items())}
    if isinstance(value, list | tuple):
        return [_jsonable(item) for item in value]
    return value


def _preview_token(
    email_row: Email,
    rule: FetchRule,
    target: Transaction,
    txn_data: dict,
    diff: EnrichmentDiff,
    raw_bytes: bytes,
) -> str:
    payload = {
        "version": 1,
        "raw_sha256": hashlib.sha256(raw_bytes).hexdigest(),
        "email": {
            "id": email_row.id,
            "status": email_row.status,
            "error": email_row.error,
            "rule_id": email_row.rule_id,
            "source_id": email_row.source_id,
            "remote_id": email_row.remote_id,
            "message_id": email_row.message_id,
        },
        "rule": {
            "id": rule.id,
            "bank": rule.bank,
            "email_kind": rule.email_kind,
        },
        "target": {field: getattr(target, field) for field in _TOKEN_TARGET_FIELDS},
        "parsed": txn_data,
        "diff": {
            "filled": diff.filled,
            "overwritten": diff.overwritten,
        },
    }
    encoded = json.dumps(
        _jsonable(payload), sort_keys=True, separators=(",", ":")
    ).encode()
    return f"v1.{hashlib.sha256(encoded).hexdigest()}"


async def _load_transaction_rule(
    session: AsyncSession, email_row: Email, *, lock: bool
) -> FetchRule:
    """Load the fetch rule of an email and check that it routes transactions.

    Args:
        session: The database session.
        email_row: The email.
        lock: True to lock the rule row.

    Returns:
        The fetch rule.

    Raises:
        DuplicateResolutionError: The rule is missing, or it routes to a
            statement pipeline.
    """
    if email_row.rule_id is None:
        raise DuplicateResolutionError(404, "Email fetch rule not found")
    rule_stmt = select(FetchRule).where(FetchRule.id == email_row.rule_id)
    if lock:
        rule_stmt = rule_stmt.with_for_update()
    rule = (await session.scalars(rule_stmt)).one_or_none()
    if rule is None:
        raise DuplicateResolutionError(404, "Email fetch rule not found")
    if rule.email_kind not in (None, EmailKind.TRANSACTION):
        raise DuplicateResolutionError(
            422, "Current parser routing does not produce a transaction"
        )
    return rule


def _ledger_txn_data(rule: FetchRule, raw_bytes: bytes) -> dict:
    """Parse a held email and check that the parse opens a ledger row.

    The checks follow the live poll. A statement summary in the body goes to
    the statement route. A completion leg or a notify-only alert opens no row.

    Args:
        rule: The fetch rule of the email.
        raw_bytes: The raw email.

    Returns:
        The transaction fields from the parser.

    Raises:
        DuplicateResolutionError: The parse does not open a ledger row.
    """
    parsed = _process_email_full(rule.bank, raw_bytes)
    if parsed.txn_data is None:
        raise DuplicateResolutionError(
            422, "Current parser did not produce a transaction"
        )
    txn_data = parsed.txn_data
    role = parsed.parsed_email.ledger_role if parsed.parsed_email else "primary"
    if (
        routes_as_summary_statement(rule.email_kind, parsed.parsed_email)
        or role == _COMPLETION_ROLE
        or non_ledger_kind(role, txn_data["direction"])
    ):
        raise DuplicateResolutionError(
            422, "Current parser does not open a transaction"
        )
    return txn_data


async def _load_eligible_rows(
    session: AsyncSession,
    email_id: int,
    transaction_id: int,
    *,
    lock: bool,
    locked_email: Email | None = None,
) -> EligibleResolutionRows:
    """Load and validate DB-only resolution preconditions.

    This is used both as a cheap preflight before provider I/O and again in the
    preview/apply transaction. The preflight only avoids unnecessary I/O; the
    locked apply invocation remains the concurrency authorization.
    """
    email_stmt = select(Email).where(Email.id == email_id)
    target_stmt = select(Transaction).where(Transaction.id == transaction_id)
    if lock:
        email_stmt = email_stmt.with_for_update()
        target_stmt = target_stmt.with_for_update()

    email_row = locked_email
    if email_row is None:
        email_row = (await session.scalars(email_stmt)).one_or_none()
    if email_row is None:
        raise DuplicateResolutionError(404, "Email not found")
    target = (await session.scalars(target_stmt)).one_or_none()
    if target is None:
        raise DuplicateResolutionError(404, "Transaction not found")
    if (
        email_row.status != "skipped"
        or not email_row.error
        or not email_row.error.startswith(DUP_DEFER_PREFIX)
    ):
        raise DuplicateResolutionError(
            409, "Email is not a deferred possible duplicate"
        )

    attached_stmt = (
        select(Transaction.id).where(Transaction.email_id == email_id).limit(1)
    )
    if lock:
        attached_stmt = attached_stmt.with_for_update()
    attached = await session.scalar(attached_stmt)
    if attached is not None:
        raise DuplicateResolutionError(409, "Email already has an attached transaction")
    if target.email_id is not None:
        raise DuplicateResolutionError(
            409, "Selected transaction already has an email attached"
        )

    rule = await _load_transaction_rule(session, email_row, lock=lock)
    return EligibleResolutionRows(email_row, target, rule)


async def _load_rows_and_evaluate(
    session: AsyncSession,
    email_id: int,
    transaction_id: int,
    raw_bytes: bytes,
    *,
    lock: bool,
    locked_email: Email | None = None,
) -> ResolutionEvaluation:
    email_row, target, rule = await _load_eligible_rows(
        session,
        email_id,
        transaction_id,
        lock=lock,
        locked_email=locked_email,
    )

    txn_data = _ledger_txn_data(rule, raw_bytes)

    if not await qualifies_as_explicit_match(session, target, txn_data):
        raise DuplicateResolutionError(
            409, "Selected transaction is not a compatible duplicate candidate"
        )

    diff = compute_enrichment_diff(target, txn_data, "email")
    before = _state(target)
    after = _projected_state(target, diff, email_id)
    token = _preview_token(email_row, rule, target, txn_data, diff, raw_bytes)
    return ResolutionEvaluation(
        email=email_row,
        target=target,
        txn_data=txn_data,
        diff=diff,
        token=token,
        before=before,
        after=after,
    )


async def _apply_merge(
    session: AsyncSession,
    evaluation: ResolutionEvaluation,
    email_id: int,
    *,
    should_notify: bool,
) -> AppliedMerge:
    """Attach a held email to its evaluated target and enrich the target.

    The merge only attaches and enriches. It does not replay payment checks,
    transaction-created notifications or account prompts.

    Args:
        session: The database session, inside the locked transaction.
        evaluation: The target, the parse and the projected diff.
        email_id: The id of the held email.
        should_notify: True to build an enrichment notification.

    Returns:
        The applied diff, and the enrichment notification to send after the
        commit, or None.

    Raises:
        DuplicateResolutionError: The applied diff is not the projected diff.
    """
    applied_diff = await apply_transaction_enrichment(
        session,
        evaluation.target,
        evaluation.txn_data,
        "email",
        email_id=email_id,
    )
    # The applied diff must equal the projection. This guards against rule drift.
    if applied_diff != evaluation.diff:
        raise DuplicateResolutionError(409, "Preview is stale; request a new preview")
    target = evaluation.target
    mask_changed = any(
        field in applied_diff.filled or field in applied_diff.overwritten
        for field in ("card_mask", "account_mask")
    )
    if target.account_id is None and mask_changed:
        link_context = await build_link_context(session)
        link_transaction(link_context, target)
        await session.flush()

    evaluation.email.status = "parsed"
    evaluation.email.error = None
    await session.flush()
    if not should_notify or not applied_diff.changed_fields:
        return AppliedMerge(applied_diff, None)
    account = (
        await session.get(Account, target.account_id) if target.account_id else None
    )
    card = await session.get(Card, target.card_id) if target.card_id else None
    return AppliedMerge(
        applied_diff,
        (
            target.id,
            applied_diff,
            {
                "bank": target.bank,
                "direction": target.direction,
                "amount": target.amount,
                "currency": target.currency,
                "counterparty": target.counterparty,
                "transaction_date": target.transaction_date,
                "transaction_time": target.transaction_time,
                "card_mask": target.card_mask,
                "account_label": build_account_label(account, card),
                "channel": target.channel,
            },
        ),
    )


async def resolve_email_duplicate(
    session: AsyncSession,
    email_id: int,
    request: DuplicateResolutionRequest,
) -> DuplicateResolutionResponse:
    """Preview or atomically apply an explicit email-to-transaction merge.

    Args:
        session: The database session. The function controls its transactions.
        email_id: The id of the email that duplicates a transaction.
        request: The target transaction and the choice of preview or apply.

    Returns:
        The evaluation of the merge. In apply mode, also the result of the
        merge.

    Raises:
        DuplicateResolutionError: The rows are not eligible, the raw email is
            not available, or the merge loses a race.
    """
    # Reject stale or structurally ineligible requests before a missing spool can
    # trigger live provider I/O. Detach the fully loaded Email before rollback so
    # the loader cannot cause an async lazy refresh while using its scalar fields.
    try:
        eligible = await _load_eligible_rows(
            session, email_id, request.transaction_id, lock=False
        )
        email_row = eligible.email
        session.expunge(email_row)
    finally:
        await session.rollback()

    raw_email_result = await load_or_fetch_raw_email(email_row)
    if raw_email_result.raw_bytes is None:
        logger.warning(
            "Raw email load failed during duplicate resolution for email %d: %s",
            email_id,
            raw_email_result.error,
        )
        raise DuplicateResolutionError(404, "Raw email source is unavailable")
    raw_bytes = raw_email_result.raw_bytes

    if not request.apply:
        async with session.begin():
            evaluation = await _load_rows_and_evaluate(
                session,
                email_id,
                request.transaction_id,
                raw_bytes,
                lock=False,
            )
            return DuplicateResolutionResponse(
                mode="preview",
                email_id=email_id,
                transaction_id=evaluation.target.id,
                email_status="skipped",
                preview_token=evaluation.token,
                before=evaluation.before,
                after=evaluation.after,
                diff=_response_diff(evaluation.diff),
            )

    should_notify = should_notify_transactions()
    response: DuplicateResolutionResponse | None = None
    notification: EnrichmentNotice | None = None
    try:
        async with session.begin():
            # This must be the first DB operation in the transaction. Existing
            # email reparse writers take the same lock before checking/inserting,
            # so both paths serialize even though transactions.email_id is not
            # unique.
            locked_email = await lock_email_for_attachment(session, email_id)
            if locked_email is None:
                raise DuplicateResolutionError(404, "Email not found")
            evaluation = await _load_rows_and_evaluate(
                session,
                email_id,
                request.transaction_id,
                raw_bytes,
                lock=True,
                locked_email=locked_email,
            )
            assert request.preview_token is not None
            if not hmac.compare_digest(request.preview_token, evaluation.token):
                raise DuplicateResolutionError(
                    409, "Preview is stale; request a new preview"
                )

            applied_diff, notification = await _apply_merge(
                session, evaluation, email_id, should_notify=should_notify
            )
            after = _state(evaluation.target)
            response = DuplicateResolutionResponse(
                mode="applied",
                email_id=email_id,
                transaction_id=evaluation.target.id,
                email_status="parsed",
                preview_token=evaluation.token,
                before=evaluation.before,
                after=after,
                diff=_response_diff(applied_diff),
            )
    except TransactionSlotConflict as exc:
        raise DuplicateResolutionError(
            409, "Selected transaction already has an email attached"
        ) from exc
    except IntegrityError as exc:
        raise DuplicateResolutionError(
            409, "Duplicate resolution conflicts with current transaction state"
        ) from exc

    # The context manager above has committed successfully. Keep network I/O out
    # of the DB transaction and never emit for a rolled-back or conflicting apply.
    if notification is not None:
        txn_id, diff, txn_info = notification
        await send_enrichment_notification(
            txn_id,
            diff,
            get_telegram_chat_id(),
            source="email",
            txn_info=txn_info,
        )
    assert response is not None
    return response


def _is_held(email_row: Email) -> bool:
    """Tell whether an email is held as a possible duplicate.

    Args:
        email_row: The email.

    Returns:
        True when the email is skipped with the ``[dup-defer]`` note.
    """
    return email_row.status == "skipped" and (email_row.error or "").startswith(
        DUP_DEFER_PREFIX
    )


async def _attached_transaction_id(session: AsyncSession, email_id: int) -> int | None:
    """Find the transaction that an email is attached to.

    Args:
        session: The database session.
        email_id: The id of the email.

    Returns:
        The id of the transaction, or None.
    """
    return await session.scalar(
        select(Transaction.id).where(Transaction.email_id == email_id).limit(1)
    )


async def _tap_merge(
    session: AsyncSession,
    email_row: Email,
    raw_bytes: bytes,
    transaction_id: int,
    *,
    should_notify: bool,
) -> EmailDuplicateTapResult:
    """Merge a locked held email into a target that the matcher still offers.

    Args:
        session: The database session, inside the locked transaction.
        email_row: The locked held email.
        raw_bytes: The raw email.
        transaction_id: The target that the button names.
        should_notify: True to build an enrichment notification.

    Returns:
        The merged result.

    Raises:
        DuplicateResolutionError: The target is no longer a candidate.
    """
    evaluation = await _load_rows_and_evaluate(
        session,
        email_row.id,
        transaction_id,
        raw_bytes,
        lock=True,
        locked_email=email_row,
    )
    decision = await find_match(
        session, evaluation.txn_data, "email", source_id=email_row.id
    )
    allowed = decision.resolution_candidate_ids
    if decision.action == "match" and decision.transaction is not None:
        allowed = (decision.transaction.id,)
    if transaction_id not in allowed:
        raise DuplicateResolutionError(
            409, "Selected transaction is no longer a compatible duplicate"
        )
    _diff, enrichment = await _apply_merge(
        session, evaluation, email_row.id, should_notify=should_notify
    )
    return EmailDuplicateTapResult(
        "merged", evaluation.target.id, enrichment=enrichment
    )


async def _tap_create_new(
    session: AsyncSession,
    email_row: Email,
    raw_bytes: bytes,
    *,
    should_notify: bool,
) -> EmailDuplicateTapResult:
    """Make a row for a locked held email while the matcher still defers it.

    Args:
        session: The database session, inside the locked transaction.
        email_row: The locked held email.
        raw_bytes: The raw email.
        should_notify: True to return the new-transaction notification.

    Returns:
        The created result and its follow-up work.

    Raises:
        DuplicateResolutionError: The email no longer parses as a transaction,
            the matcher no longer defers it, or the deferral is a reference
            conflict.
    """
    rule = await _load_transaction_rule(session, email_row, lock=True)
    txn_data = _ledger_txn_data(rule, raw_bytes)
    decision = await find_match(session, txn_data, "email", source_id=email_row.id)
    if decision.action != "defer":
        raise DuplicateResolutionError(409, "Duplicate decision is no longer deferred")
    reason = decision.deferral_reason or ""
    if reason.startswith("reference_") or reason in _REFERENCE_CONFLICT_REASONS:
        raise DuplicateResolutionError(
            409, "A reference mismatch cannot create a second transaction"
        )

    email_row.status = "parsed"
    email_row.error = None
    result = await _apply_reparsed_transaction(
        session, email_row, txn_data, was_dup_deferred=True, force_new=True
    )
    if result.txn_id is None:
        raise DuplicateResolutionError(409, "Could not create a transaction")
    return EmailDuplicateTapResult(
        "created",
        result.txn_id,
        result.pending_payment_check,
        result.pending_disambiguation,
        txn_data if should_notify else None,
    )


async def resolve_email_duplicate_tap(
    session: AsyncSession,
    email_id: int,
    action: EmailDuplicateAction,
    transaction_id: int | None = None,
) -> EmailDuplicateTapResult:
    """Lock, revalidate, mutate and commit one Telegram choice on a held email.

    The raw email loads once, before the lock. Under the email lock, the
    function checks that the email is still held and attached to no row. It
    then asks the matcher again. A merge must name a target that the matcher
    still offers. A create needs a deferral that is not a reference conflict.

    Args:
        session: The database session. The function controls its transactions.
        email_id: The id of the held email.
        action: ``merge`` to attach the email to a row. ``create_new`` to make
            a new row from it.
        transaction_id: The row to merge into. Used only for a merge.

    Returns:
        The status and the transaction id, with the follow-up work for after
        the commit. The status is ``already_resolved`` when the email is
        already attached to a row. That result writes nothing.

    Raises:
        DuplicateResolutionError: The email does not exist, is not held, or
            the matcher no longer allows the choice.
    """
    if action == "merge" and transaction_id is None:
        raise DuplicateResolutionError(422, "Merge target is required")
    try:
        email_row = await session.get(Email, email_id)
        if email_row is None:
            raise DuplicateResolutionError(404, "Email not found")
        attached = await _attached_transaction_id(session, email_id)
        if attached is not None:
            return EmailDuplicateTapResult("already_resolved", attached)
        # Refuse a stale tap here, before any provider I/O.
        if not _is_held(email_row):
            raise DuplicateResolutionError(
                409, "Email is not a deferred possible duplicate"
            )
        if action == "merge":
            assert transaction_id is not None
            await _load_eligible_rows(session, email_id, transaction_id, lock=False)
        else:
            await _load_transaction_rule(session, email_row, lock=False)
        session.expunge(email_row)
    finally:
        await session.rollback()

    raw_email_result = await load_or_fetch_raw_email(email_row)
    if raw_email_result.raw_bytes is None:
        logger.warning(
            "Raw email load failed during duplicate tap for email %d: %s",
            email_id,
            raw_email_result.error,
        )
        raise DuplicateResolutionError(404, "Raw email source is unavailable")
    raw_bytes = raw_email_result.raw_bytes
    should_notify = should_notify_transactions()

    try:
        async with session.begin():
            locked = await lock_email_for_attachment(session, email_id)
            if locked is None:
                raise DuplicateResolutionError(404, "Email not found")
            attached = await _attached_transaction_id(session, email_id)
            if attached is not None:
                return EmailDuplicateTapResult("already_resolved", attached)
            if not _is_held(locked):
                raise DuplicateResolutionError(
                    409, "Email is not a deferred possible duplicate"
                )
            if action == "merge":
                assert transaction_id is not None
                return await _tap_merge(
                    session,
                    locked,
                    raw_bytes,
                    transaction_id,
                    should_notify=should_notify,
                )
            return await _tap_create_new(
                session, locked, raw_bytes, should_notify=should_notify
            )
    except TransactionSlotConflict as exc:
        raise DuplicateResolutionError(
            409, "Selected transaction already has an email attached"
        ) from exc
    except IntegrityError as exc:
        raise DuplicateResolutionError(
            409, "Duplicate resolution conflicts with current transaction state"
        ) from exc
