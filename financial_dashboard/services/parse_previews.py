"""Side-effect-free parser previews for stored source records."""

import datetime
import logging
from typing import Any, Literal

from bank_email_parser.models import StatementSummary
from bank_sms_parser import parse_sms
from bank_sms_parser.exceptions import ParseError, UnsupportedSmsTypeError
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from fastapi import status

from financial_dashboard.core.masks import display_mask
from financial_dashboard.db import Email, EmailKind, FetchRule, SmsMessage, Transaction
from financial_dashboard.exceptions import EmailParsePreviewError
from financial_dashboard.integrations.email.body import load_or_fetch_raw_email
from financial_dashboard.schemas import emails as email_schemas
from financial_dashboard.schemas import sms as sms_schemas
from financial_dashboard.schemas.parse_previews import MatchEvidencePreview
from financial_dashboard.services.email_refresh import (
    email_fill_diff,
    email_overwrite_diff,
    protection_reasons,
)
from financial_dashboard.services.emails import _process_email_full
from financial_dashboard.services.ledger_gate import non_ledger_kind
from financial_dashboard.services.sms_pipeline import (
    COMPLETION_ROLE,
    SETTLEMENT_ROLE,
    _find_completion_primary,
    find_settled_row,
    parsed_sms_to_txn_data,
)
from financial_dashboard.services.txn_merge import (
    DUP_DEFER_PREFIX,
    _bank_name_replaces_alias,
    MatchEvidence,
    compute_applied_enrichment_diff,
    find_match,
)

_IDENTITY_FIELDS = ("bank", "direction", "amount", "currency")
_ERROR_LIMIT = 1_000
_LINK_LIMIT = 10
logger = logging.getLogger(__name__)

MergePreviewAction = Literal[
    "none",
    "notify_only",
    "declined",
    "match",
    "insert",
    "defer",
    "completion",
]


async def _settled_row_preview(
    session: AsyncSession, sms: SmsMessage, txn_data: dict
) -> Transaction | None:
    """Find the row a settlement SMS would link to, without writes.

    Args:
        session: The database session.
        sms: The settlement SMS.
        txn_data: The transaction fields of the SMS.

    Returns:
        The row, or None when the SMS would go to the matcher.
    """
    with session.no_autoflush:
        return await find_settled_row(session, sms, txn_data)


def _error_text(error: Exception) -> str:
    """Bound parser diagnostics before returning them through the API.

    Args:
        error: Parser exception whose message is safe for the preview response.

    Returns:
        The exception message truncated to the configured error-text limit.
    """
    return str(error)[:_ERROR_LIMIT]


def _bounded(value: object | None, limit: int) -> str | None:
    """Convert an optional parser value to bounded response text.

    Args:
        value: Parser value to stringify, or ``None`` when the field is absent.
        limit: Maximum number of characters returned.

    Returns:
        The stringified value truncated to ``limit``, or ``None`` for an absent
        value.
    """
    return str(value)[:limit] if value is not None else None


def _transaction_preview(
    txn_data: dict[str, Any],
) -> sms_schemas.SmsParsedTransactionPreview:
    """Map normalized SMS transaction data to a safe preview schema.

    Args:
        txn_data: Normalized transaction fields produced by the SMS pipeline.
            Required identity fields are read directly; optional provenance and
            enrichment fields may be absent.

    Returns:
        A bounded transaction preview with account and card values reduced to
        display masks and without raw source text.
    """
    return sms_schemas.SmsParsedTransactionPreview(
        bank=_bounded(txn_data["bank"], 64) or "",
        email_type=_bounded(txn_data["email_type"], 128) or "",
        direction=_bounded(txn_data["direction"], 16) or "",
        amount=txn_data["amount"],
        currency=_bounded(txn_data.get("currency"), 8),
        transaction_date=txn_data.get("transaction_date"),
        transaction_time=txn_data.get("transaction_time"),
        counterparty=_bounded(txn_data.get("counterparty"), 1_000),
        card_mask=display_mask(txn_data.get("card_mask")),
        account_mask=display_mask(txn_data.get("account_mask")),
        reference_number=_bounded(txn_data.get("reference_number"), 256),
        channel=_bounded(txn_data.get("channel"), 64),
        balance=txn_data.get("balance"),
    )


def _identity_conflicts(
    transaction: Transaction,
    txn_data: dict[str, Any],
) -> list[str]:
    """Find immutable transaction identity fields changed by parsing.

    Args:
        transaction: Existing database transaction used as the comparison base.
        txn_data: Newly normalized parser fields proposed for the transaction.

    Returns:
        Identity-field names whose normalized parsed values differ from storage.
        Missing currencies are compared as INR for legacy-row compatibility.
    """
    conflicts = []
    for field in _IDENTITY_FIELDS:
        stored = getattr(transaction, field)
        parsed = txn_data.get(field)
        if field == "currency":
            stored = str(stored or "INR").upper()
            parsed = str(parsed or "INR").upper()
        if stored != parsed:
            conflicts.append(field)
    return conflicts


def _match_evidence_preview(evidence: MatchEvidence) -> MatchEvidencePreview:
    """Map internal matcher diagnostics to the public preview schema.

    Args:
        evidence: Candidate IDs, gates, and decision reason collected by the
            transaction matcher.

    Returns:
        Serializable matcher evidence with the matcher's existing bounds and
        truncation indicators preserved.
    """
    return MatchEvidencePreview(
        path=evidence.path,
        candidate_ids=evidence.candidate_ids,
        observed_candidate_count=evidence.observed_candidate_count,
        candidate_ids_truncated=evidence.candidate_ids_truncated,
        gates=evidence.gates,
        reason=evidence.reason,
    )


def _empty_merge(
    action: MergePreviewAction = "none",
) -> sms_schemas.SmsMergePreview:
    """Build an SMS merge projection without a transaction target.

    Args:
        action: Parser disposition represented by the empty projection.

    Returns:
        A merge preview with no target, match kind, changed fields, conflicts,
        or matcher evidence.
    """
    return sms_schemas.SmsMergePreview(
        action=action,
        target_transaction_id=None,
        match_kind=None,
        changed_fields=[],
        identity_conflicts=[],
        match_evidence=None,
    )


async def preview_sms_parse(
    session: AsyncSession,
    sms_id: int,
) -> sms_schemas.SmsParsePreviewResponse | None:
    """Parse one stored SMS and project its merge behavior without writes.

    Args:
        session: Request-scoped asynchronous database session. The function uses
            ``no_autoflush`` so preview reads cannot emit pending writes.
        sms_id: Database ID of the stored SMS to preview.

    Returns:
        Parser disposition and projected merge evidence, or ``None`` when the SMS
        does not exist. No transaction, notification, or source state is changed.
    """
    with session.no_autoflush:
        sms = await session.get(SmsMessage, sms_id)
        if sms is None:
            return None
        linked = (
            await session.get(Transaction, sms.transaction_id)
            if sms.transaction_id is not None
            else None
        )

    received_at = sms.received_at
    if received_at.tzinfo is None:
        received_at = received_at.replace(tzinfo=datetime.UTC)

    try:
        parsed = parse_sms(
            sms.bank,
            sms.body,
            sender=sms.sender,
            received_at=received_at,
        )
    except (ParseError, UnsupportedSmsTypeError) as error:
        skipped = (
            isinstance(error, UnsupportedSmsTypeError) or "_stub" in str(error).lower()
        )
        return sms_schemas.SmsParsePreviewResponse(
            sms_id=sms.id,
            current_status=sms.status,
            current_transaction_id=sms.transaction_id,
            parser=sms_schemas.SmsParserPreview(
                disposition="skipped" if skipped else "error",
                email_type=None,
                ledger_role=None,
                error=_error_text(error),
                transaction=None,
            ),
            merge=_empty_merge(),
        )

    txn_data = parsed_sms_to_txn_data(parsed, sms)
    parser = sms_schemas.SmsParserPreview(
        disposition="transaction" if txn_data is not None else "non_transaction",
        email_type=_bounded(parsed.email_type, 128),
        ledger_role=_bounded(parsed.ledger_role, 32),
        error=None,
        transaction=_transaction_preview(txn_data) if txn_data is not None else None,
    )
    if txn_data is None:
        merge = _empty_merge()
    elif gate := non_ledger_kind(parsed.ledger_role, txn_data["direction"]):
        merge = _empty_merge(gate)
    elif parsed.ledger_role == COMPLETION_ROLE:
        # A completion leg does not enter the matcher. It stamps its reference
        # onto the one matching primary row, or skips. Project that, so the
        # preview matches execution instead of reporting insert/match/defer.
        reference = (txn_data.get("reference_number") or "").strip()
        if linked is not None and (linked.reference_number or "").strip() == reference:
            # Already completed. A reparse keeps the link and changes nothing,
            # so the preview must too — do not report a phantom change.
            merge = sms_schemas.SmsMergePreview(
                action="completion",
                target_transaction_id=linked.id,
                match_kind=None,
                changed_fields=[],
                identity_conflicts=[],
                match_evidence=None,
            )
        else:
            with session.no_autoflush:
                primary, _count = await _find_completion_primary(session, txn_data)
            changed = ["reference_number"] if primary is not None else []
            if (
                primary is not None
                and txn_data.get("counterparty")
                and (
                    primary.counterparty is None
                    or _bank_name_replaces_alias(primary, txn_data)
                )
            ):
                changed += ["counterparty", "counterparty_source"]
            merge = sms_schemas.SmsMergePreview(
                action="completion",
                target_transaction_id=primary.id if primary is not None else None,
                match_kind=None,
                changed_fields=changed,
                identity_conflicts=[],
                match_evidence=None,
            )
    elif parsed.ledger_role == SETTLEMENT_ROLE and (
        settled := await _settled_row_preview(session, sms, txn_data)
    ):
        # A settlement links to the row of its earlier alert and changes no
        # field. Execution does the same.
        merge = sms_schemas.SmsMergePreview(
            action="match",
            target_transaction_id=settled.id,
            match_kind=SETTLEMENT_ROLE,
            changed_fields=[],
            identity_conflicts=[],
            match_evidence=None,
        )
    else:
        conflicts = _identity_conflicts(linked, txn_data) if linked is not None else []
        evidence = MatchEvidence()
        with session.no_autoflush:
            decision = await find_match(
                session, txn_data, "sms", evidence=evidence, source_id=sms.id
            )
        diff = (
            compute_applied_enrichment_diff(
                decision.transaction,
                txn_data,
                "sms",
                decision.kind,
            )
            if decision.transaction is not None
            else None
        )
        merge = sms_schemas.SmsMergePreview(
            action=decision.action,
            target_transaction_id=(
                decision.transaction.id if decision.transaction is not None else None
            ),
            match_kind=decision.kind,
            changed_fields=diff.changed_fields if diff is not None else [],
            identity_conflicts=conflicts,
            match_evidence=_match_evidence_preview(evidence),
        )

    return sms_schemas.SmsParsePreviewResponse(
        sms_id=sms.id,
        current_status=sms.status,
        current_transaction_id=sms.transaction_id,
        parser=parser,
        merge=merge,
    )


def _email_transaction_preview(
    txn_data: dict[str, Any],
) -> email_schemas.EmailParsedTransactionPreview:
    """Map normalized email transaction data to a safe preview schema.

    Args:
        txn_data: Normalized transaction fields produced by the email parser.

    Returns:
        A bounded transaction preview with display-safe masks and without raw
        email bodies or parser descriptions.
    """
    return email_schemas.EmailParsedTransactionPreview(
        bank=_bounded(txn_data["bank"], 64) or "",
        email_type=_bounded(txn_data["email_type"], 128) or "",
        direction=_bounded(txn_data["direction"], 16) or "",
        amount=txn_data["amount"],
        currency=_bounded(txn_data.get("currency"), 8),
        transaction_date=txn_data.get("transaction_date"),
        transaction_time=txn_data.get("transaction_time"),
        counterparty=_bounded(txn_data.get("counterparty"), 1_000),
        card_mask=display_mask(txn_data.get("card_mask")),
        account_mask=display_mask(txn_data.get("account_mask")),
        reference_number=_bounded(txn_data.get("reference_number"), 256),
        channel=_bounded(txn_data.get("channel"), 64),
        balance=txn_data.get("balance"),
    )


def _statement_summary_preview(
    statement: StatementSummary,
) -> email_schemas.EmailStatementSummaryPreview:
    """Map a parsed email statement summary to bounded response fields.

    Args:
        statement: Statement summary extracted from the email body.

    Returns:
        Amounts, dates, statement period, and display-safe card mask required by
        the preview API. Parser debug text and raw email content are excluded.
    """
    return email_schemas.EmailStatementSummaryPreview(
        total_amount_due=(
            statement.total_amount_due.amount
            if statement.total_amount_due is not None
            else None
        ),
        minimum_amount_due=(
            statement.minimum_amount_due.amount
            if statement.minimum_amount_due is not None
            else None
        ),
        due_date=statement.due_date,
        card_mask=display_mask(statement.card_mask),
        statement_period_start=statement.statement_period_start,
        statement_period_end=statement.statement_period_end,
    )


def _email_merge(
    action: Literal[
        "none",
        "routed_statement_pipeline",
        "routed_cas_pipeline",
        "refresh_linked",
        "match",
        "insert",
        "defer",
        "multiple_linked",
        "completion",
        "notify_only",
        "declined",
    ],
    *,
    target_id: int | None = None,
    match_kind: str | None = None,
    changed_fields: list[str] | None = None,
    identity_conflicts: list[str] | None = None,
    linked_attribution_refresh: bool = False,
    match_evidence: MatchEvidence | None = None,
    protection_reasons: list[str] | None = None,
    refresh_changed_fields: list[str] | None = None,
) -> email_schemas.EmailMergePreview:
    """Build a bounded projection of the email reparse decision.

    Args:
        action: Operation the real reparse path would attempt.
        target_id: Existing transaction selected by linking or matching.
        match_kind: Matcher path or routing rule that produced the action.
        changed_fields: Stored fields that the projected operation would change.
        identity_conflicts: Immutable identity fields that disagree with parsing.
        linked_attribution_refresh: Whether linked-source attribution would rerun.
        match_evidence: Internal candidate and gate diagnostics, when matching ran.
        protection_reasons: Why a reparse only fills the linked row's empty
            fields. Empty when the reparse overwrites the row.
        refresh_changed_fields: Stored fields that "Refresh from email" would
            change on the linked row.

    Returns:
        Serializable merge projection with empty collections substituted for
        omitted field-change and conflict lists.
    """
    return email_schemas.EmailMergePreview(
        action=action,
        target_transaction_id=target_id,
        match_kind=match_kind,
        changed_fields=changed_fields or [],
        identity_conflicts=identity_conflicts or [],
        linked_attribution_refresh=linked_attribution_refresh,
        protection_reasons=protection_reasons or [],
        refresh_changed_fields=refresh_changed_fields or [],
        match_evidence=(
            _match_evidence_preview(match_evidence)
            if match_evidence is not None
            else None
        ),
    )


async def preview_email_parse(
    session: AsyncSession,
    email_id: int,
) -> email_schemas.EmailParsePreviewResponse | None:
    """Refetch and parse one email while projecting the reparse workflow.

    Args:
        session: Request-scoped asynchronous database session. Preview queries run
            with autoflush disabled and the initial read transaction is released
            before provider I/O.
        email_id: Database ID of the stored email to preview.

    Returns:
        Parser output, safe raw-source provenance, routing classification, linked
        transaction IDs, and projected merge behavior; or ``None`` when the email
        does not exist. The function performs no writes or notifications.

    Raises:
        EmailParsePreviewError: If the email lacks a fetch rule or its raw source
            cannot be loaded safely.
    """
    with session.no_autoflush:
        email_row = await session.get(Email, email_id)
        if email_row is None:
            return None
        rule = (
            await session.get(FetchRule, email_row.rule_id)
            if email_row.rule_id is not None
            else None
        )
    if rule is None:
        raise EmailParsePreviewError(
            status.HTTP_400_BAD_REQUEST,
            "Email has no associated fetch rule",
        )

    bank = rule.bank
    email_kind = rule.email_kind
    routing: Literal["transaction", "statement", "cas"] = (
        "cas"
        if email_kind == EmailKind.CAS_STATEMENT
        else "statement"
        if email_kind
        in {EmailKind.CC_STATEMENT, EmailKind.BANK_STATEMENT, EmailKind.STATEMENT}
        else "transaction"
    )
    current_status = email_row.status
    current_error = email_row.error
    session.expunge_all()
    await session.rollback()

    try:
        raw_email_result = await load_or_fetch_raw_email(email_row)
    except Exception:
        logger.warning(
            "Raw email loader raised during parse preview for email %d",
            email_id,
        )
        raise EmailParsePreviewError(
            status.HTTP_404_NOT_FOUND,
            "Raw email is unavailable",
        ) from None
    if raw_email_result.raw_bytes is None or raw_email_result.provenance is None:
        raise EmailParsePreviewError(
            status.HTTP_404_NOT_FOUND,
            "Raw email is unavailable",
        )
    raw_bytes = raw_email_result.raw_bytes

    if routing == "cas":
        error = txn_data = password_hint = parsed = None
    else:
        error, txn_data, password_hint, parsed = _process_email_full(bank, raw_bytes)
    statement_fallback = (
        email_kind in {None, EmailKind.TRANSACTION} and txn_data is None
    )
    if statement_fallback:
        routing = "statement"
    statement_match_kind = (
        "transaction_parse_fallback" if statement_fallback else "statement_rule"
    )

    with session.no_autoflush:
        linked = list(
            (
                await session.execute(
                    select(Transaction)
                    .where(Transaction.email_id == email_id)
                    .order_by(Transaction.id)
                    .limit(_LINK_LIMIT + 1)
                    .execution_options(autoflush=False)
                )
            )
            .scalars()
            .all()
        )
    linked_ids = [row.id for row in linked[:_LINK_LIMIT]]

    if routing == "cas":
        parser = email_schemas.EmailParserPreview(
            disposition="routed_elsewhere",
            email_type=None,
            error=None,
            password_hint_present=False,
            transaction=None,
            statement=None,
        )
        merge = _email_merge("routed_cas_pipeline", match_kind="cas_rule")
    elif parsed is None:
        parser = email_schemas.EmailParserPreview(
            disposition="error",
            email_type=None,
            error=_bounded(error or "Parser failed", _ERROR_LIMIT),
            password_hint_present=False,
            transaction=None,
            statement=None,
        )
        merge = (
            _email_merge(
                "routed_statement_pipeline",
                match_kind=statement_match_kind,
            )
            if routing == "statement"
            else _email_merge("none")
        )
    else:
        statement = (
            _statement_summary_preview(parsed.statement)
            if parsed.statement is not None
            else None
        )
        parser = email_schemas.EmailParserPreview(
            disposition=(
                "transaction"
                if txn_data is not None
                else "statement_summary"
                if statement is not None
                else "non_transaction"
            ),
            email_type=_bounded(parsed.email_type, 128),
            error=_bounded(error, _ERROR_LIMIT),
            password_hint_present=password_hint is not None,
            transaction=(
                _email_transaction_preview(txn_data) if txn_data is not None else None
            ),
            statement=statement,
        )
        if routing == "statement":
            merge = _email_merge(
                "routed_statement_pipeline",
                match_kind=statement_match_kind,
            )
        elif txn_data is None:
            merge = _email_merge("none")
        elif gate := non_ledger_kind(parsed.ledger_role, txn_data["direction"]):
            merge = _email_merge(gate)
        elif len(linked) > 1:
            merge = _email_merge("multiple_linked")
        elif linked:
            existing = linked[0]
            with session.no_autoflush:
                reasons = await protection_reasons(session, existing)
            overwrite = email_overwrite_diff(existing, txn_data).changed_fields
            merge = _email_merge(
                "refresh_linked",
                target_id=existing.id,
                match_kind="linked_source",
                changed_fields=(
                    email_fill_diff(existing, txn_data).changed_fields
                    if reasons
                    else overwrite
                ),
                identity_conflicts=_identity_conflicts(existing, txn_data),
                linked_attribution_refresh=existing.account_id is None,
                protection_reasons=reasons,
                refresh_changed_fields=overwrite,
            )
        elif parsed.ledger_role == COMPLETION_ROLE:
            # A completion leg does not enter the matcher. It stamps its
            # reference onto the one matching primary row, or skips. Project
            # that, so the preview matches execution instead of reporting
            # insert/match/defer.
            with session.no_autoflush:
                primary, _count = await _find_completion_primary(session, txn_data)
            changed = ["reference_number"] if primary is not None else []
            if (
                primary is not None
                and txn_data.get("counterparty")
                and (
                    primary.counterparty is None
                    or _bank_name_replaces_alias(primary, txn_data)
                )
            ):
                changed += ["counterparty", "counterparty_source"]
            merge = _email_merge(
                "completion",
                target_id=primary.id if primary is not None else None,
                changed_fields=changed,
            )
        elif (
            current_status == "skipped"
            and current_error
            and current_error.startswith(DUP_DEFER_PREFIX)
        ):
            merge = _email_merge("defer", match_kind="existing_dup_defer")
        else:
            evidence = MatchEvidence()
            with session.no_autoflush:
                decision = await find_match(
                    session, txn_data, "email", evidence=evidence
                )
            if decision.action == "match" and decision.transaction is not None:
                diff = compute_applied_enrichment_diff(
                    decision.transaction, txn_data, "email", decision.kind
                )
                merge = _email_merge(
                    "match",
                    target_id=decision.transaction.id,
                    match_kind=decision.kind,
                    changed_fields=diff.changed_fields,
                    match_evidence=evidence,
                )
            elif decision.action == "defer":
                merge = _email_merge(
                    "defer",
                    match_kind=decision.kind or decision.deferral_reason,
                    match_evidence=evidence,
                )
            else:
                merge = _email_merge("insert", match_evidence=evidence)

    return email_schemas.EmailParsePreviewResponse(
        email_id=email_id,
        current_status=current_status,
        current_transaction_ids=linked_ids,
        current_transaction_ids_truncated=len(linked) > _LINK_LIMIT,
        raw_provenance=raw_email_result.provenance,
        routing=routing,
        parser=parser,
        merge=merge,
    )
