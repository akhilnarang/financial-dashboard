"""Provider-independent assistant turn orchestration.

This module deliberately knows nothing about Telegram update objects.  The
transport resolves the trusted reply target and passes it here.
"""

import asyncio
import datetime
import hashlib
import html
import json
import logging
import re
import traceback
from collections.abc import Awaitable, Callable, Mapping, Sequence
from typing import NamedTuple, cast

from sqlalchemy import select, update
from sqlalchemy.engine import CursorResult
from sqlalchemy.ext.asyncio import AsyncSession

from telegram import Bot

from telegram import Document
from telegram.ext import ContextTypes

from financial_dashboard.core.links import page_link
from financial_dashboard.core.dates import IST
from financial_dashboard.core.templating import format_inr_exact
from financial_dashboard.db.models import (
    Account,
    AuditAction,
    AuditInteraction,
    CategoryReviewDecision,
    Setting,
    TelegramMessageContext,
    TelegramConversation,
    Transaction,
    as_utc,
    utc_now,
)
from financial_dashboard.services.assistant.context import (
    MAX_CONTEXT_CHARS,
    bounded_history,
    ToolResult,
)
from financial_dashboard.services.assistant.contracts import (
    Answer,
    AppendTextValue,
    AttachTransactionImage,
    ReportCall,
    ApplyTransactionChanges,
    AssistantResponse,
    ClearValue,
    ConfirmationAction,
    CategoryCandidate,
    CategoryPatch,
    CategoryProposal,
    Clarification,
    Error,
    ToolCalls,
    ListTransactions,
    AddPersonIdentifier,
    CreateCategory,
    CreateReceivable,
    LinkReceivable,
    MergeTransactions,
    UpdateReceivable,
    VoidTransaction,
    MerchantRuleConfirmation,
    PackName,
    RequestPacks,
    ScreenshotTransaction,
    ScreenshotTransactionConfirmation,
    SetTextValue,
    AssistantWrite,
    AssistantWriteCall,
    AssistantWriteConfirmation,
    PendingChain,
    StoredConfirmation,
    TransactionChangeConfirmation,
    TransactionChanges,
    TransactionChangesConfirmation,
    parse_response,
)
from financial_dashboard.services.assistant.intent_policy import (
    POLICY_VERSION,
    derive_merchant_pattern,
    has_ambiguous_intent,
    has_global_no_change,
    has_non_mutating_intent,
    is_assistant_write_request,
    is_card_bill_only,
    is_confirmation_only,
    is_direct_affirmative,
    parse_instruction,
)
from financial_dashboard.services.assistant.mutations import (
    DirectionPolicy,
    ExplicitlyDenied,
    MutationRejected,
    MutationResult,
    apply_transaction_changes,
    raise_vetoes,
    unnamed_category,
    unrequested_exclusion,
)
from financial_dashboard.services.assistant.packs import choose_packs, pack_refusal
from financial_dashboard.services.assistant.reads import (
    dispatch_read,
    read_transactions,
)
from financial_dashboard.services.assistant.prompt import PromptContext
from financial_dashboard.services.assistant.reports import render_report
from financial_dashboard.services.assistant.assistant_writes import (
    apply_assistant_write,
    describe_assistant_write,
    assistant_write_state_hash,
)
from financial_dashboard.services.assistant.provider import (
    AssistantProvider,
    ProviderFailure,
)
from financial_dashboard.services.assistant.transaction_reads import (
    AssistantTransaction,
    get_transaction,
)
from financial_dashboard.services.categorization.polarity import resolve_direction
from financial_dashboard.services.categorization.hashing import (
    build_input_payload,
    compute_transaction_confirmation_hash,
    compute_input_hash,
)

from financial_dashboard.services.categorization.vocabulary import (
    get_active_slugs,
    load_user_buckets,
)
from financial_dashboard.services.categorization.decision_lifecycle import (
    supersede_active_decisions,
)
from financial_dashboard.services.categorization.normalize import normalize_text
from financial_dashboard.services.categorization.slugs import (
    CREDIT_CARD_ACCOUNT_TYPE,
    CREDIT_CARD_PAYMENT_SLUG,
    MANUAL_ONLY_SLUGS,
)
from financial_dashboard.services.screenshot_transactions import (
    ACCOUNT_FIELD,
    ScreenshotReview,
    apply_corrections,
    bare_account_hint,
    direction_unclear,
    direction_word,
    is_self_transfer,
    orient_read,
    owner_side,
    review_screenshot,
    save_screenshot_transaction,
)

logger = logging.getLogger(__name__)

# A turn must end inside the processing lease, so another worker does not
# take it over while it runs.
TURN_TIMEOUT_SECONDS = 180


# Each candidate row gets a button, so the question stays short.
MAX_FOUND_CANDIDATES = 3
EMPTY_LIST_HINT = (
    "No row matched every filter. If the filters fit the request, there are no "
    "such rows: answer that. If a name did not fit, list_accounts gives the "
    "account and card names with the ids for account_id and card_id, and "
    "the category filter takes a slug from ACTIVE CATEGORY SLUGS."
)
INVALID_OUTPUT = Error(
    outcome="error",
    message="I couldn't safely interpret that request. Please rephrase it.",
    code="invalid_model_output",
)
_CALLBACK_TRIGGERS = frozenset({"category_button", "undo", "confirm_button"})
_REREAD_KEPT_FIELDS = ("counterparty", "vpa", "utr", "amount", "occurred_at")
_SECRET_TRACEBACK_RE = re.compile(
    r"(https?://api\.telegram\.org/(?:file/)?bot)[^/\s'\"]+|(Bearer\s+)[^\s'\"]+|(\bsk-[A-Za-z0-9_-]{8,})"
)


class OrchestrationResult(NamedTuple):
    response: AssistantResponse
    mutation: MutationResult | None = None
    decision_id: int | None = None
    model_input_json: str | None = None
    model_output_json: str | None = None
    model_explanation: str | None = None
    provider: str | None = None
    model: str | None = None
    prompt_version: str | None = None
    output_mode: str | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    latency_ms: int | None = None
    transaction_ids: tuple[int, ...] = ()
    confirmed_write: bool = False
    error_detail: str | None = None
    server_figures: bool = False
    image_target: int | None = None


class SentImage(NamedTuple):
    """The Telegram file of an image that the user already sent."""

    file_id: str
    declared_size: int | None


# The audit outcome of a turn that sent a server report. Model history keeps only
# the heading of such a reply, so the figures never reach the model.
REPORT_OUTCOME = "server_report"
# Turns stored before the reports had one outcome name hold figures too.
REPORT_OUTCOMES = frozenset({REPORT_OUTCOME, "cashflow_summary"})


class AuthorizationChanged(MutationRejected):
    """The persisted Telegram recipient changed while work was in flight."""


class ProcessingLeaseLost(Exception):
    """Another worker reclaimed this interaction while a turn was running."""


class SavedProposal(NamedTuple):
    decision_id: int
    proposal: CategoryProposal


def _format_exception_detail(exc: BaseException) -> str:
    """Format an exception with its full stack trace for audit storage.

    Args:
        exc: The caught exception.

    Returns:
        The formatted traceback string.
    """
    from financial_dashboard.services.settings import (
        get_openai_api_key,
        get_telegram_bot_token,
    )

    text = "".join(traceback.format_exception(exc)).strip()
    for secret in (get_telegram_bot_token(), get_openai_api_key()):
        if secret:
            text = text.replace(secret, "[REDACTED]")
    return _SECRET_TRACEBACK_RE.sub(
        lambda m: f"{m.group(1) or m.group(2) or ''}[REDACTED]", text
    )


def _request_direction_policy(
    request: ApplyTransactionChanges,
    user_message: str,
    default: DirectionPolicy,
) -> DirectionPolicy:
    patch = request.changes.category
    if patch is None or patch.op != "set" or patch.value is None:
        return default
    category_words = normalize_text(patch.value.replace("_", " ")).strip()
    instruction = parse_instruction(user_message)
    if (
        has_ambiguous_intent(instruction.text)
        or has_global_no_change(instruction.text)
        or has_non_mutating_intent(instruction.text)
        or (
            instruction.note_shorthand
            and (
                has_ambiguous_intent(user_message)
                or has_global_no_change(user_message)
                or has_non_mutating_intent(user_message)
            )
        )
    ):
        return default
    normalized_message = normalize_text(instruction.text or user_message)
    if re.search(rf"(?<!\w){re.escape(category_words)}(?!\w)", normalized_message):
        return DirectionPolicy.EXPLICIT_MANUAL_OVERRIDE
    return default


async def _lock_authorized_chat(
    session: AsyncSession, expected_chat_id: int | None
) -> None:
    """Acquire a real write fence and verify the persisted Telegram recipient."""
    if expected_chat_id is None:
        await session.execute(
            update(Setting)
            .where(Setting.key == "category_vocab_version")
            .values(value=Setting.value)
        )
        return
    fenced = cast(
        CursorResult,
        await session.execute(
            update(Setting)
            .where(
                Setting.key == "telegram.chat_id",
                Setting.value == str(expected_chat_id),
            )
            .values(value=Setting.value)
        ),
    )
    if fenced.rowcount == 1:
        return
    row = await session.get(Setting, "telegram.chat_id")
    if row is None:
        from financial_dashboard.services.settings import get_telegram_chat_id

        if get_telegram_chat_id() == expected_chat_id:
            # Test/fresh-install compatibility.  The flush is also the required
            # outer SQLite write transaction before any nested mutation savepoint.
            session.add(Setting(key="telegram.chat_id", value=str(expected_chat_id)))
            await session.flush()
            return
    raise AuthorizationChanged("Telegram authorization changed")


def _screenshot_state_hash(action: ScreenshotTransactionConfirmation) -> str:
    """Fingerprint a screenshot action, so a Yes applies only the question it answers."""
    return hashlib.sha256(action.model_dump_json().encode()).hexdigest()


async def _screenshot_result(
    session: AsyncSession,
    review: ScreenshotReview,
    *,
    conversation_id: int,
    interaction_id: int,
) -> OrchestrationResult:
    """Store the screenshot action of a review as the pending confirmation.

    A refused screenshot has no action, so the reply is a plain answer.
    """
    if review.action is None:
        return OrchestrationResult(Answer(outcome="answer", text=review.text))
    await _persist_pending(
        session,
        conversation_id,
        review.action,
        source_interaction_id=interaction_id,
        transaction_state_hash=_screenshot_state_hash(review.action),
        direction_policy=DirectionPolicy.INFERRED_STRICT,
    )
    return OrchestrationResult(
        Clarification(outcome="clarification", question=review.text)
    )


def _confirmation_question(
    pending: MerchantRuleConfirmation,
    counterparty: str | None,
) -> str:
    """Render confirmations from validated application state, never model prose.

    The pattern comes from the stored counterparty, so the user sees the rule
    that the apply step writes.
    """
    try:
        pattern = derive_merchant_pattern(counterparty)
    except ValueError as exc:
        raise MutationRejected(str(exc)) from exc
    return (
        f"Create a merchant rule for '{pattern}' using category "
        f"'{pending.category}' and assign it to transaction "
        f"#{pending.transaction_id}? Reply yes to confirm."
    )


async def _pending_conversation(
    session: AsyncSession, source_interaction_id: int
) -> TelegramConversation | None:
    """Return the conversation that waits on a confirmation from this turn."""
    return await session.scalar(
        select(TelegramConversation).where(
            TelegramConversation.pending_confirmation_source_interaction_id
            == source_interaction_id,
            TelegramConversation.pending_confirmation_json.is_not(None),
        )
    )


def _without(call: ApplyTransactionChanges, field: str) -> ApplyTransactionChanges:
    """Return the patch with one changes field left unchanged."""
    changes = call.changes.model_copy(update={field: None})
    return call.model_copy(update={"changes": changes})


async def _account_type(session: AsyncSession, account_id: int | None) -> str | None:
    """Read the type of an account.

    Args:
        session: The database session to read from.
        account_id: The id of the account, or None.

    Returns:
        The account type, or None when there is no account.
    """
    account = await session.get(Account, account_id) if account_id is not None else None
    return account.type if account is not None else None


async def _with_card_bill_category(
    session: AsyncSession,
    response: AssistantResponse,
    target: AssistantTransaction | None,
    user_message: str,
) -> AssistantResponse:
    """Set the card payment category when the reply says only "CC bill".

    The model can give a different answer for the same reply.

    Args:
        session: The database session to read from.
        response: The answer of the model.
        target: The trusted transaction target, or None.
        user_message: The text of the current turn.

    Returns:
        A change of the note and the category for a bank debit, else the same
        answer. Tool calls that do not change the target also stay the same.
    """
    if (
        target is None
        or not is_card_bill_only(user_message)
        or target.direction != "debit"
        or await _account_type(session, target.account_id) == CREDIT_CARD_ACCOUNT_TYPE
    ):
        return response
    if isinstance(response, ToolCalls):
        changes = next(
            (
                call.changes
                for call in response.calls
                if isinstance(call, ApplyTransactionChanges)
                and call.transaction_id == target.id
            ),
            None,
        )
        if changes is None:
            return response
    else:
        text = user_message.strip()
        changes = TransactionChanges(
            note=AppendTextValue(op="append", value=text)
            if target.note
            else SetTextValue(op="set", value=text)
        )
    category = CategoryPatch(op="set", value=CREDIT_CARD_PAYMENT_SLUG)
    return ToolCalls(
        outcome="tool_calls",
        calls=[
            ApplyTransactionChanges(
                name="apply_transaction_changes",
                transaction_id=target.id,
                changes=changes.model_copy(update={"category": category}),
            )
        ],
    )


async def current_transaction_state_hash(
    session: AsyncSession, transaction_id: int
) -> str | None:
    """Hash the categorization input of a transaction.

    Args:
        session: The database session to read from.
        transaction_id: The id of the transaction.

    Returns:
        The input hash, or None when the transaction does not exist.
    """
    txn = await session.get(Transaction, transaction_id)
    if txn is None:
        return None
    account_type = await _account_type(session, txn.account_id)
    return compute_input_hash(build_input_payload(txn, account_type))


async def current_confirmation_state_hash(
    session: AsyncSession, transaction_id: int
) -> str | None:
    """Hash the fields of a transaction that a confirmation depends on.

    The rows are read again from the database, so a change by another writer
    gives a different hash.

    Args:
        session: The database session to read from.
        transaction_id: The id of the transaction.

    Returns:
        The confirmation hash, or None when the transaction does not exist.
    """
    txn = await session.get(Transaction, transaction_id, populate_existing=True)
    if txn is None:
        return None
    account_type = None
    if txn.account_id is not None:
        account = await session.get(Account, txn.account_id, populate_existing=True)
        account_type = account.type if account is not None else None
    return compute_transaction_confirmation_hash(txn, account_type)


async def _persist_pending(
    session: AsyncSession,
    conversation_id: int | None,
    action: ConfirmationAction,
    *,
    source_interaction_id: int | None,
    transaction_state_hash: str,
    direction_policy: DirectionPolicy,
    chain: PendingChain | None = None,
) -> None:
    """Store the action that a Yes reply or tap applies on this conversation.

    ``chain`` holds the writes that follow it from the same message.

    Raises:
        MutationRejected: The turn has no conversation to hold the action.
    """
    if (
        conversation_id is None
        or (conversation := await session.get(TelegramConversation, conversation_id))
        is None
    ):
        raise MutationRejected("a confirmation needs a conversation")
    from financial_dashboard.services.assistant.conversations import (
        set_pending_confirmation,
    )

    set_pending_confirmation(
        conversation,
        StoredConfirmation(
            action=action,
            chain=chain,
            policy_version=POLICY_VERSION,
            direction_policy=direction_policy.value,
        ),
        source_interaction_id=source_interaction_id,
        expires_at=min(
            as_utc(conversation.expires_at) if conversation.expires_at else utc_now(),
            utc_now() + datetime.timedelta(hours=24),
        ),
        state_hash=transaction_state_hash,
    )


async def run_turn(
    session: AsyncSession,
    provider: AssistantProvider,
    *,
    user_message: str,
    transaction_id: int | None = None,
    conversation_id: int | None = None,
    interaction_id: int | None = None,
    history: Sequence[dict[str, str]] = (),
    categories: Sequence[str] = (),
    direction_policy: DirectionPolicy = DirectionPolicy.INFERRED_STRICT,
    authorized_chat_id: int | None = None,
    renew_lease: Callable[[], Awaitable[bool]] | None = None,
) -> OrchestrationResult:
    """Run at most four model steps and leave all writes uncommitted.

    Args:
        session: The database session. The caller commits.
        provider: The model provider.
        user_message: The text of the current user turn.
        transaction_id: The transaction that the turn is about, or None.
        conversation_id: The conversation of the turn, or None.
        interaction_id: The audit interaction of the turn, or None.
        history: The earlier turns of the conversation.
        categories: The category slugs to offer. Empty means the active slugs.
        direction_policy: How to treat a category that does not fit the direction of the
            transaction.
        authorized_chat_id: The chat to lock before a write, or None.
        renew_lease: A callback that extends the processing lease before each later
            model step. The turn stops when it returns False.

    Returns:
        The final response with the mutation, the decision id and the model
        records for the audit row.
    """
    await load_user_buckets(session)
    expected_state_hash = (
        await current_confirmation_state_hash(session, transaction_id)
        if transaction_id is not None
        else None
    )
    named_state_hashes = {
        named_id: await current_confirmation_state_hash(session, named_id)
        for named_id in _named_transaction_ids(user_message)
    }
    target = (
        await get_transaction(session, transaction_id)
        if transaction_id is not None
        else None
    )
    if transaction_id is not None and target is None:
        return OrchestrationResult(
            Error(
                outcome="error",
                message="That transaction no longer exists.",
                code="target_not_found",
            )
        )
    tool_results: list[ToolResult] = []
    calls_used = 0
    mutation: MutationResult | None = None
    read_rows: dict[int, AssistantTransaction] = {}
    prompt_records: list[str] = []
    output_records: list[dict[str, object]] = []
    last_result = None

    def completed(
        response: AssistantResponse,
        mutation_result: MutationResult | None = mutation,
        decision_id: int | None = None,
        error_detail: str | None = None,
    ) -> OrchestrationResult:
        """Build the result of the turn from the records so far.

        Args:
            response: The final response.
            mutation_result: The change that the turn made, or None.
            decision_id: The category review decision that the turn made, or None.
            error_detail: The detail of a failure, or None.

        Returns:
            The orchestration result with the prompts, outputs and provider data.
        """
        # Only the rows that the reply tells about get a card, and only when a
        # read of this turn returned them.
        shown = (
            response.transaction_ids
            if isinstance(response, Answer | Clarification)
            else []
        )
        return OrchestrationResult(
            response,
            mutation_result,
            decision_id,
            json.dumps(prompt_records, ensure_ascii=False),
            json.dumps(output_records, ensure_ascii=False, default=str),
            (
                response.explanation
                if isinstance(response, CategoryProposal | ToolCalls)
                else None
            ),
            last_result.provider if last_result is not None else None,
            last_result.model if last_result is not None else None,
            last_result.prompt_version if last_result is not None else None,
            last_result.output_mode if last_result is not None else None,
            last_result.input_tokens if last_result is not None else None,
            last_result.output_tokens if last_result is not None else None,
            sum(  # ty: ignore[no-matching-overload]
                record.get("latency_ms", 0)
                for record in output_records
                if isinstance(record.get("latency_ms"), int)
            ),
            tuple(dict.fromkeys(row for row in shown if row in read_rows)),
            False,
            error_detail,
        )

    active_categories = list(categories) or await get_active_slugs(session)
    fitting_categories = (
        await _fitting_slugs(session, target, active_categories)
        if target is not None
        else ()
    )
    packs: frozenset[PackName] = choose_packs(
        [user_message, *(turn["text"] for turn in history if turn["role"] == "user")],
        has_target=target is not None,
    )
    while calls_used < 4:
        if calls_used and renew_lease is not None and not await renew_lease():
            raise ProcessingLeaseLost
        prompt_context = PromptContext(
            user_message=user_message,
            history=bounded_history(history),
            transaction=target,
            tool_results=tool_results,
            categories=active_categories,
            fitting_categories=fitting_categories,
            today=datetime.datetime.now(IST).date(),
            packs=packs,
        )
        if prompt_context.data_size() > MAX_CONTEXT_CHARS:
            return completed(
                Error(
                    outcome="error",
                    message="The conversation context is too large; please start a new thread.",
                    code="context_limit",
                )
            )
        calls_used += 1
        try:
            result = await provider.complete(prompt_context)
            last_result = result
            prompt_records.append(result.prompt)
            output_records.append(
                {
                    "payload": dict(result.raw_payload),
                    "latency_ms": result.latency_ms,
                    "packs": sorted(packs),
                }
            )
            response = parse_response(result.response.model_dump())
        except (ProviderFailure, ValueError, TypeError) as exc:
            return completed(INVALID_OUTPUT, error_detail=_format_exception_detail(exc))
        if (refusal := pack_refusal(response, packs)) is not None:
            return completed(INVALID_OUTPUT, error_detail=refusal)
        if isinstance(response, RequestPacks):
            packs |= set(response.packs)
            continue
        response = await _with_card_bill_category(
            session, response, target, user_message
        )
        writes_target = (
            isinstance(response, CategoryProposal)
            or isinstance(response, Clarification)
            and response.pending_confirmation is not None
            or isinstance(response, ToolCalls)
            and any(
                isinstance(call, ApplyTransactionChanges | AssistantWriteCall)
                for call in response.calls
            )
        )
        if writes_target:
            try:
                await _lock_authorized_chat(session, authorized_chat_id)
            except AuthorizationChanged:
                return completed(
                    Error(
                        outcome="error",
                        message="Telegram authorization changed.",
                        code="authorization_changed",
                    )
                )
            # A settlement fold moves a running turn to the surviving row.
            # SQLite can give the old id to a new row with the same state.
            moved = (
                transaction_id is not None
                and interaction_id is not None
                and await session.scalar(
                    select(AuditInteraction.id).where(
                        AuditInteraction.id == interaction_id,
                        AuditInteraction.transaction_id != transaction_id,
                    )
                )
                is not None
            )
            named_changed = False
            if isinstance(response, ToolCalls):
                for call in response.calls:
                    if (
                        isinstance(call, ApplyTransactionChanges)
                        and call.transaction_id in named_state_hashes
                        and call.transaction_id != transaction_id
                        and await current_confirmation_state_hash(
                            session, call.transaction_id
                        )
                        != named_state_hashes.get(call.transaction_id)
                    ):
                        named_changed = True
            if (
                moved
                or named_changed
                or (
                    transaction_id is not None
                    and await current_confirmation_state_hash(session, transaction_id)
                    != expected_state_hash
                )
            ):
                return completed(
                    Error(
                        outcome="error",
                        message="That transaction changed while I was processing. Please reply again.",
                        code="transaction_changed",
                    )
                )
        if isinstance(response, Answer | Clarification | CategoryProposal):
            if isinstance(response, Clarification):
                pending = response.pending_confirmation
                if pending is not None:
                    if transaction_id != pending.transaction_id:
                        return completed(
                            Error(
                                outcome="error",
                                message="I need one unambiguous transaction target for that confirmation.",
                                code="ambiguous_target",
                            )
                        )
                    state_hash = await current_confirmation_state_hash(
                        session, pending.transaction_id
                    )
                    if state_hash is None:
                        return completed(
                            Error(
                                outcome="error",
                                message="That transaction no longer exists.",
                                code="target_not_found",
                            )
                        )
                    try:
                        if target is None:
                            raise MutationRejected("confirmation target is not trusted")
                        stored = await session.get(Transaction, pending.transaction_id)
                        response = response.model_copy(
                            update={
                                "question": _confirmation_question(
                                    pending,
                                    stored.counterparty if stored else None,
                                ),
                                "transaction_ids": [],
                            }
                        )
                        await _persist_pending(
                            session,
                            conversation_id,
                            pending,
                            source_interaction_id=interaction_id,
                            transaction_state_hash=state_hash,
                            direction_policy=_request_direction_policy(
                                ApplyTransactionChanges(
                                    name="apply_transaction_changes",
                                    transaction_id=pending.transaction_id,
                                    changes={
                                        "category": {
                                            "op": "set",
                                            "value": (pending.category),
                                        }
                                    },
                                ),
                                user_message,
                                direction_policy,
                            ),
                        )
                    except MutationRejected as exc:
                        return completed(
                            Error(
                                outcome="error",
                                message=str(exc),
                                code="confirmation_rejected",
                            ),
                            error_detail=_format_exception_detail(exc),
                        )
            if isinstance(response, CategoryProposal):
                try:
                    saved = await _save_proposal(
                        session, response, target, interaction_id
                    )
                except MutationRejected as exc:
                    return completed(
                        Error(
                            outcome="error",
                            message=(
                                f"I couldn't safely propose that: {exc}. Say the "
                                "category plainly, e.g. 'category groceries'."
                            ),
                            code="proposal_rejected",
                        ),
                        error_detail=_format_exception_detail(exc),
                    )
                return completed(saved.proposal, None, saved.decision_id)
            return completed(response, mutation)
        if isinstance(response, ToolCalls) and any(
            isinstance(call, AttachTransactionImage) for call in response.calls
        ):
            request = await _image_request(session, response.calls, transaction_id)
            if isinstance(request, Error):
                return completed(request)
            # A reply to this answer must target the row, so the answer binds it.
            [target_row] = request.transaction_ids
            return completed(request)._replace(
                transaction_ids=(target_row,), image_target=target_row
            )
        if isinstance(response, ToolCalls) and (
            report_calls := [
                call for call in response.calls if isinstance(call, ReportCall)
            ]
        ):
            if len(response.calls) > 1:
                return completed(
                    Error(
                        outcome="error",
                        message="Ask for that report in a message of its own.",
                        code="mixed_report",
                    )
                )
            answer = await render_report(session, report_calls[0])
            return completed(answer)._replace(server_figures=isinstance(answer, Answer))
        if isinstance(response, ToolCalls):
            writes = [
                call
                for call in response.calls
                if isinstance(call, ApplyTransactionChanges | AssistantWriteCall)
            ]
            first = writes[:1]
            mutation_calls = [
                call for call in first if isinstance(call, ApplyTransactionChanges)
            ]
            receivable_calls = [
                call for call in first if isinstance(call, AssistantWriteCall)
            ]
            chain = (
                PendingChain(
                    calls=writes[1:],
                    message=user_message,
                    transaction_id=transaction_id,
                )
                if len(writes) > 1
                else None
            )
            apply_calls = [
                call for call in writes if isinstance(call, ApplyTransactionChanges)
            ]
            trusted_ids = {
                *named_state_hashes,
                *([transaction_id] if transaction_id is not None else []),
            }
            found_ids = {call.transaction_id for call in apply_calls} - trusted_ids
            # A change on a row that an earlier read returned always asks first.
            confirm_found = (
                bool(found_ids)
                and found_ids <= read_rows.keys()
                and len(apply_calls) == len(writes)
            )
            if not confirm_found and found_ids & read_rows.keys():
                return completed(
                    Error(
                        outcome="error",
                        message=(
                            "I can confirm a found row only with transaction "
                            "changes on rows I found or you named. Ask for the "
                            "other changes separately."
                        ),
                        code="ambiguous_target",
                    )
                )
            if not confirm_found and (
                mutation_calls
                and mutation_calls[0].transaction_id != transaction_id
                and named_state_hashes.get(mutation_calls[0].transaction_id) is None
            ):
                return completed(
                    Error(
                        outcome="error",
                        message=(
                            "Which transaction? Reply to its message, or give its "
                            "number, e.g. 'exclude 8788 from cashflow'."
                        ),
                        code="ambiguous_target",
                    )
                )
            pending_tool_results: list[ToolResult] = []
            pending_rows: dict[int, AssistantTransaction] = {}
            unfit_guess: str | None = None
            try:
                # Validate and execute every read before the first write applies.
                # A rejected read can therefore never leave an earlier write.
                for call in response.calls:
                    if isinstance(
                        call,
                        ApplyTransactionChanges
                        | AssistantWriteCall
                        | ReportCall
                        | AttachTransactionImage,
                    ):
                        continue
                    if isinstance(call, ListTransactions):
                        rows = await read_transactions(session, call)
                        pending_rows.update((row.id, row) for row in rows)
                        result = ToolResult(
                            tool=call.name,
                            items=rows,
                            hint=None if rows else EMPTY_LIST_HINT,
                        )
                    else:
                        result = ToolResult(
                            tool=call.name, items=await dispatch_read(session, call)
                        )
                    pending_tool_results.append(result)
                if confirm_found:
                    try:
                        found_question = await _confirm_found_changes(
                            session,
                            apply_calls,
                            read_rows,
                            trusted_ids=trusted_ids,
                            user_message=user_message,
                            conversation_id=conversation_id,
                            interaction_id=interaction_id,
                            direction_policy=direction_policy,
                        )
                    except MutationRejected as exc:
                        return completed(
                            Error(
                                outcome="error",
                                message=f"I couldn't safely apply that: {exc}.",
                                code="mutation_rejected",
                            ),
                            error_detail=_format_exception_detail(exc),
                        )
                    return completed(found_question)
                if receivable_calls:
                    return completed(
                        await _confirm_assistant_write(
                            session,
                            receivable_calls[0],
                            user_message=user_message,
                            conversation_id=conversation_id,
                            interaction_id=interaction_id,
                            chain=chain,
                        )
                    )
                if mutation_calls:
                    call = mutation_calls[0]
                    call_target = (
                        target
                        if call.transaction_id == transaction_id
                        else await get_transaction(session, call.transaction_id)
                    )
                    if call_target is None:
                        raise MutationRejected("transaction not found")
                    if unrequested_exclusion(call, user_message):
                        call = _without(call, "exclude_from_cashflow")
                    if call.transaction_id != transaction_id and (
                        call.transaction_id not in _marked_transaction_ids(user_message)
                    ):
                        return completed(
                            await _confirm_change(
                                session,
                                call,
                                call_target,
                                user_message=user_message,
                                conversation_id=conversation_id,
                                interaction_id=interaction_id,
                                direction_policy=_request_direction_policy(
                                    call, user_message, direction_policy
                                ),
                                chain=chain,
                            )
                        )
                    if (
                        call.changes.note is not None
                        and call.changes.category is not None
                        and is_confirmation_only(user_message)
                    ):
                        # A reply that only confirms the guess is not a note.
                        call = _without(call, "note")
                    note = call.changes.note
                    category = call.changes.category
                    if (
                        isinstance(note, SetTextValue | AppendTextValue)
                        and category is not None
                        and category.op == "set"
                        and normalize_text(note.value).strip()
                        == normalize_text(user_message).strip()
                        and normalize_text(note.value).strip()
                        == normalize_text((category.value or "").replace("_", " "))
                    ):
                        # A reply that names only a category keeps the old note.
                        call = _without(call, "note")
                    # A guess drops the category. Check the vetoes first.
                    await raise_vetoes(session, call, user_message)
                    guessed = await unnamed_category(session, call, user_message)
                    if guessed is not None:
                        call = _without(call, "category")
                    if guessed is not None and chain is not None:
                        # A proposal ends the turn, so the guess asks for its
                        # own Yes after the other writes instead.
                        if guessed in await _fitting_slugs(
                            session, call_target, active_categories
                        ):
                            chain = chain.model_copy(
                                update={
                                    "calls": [
                                        *chain.calls,
                                        ApplyTransactionChanges(
                                            name="apply_transaction_changes",
                                            transaction_id=call.transaction_id,
                                            changes=TransactionChanges(
                                                category=CategoryPatch(
                                                    op="set", value=guessed
                                                )
                                            ),
                                        ),
                                    ]
                                }
                            )
                        else:
                            unfit_guess = (
                                f"I did not set the category to {guessed} for "
                                f"#{call.transaction_id}. It does not fit this "
                                "transaction.\n"
                            )
                    if (
                        guessed is None
                        or call.changes.note is not None
                        or call.changes.exclude_from_cashflow is not None
                        or call.merchant_rule is not None
                    ):
                        try:
                            mutation = await apply_transaction_changes(
                                session,
                                call,
                                current_user_message=user_message,
                                interaction_id=interaction_id,
                                direction_policy=_request_direction_policy(
                                    call, user_message, direction_policy
                                ),
                            )
                        except ExplicitlyDenied:
                            raise
                        except MutationRejected:
                            return completed(
                                await _confirm_change(
                                    session,
                                    call,
                                    call_target,
                                    user_message=user_message,
                                    conversation_id=conversation_id,
                                    interaction_id=interaction_id,
                                    direction_policy=_request_direction_policy(
                                        call, user_message, direction_policy
                                    ),
                                    chain=chain,
                                )
                            )
                    if guessed is not None and chain is None:
                        proposal = CategoryProposal(
                            outcome="category_proposal",
                            transaction_id=call.transaction_id,
                            explanation=f"Is '{guessed}' the right category?",
                            candidates=[
                                CategoryCandidate(
                                    slug=guessed,
                                    reason="Guessed from your message.",
                                    confidence=0.5,
                                )
                            ],
                        )
                        try:
                            saved = await _save_proposal(
                                session, proposal, call_target, interaction_id
                            )
                        except MutationRejected:
                            if mutation is None:
                                raise
                            # The note is saved. An unsafe guess gets no button.
                            return completed(response, mutation)
                        return completed(saved.proposal, mutation, saved.decision_id)
            except MutationRejected as exc:
                return completed(
                    Error(
                        outcome="error",
                        message=(
                            f"I couldn't safely apply that: {exc}. Say the change "
                            "plainly, e.g. 'category groceries' or "
                            "'exclude from cashflow'."
                        ),
                        code="mutation_rejected",
                    ),
                    error_detail=_format_exception_detail(exc),
                )
            read_rows.update(pending_rows)
            tool_results.extend(pending_tool_results)
            if chain is not None:
                try:
                    question = await _confirm_next(
                        session,
                        chain,
                        conversation_id=conversation_id,
                        interaction_id=interaction_id,
                    )
                except MutationRejected as exc:
                    return completed(
                        Error(
                            outcome="error",
                            message=(
                                f"{unfit_guess or ''}I stopped and did not do the "
                                f"other changes: {exc}."
                            ),
                            code="chain_stopped",
                        ),
                        mutation,
                        error_detail=_format_exception_detail(exc),
                    )
                return completed(
                    question.model_copy(
                        update={
                            "question": f"{unfit_guess or ''}"
                            + ("Next: " if mutation is not None else "")
                            + question.question
                        }
                    ),
                    mutation,
                )
            if mutation is not None:
                return completed(response, mutation)
            continue
        return completed(response, mutation)
    return completed(
        Error(
            outcome="error",
            message="I couldn't resolve that in one turn. Please narrow the request.",
            code="tool_round_limit",
        ),
        mutation,
    )


def _confirmation_or_none(
    conversation: TelegramConversation,
) -> StoredConfirmation | None:
    """Parse the stored confirmation, or return None when it is invalid.

    An invalid confirmation is cleared, so a No or a reply still answers.
    """
    try:
        return _stored_confirmation(
            conversation, conversation.pending_confirmation_json or ""
        )
    except MutationRejected:
        return None


def _stored_confirmation(
    conversation: TelegramConversation, payload: str
) -> StoredConfirmation:
    """Parse the stored confirmation JSON of a conversation, or clear and refuse it.

    A confirmation that does not parse can never apply. Clearing it keeps it
    from blocking every later "yes".

    Raises:
        MutationRejected: The stored JSON is not a valid confirmation.
    """
    from financial_dashboard.services.assistant.conversations import (
        clear_pending_confirmation,
    )

    try:
        return StoredConfirmation.model_validate_json(payload)
    except ValueError as exc:
        clear_pending_confirmation(conversation)
        raise MutationRejected("stored confirmation is invalid") from exc


async def claim_pending_confirmation(
    session: AsyncSession,
    conversation_id: int,
    state_hash: str,
    *,
    replied_to_interaction_id: int,
) -> (
    ApplyTransactionChanges
    | AssistantWrite
    | ScreenshotTransactionConfirmation
    | TransactionChangesConfirmation
    | None
):
    """Use compare-and-swap to claim an application-authored pending action for a direct
    reply.

    Args:
        session: The database session.
        conversation_id: The conversation that holds the pending action.
        state_hash: The current hash of the target state. It must equal the stored hash.
        replied_to_interaction_id: The interaction that the user replied to. It must be
            the one that asked.

    Returns:
        The stored action, now claimed. None when there is no fresh pending
        action that matches, or another turn claimed it first.
    """
    conversation = await session.get(TelegramConversation, conversation_id)
    if (
        conversation is None
        or conversation.pending_confirmation_kind == "consuming"
        or conversation.pending_confirmation_state_hash != state_hash
        or conversation.pending_confirmation_source_interaction_id
        != replied_to_interaction_id
        or conversation.pending_confirmation_expires_at is None
        or as_utc(conversation.pending_confirmation_expires_at) <= utc_now()
    ):
        return None
    payload = conversation.pending_confirmation_json
    if not payload:
        return None
    stored = _stored_confirmation(conversation, payload)
    if stored.policy_version != POLICY_VERSION:
        return None
    match stored.action:
        case MerchantRuleConfirmation(transaction_id=transaction_id, category=slug):
            request = ApplyTransactionChanges(
                name="apply_transaction_changes",
                transaction_id=transaction_id,
                changes={"category": {"op": "set", "value": slug}},
                merchant_rule={"category": slug, "intent_evidence": slug},
            )
        case TransactionChangeConfirmation(transaction_id=transaction_id):
            request = stored.action.request
            if request.transaction_id != transaction_id:
                return None
        case AssistantWriteConfirmation():
            request = stored.action.request
        case ScreenshotTransactionConfirmation() | TransactionChangesConfirmation():
            request = stored.action
    claimed = await session.execute(
        update(TelegramConversation)
        .where(
            TelegramConversation.id == conversation_id,
            TelegramConversation.pending_confirmation_state_hash == state_hash,
            TelegramConversation.pending_confirmation_source_interaction_id
            == replied_to_interaction_id,
            TelegramConversation.pending_confirmation_kind != "consuming",
            TelegramConversation.pending_confirmation_expires_at > utc_now(),
        )
        .values(pending_confirmation_kind="consuming")
        .execution_options(synchronize_session=False)
    )
    return request if cast(CursorResult, claimed).rowcount == 1 else None


async def _fresh_state_hash(
    session: AsyncSession, action: ConfirmationAction, choice: int | None
) -> str | None:
    """Fingerprint the current state of what a pending action changes.

    Args:
        session: The session that holds the write lock.
        action: The stored pending action.
        choice: The candidate row that the user tapped, or None for a Yes.

    Returns:
        The hash to compare with the hash of the question.

    Raises:
        MutationRejected: The answer does not fit the question.
    """
    if choice is not None and not isinstance(action, TransactionChangesConfirmation):
        raise MutationRejected("this question has no row to choose")
    match action:
        case AssistantWriteConfirmation(request=write):
            return await assistant_write_state_hash(session, write)
        case ScreenshotTransactionConfirmation():
            return _screenshot_state_hash(action)
        case TransactionChangesConfirmation():
            _chosen_requests(action, choice)
            return await _rows_state_hash(session, _confirmation_rows(action))
        case (
            MerchantRuleConfirmation(transaction_id=transaction_id)
            | TransactionChangeConfirmation(transaction_id=transaction_id)
        ):
            return await current_confirmation_state_hash(session, transaction_id)


async def run_pending_confirmation(
    session: AsyncSession,
    *,
    conversation_id: int,
    state_hash: str,
    user_message: str,
    replied_to_interaction_id: int,
    interaction_id: int | None = None,
    authorized_chat_id: int | None = None,
    choice: int | None = None,
) -> MutationResult | str:
    """Consume a pending confirmation and apply it atomically.

    ``choice`` is the candidate row that the user tapped, if the question
    offers rows.

    Returns:
        The transaction change, or the reply text of a receivable write or of
        several changes.

    Args:
        session: The database session. The caller commits.
        conversation_id: The conversation that holds the pending action.
        state_hash: The hash of the target state from the question.
        user_message: The reply of the user. It must be a short confirmation.
        replied_to_interaction_id: The interaction that the user replied to.
        interaction_id: The audit interaction of this turn, or None.
        authorized_chat_id: The chat to lock before the write, or None.
        choice: The index of the candidate row that the user tapped, or None.
    """
    if not is_direct_affirmative(user_message):
        raise MutationRejected("confirmation must be a direct affirmative")
    # Acquire SQLite's writer lock before reading the confirmation fingerprint.
    # Otherwise a concurrent manual edit could land between the freshness read
    # and the confirmation compare-and-swap, allowing a stale action to proceed.
    await _lock_authorized_chat(session, authorized_chat_id)
    await load_user_buckets(session)
    fresh_hash = None
    pending_direction_policy = DirectionPolicy.INFERRED_STRICT
    conversation = await session.get(TelegramConversation, conversation_id)
    if conversation is not None and conversation.pending_confirmation_json:
        stored = _stored_confirmation(
            conversation, conversation.pending_confirmation_json
        )
        fresh_hash = await _fresh_state_hash(session, stored.action, choice)
        pending_direction_policy = DirectionPolicy(stored.direction_policy)
    if fresh_hash != state_hash:
        raise MutationRejected("transaction changed since confirmation was requested")
    async with session.begin_nested():
        request = await claim_pending_confirmation(
            session,
            conversation_id,
            state_hash,
            replied_to_interaction_id=replied_to_interaction_id,
        )
        if request is None:
            raise MutationRejected("confirmation is expired or already used")
        match request:
            case ApplyTransactionChanges():
                result = await apply_transaction_changes(
                    session,
                    request,
                    current_user_message=user_message,
                    interaction_id=interaction_id,
                    confirmed_pending=True,
                    direction_policy=pending_direction_policy,
                )
            case (
                CreateReceivable()
                | LinkReceivable()
                | UpdateReceivable()
                | AddPersonIdentifier()
                | CreateCategory()
                | VoidTransaction()
                | MergeTransactions()
            ):
                result = await apply_assistant_write(session, request)
            case ScreenshotTransactionConfirmation():
                result = await save_screenshot_transaction(
                    session, request, interaction_id=interaction_id
                )
            case TransactionChangesConfirmation():
                saved = [
                    await apply_transaction_changes(
                        session,
                        change,
                        current_user_message=user_message,
                        interaction_id=interaction_id,
                        confirmed_pending=True,
                        direction_policy=pending_direction_policy,
                    )
                    for change in _chosen_requests(request, choice)
                ]
                result = "\n".join(map(_saved_line, saved))
        await session.execute(
            update(TelegramConversation)
            .where(TelegramConversation.id == conversation_id)
            .values(
                pending_confirmation_kind=None,
                pending_confirmation_json=None,
                pending_confirmation_state_hash=None,
                pending_confirmation_source_interaction_id=None,
                pending_confirmation_expires_at=None,
            )
        )
    return result


async def _fitting_slugs(
    session: AsyncSession,
    target: AssistantTransaction,
    slugs: Sequence[str],
) -> list[str]:
    """Return the slugs that the target transaction can take, in order.

    A manual-only slug never fits a guess; the owner sets it by naming it.
    """
    account_type = await _account_type(session, target.account_id)
    return [
        slug
        for slug in slugs
        if slug not in MANUAL_ONLY_SLUGS
        and resolve_direction(slug, target.direction, account_type).slug == slug
    ]


async def _save_proposal(
    session: AsyncSession,
    response: CategoryProposal,
    target: AssistantTransaction | None,
    interaction_id: int | None,
) -> SavedProposal:
    """Save the valid candidates of a proposal, and drop the rest.

    The caller must render buttons from the returned proposal. Its candidate
    order is the order that the saved decision stores.
    """
    if target is None:
        raise MutationRejected("category proposal target is not trusted")
    if response.transaction_id != target.id:
        raise MutationRejected("category proposal target is not trusted")
    fitting = set(
        await _fitting_slugs(session, target, await get_active_slugs(session))
    )
    candidates = [c for c in response.candidates if c.slug in fitting]
    if not candidates:
        raise MutationRejected("no proposed category fits this transaction")
    update: dict[str, object] = {"candidates": candidates}
    if len(candidates) < len(response.candidates):
        # The model text can name a dropped category.
        update["explanation"] = f"Is '{candidates[0].slug}' the right category?"
    response = response.model_copy(update=update)
    await supersede_active_decisions(session, target.id)
    state_hash = await current_transaction_state_hash(session, target.id)
    if state_hash is None:
        raise MutationRejected("transaction not found")
    decision = CategoryReviewDecision(
        transaction_id=target.id,
        source_interaction_id=interaction_id,
        category_input_hash=state_hash,
        candidates_json=json.dumps(
            [candidate.model_dump() for candidate in response.candidates],
            sort_keys=True,
        ),
        proposed_slug=response.candidates[0].slug,
        confidence=response.candidates[0].confidence,
        gate_reason=response.explanation,
    )
    session.add(decision)
    await session.flush()
    return SavedProposal(decision.id, response)


def _named_transaction_ids(text: str) -> set[int]:
    """Return the transaction numbers that the user typed, such as 8788 or #8788.

    A number with a currency mark, or a part of a date, time, or amount, is
    not a transaction number.
    """
    text = re.sub(
        r"(?:₹|\brs\.?|\binr)\s*[\d,.]+|[\d,.]+\s*(?:rupees|rs\b|inr\b|/-)",
        " ",
        text.lower(),
    )
    return {
        int(match)
        for match in re.findall(r"(?<![\d.,/:-])#?(\d+)(?![\d,/:-]|\.\d)", text)
    }


def _marked_transaction_ids(text: str) -> set[int]:
    """Return the numbers that the user marked as ids, such as #8788 or txn 8788."""
    return {
        int(match)
        for match in re.findall(
            r"(?:#|\b(?:txn|transaction|id)\s*#?\s*)(\d+)", text, re.IGNORECASE
        )
    }


def _describe_changes(request: ApplyTransactionChanges) -> str:
    changes = request.changes
    parts = []
    if changes.note is not None:
        match changes.note:
            case SetTextValue(value=value):
                parts.append(f"set the note to '{value}'")
            case AppendTextValue(value=value):
                parts.append(f"add '{value}' to the note")
            case ClearValue():
                parts.append("clear the note")
    if changes.category is not None:
        parts.append(
            f"set the category to {changes.category.value}"
            if changes.category.op == "set"
            else "clear the category"
        )
    if changes.exclude_from_cashflow is not None:
        parts.append(
            "exclude it from cashflow"
            if changes.exclude_from_cashflow.value
            else "include it in cashflow"
        )
    return " and ".join(parts)


async def _check_confirmable(
    session: AsyncSession,
    request: ApplyTransactionChanges,
    *,
    user_message: str,
    direction_policy: DirectionPolicy,
) -> None:
    """Check that a Yes can apply a change, and write nothing.

    Args:
        session: The turn session.
        request: The change to check.
        user_message: The message that asks for the change.
        direction_policy: The policy that the Yes applies with.

    Raises:
        MutationRejected: The message forbids the change, the change is not
            valid, or it sets a manual-only category that the message does not
            name.
    """
    if request.merchant_rule is not None:
        raise MutationRejected("a merchant rule needs a direct instruction")
    await raise_vetoes(session, request, user_message)
    if (
        (category := request.changes.category) is not None
        and category.value in MANUAL_ONLY_SLUGS
        and await unnamed_category(session, request, user_message) is not None
    ):
        raise MutationRejected(f"only you can set the category to {category.value}")
    # A validation-only apply. The tap supplies the intent; every other check runs.
    savepoint = await session.begin_nested()
    try:
        await apply_transaction_changes(
            session,
            request,
            current_user_message=user_message,
            direction_policy=direction_policy,
            confirmed_pending=True,
        )
    finally:
        await savepoint.rollback()


async def _confirm_change(
    session: AsyncSession,
    request: ApplyTransactionChanges,
    target: AssistantTransaction,
    *,
    user_message: str,
    conversation_id: int | None,
    interaction_id: int | None,
    direction_policy: DirectionPolicy,
    chain: PendingChain | None = None,
) -> Clarification:
    """Ask the user to confirm a change before it is written.

    The bot asks when a bare number names the row, which can be an amount, or
    when the message does not clearly ask for the change. The user sees the
    row and the change, and a Yes tap authorizes it. A change that the message
    forbids, or that is not valid, raises instead. A category the message never
    names that only the owner may set raises too, so the question never offers
    it.
    """
    await _check_confirmable(
        session, request, user_message=user_message, direction_policy=direction_policy
    )
    state_hash = await current_confirmation_state_hash(session, request.transaction_id)
    if state_hash is None:
        raise MutationRejected("transaction not found")
    await _persist_pending(
        session,
        conversation_id,
        TransactionChangeConfirmation(
            kind="transaction_change",
            transaction_id=request.transaction_id,
            request=request,
        ),
        source_interaction_id=interaction_id,
        transaction_state_hash=state_hash,
        direction_policy=direction_policy,
        chain=chain,
    )
    row = (
        f"#{target.id} ({target.direction} {target.amount} {target.currency or 'INR'}"
        f", {(target.counterparty or 'unknown')[:200]}, {target.transaction_date})"
    )
    # A note is at most 500 characters and is shown whole, so the user sees
    # everything a Yes saves. The row text is cut to keep the question short.
    question = f"{_describe_changes(request)} for {row[:280]}?"
    return Clarification(
        outcome="clarification", question=question[0].upper() + question[1:]
    )


async def _confirm_assistant_write(
    session: AsyncSession,
    request: AssistantWrite,
    *,
    user_message: str,
    conversation_id: int | None,
    interaction_id: int | None,
    chain: PendingChain | None = None,
) -> Clarification:
    """Ask the user to confirm an assistant write before it is written.

    A dry run checks the write first. The question comes from stored data.
    A void or a merge needs no write cue: the user explains what happened, as
    in "that payment failed", and the tap confirms it.
    """
    if not isinstance(
        request, VoidTransaction | MergeTransactions
    ) and not is_assistant_write_request(user_message):
        raise MutationRejected(
            "the message does not ask for a receivable or category change"
        )
    savepoint = await session.begin_nested()
    try:
        await apply_assistant_write(session, request)
    finally:
        await savepoint.rollback()
    if (state_hash := await assistant_write_state_hash(session, request)) is None:
        raise MutationRejected("receivable not found")
    question = await describe_assistant_write(session, request)
    await _persist_pending(
        session,
        conversation_id,
        AssistantWriteConfirmation(kind="receivable_write", request=request),
        source_interaction_id=interaction_id,
        transaction_state_hash=state_hash,
        direction_policy=DirectionPolicy.INFERRED_STRICT,
        chain=chain,
    )
    return Clarification(outcome="clarification", question=question)


def _confirmation_rows(action: TransactionChangesConfirmation) -> list[int]:
    """Return every row that the question shows, so one hash covers them all."""
    return [
        *(request.transaction_id for request in action.requests),
        *action.candidates,
    ]


async def _rows_state_hash(
    session: AsyncSession, transaction_ids: Sequence[int]
) -> str | None:
    """Fingerprint the current state of several rows.

    Args:
        session: The turn session.
        transaction_ids: The rows to fingerprint.

    Returns:
        One hash over all the rows, or None when a row no longer exists.
    """
    parts = []
    for transaction_id in sorted(set(transaction_ids)):
        state = await current_confirmation_state_hash(session, transaction_id)
        if state is None:
            return None
        parts.append(f"{transaction_id}:{state}")
    return hashlib.sha256("|".join(parts).encode()).hexdigest()


def _chosen_requests(
    action: TransactionChangesConfirmation, choice: int | None
) -> list[ApplyTransactionChanges]:
    """Return the changes that a Yes or a row tap applies.

    Args:
        action: The stored question.
        choice: The index of the tapped candidate row, or None for a Yes.

    Returns:
        The changes, with the tapped row in the request that had no row.

    Raises:
        MutationRejected: The answer does not fit the question.
    """
    if action.choose is None:
        if choice is not None:
            raise MutationRejected("this question has no row to choose")
        return action.requests
    if choice is None or not 0 <= choice < len(action.candidates):
        raise MutationRejected("tap the button of the row you mean")
    requests = list(action.requests)
    requests[action.choose] = requests[action.choose].model_copy(
        update={"transaction_id": action.candidates[choice]}
    )
    return requests


async def _row_line(session: AsyncSession, transaction_id: int) -> str:
    """Render one row in full from stored data: id, date, amount, account, payee.

    Raises:
        MutationRejected: The row does not exist.
    """
    if (txn := await session.get(Transaction, transaction_id)) is None:
        raise MutationRejected("transaction not found")
    account = (
        await session.get(Account, txn.account_id)
        if txn.account_id is not None
        else None
    )
    amount = (
        format_inr_exact(txn.amount)
        if (txn.currency or "INR") == "INR"
        else f"{txn.amount} {txn.currency}"
    )
    return " · ".join(
        (
            f"#{txn.id}",
            str(txn.transaction_date or "unknown date"),
            f"{txn.direction} {amount}",
            (f"{account.bank} {account.label}" if account else txn.bank)[:40],
            (txn.counterparty or "unknown")[:60],
        )
    )


async def _image_request(
    session: AsyncSession, calls: Sequence[object], target_id: int | None
) -> Answer | Error:
    """Ask the user to reply with the image of one transaction.

    The request saves nothing. The user replies to the answer with the image,
    and that reply attaches it.

    Args:
        session: The turn session.
        calls: The tool calls of the step. One of them asks for an image.
        target_id: The trusted transaction target of the turn, or None.

    Returns:
        The answer that names the row. An error when the step has another
        call, the row is not the trusted target, or the row does not exist.
    """
    call = calls[0]
    if (
        len(calls) > 1
        or not isinstance(call, AttachTransactionImage)
        or target_id not in (None, call.transaction_id)
    ):
        return Error(
            outcome="error",
            message="Ask to attach an image to one transaction, in a message of its own.",
            code="mixed_attachment",
        )
    try:
        line = await _row_line(session, call.transaction_id)
    except MutationRejected:
        return Error(
            outcome="error",
            message=f"I could not find transaction #{call.transaction_id}.",
            code="target_not_found",
        )
    return Answer(
        outcome="answer",
        text=f"Reply to this message with the image for {line}",
        transaction_ids=[call.transaction_id],
    )


def _names_attach_target(text: str) -> bool:
    """Whether the text asks to attach to a numbered row, as in "attach it to #12"."""
    return bool(
        re.search(r"\battach", text, re.IGNORECASE) and _named_transaction_ids(text)
    )


async def _sent_screenshot(
    session: AsyncSession, conversation_id: int
) -> SentImage | None:
    """Find the screenshot that started the conversation.

    Args:
        session: The turn session.
        conversation_id: The conversation of the turn.

    Returns:
        The file of the screenshot, or None when the conversation has none.
    """
    payload = await session.scalar(
        select(AuditInteraction.inbound_payload_json).where(
            AuditInteraction.conversation_id == conversation_id,
            AuditInteraction.trigger == "screenshot",
        )
    )
    if payload is None:
        return None
    media = json.loads(payload)
    return SentImage(media["file_id"], media.get("declared_size"))


def _plausible_rows(
    call: ApplyTransactionChanges,
    read_rows: Mapping[int, AssistantTransaction],
    taken: set[int],
) -> list[int]:
    """Return the read rows that the target of a change could be, newest first.

    A read row is plausible when its direction, amount and currency are the
    same as those of the row that the model chose.

    Args:
        call: A change on a row that a read returned.
        read_rows: The rows that the reads of this turn returned.
        taken: The rows that the other changes target.

    Returns:
        The ids of the plausible rows, the chosen row included.
    """
    found = read_rows[call.transaction_id]
    rows = sorted(
        (
            row
            for row in read_rows.values()
            if row.id not in taken
            and (row.direction, row.amount, row.currency)
            == (found.direction, found.amount, found.currency)
        ),
        key=lambda row: (row.transaction_date or datetime.date.min, row.id),
        reverse=True,
    )
    return [row.id for row in rows]


async def _found_question(
    session: AsyncSession, action: TransactionChangesConfirmation
) -> str:
    """Render the question of a found-row confirmation from stored data.

    Raises:
        MutationRejected: A row is gone, or the question is too long to send.
    """
    lines = ["Make these changes together?"]
    for index, request in enumerate(action.requests):
        change = _describe_changes(request)
        row = (
            "the row that you tap below"
            if index == action.choose
            else await _row_line(session, request.transaction_id)
        )
        lines.append(f"{change[0].upper()}{change[1:]}: {row}")
    if action.candidates:
        lines.append("Rows that match, newest first:")
        lines.extend([await _row_line(session, row) for row in action.candidates])
        lines.append("A tap makes all of these changes, or none.")
    else:
        lines.append("A Yes makes all of these changes, or none.")
    question = "\n".join(lines)
    if len(question) > 1000:
        raise MutationRejected("that is too much to confirm at once; ask for less")
    return question


async def _confirm_found_changes(
    session: AsyncSession,
    calls: list[ApplyTransactionChanges],
    read_rows: Mapping[int, AssistantTransaction],
    *,
    trusted_ids: set[int],
    user_message: str,
    conversation_id: int | None,
    interaction_id: int | None,
    direction_policy: DirectionPolicy,
) -> Clarification:
    """Ask one question for every change of a message that targets a found row.

    A found row is a row that a read of this turn returned, and that the user
    did not reply to or name. Such a change never applies at once. The question
    shows each row in full, and one Yes applies all the changes or none. When
    the reads hold other rows of the same amount, the user taps the row.

    Args:
        session: The turn session.
        calls: Every change of the message.
        read_rows: The rows that the reads of this turn returned.
        trusted_ids: The row that the user replied to and the rows they named.
        user_message: The message that asks for the changes.
        conversation_id: The conversation that holds the question.
        interaction_id: The turn that asks the question.
        direction_policy: The default category direction policy.

    Returns:
        The question to send.

    Raises:
        MutationRejected: A change is not valid, or the rows are ambiguous for
            more than one change.
    """
    calls = [
        _without(call, "exclude_from_cashflow")
        if unrequested_exclusion(call, user_message)
        else call
        for call in calls
    ]
    taken = {call.transaction_id for call in calls}
    choices = {
        index: plausible
        for index, call in enumerate(calls)
        if call.transaction_id not in trusted_ids
        and len(
            plausible := _plausible_rows(call, read_rows, taken - {call.transaction_id})
        )
        > 1
    }
    if len(choices) > 1:
        raise MutationRejected(
            "more than one change matches several rows; give the row numbers"
        )
    choose, candidates = next(iter(choices.items()), (None, []))
    if len(candidates) > MAX_FOUND_CANDIDATES:
        raise MutationRejected(
            f"{len(candidates)} rows match; give a date or the row number"
        )
    policies = {
        _request_direction_policy(call, user_message, direction_policy)
        for call in calls
    }
    policy = policies.pop() if len(policies) == 1 else DirectionPolicy.INFERRED_STRICT
    action = TransactionChangesConfirmation(
        kind="transaction_changes",
        requests=calls,
        choose=choose,
        candidates=candidates[:MAX_FOUND_CANDIDATES],
    )
    for choice in range(len(action.candidates)) if action.candidates else [None]:
        for request in _chosen_requests(action, choice):
            await _check_confirmable(
                session, request, user_message=user_message, direction_policy=policy
            )
    question = await _found_question(session, action)
    if (
        state_hash := await _rows_state_hash(session, _confirmation_rows(action))
    ) is None:
        raise MutationRejected("transaction not found")
    await _persist_pending(
        session,
        conversation_id,
        action,
        source_interaction_id=interaction_id,
        transaction_state_hash=state_hash,
        direction_policy=policy,
    )
    # The question can leave out the replied-to row, so a free reply targets none.
    if conversation_id is not None and (
        conversation := await session.get(TelegramConversation, conversation_id)
    ):
        conversation.transaction_id = None
    return Clarification(outcome="clarification", question=question)


async def _confirm_next(
    session: AsyncSession,
    chain: PendingChain,
    *,
    conversation_id: int | None,
    interaction_id: int | None,
) -> Clarification:
    """Ask the user to confirm the next write of a chain.

    The write gets the dry run, vetoes and fresh state hash of a confirmed
    write. It skips the checks that only decide whether to apply at once or
    ask, because it always asks; the question shows the exact change. An
    APPLY must change the trusted target of that message, or a transaction
    the message names. Each later write asks for its own Yes. The conversation
    then targets no row. Each question binds its own row instead, so a free
    reply to any question of the chain cannot reach another row.

    Raises:
        MutationRejected: The next write is not valid now.
    """
    call, *rest = chain.calls
    following = chain.model_copy(update={"calls": rest}) if rest else None
    if not isinstance(call, ApplyTransactionChanges):
        question = await _confirm_assistant_write(
            session,
            call,
            user_message=chain.message,
            conversation_id=conversation_id,
            interaction_id=interaction_id,
            chain=following,
        )
    else:
        if call.transaction_id != chain.transaction_id and (
            call.transaction_id not in _named_transaction_ids(chain.message)
        ):
            raise MutationRejected("the next change names another transaction")
        if (target := await get_transaction(session, call.transaction_id)) is None:
            raise MutationRejected("transaction not found")
        if unrequested_exclusion(call, chain.message):
            call = _without(call, "exclude_from_cashflow")
        question = await _confirm_change(
            session,
            call,
            target,
            user_message=chain.message,
            conversation_id=conversation_id,
            interaction_id=interaction_id,
            direction_policy=_request_direction_policy(
                call, chain.message, DirectionPolicy.INFERRED_STRICT
            ),
            chain=following,
        )
    if conversation_id is not None and (
        conversation := await session.get(TelegramConversation, conversation_id)
    ):
        conversation.transaction_id = None
    return question


def _legacy_transaction_id(text: str) -> int | None:
    """Recognize only known bot notification headers from before message mapping."""
    import re
    from financial_dashboard.services.telegram import is_duplicate_prompt

    first_line = text.splitlines()[0] if text else ""
    if is_duplicate_prompt(first_line):
        return None
    known = first_line.startswith("🔍 Needs a category:") or first_line.startswith(
        ("🔴 ", "🟢 ", "🚫 ", "⏳ ", "🔁 ", "🔄 ")
    )
    if not known:
        return None
    match = re.search(r"#(\d+)\s*$", first_line)
    return int(match.group(1)) if match else None


async def _history(session: AsyncSession, conversation_id: int) -> list[dict[str, str]]:
    from financial_dashboard.db.models import AuditInteraction

    rows = list(
        (
            await session.scalars(
                select(AuditInteraction)
                .where(
                    AuditInteraction.conversation_id == conversation_id,
                    AuditInteraction.assistant_text.is_not(None),
                )
                .order_by(AuditInteraction.id.desc())
                .limit(12)
            )
        ).all()
    )
    turns: list[dict[str, str]] = []
    for row in reversed(rows):
        if row.user_text:
            turns.append({"role": "user", "text": row.user_text})
        if row.assistant_text and row.outcome in REPORT_OUTCOMES:
            heading = html.unescape(
                re.sub(r"<[^>]+>", "", row.assistant_text.partition("\n")[0])
            ).strip()
            turns.append(
                {
                    "role": "assistant",
                    "text": f"{heading}: figures sent to the user, not shown here.",
                }
            )
        elif row.assistant_text:
            turns.append({"role": "assistant", "text": row.assistant_text})
    return turns


def _provider_from_application_settings() -> AssistantProvider:
    from financial_dashboard.services.assistant.provider import provider_from_settings
    from financial_dashboard.services.settings import (
        get_openai_api_key,
        get_openai_base_url,
        get_setting,
    )

    return provider_from_settings(
        api_key=get_openai_api_key(),
        model=get_setting("openai.model") or "gpt-4o-mini",
        base_url=get_openai_base_url(),
        reasoning_effort=get_setting("openai.reasoning_effort") or "",
    )


def _saved_line(mutation: MutationResult) -> str:
    """Name the fields that one change saved, as in "Saved category for #12."."""
    changed = [
        key
        for key in ("note", "category", "exclude_from_cashflow")
        if mutation.before.get(key) != mutation.after.get(key)
    ]
    return (
        f"Saved {', '.join(changed) or 'transaction'} for #{mutation.transaction_id}."
    )


def _response_text(result: OrchestrationResult, transaction_id: int | None) -> str:
    response = result.response
    if result.mutation is not None:
        text = _saved_line(result.mutation)
        match response:
            case CategoryProposal():
                text += f" {response.explanation}"
            case Clarification():
                text += f"\n{response.question}"
            case Error() if response.code == "chain_stopped":
                text += f"\n{response.message}"
        if result.mutation.merchant_rule_pattern:
            text += (
                f" Merchant rule '{result.mutation.merchant_rule_pattern}' uses "
                f"category '{result.mutation.merchant_rule_category}'."
            )
        return text
    if isinstance(response, Answer):
        return response.text
    if isinstance(response, Clarification):
        return response.question
    if isinstance(response, CategoryProposal):
        return response.explanation
    if isinstance(response, Error):
        return response.message
    if transaction_id is not None:
        return f"Reviewed transaction #{transaction_id}."
    return "Done."


def _transaction_result_html(transaction: Transaction, base_url: str) -> str:
    """Word the card that the bot sends for one row, outside the model.

    The card goes to the owner only, so it shows the reference and the
    source messages that the model never sees. The row id and the source
    messages link to their dashboard pages when a base URL is set.

    Args:
        transaction: The row.
        base_url: The dashboard base URL. Empty means no links.

    Returns:
        The card in Telegram HTML.
    """
    date = str(transaction.transaction_date or "unknown date")
    currency = transaction.currency or "INR"
    row_link = page_link(
        f"#{transaction.id}", f"/transactions/{transaction.id}", base_url
    )
    lines = [
        f"{row_link} · {date} · {html.escape(transaction.direction)} "
        f"{transaction.amount} {html.escape(currency)}"
    ]
    # One message holds the card. Escaping can make text six times longer,
    # so free text is cut to fit Telegram's limit even then.
    if transaction.counterparty:
        lines.append(html.escape(transaction.counterparty[:200]))
    details = [
        html.escape(value)
        for value in (
            f"category: {transaction.category}" if transaction.category else None,
            f"note: {transaction.note[:300]}" if transaction.note else None,
        )
        if value is not None
    ]
    if details:
        lines.append(" · ".join(details))
    sources = [
        value
        for value in (
            html.escape(f"ref: {transaction.reference_number[:100]}")
            if transaction.reference_number
            else None,
            html.escape(transaction.channel) if transaction.channel else None,
            page_link(
                f"SMS #{transaction.sms_message_id}",
                f"/sms/{transaction.sms_message_id}",
                base_url,
            )
            if transaction.sms_message_id
            else None,
            page_link(
                f"email #{transaction.email_id}",
                f"/emails/{transaction.email_id}",
                base_url,
            )
            if transaction.email_id
            else None,
        )
        if value is not None
    ]
    if sources:
        lines.append(" · ".join(sources))
    return "\n".join(lines)


async def _queue_result(
    session: AsyncSession,
    *,
    interaction_id: int,
    worker_token: str,
    result: OrchestrationResult,
    transaction_id: int | None,
    recipient_chat_id: int,
    outcome_override: str | None = None,
) -> list[int]:
    from financial_dashboard.services.assistant.audit import finalize_interaction
    from financial_dashboard.services.assistant.delivery import make_delivery
    from financial_dashboard.services.assistant.rendering import split_plain_text

    response_text = _response_text(result, transaction_id)
    outcome = result.response.outcome
    if result.mutation is not None:
        outcome = "mutation"
    elif result.server_figures:
        outcome = REPORT_OUTCOME
    elif result.transaction_ids and isinstance(result.response, Answer):
        # A read-only answer that returned transaction rows is a query result
        # in the audit taxonomy, even though the provider response itself is
        # the generic ``answer`` variant.
        outcome = "query_result"
    if outcome_override is not None and not isinstance(result.response, Error):
        outcome = outcome_override
    if not await finalize_interaction(
        session,
        interaction_id,
        worker_token,
        status="ready_to_send",
        outcome=outcome,
        assistant_text=response_text,
        model_input_json=result.model_input_json,
        model_output_json=result.model_output_json,
        model_explanation=result.model_explanation,
        provider=result.provider,
        model=result.model,
        prompt_version=result.prompt_version,
        output_mode=result.output_mode,
        error_code=result.response.code if isinstance(result.response, Error) else None,
        error_detail=result.error_detail,
        input_tokens=result.input_tokens,
        output_tokens=result.output_tokens,
        latency_ms=result.latency_ms,
    ):
        raise RuntimeError("assistant processing lease was lost")

    if transaction_id is not None:
        current_target = await session.scalar(
            select(AuditInteraction.transaction_id).where(
                AuditInteraction.id == interaction_id
            )
        )
        if current_target is not None and current_target != transaction_id:
            # A settlement fold moved this turn while it ran. SQLite can give
            # the old id to a new row, so the reply gets no target.
            transaction_id = None
    pending_action = None
    if (
        isinstance(result.response, Clarification)
        and (pending := await _pending_conversation(session, interaction_id))
        is not None
    ):
        pending_action = _stored_confirmation(
            pending, pending.pending_confirmation_json or ""
        ).action
    if isinstance(result.response, Clarification) and (
        result.mutation is not None
        or result.confirmed_write
        or isinstance(
            pending_action,
            TransactionChangeConfirmation | TransactionChangesConfirmation,
        )
    ):
        # A transaction-change question binds the row it shows. Any other
        # question after a write binds no row, never the row before it.
        match pending_action:
            case TransactionChangeConfirmation(transaction_id=pending_id):
                transaction_id = pending_id
            case _:
                transaction_id = None
    elif result.mutation is not None:
        transaction_id = result.mutation.transaction_id
    elif isinstance(result.response, CategoryProposal):
        transaction_id = result.response.transaction_id
    elif (
        transaction_id is None
        and len(result.transaction_ids) == 1
        and result.transaction_ids[0] in _named_transaction_ids(response_text)
    ):
        # The answer shows this one row, so a reply to it targets the row.
        transaction_id = result.transaction_ids[0]
    # A server report fits in one message and is HTML, so it is never split.
    chunks = (
        [response_text]
        if result.server_figures
        else split_plain_text(response_text, limit=4000)
    )
    delivery_ids: list[int] = []
    for ordinal, chunk in enumerate(chunks):
        delivery = make_delivery(
            recipient_chat_id=recipient_chat_id,
            text=chunk,
            ordinal=ordinal,
            interaction_id=interaction_id,
            transaction_id=transaction_id,
            parse_mode="HTML" if result.server_figures else None,
        )
        session.add(delivery)
        await session.flush()
        delivery.text = f"{delivery.text}\n\nRef: {delivery.delivery_token}"
        if ordinal == 0 and isinstance(result.response, CategoryProposal):
            delivery.reply_markup_json = json.dumps(
                [
                    [
                        {
                            "text": candidate.slug,
                            "callback_data": (
                                f"cat:v1:{result.decision_id}:{delivery.id}:{index}"
                            ),
                        }
                    ]
                    for index, candidate in enumerate(result.response.candidates)
                ],
                separators=(",", ":"),
            )
        if ordinal == 0 and isinstance(result.response, Clarification):
            if (
                pending := await _pending_conversation(session, interaction_id)
            ) is not None:
                match _stored_confirmation(
                    pending, pending.pending_confirmation_json or ""
                ).action:
                    case ScreenshotTransactionConfirmation(duplicate_of=int() as dup):
                        buttons = [(f"Attach to #{dup}", "y"), ("Skip", "n")]
                    case ScreenshotTransactionConfirmation(missing=[_, *_]):
                        buttons = [("Skip", "n")]
                    case ScreenshotTransactionConfirmation():
                        buttons = [("Yes", "y"), ("Skip", "n")]
                    case TransactionChangesConfirmation(candidates=[_, *_] as rows):
                        buttons = [
                            *(
                                (f"#{row}", str(index))
                                for index, row in enumerate(rows)
                            ),
                            ("No", "n"),
                        ]
                    case _:
                        buttons = [("Yes", "y"), ("No", "n")]
                delivery.reply_markup_json = json.dumps(
                    [
                        [
                            {
                                "text": label,
                                "callback_data": f"pc:v1:{delivery.id}:{choice}",
                            }
                            for label, choice in buttons
                        ]
                    ],
                    separators=(",", ":"),
                )
        if ordinal == 0 and result.mutation is not None:
            from financial_dashboard.db.models import AuditAction

            merchant_action = await session.scalar(
                select(AuditAction)
                .where(
                    AuditAction.id.in_(result.mutation.action_ids),
                    AuditAction.action_type == "merchant_rule",
                    AuditAction.undo_status == "available",
                )
                .limit(1)
            )
            if merchant_action is not None:
                delivery.reply_markup_json = json.dumps(
                    [
                        *json.loads(delivery.reply_markup_json or "[]"),
                        [
                            {
                                "text": "Undo merchant rule",
                                "callback_data": f"undo:v1:{merchant_action.id}",
                            }
                        ],
                    ],
                    separators=(",", ":"),
                )
        delivery_ids.append(delivery.id)
    # Each row of the reply gets its own card. A reply then targets a row
    # that the user can see. A found-row question shows its rows already.
    if (
        transaction_id is None
        and result.transaction_ids
        and not isinstance(pending_action, TransactionChangesConfirmation)
    ):
        from financial_dashboard.services.settings import get_app_base_url

        base_url = get_app_base_url()
        for transaction_result_id in result.transaction_ids:
            transaction_result = await session.get(Transaction, transaction_result_id)
            if transaction_result is None:
                continue
            delivery = make_delivery(
                recipient_chat_id=recipient_chat_id,
                text=_transaction_result_html(transaction_result, base_url),
                ordinal=len(delivery_ids),
                interaction_id=interaction_id,
                transaction_id=transaction_result.id,
                parse_mode="HTML",
            )
            session.add(delivery)
            await session.flush()
            delivery.text = f"{delivery.text}\n\nRef: {delivery.delivery_token}"
            delivery_ids.append(delivery.id)
    return delivery_ids


async def _resolve_text_context(
    session: AsyncSession, message
) -> TelegramMessageContext | None:
    from financial_dashboard.services.assistant.message_context import (
        record_physical_message,
        recover_ref_context,
        resolve_reply,
    )

    reply = message.reply_to_message
    mapped = await resolve_reply(
        session, chat_id=message.chat_id, message_id=reply.message_id
    )
    if mapped is None and reply.text:
        mapped = await recover_ref_context(
            session,
            chat_id=message.chat_id,
            message_id=reply.message_id,
            message_text=reply.text,
        )
    if mapped is not None:
        return mapped
    transaction_id = _legacy_transaction_id(reply.text or reply.caption or "")
    if transaction_id is None or await session.get(Transaction, transaction_id) is None:
        return None
    return await record_physical_message(
        session,
        chat_id=message.chat_id,
        message_id=reply.message_id,
        context_kind="transaction_notification",
        transaction_id=transaction_id,
    )


async def _conversation_for_message(
    session: AsyncSession,
    *,
    chat_id: int,
    trigger: str,
    mapped,
) -> TelegramConversation:
    from financial_dashboard.services.assistant.conversations import (
        start_conversation,
        touch_conversation,
    )

    if trigger in {"ask", "screenshot"}:
        return await start_conversation(session, chat_id=chat_id, started_by=trigger)
    if mapped.conversation_id is not None:
        conversation = await session.get(TelegramConversation, mapped.conversation_id)
        if (
            conversation is not None
            and conversation.status == "active"
            and conversation.expires_at is not None
            and as_utc(conversation.expires_at) > utc_now()
        ):
            await touch_conversation(session, conversation)
            return conversation
        if conversation is not None:
            conversation.status = "expired"
            await session.flush()
            return conversation
    return await start_conversation(
        session,
        chat_id=chat_id,
        started_by="reply",
        transaction_id=mapped.transaction_id,
    )


async def _dispatch_interaction_outputs(interaction_id: int) -> None:
    from financial_dashboard.db import async_session
    from financial_dashboard.db.models import TelegramOutboundDelivery
    from financial_dashboard.services.telegram import dispatch_saved_delivery

    async with async_session() as session:
        ids = list(
            (
                await session.scalars(
                    select(TelegramOutboundDelivery.id)
                    .where(TelegramOutboundDelivery.interaction_id == interaction_id)
                    .order_by(TelegramOutboundDelivery.ordinal)
                )
            ).all()
        )
    for delivery_id in ids:
        await dispatch_saved_delivery(delivery_id)


async def _process_text_interaction(
    *,
    interaction_id: int,
    worker_token: str,
    conversation_id: int,
    transaction_id: int | None,
    user_text: str,
    replied_to_interaction_id: int | None,
    recipient_chat_id: int,
    bot: Bot | None = None,
) -> None:
    """Finish one claimed text turn from persisted, restart-safe inputs."""
    from financial_dashboard.db import async_session

    async def renew_owned_lease() -> bool:
        """Extend the processing lease of this turn in a separate session.

        Returns:
            True when this worker still owns the turn.
        """
        from financial_dashboard.services.assistant.audit import (
            renew_processing_lease,
        )

        async with async_session() as lease_session:
            renewed = await renew_processing_lease(
                lease_session, interaction_id, worker_token
            )
            await lease_session.commit()
            return renewed

    try:
        async with async_session() as session:
            conversation = await session.get(TelegramConversation, conversation_id)
            if conversation is None:
                raise RuntimeError("assistant conversation no longer exists")
            result = (
                OrchestrationResult(
                    Error(
                        outcome="error",
                        message=(
                            "That conversation expired. Use /ask for a new search, "
                            "or reply to a transaction notification."
                        ),
                        code="conversation_expired",
                    )
                )
                if (
                    conversation.status != "active"
                    or conversation.expires_at is None
                    or as_utc(conversation.expires_at) <= utc_now()
                )
                else None
            )
            if result is None and (
                conversation.pending_confirmation_json
                and replied_to_interaction_id is not None
                and replied_to_interaction_id
                == conversation.pending_confirmation_source_interaction_id
                and is_direct_affirmative(user_text)
            ):
                result = await _apply_pending(
                    session,
                    conversation,
                    user_message=user_text,
                    source_interaction_id=replied_to_interaction_id,
                    interaction_id=interaction_id,
                    recipient_chat_id=recipient_chat_id,
                )
            elif (
                result is None
                and conversation.pending_confirmation_json
                and conversation.pending_confirmation_kind == "screenshot_transaction"
                and replied_to_interaction_id
                == conversation.pending_confirmation_source_interaction_id
                and not _names_attach_target(user_text)
            ):
                match (
                    stored.action
                    if (stored := _confirmation_or_none(conversation))
                    else None
                ):
                    case None:
                        result = OrchestrationResult(
                            Error(
                                outcome="error",
                                message=(
                                    "That screenshot question is no longer valid. "
                                    "Send the screenshot again."
                                ),
                                code="confirmation_rejected",
                            )
                        )
                    case ScreenshotTransactionConfirmation() as draft:
                        result = await _screenshot_reply_result(
                            session,
                            draft,
                            user_text=user_text,
                            conversation_id=conversation.id,
                            interaction_id=interaction_id,
                        )
            elif result is None and conversation.pending_confirmation_json:
                from financial_dashboard.services.assistant.conversations import (
                    clear_pending_confirmation,
                )

                clear_pending_confirmation(conversation)
                # Persist the deliberate dismissal before provider/tool rounds.
                # Their lease heartbeat uses an independent session so it is
                # visible to recovery; retaining this write in the turn session
                # would make that heartbeat contend with our own SQLite lock.
                await session.commit()
            if result is None:
                try:
                    provider = _provider_from_application_settings()
                except (ProviderFailure, ValueError, TypeError) as exc:
                    result = OrchestrationResult(
                        Error(
                            outcome="error",
                            message="The assistant provider is not configured correctly.",
                            code="provider_configuration",
                        ),
                        error_detail=_format_exception_detail(exc),
                    )
                else:
                    result = await run_turn(
                        session,
                        provider,
                        user_message=user_text,
                        transaction_id=transaction_id,
                        conversation_id=conversation.id,
                        interaction_id=interaction_id,
                        history=await _history(session, conversation.id),
                        authorized_chat_id=recipient_chat_id,
                        renew_lease=renew_owned_lease,
                    )
            # The user sent the image first and typed the row, so attach it now.
            if (
                bot is not None
                and result.image_target in _named_transaction_ids(user_text)
                and (image := await _sent_screenshot(session, conversation.id))
            ):
                await session.execute(
                    update(AuditInteraction)
                    .where(AuditInteraction.id == interaction_id)
                    .values(transaction_id=result.image_target)
                )
                await session.commit()
                await _process_attachment_interaction(
                    bot=bot,
                    interaction_id=interaction_id,
                    worker_token=worker_token,
                    transaction_id=result.image_target,
                    recipient_chat_id=recipient_chat_id,
                    file_id=image.file_id,
                    declared_size=image.declared_size,
                    caption=None,
                )
                return
            await _lock_authorized_chat(session, recipient_chat_id)
            delivery_ids = await _queue_result(
                session,
                interaction_id=interaction_id,
                worker_token=worker_token,
                result=result,
                transaction_id=transaction_id,
                recipient_chat_id=recipient_chat_id,
            )
            await session.commit()
    except AuthorizationChanged:
        async with async_session() as session:
            from financial_dashboard.services.assistant.audit import (
                mark_authorization_changed,
            )

            await mark_authorization_changed(session, interaction_id)
            await session.commit()
        return
    except ProcessingLeaseLost:
        return
    if result.mutation is not None or result.confirmed_write:
        try:
            async with async_session() as session:
                from financial_dashboard.services.assistant.mutations import (
                    refresh_caches_after_commit,
                )

                await refresh_caches_after_commit(session)
        except Exception:
            import logging

            logging.getLogger(__name__).exception(
                "Assistant mutation committed but cache refresh failed"
            )
    for delivery_id in delivery_ids:
        from financial_dashboard.services.telegram import dispatch_saved_delivery

        await dispatch_saved_delivery(delivery_id)


async def resume_claimed_interactions(
    *, bot: Bot | None = None, limit: int = 50
) -> int:
    """Resume persisted text and attachment turns after an interrupted worker.

    Args:
        bot: The Telegram bot. Attachment turns need it and are skipped when it is None.
        limit: The maximum number of turns to resume in one call.

    Returns:
        The number of turns resumed.
    """
    from financial_dashboard.db import AuditInteraction, async_session
    from financial_dashboard.services.assistant.audit import (
        claim_processing,
        mark_authorization_changed,
    )
    from financial_dashboard.services.assistant.message_context import resolve_reply
    from financial_dashboard.services.settings import get_telegram_chat_id

    triggers = ["ask", "reply", *_CALLBACK_TRIGGERS]
    if bot is not None:
        triggers.append("attachment")
    async with async_session() as session:
        ids = list(
            (
                await session.scalars(
                    select(AuditInteraction.id)
                    .where(
                        AuditInteraction.status == "claimed",
                        AuditInteraction.trigger.in_(triggers),
                    )
                    .order_by(AuditInteraction.id)
                    .limit(limit)
                )
            ).all()
        )
    resumed = 0
    for interaction_id in ids:
        async with async_session() as session:
            interaction, worker_token = await claim_processing(session, interaction_id)
            if interaction is None:
                await session.commit()
                continue
            if interaction.inbound_chat_id != get_telegram_chat_id():
                await mark_authorization_changed(session, interaction.id)
                await session.commit()
                continue
            attempt = interaction.attempts
            trigger = interaction.trigger
            conversation_id = interaction.conversation_id
            if conversation_id is None and trigger in {"ask", "reply", "attachment"}:
                interaction.status = "failed"
                interaction.outcome = "error"
                interaction.error_code = "conversation_missing"
                interaction.worker_token = None
                interaction.processing_lease_until = None
                await session.commit()
                continue
            replied_to_interaction_id = None
            if interaction.reply_to_message_id is not None:
                mapped = await resolve_reply(
                    session,
                    chat_id=interaction.inbound_chat_id,
                    message_id=interaction.reply_to_message_id,
                )
                replied_to_interaction_id = (
                    mapped.interaction_id if mapped is not None else None
                )
            user_text = interaction.user_text or ""
            transaction_id = interaction.transaction_id
            recipient_chat_id = interaction.inbound_chat_id
            caption = interaction.user_text
            attachment_payload = None
            if trigger == "attachment":
                try:
                    attachment_payload = json.loads(
                        interaction.inbound_payload_json or ""
                    )
                    if not isinstance(attachment_payload.get("file_id"), str):
                        raise ValueError
                except (ValueError, json.JSONDecodeError, AttributeError) as exc:
                    interaction.status = "failed"
                    interaction.outcome = "error"
                    interaction.error_code = "invalid_attachment_payload"
                    interaction.error_detail = _format_exception_detail(exc)
                    interaction.worker_token = None
                    interaction.processing_lease_until = None
                    await session.commit()
                    continue
            await session.commit()
        try:
            async with asyncio.timeout(TURN_TIMEOUT_SECONDS):
                if trigger == "attachment":
                    assert bot is not None and attachment_payload is not None
                    await _process_attachment_interaction(
                        bot=bot,
                        interaction_id=interaction_id,
                        worker_token=worker_token,
                        transaction_id=transaction_id,
                        recipient_chat_id=recipient_chat_id,
                        file_id=attachment_payload["file_id"],
                        declared_size=attachment_payload.get("declared_size"),
                        caption=caption,
                    )
                elif trigger in _CALLBACK_TRIGGERS:
                    await _process_callback_interaction(
                        interaction_id=interaction_id,
                        worker_token=worker_token,
                        trigger=trigger,
                        callback_data=user_text,
                        recipient_chat_id=recipient_chat_id,
                        physical_message_id=interaction.inbound_message_id,
                    )
                else:
                    assert conversation_id is not None
                    await _process_text_interaction(
                        interaction_id=interaction_id,
                        worker_token=worker_token,
                        conversation_id=conversation_id,
                        transaction_id=transaction_id,
                        user_text=user_text,
                        replied_to_interaction_id=replied_to_interaction_id,
                        recipient_chat_id=recipient_chat_id,
                        bot=bot,
                    )
        except Exception as exc:
            # The lease expires and a later cycle retries the turn. One bad
            # turn must not stop the turns and deliveries after it.
            logger.exception(
                "Assistant turn %s failed on attempt %s", interaction_id, attempt
            )
            try:
                async with async_session() as err_session:
                    await err_session.execute(
                        update(AuditInteraction)
                        .where(
                            AuditInteraction.id == interaction_id,
                            AuditInteraction.status == "processing",
                            AuditInteraction.worker_token == worker_token,
                        )
                        .values(error_detail=_format_exception_detail(exc))
                    )
                    await err_session.commit()
            except Exception:
                logger.exception(
                    "Failed to record error detail for interaction %s", interaction_id
                )
            continue
        resumed += 1
    return resumed


async def handle_telegram_update(
    update, context: ContextTypes.DEFAULT_TYPE, *, trigger: str
) -> None:
    """Narrow Telegram transport entrypoint with durable claim and replay.

    Args:
        update: The Telegram update.
        context: The handler context of the Telegram library.
        trigger: The kind of entry point, such as a command, a reply or a button.
    """
    from financial_dashboard.db import async_session
    from financial_dashboard.services.assistant.audit import (
        claim_interaction,
        claim_processing,
        mark_authorization_changed,
    )
    from financial_dashboard.services.settings import get_telegram_chat_id

    query = update.callback_query
    message = update.message or (query.message if query is not None else None)
    if message is None or message.chat.id != get_telegram_chat_id():
        return
    if trigger in _CALLBACK_TRIGGERS:
        await _handle_assistant_callback(update, context=context, trigger=trigger)
        return

    mapped = None
    async with async_session() as session:
        if trigger not in {"ask", "screenshot"}:
            mapped = await _resolve_text_context(session, message)
            if mapped is None:
                return
        mapped_conversation_exists = bool(
            mapped is not None
            and mapped.conversation_id is not None
            and await session.get(TelegramConversation, mapped.conversation_id)
            is not None
        )
        conversation = await _conversation_for_message(
            session,
            chat_id=message.chat_id,
            trigger=trigger,
            mapped=mapped,
        )
        transaction_id = (
            mapped.transaction_id
            if mapped is not None and mapped.transaction_id is not None
            else conversation.transaction_id
        )
        if trigger == "ask" and context.args:
            user_text = " ".join(context.args).strip()
        elif trigger in {"attachment", "screenshot"}:
            # A receipt caption is transaction data; preserve it verbatim.
            user_text = message.caption
        else:
            user_text = (message.text or "").strip()
        inbound_payload = None
        if trigger in {"attachment", "screenshot"}:
            media = message.document or (message.photo[-1] if message.photo else None)
            if media is None:
                raise MutationRejected("attachment has no media")
            inbound_payload = json.dumps(
                {
                    "file_id": media.file_id,
                    "file_unique_id": media.file_unique_id,
                    "declared_size": media.file_size,
                    "mime_type": media.mime_type
                    if isinstance(media, Document) and media.mime_type
                    else "image/jpeg",
                },
                sort_keys=True,
            )
        interaction, is_new = await claim_interaction(
            session,
            telegram_update_id=str(update.update_id),
            chat_id=message.chat_id,
            message_id=message.message_id,
            reply_to_message_id=(
                message.reply_to_message.message_id
                if message.reply_to_message is not None
                else None
            ),
            trigger=trigger,
            user_text=user_text,
            inbound_payload_json=inbound_payload,
        )
        if is_new:
            interaction.conversation_id = conversation.id
            interaction.transaction_id = transaction_id
        else:
            conversation_was_created = (
                trigger == "ask" or not mapped_conversation_exists
            )
            if (
                conversation_was_created
                and conversation.id != interaction.conversation_id
            ):
                await session.delete(conversation)
            if interaction.conversation_id is not None:
                stored_conversation = await session.get(
                    TelegramConversation, interaction.conversation_id
                )
                if stored_conversation is not None:
                    conversation = stored_conversation
            transaction_id = interaction.transaction_id
        await session.commit()
        if not is_new and interaction.status in {
            "ready_to_send",
            "delivery_partial",
            "delivered",
            "delivery_failed",
        }:
            interaction_id = interaction.id
            if interaction.status in {"ready_to_send", "delivery_partial"}:
                await _dispatch_interaction_outputs(interaction_id)
            return
        interaction, worker_token = await claim_processing(session, interaction.id)
        if interaction is None:
            await session.commit()
            return
        if interaction.inbound_chat_id != get_telegram_chat_id():
            await mark_authorization_changed(session, interaction.id)
            await session.commit()
            return
        await session.commit()

    async with asyncio.timeout(TURN_TIMEOUT_SECONDS):
        if trigger == "attachment":
            await _process_attachment_interaction(
                bot=context.bot,
                interaction_id=interaction.id,
                worker_token=worker_token,
                transaction_id=transaction_id,
                recipient_chat_id=message.chat.id,
                file_id=media.file_id,
                declared_size=media.file_size,
                caption=message.caption,
            )
            return
        if trigger == "screenshot":
            await _process_screenshot_interaction(
                bot=context.bot,
                interaction_id=interaction.id,
                worker_token=worker_token,
                conversation_id=conversation.id,
                recipient_chat_id=message.chat.id,
                file_id=media.file_id,
                declared_size=media.file_size,
                caption=message.caption,
            )
            return

    async with asyncio.timeout(TURN_TIMEOUT_SECONDS):
        await _process_text_interaction(
            interaction_id=interaction.id,
            worker_token=worker_token,
            conversation_id=conversation.id,
            transaction_id=transaction_id,
            user_text=user_text,
            replied_to_interaction_id=(
                mapped.interaction_id if mapped is not None else None
            ),
            recipient_chat_id=message.chat.id,
            bot=context.bot,
        )


async def _process_attachment_interaction(
    *,
    bot: Bot,
    interaction_id: int,
    worker_token: str,
    transaction_id: int | None,
    recipient_chat_id: int,
    file_id: str,
    declared_size: int | None,
    caption: str | None,
) -> None:
    import asyncio
    import httpx
    from telegram.error import TelegramError
    from sqlalchemy.exc import SQLAlchemyError
    from financial_dashboard.db import async_session
    from financial_dashboard.services.transaction_attachments import (
        AttachmentError,
        attach_downloaded_attachment,
        cleanup_replaced_attachment,
        download_attachment,
        record_attachment_cleanup_warning,
        remove_attachment,
    )
    from financial_dashboard.services.telegram import dispatch_saved_delivery

    mutation = None
    stored = None
    committed = False
    # Apply the same 24-hour conversation gate used by text turns before any
    # Telegram download. An expired reply must not attach a file or replace a
    # transaction caption, even if the worker was claimed before expiry.
    async with async_session() as session:
        interaction = await session.get(AuditInteraction, interaction_id)
        conversation = (
            await session.get(TelegramConversation, interaction.conversation_id)
            if interaction is not None and interaction.conversation_id is not None
            else None
        )
        expired = (
            conversation is None
            or conversation.status != "active"
            or conversation.expires_at is None
            or as_utc(conversation.expires_at) <= utc_now()
        )
    if expired:
        result = OrchestrationResult(
            Error(
                outcome="error",
                message=(
                    "That conversation expired. Use /ask for a new search, "
                    "or reply to a transaction notification."
                ),
                code="conversation_expired",
            )
        )
    elif transaction_id is None:
        result = OrchestrationResult(
            Error(
                outcome="error",
                message="Reply to one transaction to attach a receipt.",
                code="target_required",
            )
        )
    else:
        try:
            telegram_file = await bot.get_file(file_id)
            if not telegram_file.file_path:
                raise AttachmentError("Telegram did not provide a receipt download URL")
            stored = await download_attachment(
                str(telegram_file.file_path),
                transaction_id=transaction_id,
                declared_size=declared_size,
            )
            async with async_session() as session:
                await _lock_authorized_chat(session, recipient_chat_id)
                mutation = await attach_downloaded_attachment(
                    session,
                    transaction_id,
                    stored,
                    caption=caption,
                    interaction_id=interaction_id,
                    worker_token=worker_token,
                )
                result = OrchestrationResult(
                    Answer(
                        outcome="answer", text=f"Attached receipt to #{transaction_id}."
                    )
                )
                delivery_ids = await _queue_result(
                    session,
                    interaction_id=interaction_id,
                    worker_token=worker_token,
                    result=result,
                    transaction_id=transaction_id,
                    recipient_chat_id=recipient_chat_id,
                    outcome_override="attachment",
                )
                await session.commit()
                committed = True
            try:
                if not cleanup_replaced_attachment(mutation.old_path):
                    async with async_session() as session:
                        await record_attachment_cleanup_warning(
                            session, mutation.audit_action_id, mutation.old_path or ""
                        )
            except Exception:
                import logging

                logging.getLogger(__name__).exception(
                    "Receipt attached but old-file cleanup reporting failed"
                )
            for delivery_id in delivery_ids:
                await dispatch_saved_delivery(delivery_id)
            return
        except asyncio.CancelledError:
            if stored is not None and not committed:
                try:
                    remove_attachment(stored.relative_path)
                except OSError:
                    import logging

                    logging.getLogger(__name__).exception(
                        "Failed to clean up cancelled receipt download"
                    )
            raise
        except AuthorizationChanged:
            if stored is not None:
                remove_attachment(stored.relative_path)
            async with async_session() as session:
                from financial_dashboard.services.assistant.audit import (
                    mark_authorization_changed,
                )

                await mark_authorization_changed(session, interaction_id)
                await session.commit()
            return
        except AttachmentError as exc:
            if stored is not None:
                remove_attachment(stored.relative_path)
            result = OrchestrationResult(
                Error(outcome="error", message=str(exc), code="attachment_failed"),
                error_detail=_format_exception_detail(exc),
            )
        except (
            OSError,
            httpx.HTTPError,
            TelegramError,
            RuntimeError,
            SQLAlchemyError,
        ) as exc:
            if committed:
                import logging

                logging.getLogger(__name__).exception(
                    "Receipt committed but post-commit delivery failed"
                )
                return
            if stored is not None:
                remove_attachment(stored.relative_path)
            result = OrchestrationResult(
                Error(
                    outcome="error",
                    message="I couldn't download or store that receipt.",
                    code="attachment_failed",
                ),
                error_detail=_format_exception_detail(exc),
            )
    async with async_session() as session:
        try:
            await _lock_authorized_chat(session, recipient_chat_id)
            delivery_ids = await _queue_result(
                session,
                interaction_id=interaction_id,
                worker_token=worker_token,
                result=result,
                transaction_id=transaction_id,
                recipient_chat_id=recipient_chat_id,
                outcome_override="attachment",
            )
            await session.commit()
        except AuthorizationChanged:
            await session.rollback()
            from financial_dashboard.services.assistant.audit import (
                mark_authorization_changed,
            )

            await mark_authorization_changed(session, interaction_id)
            await session.commit()
            return
    for delivery_id in delivery_ids:
        await dispatch_saved_delivery(delivery_id)


async def _screenshot_reply_result(
    session: AsyncSession,
    draft: ScreenshotTransactionConfirmation,
    *,
    user_text: str,
    conversation_id: int,
    interaction_id: int,
) -> OrchestrationResult:
    """Apply a user reply to a pending screenshot draft and build the result.

    The screenshot is read again with the reply. A value that the new read
    loses keeps the previous value, and a typed correction still replaces it.
    A "self transfer" reply keeps the direction of the read, and marks the
    draft as a self transfer until a "received" or "paid" reply. Without
    such a reply, the receipt blocks of each read decide. While the account is missing, a reply of only
    a bank or an account label names the account.

    Args:
        session: The turn session.
        draft: The stored pending screenshot confirmation.
        user_text: The owner's reply text.
        conversation_id: The active Telegram conversation id.
        interaction_id: The inbound audit interaction id.

    Returns:
        The orchestration result for the updated screenshot review.
    """
    import httpx
    from openai import OpenAIError
    from financial_dashboard.services.assistant.conversations import (
        clear_pending_confirmation,
    )
    from financial_dashboard.services.settings import (
        get_openai_vision_model,
        get_self_identifier_tokens,
    )
    from financial_dashboard.services.transaction_attachments import (
        resolve_attachment_path,
    )

    is_new = draft.duplicate_of is not None and user_text.strip().lower() == "new"
    notes = draft.notes if is_new else [*draft.notes, user_text][-20:]
    tokens = get_self_identifier_tokens()
    corrected = draft.read
    model = None
    if not is_new:
        model = get_openai_vision_model()
        try:
            reread = await _vision_read(
                resolve_attachment_path(draft.attachment_path).read_bytes(),
                draft.media_type,
                model=model,
                notes=notes,
                current=draft.read,
            )
            lost = {
                field: value
                for field in _REREAD_KEPT_FIELDS
                if (value := getattr(draft.read, field)) is not None
                and getattr(reread, field) is None
            }
            reread = ScreenshotTransaction.model_validate(reread.model_dump() | lost)
            oriented = orient_read(reread, tokens)
            corrected = (
                reread
                if owner_side(reread, tokens) is None
                else (
                    reread if oriented.direction == reread.direction else oriented
                ).model_copy(update={"account_hint": oriented.account_hint})
            )
        except OSError, ValueError, httpx.HTTPError, OpenAIError:
            logger.exception("Screenshot reply %s was not read", interaction_id)
    said = word = direction_word(user_text)
    if said == "self":
        said = corrected.direction
    if said is not None:
        corrected = orient_read(
            corrected, tokens, side="payee" if said == "credit" else "payer"
        )
    elif said := draft.owner_direction:
        corrected = corrected.model_copy(
            update=draft.read.model_dump(
                include={"direction", "counterparty", "vpa", "account_hint"}
            )
        )
    corrected = apply_corrections(corrected, user_text)
    if ACCOUNT_FIELD in draft.missing and (
        hint := await bare_account_hint(session, user_text)
    ):
        corrected = corrected.model_copy(update={"account_hint": hint})
    settled = (
        said is not None
        or owner_side(corrected, tokens) is not None
        or (draft.direction_settled and not direction_unclear(corrected, tokens))
    )
    review = await review_screenshot(
        session,
        corrected,
        attachment_path=draft.attachment_path,
        media_type=draft.media_type,
        not_duplicates=[
            *draft.not_duplicates,
            *([draft.duplicate_of] if is_new else []),
        ],
        notes=notes,
        direction_settled=settled,
        owner_direction=said,
        self_transfer=word == "self"
        or (
            word is None
            and (
                is_self_transfer(corrected, tokens)
                if draft.owner_direction is None
                else draft.self_transfer
            )
        ),
    )
    before = (
        draft.read,
        draft.direction_settled,
        draft.owner_direction,
        draft.self_transfer,
    )
    after = (
        (
            review.action.read,
            review.action.direction_settled,
            review.action.owner_direction,
            review.action.self_transfer,
        )
        if review.action is not None
        else (corrected, *before[1:])
    )
    if after == before and not is_new:
        review = review._replace(
            text=f"I found no new value in your reply.\n{review.text}"
        )
    if review.action is None:
        conversation = await session.get(TelegramConversation, conversation_id)
        if conversation is not None:
            clear_pending_confirmation(conversation)
    result = await _screenshot_result(
        session,
        review,
        conversation_id=conversation_id,
        interaction_id=interaction_id,
    )
    return result._replace(provider="openai", model=model) if model else result


async def _vision_read(
    image: bytes,
    media_type: str,
    *,
    model: str,
    notes: list[str],
    current: ScreenshotTransaction | None = None,
) -> ScreenshotTransaction:
    """Read a screenshot with the vision model.

    Args:
        image: The screenshot file.
        media_type: Its MIME type.
        model: The vision model id.
        notes: The owner's caption and replies, oldest first.
        current: The read that the newest note corrects, if any.

    Returns:
        The read.
    """
    from financial_dashboard.services.categorization import openai_provider
    from financial_dashboard.services.settings import (
        get_openai_api_key,
        get_openai_base_url,
    )

    return await openai_provider.read_screenshot(
        image=image,
        media_type=media_type,
        api_key=get_openai_api_key(),
        model=model,
        base_url=get_openai_base_url(),
        notes=notes,
        current=current,
    )


async def _process_screenshot_interaction(
    *,
    bot: Bot,
    interaction_id: int,
    worker_token: str,
    conversation_id: int,
    recipient_chat_id: int,
    file_id: str,
    declared_size: int | None,
    caption: str | None,
) -> None:
    """Read one UPI screenshot and ask the owner about the row it shows.

    Nothing is saved here. The reply holds a pending confirmation that a Yes
    tap applies. The file stays on disk only while a confirmation holds it.
    """
    import httpx
    from openai import OpenAIError
    from telegram.error import TelegramError
    from financial_dashboard.db import async_session
    from financial_dashboard.services.settings import (
        get_openai_vision_model,
        get_self_identifier_tokens,
    )
    from financial_dashboard.services.transaction_attachments import (
        AttachmentError,
        download_attachment,
        remove_attachment,
    )
    from financial_dashboard.services.telegram import dispatch_saved_delivery

    stored = None
    read = None
    error_detail: str | None = None
    vision_model = get_openai_vision_model()
    try:
        telegram_file = await bot.get_file(file_id)
        if not telegram_file.file_path:
            raise AttachmentError("Telegram did not provide a download URL")
        stored = await download_attachment(
            str(telegram_file.file_path), transaction_id=0, declared_size=declared_size
        )
        read = orient_read(
            await _vision_read(
                stored.absolute_path.read_bytes(),
                stored.media_type,
                model=vision_model,
                notes=[caption] if caption else [],
            ),
            get_self_identifier_tokens(),
        )
    except (OSError, ValueError, httpx.HTTPError, TelegramError, OpenAIError) as exc:
        if stored is not None:
            remove_attachment(stored.relative_path)
            stored = None
        error_detail = _format_exception_detail(exc)
        logger.exception("Screenshot %s could not be read", interaction_id)
    async with async_session() as session:
        try:
            await _lock_authorized_chat(session, recipient_chat_id)
            if stored is None or read is None:
                result = OrchestrationResult(
                    Error(
                        outcome="error",
                        message="I couldn't read that screenshot.",
                        code="screenshot_unreadable",
                    ),
                    provider="openai",
                    model=vision_model,
                    error_detail=error_detail,
                )
            else:
                result = (
                    await _screenshot_result(
                        session,
                        await review_screenshot(
                            session,
                            read,
                            attachment_path=stored.relative_path,
                            media_type=stored.media_type,
                            not_duplicates=[],
                            notes=[caption] if caption else [],
                            direction_settled=not direction_unclear(
                                read, get_self_identifier_tokens()
                            ),
                            self_transfer=is_self_transfer(
                                read, get_self_identifier_tokens()
                            ),
                        ),
                        conversation_id=conversation_id,
                        interaction_id=interaction_id,
                    )
                )._replace(provider="openai", model=vision_model)
            delivery_ids = await _queue_result(
                session,
                interaction_id=interaction_id,
                worker_token=worker_token,
                result=result,
                transaction_id=None,
                recipient_chat_id=recipient_chat_id,
                outcome_override="screenshot",
            )
            await session.commit()
        except AuthorizationChanged:
            await session.rollback()
            if stored is not None:
                remove_attachment(stored.relative_path)
            from financial_dashboard.services.assistant.audit import (
                mark_authorization_changed,
            )

            await mark_authorization_changed(session, interaction_id)
            await session.commit()
            return
    if stored is not None and not isinstance(result.response, Clarification):
        remove_attachment(stored.relative_path)
    for delivery_id in delivery_ids:
        await dispatch_saved_delivery(delivery_id)


async def _process_callback_interaction(
    *,
    interaction_id: int,
    worker_token: str,
    trigger: str,
    callback_data: str,
    recipient_chat_id: int,
    physical_message_id: int | None,
) -> None:
    from financial_dashboard.db import async_session
    from financial_dashboard.services.assistant.delivery import (
        settle_delivery_from_callback,
        validate_delivery_proof,
    )
    from financial_dashboard.services.assistant.message_context import (
        record_physical_message,
        resolve_reply,
    )
    from financial_dashboard.services.assistant.mutations import undo_merchant_rule
    from financial_dashboard.services.categorization.review_decisions import (
        consume_decision,
    )
    from financial_dashboard.services.telegram import dispatch_saved_delivery

    async with async_session() as session:
        interaction = await session.get(AuditInteraction, interaction_id)
        if interaction is None:
            raise RuntimeError("assistant callback interaction no longer exists")
        try:
            await _lock_authorized_chat(session, recipient_chat_id)
            if trigger == "category_button":
                try:
                    _, _, raw_decision, raw_delivery, raw_index = callback_data.split(
                        ":"
                    )
                    decision_id = int(raw_decision)
                    delivery_id = int(raw_delivery)
                    index = int(raw_index)
                    if index < 0:
                        raise ValueError("negative category index")
                    decision = await session.get(CategoryReviewDecision, decision_id)
                    if decision is None:
                        raise ValueError("unknown category decision")
                    candidates = (
                        json.loads(decision.candidates_json) if decision else []
                    )
                    selected_slug = candidates[index].get(
                        "category", candidates[index].get("slug")
                    )
                except ValueError, IndexError, AttributeError, TypeError:
                    action = None
                else:
                    # Telegram callback delivery is proof that this exact
                    # choice message was rendered.  Establish that proof
                    # before applying the category; a stale or unrelated
                    # delivery must never authorize a mutation.
                    owner_kwargs = {
                        "category_review_decision_id": decision_id
                        if decision.source_interaction_id is None
                        else None,
                        "interaction_id": decision.source_interaction_id,
                    }
                    delivery_proven = await validate_delivery_proof(
                        session,
                        delivery_id,
                        recipient_chat_id=recipient_chat_id,
                        transaction_id=decision.transaction_id,
                        **owner_kwargs,
                    ) and await settle_delivery_from_callback(session, delivery_id)
                    source_interaction = None
                    if delivery_proven:
                        interaction.transaction_id = decision.transaction_id
                        if decision.source_interaction_id is not None:
                            source_interaction = await session.get(
                                AuditInteraction, decision.source_interaction_id
                            )
                            if source_interaction is not None:
                                interaction.conversation_id = (
                                    source_interaction.conversation_id
                                )
                    action = (
                        await consume_decision(
                            session,
                            decision_id,
                            selected_slug=selected_slug,
                            category_input_hash=decision.category_input_hash,
                            interaction_id=interaction.id,
                            delivery_id=delivery_id,
                        )
                        if delivery_proven
                        else None
                    )
                if action is None:
                    result = OrchestrationResult(
                        Error(
                            outcome="error",
                            message="That category choice is stale.",
                            code="stale_choice",
                        )
                    )
                else:
                    if physical_message_id is not None and (
                        await resolve_reply(
                            session,
                            chat_id=recipient_chat_id,
                            message_id=physical_message_id,
                        )
                        is None
                    ):
                        await record_physical_message(
                            session,
                            chat_id=recipient_chat_id,
                            message_id=physical_message_id,
                            context_kind="category_review",
                            conversation_id=(
                                source_interaction.conversation_id
                                if source_interaction is not None
                                else None
                            ),
                            transaction_id=action.target_id,
                            interaction_id=(
                                source_interaction.id
                                if source_interaction is not None
                                else None
                            ),
                            outbound_delivery_id=delivery_id,
                        )
                    result = OrchestrationResult(
                        Answer(
                            outcome="answer",
                            text=f"Saved category {selected_slug} for #{action.target_id}.",
                        )
                    )
            elif trigger == "confirm_button":
                result = await _confirm_from_button(
                    session,
                    interaction,
                    callback_data=callback_data,
                    recipient_chat_id=recipient_chat_id,
                    physical_message_id=physical_message_id,
                )
            else:
                try:
                    _, _, raw_action = callback_data.split(":")
                    action_id = int(raw_action)
                    source_action = await session.get(AuditAction, action_id)
                    source_interaction = (
                        await session.get(
                            AuditInteraction, source_action.interaction_id
                        )
                        if source_action is not None
                        and source_action.action_type == "merchant_rule"
                        and source_action.interaction_id is not None
                        else None
                    )
                    if source_interaction is not None:
                        # An undo only restores a rule. Its reply has no
                        # transaction, so it cannot bind an id that a
                        # settlement fold deleted.
                        interaction.conversation_id = source_interaction.conversation_id
                    undone = await undo_merchant_rule(
                        session, action_id, interaction_id=interaction.id
                    )
                except ValueError:
                    undone = False
                result = OrchestrationResult(
                    Answer(outcome="answer", text="Merchant rule restored.")
                    if undone
                    else Error(
                        outcome="error",
                        message="That undo is stale or already used.",
                        code="stale_undo",
                    )
                )
            delivery_ids = await _queue_result(
                session,
                interaction_id=interaction.id,
                worker_token=worker_token,
                result=result,
                transaction_id=interaction.transaction_id,
                recipient_chat_id=recipient_chat_id,
                outcome_override={
                    "category_button": "category_choice",
                    "confirm_button": "confirmation",
                }.get(trigger, "undo"),
            )
            await session.commit()
        except AuthorizationChanged:
            await session.rollback()
            from financial_dashboard.services.assistant.audit import (
                mark_authorization_changed,
            )

            await mark_authorization_changed(session, interaction_id)
            await session.commit()
            return
    if (
        (trigger == "undo" and result.response.outcome != "error")
        or result.mutation is not None
        or result.confirmed_write
    ):
        try:
            async with async_session() as session:
                from financial_dashboard.services.assistant.mutations import (
                    refresh_caches_after_commit,
                )

                await refresh_caches_after_commit(session)
        except Exception:
            import logging

            logging.getLogger(__name__).exception(
                "Assistant callback committed but cache refresh failed"
            )
    for delivery_id in delivery_ids:
        await dispatch_saved_delivery(delivery_id)


async def _apply_pending(
    session: AsyncSession,
    conversation: TelegramConversation,
    *,
    user_message: str,
    source_interaction_id: int,
    interaction_id: int,
    recipient_chat_id: int,
    choice: int | None = None,
) -> OrchestrationResult:
    """Apply the conversation's pending confirmation, or explain why not.

    ``choice`` is the candidate row that a button tap chose. When the
    confirmation has a chain, ask for the next write after it.
    """
    try:
        chain = (
            _stored_confirmation(conversation, payload).chain
            if (payload := conversation.pending_confirmation_json)
            else None
        )
        mutation = await run_pending_confirmation(
            session,
            conversation_id=conversation.id,
            state_hash=conversation.pending_confirmation_state_hash or "",
            user_message=user_message,
            replied_to_interaction_id=source_interaction_id,
            interaction_id=interaction_id,
            authorized_chat_id=recipient_chat_id,
            choice=choice,
        )
    except AuthorizationChanged:
        raise
    except MutationRejected as exc:
        return OrchestrationResult(
            Error(outcome="error", message=str(exc), code="confirmation_rejected"),
            error_detail=_format_exception_detail(exc),
        )
    done = mutation if isinstance(mutation, str) else "Saved."
    result = (
        OrchestrationResult(Answer(outcome="answer", text=done), confirmed_write=True)
        if isinstance(mutation, str)
        else OrchestrationResult(Answer(outcome="answer", text=done), mutation=mutation)
    )
    if chain is None:
        return result
    from financial_dashboard.services.assistant.conversations import (
        touch_conversation,
    )

    # A button Yes does not refresh the conversation, and the next question
    # expires with it.
    await touch_conversation(session, conversation)
    # A saved transaction change renders its own line before this text.
    lead = "" if result.mutation is not None else f"{done}\n"
    try:
        question = await _confirm_next(
            session,
            chain,
            conversation_id=conversation.id,
            interaction_id=interaction_id,
        )
    except MutationRejected as exc:
        return result._replace(
            response=Error(
                outcome="error",
                message=f"{lead}I stopped and did not do the other changes: {exc}.",
                code="chain_stopped",
            ),
            error_detail=_format_exception_detail(exc),
        )
    return result._replace(
        response=question.model_copy(
            update={"question": f"{lead}Next: {question.question}"}
        )
    )


async def _confirm_from_button(
    session: AsyncSession,
    interaction: AuditInteraction,
    *,
    callback_data: str,
    recipient_chat_id: int,
    physical_message_id: int | None,
) -> OrchestrationResult:
    """Apply or dismiss the pending confirmation that a button shows.

    A Yes or a candidate row button applies it. A No dismisses it.
    """
    from financial_dashboard.db.models import TelegramOutboundDelivery
    from financial_dashboard.services.assistant.conversations import (
        clear_pending_confirmation,
    )
    from financial_dashboard.services.assistant.delivery import (
        settle_delivery_from_callback,
        validate_delivery_proof,
    )
    from financial_dashboard.services.assistant.message_context import resolve_reply

    stale = OrchestrationResult(
        Error(
            outcome="error",
            message="That confirmation is stale or already used.",
            code="stale_confirmation",
        )
    )
    try:
        _, _, raw_delivery, choice = callback_data.split(":")
        delivery_id = int(raw_delivery)
    except ValueError:
        return stale
    # The tapped message must be the confirmation delivery itself.
    tapped = (
        await resolve_reply(
            session, chat_id=recipient_chat_id, message_id=physical_message_id
        )
        if physical_message_id is not None
        else None
    )
    delivery = await session.get(TelegramOutboundDelivery, delivery_id)
    if (
        (choice not in {"y", "n"} and not choice.isdecimal())
        or tapped is None
        or tapped.outbound_delivery_id != delivery_id
        or delivery is None
        or delivery.interaction_id is None
        or not await validate_delivery_proof(
            session, delivery_id, recipient_chat_id=recipient_chat_id
        )
        or not await settle_delivery_from_callback(session, delivery_id)
    ):
        return stale
    conversation = await _pending_conversation(session, delivery.interaction_id)
    if conversation is None:
        return stale
    interaction.conversation_id = conversation.id
    if choice == "n":
        stored = _confirmation_or_none(conversation)
        if stored is not None and isinstance(
            stored.action, ScreenshotTransactionConfirmation
        ):
            from financial_dashboard.services.transaction_attachments import (
                remove_attachment,
            )

            remove_attachment(stored.action.attachment_path)
        chained = stored is not None and stored.chain is not None
        clear_pending_confirmation(conversation)
        return OrchestrationResult(
            Answer(
                outcome="answer",
                text="Okay. I did not make this change"
                + (" or the ones after it." if chained else "."),
            )
        )
    result = await _apply_pending(
        session,
        conversation,
        # A Yes tap is a direct affirmative.
        user_message="yes",
        source_interaction_id=delivery.interaction_id,
        interaction_id=interaction.id,
        recipient_chat_id=recipient_chat_id,
        choice=int(choice) if choice.isdecimal() else None,
    )
    if result.mutation is not None:
        interaction.transaction_id = result.mutation.transaction_id
    return result


async def _handle_assistant_callback(
    update, context: ContextTypes.DEFAULT_TYPE, *, trigger: str
) -> None:
    from financial_dashboard.db import async_session
    from financial_dashboard.services.assistant.audit import (
        claim_interaction,
        claim_processing,
    )
    from financial_dashboard.services.assistant.message_context import (
        recover_ref_context,
        resolve_reply,
    )

    query = update.callback_query
    message = query.message
    bot_user = await context.bot.get_me()
    if (
        message is None
        or message.from_user is None
        or message.from_user.id != bot_user.id
    ):
        await query.answer("Invalid button")
        return
    async with async_session() as session:
        interaction, is_new = await claim_interaction(
            session,
            telegram_update_id=str(update.update_id),
            chat_id=message.chat.id,
            message_id=message.message_id,
            reply_to_message_id=None,
            trigger=trigger,
            user_text=query.data,
        )
        if (
            trigger == "confirm_button"
            and message.text
            and await resolve_reply(
                session, chat_id=message.chat.id, message_id=message.message_id
            )
            is None
        ):
            # The send can fail after Telegram shows the message. Its Ref
            # footer then binds the message to the delivery. Save the binding
            # with the claim, so that a replay after a crash finds it.
            await recover_ref_context(
                session,
                chat_id=message.chat.id,
                message_id=message.message_id,
                message_text=message.text,
            )
        await session.commit()
        if not is_new:
            await query.answer("Already handled")
            return
        interaction, worker_token = await claim_processing(session, interaction.id)
        assert interaction is not None
        interaction_id = interaction.id
        await session.commit()
    async with asyncio.timeout(TURN_TIMEOUT_SECONDS):
        await _process_callback_interaction(
            interaction_id=interaction_id,
            worker_token=worker_token,
            trigger=trigger,
            callback_data=query.data,
            recipient_chat_id=message.chat.id,
            physical_message_id=message.message_id,
        )
    await query.answer()
