"""Telegram message to application-record lookup and recovery helpers."""

import re

from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from financial_dashboard.db.models import (
    AuditInteraction,
    CategoryReviewDecision,
    TelegramConversation,
    TelegramMessageContext,
    TelegramOutboundDelivery,
)
from financial_dashboard.services.assistant.contracts import (
    ApplyTransactionChanges,
    ChainedWrite,
    CreateReceivable,
    LinkReceivable,
    MergeTransactions,
    MerchantRuleConfirmation,
    ScreenshotTransactionConfirmation,
    AssistantWriteConfirmation,
    StoredConfirmation,
    TransactionChangeConfirmation,
    TransactionChangesConfirmation,
    VoidTransaction,
)

# Only the application-appended footer is authoritative.  Anchoring the end
# with ``\Z`` prevents a quoted Ref from selecting an earlier delivery token.
_REF_RE = re.compile(r"(?:^|\n)Ref:\s*([A-Za-z0-9_-]{8,100})\s*\Z")


async def resolve_reply(
    session: AsyncSession, *, chat_id: int, message_id: int
) -> TelegramMessageContext | None:
    """Find what a Telegram message of the bot was about.

    Args:
        session: The database session to read from.
        chat_id: The chat of the message.
        message_id: The id of the message that the user replied to.

    Returns:
        The stored context of the message, or None when none is recorded.
    """
    return await session.scalar(
        select(TelegramMessageContext).where(
            TelegramMessageContext.chat_id == chat_id,
            TelegramMessageContext.message_id == message_id,
        )
    )


async def resolve_delivery_token(
    session: AsyncSession, token: str
) -> TelegramOutboundDelivery | None:
    """Find an outbound delivery by its Ref token.

    Args:
        session: The database session to read from.
        token: The delivery token printed in the message.

    Returns:
        The delivery, or None when no delivery has the token.
    """
    return await session.scalar(
        select(TelegramOutboundDelivery).where(
            TelegramOutboundDelivery.delivery_token == token
        )
    )


async def recover_ref_context(
    session: AsyncSession,
    *,
    chat_id: int,
    message_id: int,
    message_text: str,
) -> TelegramMessageContext | None:
    """Repair a missing mapping using the stored outbound Ref token.

    The caller must first verify that the replied-to message was authored by
    this bot.  A token alone is never accepted as a free-text mutation target.

    Args:
        session: The database session. The function flushes but does not commit.
        chat_id: The chat of the message.
        message_id: The id of the message that the user replied to.
        message_text: The text of that message, which holds the Ref token.

    Returns:
        The new context row. None when the text has no token, or the delivery
        does not belong to this chat or is cancelled.
    """
    match = _REF_RE.search(message_text)
    if match is None:
        return None
    delivery = await resolve_delivery_token(session, match.group(1))
    if delivery is None or delivery.recipient_chat_id != chat_id:
        return None
    conversation_id: int | None = None
    context_kind = "assistant_response"
    if delivery.interaction_id is not None:
        interaction = await session.get(AuditInteraction, delivery.interaction_id)
        if interaction is None or interaction.inbound_chat_id != chat_id:
            return None
        conversation_id = interaction.conversation_id
        context_kind = (
            "query_result" if delivery.transaction_id is not None else context_kind
        )
    elif delivery.category_review_decision_id is not None:
        decision = await session.get(
            CategoryReviewDecision, delivery.category_review_decision_id
        )
        if decision is None:
            return None
        if decision.source_interaction_id is not None:
            interaction = await session.get(
                AuditInteraction, decision.source_interaction_id
            )
            if interaction is None or interaction.inbound_chat_id != chat_id:
                return None
            conversation_id = interaction.conversation_id
        context_kind = "category_review"
    # The Ref token is only present in a message Telegram accepted.  Settle a
    # retryable outbox row before exposing its context so restart recovery does
    # not send it a second time.  ``settle_delivery_from_callback`` also
    # accepts an already delivered row and refreshes its owning interaction.
    from financial_dashboard.services.assistant.delivery import (
        settle_delivery_from_callback,
        validate_delivery_proof,
    )

    if not await validate_delivery_proof(
        session, delivery.id, recipient_chat_id=chat_id
    ):
        return None
    if not await settle_delivery_from_callback(session, delivery.id):
        return None
    context = TelegramMessageContext(
        chat_id=chat_id,
        message_id=message_id,
        conversation_id=conversation_id,
        transaction_id=delivery.transaction_id,
        interaction_id=delivery.interaction_id,
        outbound_delivery_id=delivery.id,
        context_kind=context_kind,
    )
    session.add(context)
    await session.flush()
    return context


async def record_physical_message(
    session: AsyncSession,
    *,
    chat_id: int,
    message_id: int,
    context_kind: str,
    conversation_id: int | None = None,
    transaction_id: int | None = None,
    interaction_id: int | None = None,
    outbound_delivery_id: int | None = None,
) -> TelegramMessageContext:
    """Store what one sent Telegram message was about.

    A later reply to the message finds its conversation and its transaction
    through this row.

    Args:
        session: The database session. The function flushes but does not commit.
        chat_id: The chat of the message.
        message_id: The id that Telegram gave the message.
        context_kind: The kind of message, such as an assistant response.
        conversation_id: The conversation of the message, or None.
        transaction_id: The transaction that the message is about, or None.
        interaction_id: The interaction that produced the message, or None.
        outbound_delivery_id: The outbound delivery that sent the message, or None.

    Returns:
        The new context row.
    """
    row = TelegramMessageContext(
        chat_id=chat_id,
        message_id=message_id,
        context_kind=context_kind,
        conversation_id=conversation_id,
        transaction_id=transaction_id,
        interaction_id=interaction_id,
        outbound_delivery_id=outbound_delivery_id,
    )
    session.add(row)
    await session.flush()
    return row


def _named_rows(request: ChainedWrite) -> set[int]:
    """Return the transaction ids that one write names."""
    match request:
        case (
            ApplyTransactionChanges(transaction_id=transaction_id)
            | LinkReceivable(transaction_id=transaction_id)
            | VoidTransaction(transaction_id=transaction_id)
        ):
            return {transaction_id}
        case MergeTransactions(keep_id=keep_id, duplicate_id=duplicate_id):
            return {keep_id, duplicate_id}
        case CreateReceivable(charge_transaction_ids=charges):
            return set(charges)
        case _:
            return set()


async def move_transaction_references(
    session: AsyncSession, old_id: int, new_id: int | None
) -> None:
    """Point reply mappings at the row that survives a fold, or clear them.

    SQLite can give a deleted transaction id to a new row. A reply to an old
    message must not reach that new row.

    Args:
        session: The session that deletes the old row.
        old_id: The id of the transaction to delete.
        new_id: The id of the transaction that keeps the data, or ``None``
            when the old row is deleted without a keeper.
    """
    from financial_dashboard.services.assistant.conversations import (
        clear_pending_confirmation,
    )

    # A pending "yes" names the old id. SQLite can give that id to a new row.
    pending = await session.scalars(
        select(TelegramConversation).where(
            TelegramConversation.pending_confirmation_json.is_not(None)
        )
    )
    for conversation in pending:
        try:
            stored = StoredConfirmation.model_validate_json(
                conversation.pending_confirmation_json or ""
            )
        except ValueError:
            # A confirmation that does not parse can never apply.
            clear_pending_confirmation(conversation)
            continue
        match stored.action:
            case (
                MerchantRuleConfirmation(transaction_id=transaction_id)
                | TransactionChangeConfirmation(transaction_id=transaction_id)
            ):
                named = {transaction_id}
            case AssistantWriteConfirmation(request=request):
                named = _named_rows(request)
            case TransactionChangesConfirmation(
                requests=requests, candidates=candidates
            ):
                named = {*(call.transaction_id for call in requests), *candidates}
            case ScreenshotTransactionConfirmation(
                duplicate_of=duplicate_of, not_duplicates=not_duplicates
            ):
                named = {duplicate_of, *not_duplicates}
            case _:
                named = set()
        if (chain := stored.chain) is not None:
            if chain.transaction_id is not None:
                named.add(chain.transaction_id)
            named |= {*_named_rows(call) for call in chain.calls}
        if old_id in named:
            clear_pending_confirmation(conversation)
    for model in (
        TelegramConversation,
        TelegramMessageContext,
        TelegramOutboundDelivery,
    ):
        await session.execute(
            update(model)
            .where(model.transaction_id == old_id)
            .values(transaction_id=new_id)
        )
    # A queued turn reads its target from the interaction when it resumes.
    await session.execute(
        update(AuditInteraction)
        .where(
            AuditInteraction.transaction_id == old_id,
            AuditInteraction.status.in_(("claimed", "processing")),
        )
        .values(transaction_id=new_id)
    )
