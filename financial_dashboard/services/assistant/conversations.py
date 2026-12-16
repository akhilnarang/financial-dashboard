"""Reply-thread and pending-confirmation persistence."""

import json
import datetime

from sqlalchemy.ext.asyncio import AsyncSession

from financial_dashboard.db.models import TelegramConversation, utc_now
from financial_dashboard.services.assistant.contracts import StoredConfirmation

CONVERSATION_TTL = datetime.timedelta(hours=24)


async def start_conversation(
    session: AsyncSession,
    *,
    chat_id: int,
    started_by: str,
    transaction_id: int | None = None,
) -> TelegramConversation:
    """Open a new Telegram conversation.

    Args:
        session: The database session. The function flushes but does not commit.
        chat_id: The chat that the conversation belongs to.
        started_by: What started the conversation.
        transaction_id: The transaction that the conversation is about, or None.

    Returns:
        The new active conversation. It expires after the conversation
        lifetime without activity.
    """
    now = utc_now()
    row = TelegramConversation(
        chat_id=chat_id,
        started_by=started_by,
        transaction_id=transaction_id,
        started_at=now,
        last_activity_at=now,
        expires_at=now + CONVERSATION_TTL,
        status="active",
    )
    session.add(row)
    await session.flush()
    return row


async def touch_conversation(
    session: AsyncSession, conversation: TelegramConversation
) -> None:
    """Record activity and push the expiry of a conversation forward.

    Args:
        session: The database session. The function flushes but does not commit.
        conversation: The conversation that had activity.
    """
    now = utc_now()
    conversation.last_activity_at = now
    conversation.expires_at = now + CONVERSATION_TTL
    await session.flush()


def set_pending_confirmation(
    conversation: TelegramConversation,
    payload: StoredConfirmation,
    *,
    source_interaction_id: int | None,
    expires_at: datetime.datetime,
    state_hash: str,
) -> None:
    """Store the action that waits for the user to confirm.

    A conversation holds one pending confirmation. A new one replaces the old
    one.

    Args:
        conversation: The conversation to change.
        payload: The action to apply after the user confirms.
        source_interaction_id: The interaction that asked the question. The
            user must reply to it.
        expires_at: The time after which the confirmation is refused.
        state_hash: The hash of the target state when the question was asked. A
            later change of the target makes the confirmation stale.
    """
    conversation.pending_confirmation_json = json.dumps(
        payload.model_dump(mode="json"), separators=(",", ":"), sort_keys=True
    )
    conversation.pending_confirmation_kind = payload.action.kind
    conversation.pending_confirmation_state_hash = state_hash
    conversation.pending_confirmation_source_interaction_id = source_interaction_id
    conversation.pending_confirmation_expires_at = expires_at


def clear_pending_confirmation(conversation: TelegramConversation) -> None:
    """Remove the pending confirmation of a conversation.

    Args:
        conversation: The conversation to change.
    """
    conversation.pending_confirmation_json = None
    conversation.pending_confirmation_kind = None
    conversation.pending_confirmation_state_hash = None
    conversation.pending_confirmation_source_interaction_id = None
    conversation.pending_confirmation_expires_at = None
