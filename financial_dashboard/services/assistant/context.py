"""Bounded application context supplied to assistant model calls."""

from collections.abc import Mapping, Sequence

from pydantic import BaseModel, ConfigDict

from financial_dashboard.schemas.receivables import ReceivableRead
from financial_dashboard.services.assistant.transaction_reads import (
    AssistantAccount,
    AssistantTransaction,
)
from financial_dashboard.services.categorization.normalize import (
    redact_names,
    redact_pii,
)
from financial_dashboard.services.settings import get_redact_name_tokens

MAX_HISTORY_TURNS = 12
MAX_CONTEXT_CHARS = 18_000


class ToolResult(BaseModel):
    """The result of one read, as the model sees it.

    The prompt quotes it as JSON. The model never sees the database rows.

    Attributes:
        tool: The name of the read tool, such as ``list_transactions``.
        items: The rows that the read returns, already redacted.
        hint: What to do next when the read found nothing, or None.
    """

    model_config = ConfigDict(frozen=True)

    tool: str
    items: list[AssistantTransaction] | list[AssistantAccount] | list[ReceivableRead]
    hint: str | None = None


def bounded_history(history: Sequence[Mapping[str, str]]) -> list[dict[str, str]]:
    """Prepare the conversation history for a model prompt.

    Keep only the last turns, redact personal data, and cut each text to a
    fixed length. Names are redacted in the turns that the user did not write.

    Args:
        history: The turns of the conversation, oldest first. Each turn has a
            ``role`` and a ``text``.

    Returns:
        The bounded and redacted turns, oldest first.
    """
    result = []
    name_tokens = get_redact_name_tokens()
    for turn in history[-MAX_HISTORY_TURNS:]:
        text = redact_pii(str(turn.get("text", "")))
        if turn.get("role") != "user":
            text = redact_names(text, name_tokens)
        result.append({"role": str(turn.get("role", ""))[:30], "text": text[:1500]})
    return result
