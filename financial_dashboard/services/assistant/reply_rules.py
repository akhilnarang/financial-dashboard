"""Fixed rules for a reply to a transaction. They run before the model.

A rule reads the whole reply. A reply with other words goes to the model.
"""

import re
from collections.abc import Collection

from financial_dashboard.services.assistant.contracts import (
    AppendTextValue,
    ApplyTransactionChanges,
    CategoryPatch,
    ToolCalls,
    TransactionChanges,
)
from financial_dashboard.services.assistant.transaction_reads import (
    AssistantTransaction,
)
from financial_dashboard.services.assistant.provider import StructuredResult
from financial_dashboard.services.categorization.slugs import (
    CREDIT_CARD_ACCOUNT_TYPE,
    CREDIT_CARD_PAYMENT_SLUG,
)

REPLY_RULES_VERSION = "reply-rules-v1"

_CATEGORY_BY_PHRASE = {
    "cc bill": CREDIT_CARD_PAYMENT_SLUG,
    "cc bill payment": CREDIT_CARD_PAYMENT_SLUG,
    "cc payment": CREDIT_CARD_PAYMENT_SLUG,
    "credit card bill": CREDIT_CARD_PAYMENT_SLUG,
    "credit card bill payment": CREDIT_CARD_PAYMENT_SLUG,
    "self": "self_transfer",
    "cashback": "cashback_rewards",
}
# What the bot says after it saves a change or offers a category. A reply to any
# other text can be the answer to a different question.
_OFFER = r"Is '\w+' the right category\?"
_CATEGORY_TURN = re.compile(rf"Saved [\w, ]+ for #\d+\.(?: {_OFFER})?|{_OFFER}")


def match_reply(
    text: str,
    target: AssistantTransaction,
    *,
    account_type: str | None,
    fitting_slugs: Collection[str],
    replied_text: str | None,
) -> StructuredResult | None:
    """Answer a reply that a fixed rule can read.

    Two rules exist: a reply that is only a category name, and a reply that is
    only a known phrase, such as "CC bill". The change holds the reply as the
    note, unless the note has it already. The caller sets a category that the
    reply names and drops that note. It offers any other category as a button.

    Args:
        text: The text of the user turn.
        target: The transaction that the reply is about.
        account_type: The type of the account of the transaction, or None.
        fitting_slugs: The categories that the transaction can take.
        replied_text: The text of the bot turn that the user replied to, or None
            for a message that is not a turn, such as a transaction alert.

    Returns:
        The change of the target in place of a model answer, or None when the
        model must read the reply.
    """
    if replied_text is not None and not _CATEGORY_TURN.fullmatch(replied_text):
        return None
    words = " ".join(text.lower().split())
    slug = words.replace(" ", "_")
    if slug not in fitting_slugs:
        slug = _CATEGORY_BY_PHRASE.get(words)
    if slug not in fitting_slugs:
        return None
    if slug == CREDIT_CARD_PAYMENT_SLUG and (
        target.direction != "debit" or account_type == CREDIT_CARD_ACCOUNT_TYPE
    ):
        return None
    has_note = re.search(rf"\b{re.escape(words)}\b", (target.note or "").lower())
    change = ToolCalls(
        outcome="tool_calls",
        calls=[
            ApplyTransactionChanges(
                name="apply_transaction_changes",
                transaction_id=target.id,
                changes=TransactionChanges(
                    note=None
                    if has_note
                    else AppendTextValue(op="append", value=text.strip()),
                    category=CategoryPatch(op="set", value=slug),
                ),
            )
        ],
    )
    return StructuredResult(
        response=change,
        prompt="",
        output_mode="rule",
        provider="rules",
        model="reply-rules",
        latency_ms=0,
        raw_payload=change.model_dump(mode="json"),
        prompt_version=REPLY_RULES_VERSION,
    )
