"""Pure, versioned checks for high-impact assistant intent."""

import re
from typing import NamedTuple

from financial_dashboard.services.categorization.normalize import normalize_text

POLICY_VERSION = "v1"
_DURABLE_RULE_CUE = re.compile(
    r"\b(?:always|every\s+time|from\s+now\s+on|going\s+forward)\b"
    r"|\b(?:create|add|make)\b.{0,32}\b(?:merchant\s+)?rule\b",
    re.IGNORECASE,
)
_AFFIRMATIVE = re.compile(
    r"^(?:yes|yep|yeah|confirm|confirmed|do it|go ahead|please do|create it)"
    r"(?:\s*,?\s*(?:create|do)\s+it)?[.! ]*$",
    re.IGNORECASE,
)
# A reply that only answers yes or no to the bot. Match on normalized text.
_CONFIRMATION_ONLY = re.compile(
    r"(?:(?:no|ok|okay|yes|yeah|yep|yup|sure|correct|right|exactly) )?(?:actually )?"
    r"(?:(?:(?:it|this|that)(?: is| s| was)|its|thats) )?(?:actually )?"
    r"(?:no|ok|okay|yes|yeah|yep|yup|sure|correct|right|exactly|same"
    r"|it|that|that one|the one)"
)
_CARD_BILL_ONLY = re.compile(
    r"(?:cc|credit card) bill(?: payment)?|cc payment", re.IGNORECASE
)
_REFERENCE_DIGITS = re.compile(r"\d{7,}")
_ASSISTANT_WRITE_CUE = re.compile(
    r"\b(?:create|make|add|record|log|track|link|settle|settled|mark|write\s+off|"
    r"rename|change|set|update|save|remember|owes?|lent|borrowed|repaid|paid|"
    r"split|splits|splitting|divide)\b"
    r"|\b(?:upi|vpa|phone|number|mobile)\s+is\b",
    re.IGNORECASE,
)
_EDIT_CUE = re.compile(
    r"\b(?:exclude|include|cash\s*flow|notes?|categor(?:y|ies|i[sz]e)|mark|void|"
    r"merge|duplicate|same\s+payment|failed|reversed|never\s+happened|rule|"
    r"attach|screenshots?|receipts?|images?|photos?)\b",
    re.IGNORECASE,
)
_RECEIVABLE_CUE = re.compile(
    r"\b(?:receivables?|payables?|owes?|owed|owing|lent|borrowed|settled?|link|"
    r"write\s+off|written\s+off|vpa|upi\s+id|split|splits|splitting|divide)\b"
    r"|\b(?:upi|vpa|phone|number|mobile)\s+is\b",
    re.IGNORECASE,
)
_REPORT_CUE = re.compile(
    r"\b(?:show|list|how\s+much|totals?|summary|report|net\s*worth|holdings?|"
    r"portfolio|spends?|spent|spending|dues?|balances?|income|investments?)\b",
    re.IGNORECASE,
)
_NEW_CATEGORY_CUE = re.compile(
    r"\b(?:create|new)\b|\b(?:add|make)\b.{0,32}\bcategor(?:y|ies)\b",
    re.IGNORECASE,
)
_GENERIC_PATTERNS = frozenset(
    {
        "ach",
        "atm",
        "auto",
        "autopay",
        "bank",
        "bill",
        "card",
        "cash",
        "credit",
        "debit",
        "imps",
        "instruction",
        "merchant",
        "nach",
        "neft",
        "offline",
        "online",
        "paid",
        "pay",
        "payment",
        "pos",
        "purchase",
        "qr",
        "rtgs",
        "standing",
        "transaction",
        "transfer",
        "txn",
        "upi",
        "vpa",
        "wallet",
        "withdrawal",
        "to",
        "from",
        "via",
        "at",
        "for",
        "the",
        "a",
        "an",
        "on",
        "of",
        "by",
        "in",
        "and",
        "or",
        "but",
        "with",
        "through",
        "per",
        "toward",
        "towards",
        "into",
        "onto",
        "under",
        "about",
        "over",
        "thru",
    }
)
_NEGATION_CUE = re.compile(
    r"\b(?:don['’]?t|don\s+t|do\s+not|never|no\s+longer|stop|not|"
    r"shouldn['’]?t|shouldn\s+t|should\s+not|can['’]?t|can\s+t|cannot|"
    r"won['’]?t|won\s+t|will\s+not|wouldn['’]?t|wouldn\s+t|would\s+not|"
    r"mustn['’]?t|mustn\s+t|must\s+not|couldn['’]?t|couldn\s+t|could\s+not|"
    r"may\s+not|might\s+not)\b",
    re.IGNORECASE,
)
_GLOBAL_NO_CHANGE = re.compile(
    r"^(?:(?:but|and|also|however|just)\s+)?(?:please\s+)?(?:"
    r"(?:don\s+t|do\s+not|never|shouldn\s+t|should\s+not|can\s+t|cannot|"
    r"won\s+t|will\s+not|wouldn\s+t|would\s+not|mustn\s+t|must\s+not|"
    r"couldn\s+t|could\s+not|may\s+not|might\s+not)"
    r"\s+(?:make|apply)\s+(?:any\s+)?changes?"
    r"(?:\s+(?:to|for)\s+(?:anything|everything|this|(?:this|the)\s+transaction|"
    r"(?:this|the)\s+record|(?:the\s+)?data))?"
    r"|(?:don\s+t|do\s+not|never|shouldn\s+t|should\s+not|can\s+t|cannot|"
    r"won\s+t|will\s+not|wouldn\s+t|would\s+not|mustn\s+t|must\s+not|"
    r"couldn\s+t|could\s+not|may\s+not|might\s+not)"
    r"\s+(?:change|modify|update)\s+"
    r"(?:anything|everything|this|(?:this|the)\s+transaction|"
    r"(?:this|the)\s+record|(?:the\s+)?data)"
    r"|(?:no|without)\s+changes?"
    r")(?:\s+(?:please|at\s+all|for\s+now|right\s+now|yet|anymore|though))?$",
    re.IGNORECASE,
)
_GLOBAL_NO_CHANGE_CUE = re.compile(
    r"\b(?:don\s+t|do\s+not|never|shouldn\s+t|should\s+not|can\s+t|cannot|"
    r"won\s+t|will\s+not|wouldn\s+t|would\s+not|mustn\s+t|must\s+not|"
    r"couldn\s+t|could\s+not|may\s+not|might\s+not)"
    r"\s+(?:make|apply)\s+(?:any\s+)?changes?\b"
    r"|\b(?:don\s+t|do\s+not|never|shouldn\s+t|should\s+not|can\s+t|cannot|"
    r"won\s+t|will\s+not|wouldn\s+t|would\s+not|mustn\s+t|must\s+not|"
    r"couldn\s+t|could\s+not|may\s+not|might\s+not)"
    r"\s+change\s+anything\b"
    r"|\b(?:no|without)\s+changes?\b",
    re.IGNORECASE,
)
_AMBIGUOUS_INTENT = re.compile(
    r"\b(?:maybe|likely|perhaps|possibly|probably|unsure)\b"
    r"|\b(?:may|might|could)\b(?!\s+not\b)(?:\s+\w+){0,2}\s+"
    r"(?:be|belong|fit|go|fall|categorize|categorise|classify)\b"
    r"|\b(?:either\b[^,.;!?]*\bor\b)"
    r"|\b[\w-]+\s+or\s+[\w-]+\b|\bbetween\b[^,.;!?]*\band\b"
    r"|\bvs\.?\b|\b[A-Za-z][\w-]*\s*/\s*[A-Za-z][\w-]*\b",
    re.IGNORECASE,
)
_NON_MUTATING_START = re.compile(
    r"^(?:please\s+)?(?:why|what|when|where|who|how|is|are|was|were|do|does|"
    r"did|can|could|would|should|will|"
    r"may\s+(?:i|we|you|this|that|it|the|there)\b|might|"
    r"explain|describe|show|list|"
    r"find|search|tell|give|check|inspect|review|look\s+up|"
    r"take\s+a\s+look(?:\s+at)?|(?:keep|leave|retain)\b.{0,48}\b(?:unchanged|"
    r"as\s+(?:it\s+)?is|the\s+same|alone|intact|as\s+before)|preserve|"
    r"help\s+me\s+understand)\b"
    r"|^i\s+(?:want|need|would\s+like|'d\s+like)\s+to\s+"
    r"(?:understand|know|see|review|inspect)\b",
    re.IGNORECASE,
)


class IntentSignals(NamedTuple):
    """The fixed signals in a user message that pick the tool packs.

    Attributes:
        edit: The message asks to change, void or merge a transaction.
        receivables: The message is about money that a person owes.
        reports: The message asks for figures or a list of rows.
        categories: The message can ask for a new category.
    """

    edit: bool
    receivables: bool
    reports: bool
    categories: bool


class InstructionParts(NamedTuple):
    text: str
    note_payload: str | None
    note_requires_category: bool
    note_shorthand: bool


def _find_closing_quote(text: str, start: int, closing: str) -> int | None:
    """Find a quoted note terminator without treating contractions as quotes."""
    index = start + 1
    while index < len(text):
        if text[index] == "\\" and index + 1 < len(text):
            index += 2
            continue
        if text[index] == closing:
            if (
                closing in {"'", "’"}
                and index > start + 1
                and index + 1 < len(text)
                and text[index - 1].isalnum()
                and text[index + 1].isalnum()
            ):
                index += 1
                continue
            return index
        index += 1
    return None


def has_global_no_change(text: str) -> bool:
    """Return whether the turn explicitly forbids all changes.

    Args:
        text: The text of the user turn.

    Returns:
        True when a clause forbids all changes. A clause that asks to change
        the category or the note does not count.
    """
    for clause in re.split(r"[,.;:!?\n]", text):
        normalized_clause = normalize_text(clause).strip()
        if re.search(
            r"\b(?:make|apply) changes?\s+to\s+(?:the\s+)?(?:category|note)\b",
            normalized_clause,
        ):
            continue
        if _GLOBAL_NO_CHANGE.fullmatch(
            normalized_clause
        ) or _GLOBAL_NO_CHANGE_CUE.search(normalized_clause):
            return True
    return False


def has_ambiguous_intent(text: str) -> bool:
    """Tell if the turn is unsure or offers alternatives.

    Args:
        text: The text of the user turn.

    Returns:
        True when the text has a word of doubt or a choice between two options.
    """
    return bool(_AMBIGUOUS_INTENT.search(text))


def has_non_mutating_intent(text: str) -> bool:
    """Return whether the turn begins as a read or preservation request.

    Args:
        text: The text of the user turn.

    Returns:
        True when the text starts with a read or a keep request.
    """
    return bool(_NON_MUTATING_START.search(normalize_text(text).strip()))


def is_confirmation_only(text: str) -> bool:
    """Tell if a reply only answers yes or no, such as "it is that.".

    Args:
        text: The text of the user turn.

    Returns:
        True when the reply holds no other words.
    """
    return bool(_CONFIRMATION_ONLY.fullmatch(normalize_text(text)))


def is_card_bill_only(text: str) -> bool:
    """Tell if a reply only says that the payment is a card bill, such as "CC bill".

    Args:
        text: The text of the user turn.

    Returns:
        True when the reply holds no other words and no punctuation. A
        question such as "CC bill?" is False.
    """
    return bool(_CARD_BILL_ONLY.fullmatch(text.strip()))


def _safe_shorthand_note(payload: str) -> bool:
    """Accept plain note text only; directive-like shorthand must clarify."""
    normalized = normalize_text(payload).strip()
    return bool(
        normalized
        and not is_confirmation_only(payload)
        and "?" not in payload
        and not _NEGATION_CUE.search(payload)
        and not _DURABLE_RULE_CUE.search(payload)
        and not _AMBIGUOUS_INTENT.search(payload)
        and not re.search(
            r"\b(?:category|categorize|categorise|classify|cashflow|cash\s+flow|"
            r"exclude|include|rule|set|change|update|clear|remove|delete)\b",
            normalized,
        )
        and not has_non_mutating_intent(payload)
    )


def _parse_note_shorthand(text: str) -> InstructionParts | None:
    if is_confirmation_only(text):
        return None
    preserve = re.fullmatch(
        r"\s*(?P<context>(?:actually\s+)?(?:this|it)\s+was\s+"
        r"[^,.;:!?\n]+?)\s*,\s*(?:keep|leave|preserve)\s+"
        r"(?:the\s+)?note(?:\s+(?:unchanged|as\s+is))?\s*[.!]?\s*",
        text,
        re.IGNORECASE,
    )
    if preserve is not None:
        return InstructionParts(preserve.group("context"), None, False, False)

    contextual = re.fullmatch(
        r"(?P<prefix>\s*this\s+was\s+)(?P<payload>[^,.;:!?\n]+?)"
        r"(?P<suffix>,\s*note\s+that\b.*)",
        text,
        re.IGNORECASE,
    )
    if contextual is not None:
        payload = contextual.group("payload").strip()
        if _safe_shorthand_note(payload):
            return InstructionParts(
                contextual.group("prefix") + contextual.group("suffix"),
                payload,
                True,
                True,
            )

    direct_context = re.fullmatch(
        r"\s*(?:actually\s+)?(?:this|it)\s+was\s+"
        r"(?P<payload>[^,.;:!?\n]+?)\s*[.!]?\s*",
        text,
        re.IGNORECASE,
    )
    if direct_context is not None:
        payload = direct_context.group("payload").strip()
        if is_confirmation_only(payload):
            return None
        if _safe_shorthand_note(payload):
            return InstructionParts(text, payload, False, True)

    bare = re.fullmatch(
        r"\s*(?P<payload>[^,.;:!?\n]+?)\s*,\s*"
        r"(?P<category>[A-Za-z][\w -]*?)\s*[.!]?\s*",
        text,
    )
    if bare is not None and _safe_shorthand_note(bare.group("payload")):
        return InstructionParts(
            ", " + bare.group("category").strip(),
            bare.group("payload").strip(),
            True,
            True,
        )
    # Plain context with no instruction is the note itself.
    if _safe_shorthand_note(text):
        return InstructionParts("", text.strip(), False, True)
    return None


# Every character that str.splitlines() treats as a line break.
_LINE_BREAKS = r"\n\r\x0b\x0c\x1c\x1d\x1e\x85\u2028\u2029"


def parse_instruction(text: str) -> InstructionParts:
    """Split application-bounded note content from the remaining instructions.

    Args:
        text: The text of the user turn.

    Returns:
        The instruction text without the note content, the note content or
        None, a flag that tells if a category instruction follows the note, and
        a flag that tells if the note used the short form.
    """
    match = re.search(
        rf"(?:\b(?:set|change|update|add|write)\s+(?:the\s+)?note[^\S{_LINE_BREAKS}]*"
        rf"(?:(?:to|as|is)\b|[:=])?[^\S{_LINE_BREAKS}]*|\bnote[^\S{_LINE_BREAKS}]*:[^\S{_LINE_BREAKS}]*"
        # A label at the start of a line, such as "Description: ...".
        rf"|(?m:^)[^\S{_LINE_BREAKS}]*(?:description|desc|memo)[^\S{_LINE_BREAKS}]*:[^\S{_LINE_BREAKS}]*)",
        text,
        re.IGNORECASE,
    )
    if match is None:
        return _parse_note_shorthand(text) or InstructionParts(text, None, False, False)
    start = match.end()
    if start < len(text) and text[start] in "\"'“‘":
        closing = {"“": "”", "‘": "’"}.get(text[start], text[start])
        end = _find_closing_quote(text, start, closing)
        if end is not None:
            suffix = text[end + 1 :]
            return InstructionParts(
                text[:start] + suffix,
                text[start + 1 : end].strip(),
                bool(
                    re.match(
                        r"\s+and\s+(?:(?:set|change|update|assign)\s+)?"
                        r"(?:the\s+)?category\b",
                        suffix,
                        re.IGNORECASE,
                    )
                ),
                False,
            )
    delimiter = re.search(
        rf"[,.;:!?{_LINE_BREAKS}]|\s+and\s+(?=(?:(?:set|change|update|assign)\s+)?"
        r"(?:the\s+)?category\b)",
        text[start:],
        re.IGNORECASE,
    )
    end = start + delimiter.start() if delimiter else len(text)
    requires_category = bool(
        delimiter is not None
        and re.fullmatch(r"\s+and\s+", delimiter.group(0), re.IGNORECASE)
    )
    return InstructionParts(
        text[:start] + text[end:],
        text[start:end].strip(),
        requires_category,
        False,
    )


def instruction_view(text: str) -> str:
    """Return the application-derived text used for privileged intent checks.

    Args:
        text: The text of the user turn.

    Returns:
        The text without the note content. Words inside a note must not
        trigger an intent check.
    """
    return parse_instruction(text).text


def negates_target(text: str, target: str) -> bool:
    """Return whether a negation cue governs this specific target phrase.

    Args:
        text: The instruction text.
        target: The word or slug that could be negated. Underscores count as spaces.

    Returns:
        True when a negation comes a few words before the target in the same
        clause.
    """
    target_text = normalize_text(target.replace("_", " ")).strip()
    if not target_text:
        return False
    # Keep the scope local to a clause: a negation followed by at most a few
    # words and the requested target. This avoids treating note payload text
    # or a negation in a separate clause as a denied mutation.
    for clause in re.split(r"[,.;:!?\n]", text):
        normalized_clause = normalize_text(clause)
        if re.search(
            rf"{_NEGATION_CUE.pattern}(?:\s+\w+){{0,7}}\s+"
            rf"{re.escape(target_text)}(?!\w)",
            normalized_clause,
            re.IGNORECASE,
        ):
            return True
    return False


def preserves_target(text: str, target: str) -> bool:
    """Return whether a clause asks to keep this target as it is.

    Args:
        text: The instruction text.
        target: A regex alternation of target words, such as "note|memo".

    Returns:
        True when one clause asks to keep, leave, preserve or retain the
        target.
    """
    return any(
        re.search(
            rf"\b(?:keep|leave|preserve|retain)\s+"
            rf"(?:(?:the|this|its|my|current|existing|old)\s+){{0,2}}(?:{target})"
            r"(?:\s+(?:unchanged|as (?:it )?is|(?:the )?same|alone|intact|as before)"
            r"\b|$)",
            normalize_text(clause),
        )
        for clause in re.split(r"[,.;:!?\n]", text)
    )


def evidence_is_current(user_text: str, evidence: str) -> bool:
    """Require the model's evidence to be an exact span of this user turn.

    Args:
        user_text: The text of the current user turn.
        evidence: The quote that the model gives as its reason.

    Returns:
        True when the evidence is not empty and occurs in the user text. The
        match ignores case.
    """
    cleaned = evidence.strip()
    return bool(cleaned) and cleaned.casefold() in user_text.casefold()


def mentions_category(text: str, category_slug: str) -> bool:
    """Tell if the text names a category in whole words.

    Args:
        text: The text to search.
        category_slug: The category slug. Underscores count as spaces.

    Returns:
        True when the words of the slug occur in the text. The match ignores
        case.
    """
    words = normalize_text(category_slug.replace("_", " ")).strip().casefold()
    normalized = normalize_text(text).casefold()
    if not words:
        return False
    return bool(re.search(rf"(?<!\w){re.escape(words)}(?!\w)", normalized))


def merchant_rule_is_explicit(
    user_text: str,
    evidence: str,
    category_slug: str,
) -> bool:
    """Authorize a durable rule only from a current-turn durable cue.

    Args:
        user_text: The text of the current user turn.
        evidence: The quote that the model gives as its reason.
        category_slug: The category that the rule would assign.

    Returns:
        True when the user text and the evidence each have a clause that asks
        for a lasting rule and names the category, and no clause denies it.
    """
    # An explicit denial vetoes any positive durable cue in another clause.
    if any(
        negates_target(text, target)
        for text in (user_text, evidence)
        for target in ("rule", "permanent")
    ):
        return False
    if not evidence_is_current(user_text, evidence):
        return False

    def clause_authorizes(clause: str) -> bool:
        """Tell if one clause asks for a lasting rule for the category.

        Args:
            clause: One clause of the text.

        Returns:
            True when the clause has a lasting-rule cue and the category, and
            negates neither.
        """
        cue = _DURABLE_RULE_CUE.search(clause)
        return bool(
            cue
            and mentions_category(clause, category_slug)
            and not negates_target(clause, category_slug)
            and not negates_target(clause, cue.group(0))
        )

    # Check both strings. Evidence may be an exact positive-looking substring
    # that omits a governing negation from the surrounding user clause.
    return all(
        any(clause_authorizes(clause) for clause in re.split(r"[,.;:!?\n]", text))
        for text in (user_text, evidence)
    )


def is_assistant_write_request(user_text: str) -> bool:
    """Return whether the turn plainly asks to change a receivable or a person,
    or to create a category, such as "create a laundry category".

    A question, a read request, or a turn that forbids changes does not ask.
    A turn that negates the action, such as "don't settle", does not ask.

    Args:
        user_text: The current user message.

    Returns:
        True when the message names a receivable action and nothing in it
        asks a question, reads, forbids changes, or negates that action.
    """
    cues = [cue.group(0) for cue in _ASSISTANT_WRITE_CUE.finditer(user_text)]
    return (
        bool(cues)
        and not any(negates_target(user_text, cue) for cue in cues)
        and not user_text.rstrip().endswith("?")
        and not has_non_mutating_intent(user_text)
        and not has_global_no_change(user_text)
    )


def intent_signals(user_text: str) -> IntentSignals:
    """Find the fixed signals that pick the tool packs of a turn.

    A signal only adds a pack, so a false signal costs prompt size and never
    allows a write. The write checks stay the same.

    Args:
        user_text: One user message.

    Returns:
        The signals in the message.
    """
    return IntentSignals(
        edit=is_assistant_write_request(user_text) or bool(_EDIT_CUE.search(user_text)),
        receivables=bool(_RECEIVABLE_CUE.search(user_text)),
        reports=bool(_REPORT_CUE.search(user_text)),
        categories=bool(_NEW_CATEGORY_CUE.search(user_text)),
    )


def is_direct_affirmative(user_text: str) -> bool:
    """Recognize a terse reply to an application-authored confirmation.

    Args:
        user_text: The reply of the user.

    Returns:
        True when the whole reply is a short confirmation, such as a yes.
    """
    return bool(_AFFIRMATIVE.fullmatch(user_text.strip()))


def is_generic_counterparty(counterparty: str | None) -> bool:
    """Return whether a counterparty names nobody, such as a bare "UPI TRANSFER".

    Args:
        counterparty: The stored counterparty of a row.

    Returns:
        True when it is too short, has no letters, has only generic bank
        words, or carries a long reference number.
    """
    pattern = normalize_text(counterparty or "").strip()
    meaningful_tokens = [
        token
        for token in pattern.split()
        if token not in _GENERIC_PATTERNS
        and any(character.isalpha() for character in token)
    ]
    return (
        len(pattern) < 4
        or not any(character.isalpha() for character in pattern)
        or not meaningful_tokens
        or bool(_REFERENCE_DIGITS.search(pattern))
    )


def derive_merchant_pattern(counterparty: str | None) -> str:
    """Derive and validate the V1 rule pattern from trusted transaction data.

    Args:
        counterparty: The counterparty of the transaction, or None.

    Returns:
        The normalized counterparty, used as the rule pattern.

    Raises:
        ValueError: The counterparty is too generic to identify a merchant.
    """
    if is_generic_counterparty(counterparty):
        raise ValueError("Transaction counterparty is too generic for a merchant rule")
    return normalize_text(counterparty or "").strip()
