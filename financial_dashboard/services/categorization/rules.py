"""Deterministic, high-confidence categorization rules (run before the LLM).

Structural rules live here in code; merchant→category mappings live in the
DB-backed merchant_rules table and are loaded into memory at startup.
"""

from typing import NamedTuple

from financial_dashboard.services.categorization.normalize import (
    normalize_counterparty,
    normalize_text,
)
from financial_dashboard.services.categorization.merchant_rules import (
    MerchantPattern,
    get_merchant_rules,
)
from financial_dashboard.services.categorization.polarity import (
    is_expense_slug,
    is_income_slug,
)
from financial_dashboard.services.categorization.slugs import (
    CREDIT_CARD_ACCOUNT_TYPE,
    CREDIT_CARD_PAYMENT_SLUG,
    FAMILY_SLUG,
    REFUND_SLUG,
)
from financial_dashboard.services.settings import (
    get_family_payer_tokens,
    get_self_identifier_tokens,
)

RULESET_VERSION = "rules-v1"


class RuleConfig(NamedTuple):
    self_name_tokens: tuple[str, ...]
    merchant_rules: tuple[MerchantPattern, ...]
    family_payer_tokens: tuple[str, ...] = ()


class RuleResult(NamedTuple):
    slug: str
    confidence: float


def is_fd_counterparty(counterparty: str | None, bank: str | None) -> bool:
    """True when the counterparty is the parser's "<Bank> FD" fixed-deposit label.

    The label is the row's own bank name plus " FD" (an ``idfc`` row is labeled
    "IDFC FD"), so it is derived from the bank — no hardcoded list, and it
    self-extends to any bank whose parser emits the label. It is also stricter
    than a " FD" suffix test: an unrelated "ACME FD" never matches, because it is
    not "<this row's bank> FD".

    Args:
        counterparty: The counterparty of the row, or None.
        bank: The bank of the row, or None.

    Returns:
        True when the counterparty equals the bank name plus " FD". The match
        ignores case.
    """
    bank_norm = (bank or "").strip().lower()
    if not bank_norm:
        return False
    return (counterparty or "").strip().lower() == f"{bank_norm} fd"


# Narration evidence for the two things that can credit a credit card. Matched as
# whole tokens (not bare substrings) so e.g. "cc payment" cannot fire on an
# unrelated "...acc payment..." run of characters.
CARD_BILL_PAYMENT_MARKERS: tuple[str, ...] = (
    "cc payment",
    "credit card payment",
    "card payment",
    "bill payment",
    "bill repayment",
    "bppy",
    "bbps pmt",
    "payment received",
)
CARD_REFUND_MARKERS: tuple[str, ...] = (
    "refund",
    "refunded",
    "reversal",
    "reversed",
    "chargeback",
    "cancellation",
)

# Narration evidence for a credit that reverses a previously-debited fee. A
# real fee reversal nets against the fee it reversed, so it belongs on the
# ``fees_charges`` line as a contra-credit rather than on ``refund`` /
# ``repayment``. This is the one explicit, evidence-gated path that lets a
# credit ``fees_charges`` through: the polarity guard still flips a credit
# ``fees_charges`` (LLM output, no evidence) to ``repayment`` / a card bill,
# so ordinary contra-credit slugs stay guarded. Whole-token matched like the
# card markers, so a generic "...fees..." run of characters cannot fire it.
FEE_REVERSAL_MARKERS: tuple[str, ...] = (
    "fee reversal",
    "fee reversed",
    "fee refund",
    "fee waived",
    "fees reversed",
    "fees refund",
    "fees waived",
    "annual fee reversal",
    "annual fee reversed",
    "annual fee refund",
    "annual charges reversal",
    "annual charges reversed",
    "joining fee reversal",
    "joining fee reversed",
    "card fee reversal",
    "card fee reversed",
    "late fee reversal",
    "late fee reversed",
    "finance charges reversal",
    "finance charges reversed",
)


# Narration evidence for a share or fund dividend. Banks write the payout as
# "<COMPANY> FINAL DIV 25 26" or "<FUND> DIV 2025 26". Whole-token matched, so
# "div" cannot fire inside "individual" or a merchant name.
DIVIDEND_MARKERS: tuple[str, ...] = (
    "dividend",
    "div",
    "divd",
)


def has_marker(text_norm: str, markers: tuple[str, ...]) -> bool:
    """Say whether a whole-word marker occurs in normalized text.

    Args:
        text_norm: Text already passed through ``normalize_text``.
        markers: Lowercase markers, words separated by single spaces.

    Returns:
        True when a marker occurs with word boundaries on both sides.
    """
    padded = f" {text_norm} "
    return any(f" {marker} " in padded for marker in markers)


def default_rule_config() -> RuleConfig:
    """Build the rule configuration that needs no settings.

    Returns:
        A configuration with the word "self" as the only self-name token and
        no merchant rules.
    """
    return RuleConfig(
        self_name_tokens=("self",),
        merchant_rules=(),
    )


def load_rule_config() -> RuleConfig:
    """Build the rule configuration from the settings and the merchant-rule cache.

    Returns:
        The default configuration plus the self-identifier tokens, the cached
        merchant rules and the family payer tokens of the user.
    """
    # Drop tokens shorter than 3 chars: substring-matched against the normalized
    # counterparty, a 1-2 char token would false-positive on many merchants.
    extra = [t for t in get_self_identifier_tokens() if len(t) >= 3]
    base = default_rule_config()
    tokens = tuple(dict.fromkeys((*base.self_name_tokens, *(t.lower() for t in extra))))
    return base._replace(
        self_name_tokens=tokens,
        merchant_rules=get_merchant_rules(),
        family_payer_tokens=tuple(
            t.lower() for t in get_family_payer_tokens() if len(t) >= 3
        ),
    )


def match_rules(fields: dict, config: RuleConfig) -> RuleResult | None:
    """Categorize one transaction with the fixed rules.

    The first rule that matches wins, so the order of the rules is part of the
    behavior.

    Args:
        fields: The fields of the transaction, such as counterparty, narration,
            channel, direction, bank and account type.
        config: The name tokens and merchant rules to match against.

    Returns:
        The category and its confidence, or None when no rule matches.
    """
    text_norm = normalize_text(
        " ".join(
            filter(None, (fields.get("counterparty"), fields.get("raw_description")))
        )
    )
    cp_norm = normalize_counterparty(fields.get("counterparty"))
    channel = (fields.get("channel") or "").lower()
    direction = (fields.get("direction") or "").lower()
    email_type = (fields.get("email_type") or "").lower()

    # A credit on a family card can also be a bill payment, so only a refund
    # or a cashback goes with the family spend.
    if fields.get("family_card") and (
        direction == "debit"
        or "cc_refund" in email_type
        or "cc_reversal" in email_type
        or has_marker(text_norm, (*CARD_REFUND_MARKERS, "cashback"))
    ):
        return RuleResult(FAMILY_SLUG, 1.0)

    # Fixed-deposit legs. The statement/SMS parser labels the counterparty
    # "<Bank> FD" for an FD booking or maturity. A debit is money INTO the
    # deposit (a contribution); a credit is the matured principal returning.
    # This runs ABOVE the interest shortcut: a maturity credit carries the
    # "interest" channel, but the whole row is a redemption, not income.
    if is_fd_counterparty(fields.get("counterparty"), fields.get("bank")):
        if direction == "credit":
            return RuleResult("investment_redemption", 0.95)
        return RuleResult("investment", 0.95)

    # A "spent on ... credit card" alert is a SPEND (purchase), never a payment
    # toward a card bill — guard so cc-payment merchant rules don't mislabel it.
    is_cc_spend = "spent on" in text_norm and "credit card" in text_norm

    # Interest EARNED is a credit. A debit on the interest channel is interest
    # PAID (a cost) — let it fall through to the spend side, not income.
    if channel == "interest" and direction != "debit":
        return RuleResult("interest", 1.0)

    # Structural email_type signals: parsers tag card payoffs/refunds even when
    # there's no counterparty/narration. Spend alerts lack these tokens (so are
    # excluded); generic cc_credit is ambiguous and left to the rules/LLM below.
    if "cc_refund" in email_type or email_type.endswith("refund_screenshot"):
        return RuleResult(REFUND_SLUG, 0.9)
    if "cc_payment" in email_type or "cc_bill_paid" in email_type:
        return RuleResult("credit_card_payment", 0.95)

    # Fee reversal: a credit reversing a previously-debited fee nets against the
    # fee it reversed, so it belongs on the fees_charges line as a contra-credit
    # (the cashflow report's expense bucket reads it as a negative contra). This
    # is the explicit, evidence-gated path the polarity guard deliberately does
    # NOT take: a credit fees_charges is directionally impossible for the LLM
    # (which has no evidence to offer), so the guard still flips a no-evidence
    # credit fees_charges to 'repayment' / a card bill. Direction-gated to
    # credit because the markers themselves describe a credit event.
    if direction == "credit" and has_marker(text_norm, FEE_REVERSAL_MARKERS):
        return RuleResult("fees_charges", 0.9)

    # A credit on a credit card is money returning TO the card — the account
    # holds what you owe, so it cannot receive inbound income. Only two things
    # produce one: a merchant reversing a charge, or a payment against the bill.
    # Decide on narration evidence here, ahead of the merchant rules, so a bill
    # payment routed through a merchant-looking rail is still read as a payment.
    is_card_credit = (
        direction == "credit" and fields.get("account_type") == CREDIT_CARD_ACCOUNT_TYPE
    )
    if is_card_credit:
        # An SMS has no narration, so its message type is the evidence.
        if "cc_reversal" in email_type or has_marker(text_norm, CARD_REFUND_MARKERS):
            return RuleResult(REFUND_SLUG, 0.9)
        # A leading "Payment/..." is the bank's own label for a card bill payment.
        if has_marker(text_norm, CARD_BILL_PAYMENT_MARKERS) or text_norm.startswith(
            "payment "
        ):
            return RuleResult(CREDIT_CARD_PAYMENT_SLUG, 0.95)

    # A dividend is income from a holding. It is never a person paying you
    # back, so decide it before the merchant rules and the credit fallback. Not
    # on a card: a card cannot receive a dividend, and the card block above
    # owns card credits.
    if (
        direction == "credit"
        and not is_card_credit
        and has_marker(text_norm, DIVIDEND_MARKERS)
    ):
        return RuleResult("other_income", 0.9)

    # Merchant/type rules run BEFORE the self-by-counterparty rule: a specific
    # narration signal (e.g. "CASHBACK FOR BILLPAY", a CRED payment) must win
    # over a weak "Self"/own-name counterparty label (common in bank statements).
    for pattern, category in config.merchant_rules:
        if is_cc_spend and category == "credit_card_payment":
            continue
        # Polarity guard: a spend-merchant rule must not fire on a CREDIT (a
        # refund at that merchant), nor an income rule on a DEBIT. Let those
        # fall through to the LLM/fallback (e.g. a credit at a dining merchant →
        # refund, not dining). Neutral categories (credit_card_payment,
        # investment) are unaffected and apply either direction.
        if direction == "credit" and is_expense_slug(category):
            continue
        if direction == "debit" and is_income_slug(category):
            continue
        if pattern in text_norm:
            # Investing is an outflow (debit). A CREDIT at an investment
            # merchant is money coming back — a redemption/payout/dividend.
            if category == "investment" and direction == "credit":
                return RuleResult("investment_redemption", 0.9)
            return RuleResult(category, 0.9)

    # An ACH credit is a NACH bulk payout, and on this ledger every one is a
    # share dividend paid to the stockholder. The payer is the listed company,
    # so "AXIS BANK LIMITED" here is the company that pays the dividend, not a
    # bank moving money. Runs after the merchant rules so a narration-backed
    # rule (a tax refund, an employer) still wins. Matches the parser channel,
    # or the HDFC "ACH C-" narration when the channel is missing.
    if (
        direction == "credit"
        and not is_card_credit
        and (channel == "ach_credit" or text_norm.startswith("ach c "))
    ):
        return RuleResult("other_income", 0.9)

    # Self-transfer by counterparty token — only after no merchant/type rule hit.
    if any(
        tok and tok in cp_norm
        for tok in (normalize_counterparty(t) for t in config.self_name_tokens)
    ):
        return RuleResult("self_transfer", 0.9)

    # A family member paying money into a bank account is family money. This
    # runs after the self check, because an own-account narration can carry a
    # parent's name. A debit to them can be a card bill they pay for you.
    if (
        direction == "credit"
        and not is_card_credit
        and any(
            tok and tok in cp_norm
            for tok in (normalize_counterparty(t) for t in config.family_payer_tokens)
        )
    ):
        return RuleResult(FAMILY_SLUG, 0.9)

    # No narration or merchant evidence, but the account still constrains the
    # answer: a card credit with nothing to go on is overwhelmingly a bill
    # payment, and letting it through would hand it to the credit fallback
    # ('repayment'), which counts as inbound money on a card that cannot receive
    # any. Lower confidence than the narration-backed rules above: it is a
    # structural default, not a positive identification.
    if is_card_credit:
        return RuleResult(CREDIT_CARD_PAYMENT_SLUG, 0.7)

    return None
