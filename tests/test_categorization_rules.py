from financial_dashboard.services import settings as settings_mod
from financial_dashboard.services.categorization.rules import (
    default_rule_config,
    load_rule_config,
    match_rules,
)

# Merchant rules are DATA (DB-backed), so these tests use synthetic stand-in
# patterns — one per category the behavioral cases need — rather than real
# merchant names. The engine logic under test is independent of which merchants
# happen to be seeded.
CFG = default_rule_config()._replace(
    self_name_tokens=("alex", "doe"),
    merchant_rules=(
        ("cardpay", "credit_card_payment"),
        ("payroll inc", "salary"),
        ("investco", "investment"),
    ),
)


def _f(cp=None, raw=None, channel=None, direction="debit", bank=None):
    return {
        "counterparty": cp,
        "raw_description": raw,
        "channel": channel,
        "direction": direction,
        "bank": bank,
    }


def test_card_payment_merchant_matches_across_fields():
    # The pattern matches the narration or a normalized UPI handle
    # ("cardpay.loans@upi" -> "cardpay loans upi").
    for cp, raw in (("UPI", "Paid Via CardPay"), ("cardpay.loans@upi", None)):
        r = match_rules(_f(cp=cp, raw=raw), CFG)
        assert r is not None and r.slug == "credit_card_payment", cp


def test_interest_channel_is_credit_only_and_fd_maturity_wins():
    r = match_rules(_f(channel="interest", direction="credit"), CFG)
    assert r is not None and r.slug == "interest"
    # A debit on the interest channel is interest PAID, not income.
    assert match_rules(_f(channel="interest", direction="debit"), CFG) is None
    # A maturity row carries the "interest" channel, but the whole credit is a
    # redemption. The FD rule must win over the interest shortcut.
    r = match_rules(
        _f(cp="IDFC FD", channel="interest", direction="credit", bank="idfc"), CFG
    )
    assert r is not None and r.slug == "investment_redemption"


def test_fd_label_is_derived_from_the_row_bank():
    # The label must be the row's OWN bank plus " FD".
    assert (
        match_rules(_f(cp="ICICI FD", direction="debit", bank="icici"), CFG).slug
        == "investment"
    )
    assert match_rules(_f(cp="IDFC FD", direction="debit", bank="slice"), CFG) is None


def test_email_type_card_alerts_with_blank_fields():
    # Card payoff/refund alerts have no counterparty or narration. The
    # email_type substring decides; the bank prefix is irrelevant.
    def f(et, direction="credit"):
        return {
            "counterparty": None,
            "raw_description": None,
            "email_type": et,
            "direction": direction,
        }

    assert match_rules(f("banka_cc_payment_alert"), CFG).slug == "credit_card_payment"
    assert (
        match_rules(f("bankb_cc_bill_paid", "debit"), CFG).slug == "credit_card_payment"
    )
    # A biller paid with the card is a purchase. The LLM categorises it.
    assert match_rules(f("bankc_cc_smartpay_bbps_alert", "debit"), CFG) is None
    assert match_rules(f("bankd_cc_refund_alert"), CFG).slug == "refund"
    # A card SPEND alert must NOT be treated as a payment.
    assert match_rules(f("banke_cc_transaction_alert", "debit"), CFG) is None


def test_investment_credit_is_redemption():
    assert match_rules(_f(cp="INVESTCO", direction="debit"), CFG).slug == "investment"
    assert (
        match_rules(_f(cp="INVESTCO", direction="credit"), CFG).slug
        == "investment_redemption"
    )


def test_merchant_rule_skips_refund_credit():
    # A spend-merchant rule (foodco->dining) must NOT fire on a credit (a refund
    # at that merchant); it falls through so the LLM/fallback can call it a refund.
    cfg = CFG._replace(merchant_rules=(("foodco", "dining"),))
    assert match_rules(_f(cp="WWW FOODCO", direction="debit"), cfg).slug == "dining"
    assert match_rules(_f(cp="WWW FOODCO", direction="credit"), cfg) is None


def test_merchant_type_beats_self_by_counterparty():
    # A specific narration signal beats a weak "Self" counterparty label.
    cfg = CFG._replace(
        self_name_tokens=("self",),
        merchant_rules=(("cashback", "cashback_rewards"),),
    )
    r = match_rules(_f(cp="Self", raw="CASHBACK FOR BILLPAY", direction="credit"), cfg)
    assert r is not None and r.slug == "cashback_rewards"


def test_load_rule_config_self_identifier_triggers_rule(monkeypatch):
    monkeypatch.setitem(
        settings_mod._cache, "categorization.self_identifiers", "alex, lee"
    )
    cfg = load_rule_config()
    for cp in ("ALEX SAVINGS ACCOUNT", "Self"):
        r = match_rules(_f(cp=cp, direction="credit"), cfg)
        assert r is not None and r.slug == "self_transfer", cp


def test_family_payer_credit_into_a_bank_account_is_family(monkeypatch):
    monkeypatch.setitem(settings_mod._cache, "categorization.self_identifiers", "alex")
    monkeypatch.setitem(
        settings_mod._cache, "categorization.family_payers", "lee, jo, pat smith"
    )
    cfg = load_rule_config()
    cases = [
        (_f(cp="PAT SMITH", direction="credit"), "family"),
        (_f(cp="LEE", direction="credit"), "family"),
        # An own account can carry a parent's name: the self check wins.
        (_f(cp="ALEX LEE", direction="credit"), "self_transfer"),
        # A debit to family can be a card bill they pay for you.
        (_f(cp="PAT SMITH", direction="debit"), None),
        # A token under three characters matches too much, so it is dropped.
        (_f(cp="JOHNSON", direction="credit"), None),
    ]
    for fields, slug in cases:
        r = match_rules(fields, cfg)
        assert (r.slug if r else None) == slug, fields["counterparty"]
    card = _f(cp="PAT SMITH", direction="credit") | {"account_type": "credit_card"}
    assert match_rules(card, cfg).slug == "credit_card_payment"


def test_dividend_is_a_whole_token_credit_off_card():
    r = match_rules(
        _f(raw="ACME HOTELS COMPANY LTD FINAL DIV 25 26", direction="credit"), CFG
    )
    assert r is not None and r.slug == "other_income"
    # "div" inside a word is not a dividend; a debit with the token is not one.
    assert match_rules(_f(raw="INDIVIDUAL STORE", direction="credit"), CFG) is None
    assert match_rules(_f(raw="ACME FINAL DIV 25 26", direction="debit"), CFG) is None
    fields = _f(raw="ACME FINAL DIV 25 26", direction="credit")
    fields["account_type"] = "credit_card"
    assert match_rules(fields, CFG).slug == "credit_card_payment"


def test_ach_credit_is_a_dividend_unless_a_merchant_rule_matches():
    # A listed bank as the payer is the company paying the dividend. The
    # "ACH C-" narration matches when the channel is missing.
    for channel in ("ach_credit", None):
        r = match_rules(
            _f(
                cp="ACH C- SOME BANK LIMITED-9573935",
                direction="credit",
                channel=channel,
            ),
            CFG,
        )
        assert r is not None and r.slug == "other_income", channel
    assert match_rules(_f(cp="ACH D- ACME LTD", channel="ach_debit"), CFG) is None
    r = match_rules(
        _f(cp="ACH C- PAYROLL INC-123", direction="credit", channel="ach_credit"), CFG
    )
    assert r is not None and r.slug == "salary"
