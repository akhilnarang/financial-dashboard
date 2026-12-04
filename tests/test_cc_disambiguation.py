"""Tests for amount-based CC payment disambiguation.

Covers the public API of financial_dashboard.services.cc_disambiguation.
"""

import re
from decimal import Decimal

import pytest
from bank_email_parser.parsers import PARSERS as EMAIL_PARSERS
from bank_sms_parser.parsers import PARSERS as SMS_PARSERS
from sqlalchemy.ext.asyncio import AsyncSession

from financial_dashboard.db import (
    Account,
    PaymentStatus,
    StatementUpload,
    Transaction,
)
from financial_dashboard.services.cc_disambiguation import (
    is_cc_payment_received_email,
    resolve_cc_payment_account,
    should_auto_reconcile_statement,
)
from financial_dashboard.services.linker import expected_account_type

# Types whose name has no '_cc_', '_account_' or '_dc_' marker. The linker
# links them by mask, or by the bank-only fallback without a type filter.
UNMARKED_ACCOUNT_KIND_TYPES = frozenset(
    {
        "au_foreign_remittance_notice",
        "au_remittance_request_notice",
        "axis_neft_alert",
        "bom_neft_credit_alert",
        "bom_upi_debit_alert",
        "equitas_service_info_stub",
        "hdfc_card_debit_alert",
        "hdfc_cheque_clearing",
        "hdfc_imps_alert",
        "hdfc_reversal_alert",
        "hdfc_rupay_upi_debit",
        "hdfc_upi_alert",
        "icici_bank_transfer_alert",
        "icici_fund_transfer_alert",
        "icici_net_banking_alert",
        "idfc_asba_notice_stub",
        "jupiter_statement",
        "jupiter_upi_debit_alert",
        "kotak811_transaction",
        "kotak_card_refund",
        "kotak_card_transaction",
        "kotak_digital_transaction",
        "kotak_imps_credit",
        "kotak_nach_debit",
        "kotak_neft_credit",
        "kotak_upi_credit",
        "kotak_upi_payment",
        "kotak_upi_reversal",
        "onecard_debit_alert",
        "revolut_debit_alert",
        "revolut_pocket_topup",
        "revolut_upi_credit_alert",
        "sbi_payment_ack",
        "slice_service_info_stub",
        "slice_transaction_alert",
        "slice_transfer_alert",
        "uboi_debit_alert",
        "yesbank_service_info_stub",
    }
)
# Names that say "pay" or "bill" but are not a card bill payment credit.
NOT_CARD_BILL_PAYMENT_TYPES = frozenset(
    {
        "equitas_cc_payment_confirmation_alert",
        "equitas_cc_payment_due_stub",
        "hdfc_cc_smartpay_bbps_alert",
        "hdfc_rupay_upi_debit",
        "icici_account_credit_from_payer_alert",
        "kotak_cc_bill_paid",
        "kotak_upi_payment",
        "sbi_cc_payment_provisional_alert",
    }
)
# Card bill payment credits whose name does not say "pay" or "bill".
UNNAMED_CARD_BILL_PAYMENT_TYPES = frozenset(
    {"hsbc_cc_credit_alert", "idfc_cc_credit_alert"}
)


def _stmt(
    *,
    account_id: int,
    total: str,
    due_date: str = "20/05/2026",
    status: PaymentStatus | None = PaymentStatus.UNPAID,
    paid: Decimal | None = None,
) -> StatementUpload:
    return StatementUpload(
        account_id=account_id,
        bank="indusind",
        filename="x.pdf",
        file_path="/tmp/x.pdf",
        status="imported",
        due_date=due_date,
        total_amount_due=total,
        payment_status=status,
        payment_paid_amount=paid,
    )


async def _seed_three_indusind_ccs(session: AsyncSession) -> tuple[int, int, int]:
    a1 = Account(bank="indusind", type="credit_card", label="IndusInd A", active=True)
    a2 = Account(bank="indusind", type="credit_card", label="IndusInd B", active=True)
    a3 = Account(bank="indusind", type="credit_card", label="IndusInd C", active=True)
    session.add_all([a1, a2, a3])
    await session.flush()
    return a1.id, a2.id, a3.id


# ---------- payment gates ----------


def _bare_txn(**kwargs) -> Transaction:
    return Transaction(
        bank="indusind",
        email_type=kwargs.pop("email_type", "indusind_cc_payment_alert"),
        direction=kwargs.pop("direction", "credit"),
        amount=kwargs.pop("amount", Decimal("133")),
        currency="INR",
        account_id=kwargs.pop("account_id", 7),
    )


def test_payment_gates_accept_linked_bill_payment_credits_only():
    """Each suffix names a real parser shape. A refund or reversal is a
    credit but not a bill payment: it must not mark a statement paid."""
    for email_type in (
        "indusind_cc_payment_alert",
        "icici_cc_upi_payment_alert",
        "hsbc_cc_credit_alert",
        "kotak_cc_payment",
        "axis_cc_payment_received_alert",
        "slice_cc_bill_paid_alert",
        "slice_cc_repayment_received_alert",
        "sbi_payment_ack",
    ):
        assert is_cc_payment_received_email(email_type) is True, email_type
    for email_type in (
        "icici_cc_reversal",
        "hdfc_cc_refund_alert",
        "kotak_cc_bill_paid",
        "icici_cc_transaction_alert",
        None,
        "",
    ):
        assert is_cc_payment_received_email(email_type) is False, email_type
    assert should_auto_reconcile_statement(_bare_txn()) is True
    assert should_auto_reconcile_statement(_bare_txn(direction="debit")) is False
    assert should_auto_reconcile_statement(_bare_txn(account_id=None)) is False


def test_every_parser_email_type_is_classified():
    """Every email_type in the SMS and email parser registries gets an
    account kind and a card bill payment answer. A new type fails here until
    it is classified or listed above."""
    email_types = {
        parser.email_type
        for registry in (SMS_PARSERS, EMAIL_PARSERS)
        for bank_parser in registry.values()
        for parser in bank_parser.parsers
    }
    allow_listed = (
        UNMARKED_ACCOUNT_KIND_TYPES
        | NOT_CARD_BILL_PAYMENT_TYPES
        | UNNAMED_CARD_BILL_PAYMENT_TYPES
    )
    assert sorted(allow_listed - email_types) == []
    assert (
        sorted(
            t
            for t in email_types - UNMARKED_ACCOUNT_KIND_TYPES
            if expected_account_type(t) is None
        )
        == []
    )
    named_payments = {t for t in email_types if re.search(r"pay|bill|_ack$", t)}
    assert {t for t in email_types if is_cc_payment_received_email(t)} == (
        named_payments - NOT_CARD_BILL_PAYMENT_TYPES
    ) | UNNAMED_CARD_BILL_PAYMENT_TYPES


# ---------- resolve: total-due match ----------


@pytest.mark.anyio
async def test_multiple_matches_returns_none(session):
    """Two open statements share the same total — refuse to guess."""
    a, b, c = await _seed_three_indusind_ccs(session)
    session.add_all(
        [
            _stmt(account_id=a, total="133.00"),
            _stmt(account_id=b, total="133.00"),
            _stmt(account_id=c, total="500.00"),
        ]
    )
    await session.flush()
    t = await _txn(session, amount=Decimal("133"))
    out = await resolve_cc_payment_account(session, t)
    assert t.account_id is None
    assert out is not None
    assert set(out["candidate_account_ids"]) == {a, b, c}


@pytest.mark.anyio
async def test_paid_and_undated_statements_are_excluded(session):
    """A PAID statement, one with no due_date and one on another bank are
    not candidates, even when their totals match the payment."""
    a, b, c = await _seed_three_indusind_ccs(session)
    other = Account(bank="hdfc", type="credit_card", label="HDFC", active=True)
    session.add(other)
    await session.flush()
    session.add_all(
        [
            _stmt(account_id=a, total="133.00", status=PaymentStatus.PAID),
            _stmt(account_id=b, total="133.00", due_date=None),
            _stmt(account_id=c, total="133.00"),
            _stmt(account_id=other.id, total="133.00"),
        ]
    )
    await session.flush()
    t = await _txn(session, amount=Decimal("133"))
    assert await resolve_cc_payment_account(session, t) is None
    assert t.account_id == c


@pytest.mark.anyio
async def test_only_latest_cycle_per_account_is_considered(session):
    """An older cycle whose total matches must NOT win when a newer
    cycle on the same account is already on file with a different
    total — matches the rule in check_payment_received."""
    a, b, c = await _seed_three_indusind_ccs(session)
    session.add_all(
        [
            # Account a: older cycle matches, but newer cycle is different.
            _stmt(account_id=a, total="133.00", due_date="20/04/2026"),
            _stmt(account_id=a, total="999.00", due_date="20/05/2026"),
            # Account b: latest cycle matches.
            _stmt(account_id=b, total="133.00", due_date="20/05/2026"),
            # Account c: an unparseable total is skipped, not an error.
            _stmt(account_id=c, total="₹133.00"),
        ]
    )
    await session.flush()
    t = await _txn(session, amount=Decimal("133"))
    assert await resolve_cc_payment_account(session, t) is None
    assert t.account_id == b


# ---------- resolve_cc_payment_account ----------


async def _txn(
    session: AsyncSession,
    *,
    bank: str = "indusind",
    email_type: str = "indusind_cc_payment_alert",
    direction: str = "credit",
    amount: Decimal | None = Decimal("133"),
    account_id: int | None = None,
) -> Transaction:
    t = Transaction(
        bank=bank,
        email_type=email_type,
        direction=direction,
        amount=amount,
        currency="INR",
        account_id=account_id,
    )
    session.add(t)
    await session.flush()
    return t


@pytest.mark.anyio
async def test_resolver_ignores_rows_that_are_not_maskless_payments(session):
    """Linked, debit, non-payment and zero-amount rows are left untouched.
    Three CCs are on file, so a row that passes the gate gets a prompt."""
    await _seed_three_indusind_ccs(session)
    rows = [
        (_bare_txn(account_id=42), 42),
        (_bare_txn(account_id=None, direction="debit"), None),
        (_bare_txn(account_id=None, email_type="icici_cc_transaction_alert"), None),
        (_bare_txn(account_id=None, amount=Decimal("0")), None),
    ]
    for t, expected_account in rows:
        assert await resolve_cc_payment_account(session, t) is None
        assert t.account_id == expected_account


@pytest.mark.anyio
async def test_resolver_auto_resolves_when_single_candidate(session):
    """No CC for the bank → no-op. A single CC → auto-resolve account_id.
    The account bank matches the parser slug in any case."""
    t = await _txn(session)
    assert await resolve_cc_payment_account(session, t) is None
    assert t.account_id is None

    only = Account(bank="IndusInd", type="credit_card", label="solo", active=True)
    session.add(only)
    await session.flush()
    out = await resolve_cc_payment_account(session, t)
    assert out is None
    assert t.account_id == only.id


@pytest.mark.anyio
async def test_resolver_amount_match_auto_resolves(session):
    """Multi-CC bank, one matching open statement → auto-resolve to it."""
    a, b, c = await _seed_three_indusind_ccs(session)
    session.add_all(
        [
            _stmt(account_id=a, total="1,616.00"),
            _stmt(account_id=b, total="133.00"),  # match
            _stmt(account_id=c, total="4,661.00"),
        ]
    )
    await session.flush()
    t = await _txn(session, amount=Decimal("133"))
    out = await resolve_cc_payment_account(session, t)
    assert out is None
    assert t.account_id == b


@pytest.mark.anyio
async def test_resolver_returns_prompt_payload_when_no_amount_match(session):
    """Multi-CC, no amount match → prompt payload, account_id stays None."""
    a, b, c = await _seed_three_indusind_ccs(session)
    session.add_all(
        [
            _stmt(account_id=a, total="1,616.00"),
            _stmt(account_id=b, total="500.00"),
            _stmt(account_id=c, total="4,661.00"),
        ]
    )
    await session.flush()
    t = await _txn(session, amount=Decimal("133"))
    out = await resolve_cc_payment_account(session, t)
    assert t.account_id is None
    assert out is not None
    assert out["txn_id"] == t.id
    assert out["bank"] == "indusind"
    assert out["amount"] == Decimal("133")
    assert set(out["candidate_account_ids"]) == {a, b, c}
    assert set(out["candidate_labels"].keys()) == {a, b, c}


# ---------- resolve: outstanding-match fallback ----------


@pytest.mark.anyio
async def test_resolver_outstanding_match_both_outstanding_same(session):
    """Two cards have identical outstanding and neither matches total_due
    exactly. The resolver must fall through to the prompt."""
    a, b, c = await _seed_three_indusind_ccs(session)
    session.add_all(
        [
            _stmt(
                account_id=a,
                total="2,300.00",
                status=PaymentStatus.PARTIALLY_PAID,
                paid=Decimal("600"),
            ),
            _stmt(
                account_id=b,
                total="3,400.00",
                status=PaymentStatus.PARTIALLY_PAID,
                paid=Decimal("1700"),
            ),
            _stmt(account_id=c, total="0.00", status=PaymentStatus.PAID),
        ]
    )
    await session.flush()
    t = await _txn(session, amount=Decimal("1700"))
    out = await resolve_cc_payment_account(session, t)
    assert t.account_id is None
    assert out is not None


# ---------- resolve: no sole-outstanding guess ----------


@pytest.mark.anyio
async def test_resolver_does_not_guess_sole_outstanding_card(session):
    """Only one card has a statement balance, but the payment does not match
    it exactly. The payment can clear unbilled spend on a paid card, so the
    resolver must prompt, not guess the card with the balance."""
    a, b, c = await _seed_three_indusind_ccs(session)
    session.add_all(
        [
            _stmt(
                account_id=a,
                total="8,347.00",
                status=PaymentStatus.PARTIALLY_PAID,
                paid=Decimal("1347"),
            ),
            _stmt(
                account_id=b,
                total="512.00",
                status=PaymentStatus.PAID,
                paid=Decimal("512"),
            ),
            _stmt(
                account_id=c, total="0.00", status=PaymentStatus.PAID, paid=Decimal("0")
            ),
        ]
    )
    await session.flush()
    t = await _txn(session, amount=Decimal("4000"))
    out = await resolve_cc_payment_account(session, t)
    assert t.account_id is None
    assert out is not None


@pytest.mark.anyio
async def test_resolver_outstanding_match_skips_untracked(session):
    """An untracked candidate (payment_status=None) blocks the
    outstanding-match tier. The resolver must fall through to the prompt."""
    a, b, c = await _seed_three_indusind_ccs(session)
    session.add_all(
        [
            _stmt(
                account_id=a,
                total="6,200.00",
                status=PaymentStatus.PARTIALLY_PAID,
                paid=Decimal("2200"),
            ),
            _stmt(account_id=b, total="819.00", status=None),
            _stmt(
                account_id=c, total="0.00", status=PaymentStatus.PAID, paid=Decimal("0")
            ),
        ]
    )
    await session.flush()
    t = await _txn(session, amount=Decimal("4000"))
    out = await resolve_cc_payment_account(session, t)
    assert t.account_id is None
    assert out is not None


# ---------- resolve: missing-statement guard ----------


@pytest.mark.anyio
async def test_resolver_outstanding_skips_when_candidate_has_no_statement(session):
    """A candidate with no statement makes outstanding-based tiers
    unreliable. The resolver must fall through to the prompt."""
    a, b, c = await _seed_three_indusind_ccs(session)
    session.add_all(
        [
            _stmt(
                account_id=a,
                total="9,400.00",
                status=PaymentStatus.PARTIALLY_PAID,
                paid=Decimal("4400"),
            ),
            _stmt(
                account_id=b,
                total="512.00",
                status=PaymentStatus.PAID,
                paid=Decimal("512"),
            ),
        ]
    )
    await session.flush()
    t = await _txn(session, amount=Decimal("5000"))
    out = await resolve_cc_payment_account(session, t)
    assert t.account_id is None
    assert out is not None
