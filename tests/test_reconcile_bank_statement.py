"""Tests for ``reconcile_bank_statement``.

The reconciler matches statement rows against existing DB transactions in
two passes: deterministic ``(reference_number, direction)`` first, then a
reference-aware ``(date ±1, amount, direction)`` fallback. These tests
pin down the matching rules so the greedy-fallback regression — where an
earlier statement row consumed a DB row that a later row owned by ref —
cannot come back.

Reconciliation is a pure function over Pydantic stmt rows + a list of
DB-Transaction-like objects, so we use a lightweight stub instead of a
real DB.
"""

import datetime
from dataclasses import dataclass
from decimal import Decimal
from typing import Literal

import pytest

from bank_statement_parser.models import BankTransaction, ParsedBankStatement

from financial_dashboard.services.statements.bank import reconcile_bank_statement


@dataclass
class StubDbTxn:
    """Minimal stand-in for a DB ``Transaction`` row."""

    id: int
    transaction_date: datetime.date
    amount: Decimal
    direction: str
    reference_number: str | None = None
    counterparty: str | None = None
    raw_description: str | None = None
    channel: str | None = None
    balance: Decimal | None = None
    voided: bool = False
    source: str | None = None
    bank_statement_upload_id: int | None = None


def _stmt(
    transactions: list[BankTransaction],
    *,
    account_holder_name: str | None = None,
) -> ParsedBankStatement:
    return ParsedBankStatement(
        file="test.pdf",
        bank="kotak",
        transactions=transactions,
        account_holder_name=account_holder_name,
    )


def _txn(
    *,
    date: str,
    amount: str,
    direction: Literal["debit", "credit"],
    ref: str | None = None,
    narration: str = "",
    channel: str | None = None,
    balance: str | None = None,
) -> BankTransaction:
    return BankTransaction(
        date=date,
        narration=narration,
        amount=amount,
        transaction_type=direction,
        reference_number=ref,
        channel=channel,
        balance=balance,
    )


def test_incompatible_reference_row_does_not_demote_valid_winner():
    """A recycled reference with a different amount does not match. It blocks
    import but cannot win contention."""
    db_txn = StubDbTxn(
        id=5254,
        transaction_date=datetime.date(2026, 4, 14),
        amount=Decimal("1000.00"),
        direction="debit",
        reference_number="REF-REUSED",
    )
    parsed = _stmt(
        [
            _txn(
                date="14/04/2026",
                amount="1,000.00",
                direction="debit",
                ref="REF-REUSED",
                narration="VALID MERCHANT",
            ),
            _txn(
                date="14/04/2026",
                amount="2,000.00",
                direction="debit",
                ref="REF-REUSED",
                narration="DIFFERENT MERCHANT",
            ),
        ]
    )

    recon = reconcile_bank_statement(parsed, [db_txn], account_id=1)

    assert [entry["stmt_idx"] for entry in recon["matched"]] == [0]
    assert recon["matched"][0]["db_txn_id"] == db_txn.id
    assert [entry["stmt_idx"] for entry in recon["missing"]] == [1]
    assert recon["missing"][0]["ambiguous"] is True
    assert recon["missing"][0]["candidate_transaction_ids"] == [db_txn.id]


def test_reference_match_ignores_contradictory_known_balance():
    """An exact, non-null reference identifies the transaction even when the
    post-event balances disagree.

    An SMS-sourced row reports available balance while the statement reports
    book balance, so equal references with unequal balances is expected, not
    contradictory. ``uq_transactions_ref`` is unique on
    ``(bank, reference_number, direction)``, so one account holds at most one
    row per reference bucket — balance has nothing to arbitrate.
    """
    db_txn = StubDbTxn(
        id=5255,
        transaction_date=datetime.date(2026, 4, 14),
        amount=Decimal("2000.00"),
        direction="debit",
        reference_number="REF-BALANCE",
        balance=Decimal("5000.00"),
    )
    parsed = _stmt(
        [
            _txn(
                date="14/04/2026",
                amount="2,000.00",
                direction="debit",
                ref="REF-BALANCE",
                balance="4,000.00",
            )
        ]
    )

    recon = reconcile_bank_statement(parsed, [db_txn], account_id=1)

    assert [entry["db_txn_id"] for entry in recon["matched"]] == [db_txn.id]
    assert recon["missing"] == []


def test_fuzzy_path_matches_despite_balance_disagreement():
    """An alert balance never vetoes a statement match.

    The alert reports the available balance, which excludes funds held for an
    IPO. The statement prints the book balance. Rows that differ only by
    balance are one event, so nothing is imported. The matched entry keeps
    both balances for the tally note.
    """
    db_txn = StubDbTxn(
        id=13,
        transaction_date=datetime.date(2026, 4, 14),
        amount=Decimal("500.00"),
        direction="debit",
        reference_number=None,
        balance=Decimal("9999.00"),
    )
    parsed = _stmt(
        [
            _txn(
                date="14/04/2026",
                amount="500.00",
                direction="debit",
                ref="REF-Z",
                balance="1,111.00",
            )
        ]
    )

    recon = reconcile_bank_statement(parsed, [db_txn], account_id=1)

    assert [entry["db_txn_id"] for entry in recon["matched"]] == [db_txn.id]
    assert recon["matched"][0]["db_balance"] == "9999.00"
    assert recon["missing"] == []


def test_ref_match_takes_priority_over_date_fallback():
    """Regression: a statement row whose ref doesn't appear in the DB must
    not greedily consume (via date+amount fallback) a DB row that a
    later statement row owns by reference.

    Setup mirrors the production failure: db_txn 5257 (14 Apr, ₹2000,
    debit, ref X) plus a statement with two debit ₹2000 rows — first on
    13 Apr with a different ref Y not in the DB, second on 14 Apr with
    ref X. Old reconciler matched the 13 Apr row to db_txn via date
    offset, leaving the 14 Apr row unmatched and triggering a duplicate
    insert.
    """
    db_txn = StubDbTxn(
        id=5257,
        transaction_date=datetime.date(2026, 4, 14),
        amount=Decimal("2000.00"),
        direction="debit",
        reference_number="REF-X",
    )

    parsed = _stmt(
        [
            _txn(date="13/04/2026", amount="2,000.00", direction="debit", ref="REF-Y"),
            _txn(date="14/04/2026", amount="2,000.00", direction="debit", ref="REF-X"),
        ]
    )

    recon = reconcile_bank_statement(parsed, [db_txn], account_id=1)

    matched_refs = {m["reference_number"] for m in recon["matched"]}
    missing_refs = {m["reference_number"] for m in recon["missing"]}

    # The ref-X row matches db_txn 5257 by reference.
    assert matched_refs == {"REF-X"}
    matched_x = next(m for m in recon["matched"] if m["reference_number"] == "REF-X")
    assert matched_x["db_txn_id"] == 5257

    # The ref-Y row stays missing (DB has nothing with that ref, and the
    # date-fallback candidate has a different non-null ref).
    assert missing_refs == {"REF-Y"}


@pytest.mark.parametrize("stmt_ref", [None, "0000000000000000"])
def test_fallback_matches_when_stmt_row_has_no_ref(stmt_ref: str | None):
    """If the statement row has no ref but date+amount+direction line
    up with an unconsumed DB row, that's a valid fallback match. An
    all-zero ref counts as no ref."""
    db_txn = StubDbTxn(
        id=12,
        transaction_date=datetime.date(2026, 4, 14),
        amount=Decimal("250.00"),
        direction="credit",
        reference_number="REF-Q",
    )

    parsed = _stmt(
        [_txn(date="14/04/2026", amount="250.00", direction="credit", ref=stmt_ref)]
    )

    recon = reconcile_bank_statement(parsed, [db_txn], account_id=1)

    assert len(recon["matched"]) == 1
    assert recon["matched"][0]["db_txn_id"] == 12


def test_reference_match_ignores_leading_zero_padding():
    """One reference printed at different zero-padded widths is one row.

    A monthly statement and an account export pad the same reference to
    different widths. The export row must match the stored row and not
    import a second copy. A reference that differs after the zeros still
    refuses the date+amount fallback. A zero in a non-numeric reference
    stays significant; a 4-day date gap rules out the fallback there. Two
    stored rows that differ only by padding are ambiguous and block import.
    """
    db_txn = StubDbTxn(
        id=30,
        transaction_date=datetime.date(2026, 4, 14),
        amount=Decimal("75.00"),
        direction="credit",
        reference_number="001234567890",
    )

    padded = _stmt(
        [
            _txn(
                date="14/04/2026",
                amount="75.00",
                direction="credit",
                ref="0000001234567890",
            )
        ]
    )
    recon = reconcile_bank_statement(padded, [db_txn], account_id=1)

    assert recon["missing"] == [], recon
    assert recon["matched"][0]["db_txn_id"] == 30
    assert recon["matched"][0]["decision_reason"] == "matched_reference"

    different = _stmt(
        [
            _txn(
                date="14/04/2026",
                amount="75.00",
                direction="credit",
                ref="0000001234567891",
            )
        ]
    )
    recon = reconcile_bank_statement(different, [db_txn], account_id=1)

    assert recon["matched"] == [], recon
    assert len(recon["missing"]) == 1
    assert recon["missing"][0]["decision_reason"] == "no_candidate"

    opaque_db = StubDbTxn(
        id=32,
        transaction_date=datetime.date(2026, 4, 10),
        amount=Decimal("75.00"),
        direction="credit",
        reference_number="ABC123456",
    )
    opaque = _stmt(
        [_txn(date="14/04/2026", amount="75.00", direction="credit", ref="0ABC123456")]
    )
    recon = reconcile_bank_statement(opaque, [opaque_db], account_id=1)

    assert recon["matched"] == [], recon

    twin_db = StubDbTxn(
        id=33,
        transaction_date=datetime.date(2026, 4, 14),
        amount=Decimal("75.00"),
        direction="credit",
        reference_number="1234567890",
    )
    recon = reconcile_bank_statement(padded, [db_txn, twin_db], account_id=1)

    assert recon["matched"] == [], recon
    assert len(recon["missing"]) == 1
    assert recon["missing"][0]["ambiguous"] is True
    assert set(recon["missing"][0]["candidate_transaction_ids"]) == {30, 33}


def test_ref_with_opposite_direction_does_not_collide():
    """UPI refunds reuse the same ref with the opposite direction. The
    ref pool keys on ``(ref, direction)``, so a debit and credit sharing
    a ref do not match each other."""
    db_debit = StubDbTxn(
        id=20,
        transaction_date=datetime.date(2026, 4, 14),
        amount=Decimal("100.00"),
        direction="debit",
        reference_number="UPI-1",
    )
    parsed = _stmt(
        [_txn(date="14/04/2026", amount="100.00", direction="credit", ref="UPI-1")]
    )

    recon = reconcile_bank_statement(parsed, [db_debit], account_id=1)

    # The credit stmt row cannot match the debit DB row even though they
    # share a ref. No date-fallback either: directions differ.
    assert recon["matched"] == []
    assert len(recon["missing"]) == 1


def test_unparseable_amount_lands_in_missing():
    """Rows whose amount/date can't be parsed go straight to missing
    without consuming any DB candidate. An ISO date is not DD/MM/YYYY, so it
    is refused, not read with day and month swapped onto the DB row."""
    db_txn = StubDbTxn(
        id=30,
        transaction_date=datetime.date(2026, 4, 5),
        amount=Decimal("100.00"),
        direction="debit",
        reference_number=None,
    )
    parsed = _stmt(
        [
            _txn(
                date="05/04/2026", amount="100.00", direction="debit", ref=None
            ).model_copy(update={"date": "2026-05-04"}),
            _txn(date="05/04/2026", amount="100.00", direction="debit", ref=None),
        ]
    )

    recon = reconcile_bank_statement(parsed, [db_txn], account_id=1)

    assert [m["db_txn_id"] for m in recon["matched"]] == [30]
    assert [m["date"] for m in recon["missing"]] == ["2026-05-04"]


def test_db_ref_inside_stmt_narration_matches_despite_ref_disagreement():
    """Some banks (e.g. slice) embed the UPI/IMPS UTR inside the
    statement narration but report a different bank-internal ref in the
    ref column. The email-derived DB row carries the UTR as
    ``reference_number``. When the DB ref appears verbatim inside the
    statement narration we treat it as the same logical transaction
    even though both rows have refs that disagree. A leading zero in the
    embedded ref stays part of the match.

    Example shape: db row with ref=100200300400 (the UTR) vs statement
    row with ref=20990428180878701 (bank-internal txn id) and narration
    ``UPI-Credit-100200300400-Sample Payer-...``. Old reconciler
    refused; new reconciler accepts on UTR-substring evidence.
    """
    db_txn = StubDbTxn(
        id=6710,
        transaction_date=datetime.date(2026, 4, 28),
        amount=Decimal("650.00"),
        direction="credit",
        reference_number="0100200300400",
        counterparty="Sample Payer",
        raw_description="You have received Rs.650 via UPI in your savings account xx1234",
        channel="upi",
    )

    parsed = _stmt(
        [
            _txn(
                date="28/04/2026",
                amount="650.00",
                direction="credit",
                ref="20990428180878701",
                narration="UPI-Credit-0100200300400-Sample Payer-KARB-sample.payer-2@okaxis-amazon prime",
                channel="upi",
            )
        ]
    )

    recon = reconcile_bank_statement(parsed, [db_txn], account_id=1)

    assert len(recon["matched"]) == 1, recon
    assert recon["matched"][0]["db_txn_id"] == 6710


def test_imps_with_only_account_holder_name_overlap_is_refused():
    """Two IMPS self-transfers on the same day with same amount and
    differing refs (because email and statement use different identifier
    namespaces) must NOT auto-merge on token overlap alone — the only
    overlapping tokens would be the account holder's own name, which is
    not distinctive evidence. Better to false-split (manual cleanup) than
    false-merge (silent data loss)."""
    db_txn = StubDbTxn(
        id=5277,
        transaction_date=datetime.date(2026, 4, 15),
        amount=Decimal("200000.00"),
        direction="credit",
        reference_number="700200300400",
        counterparty="Mr Sample Holder",
        raw_description="You have received Rs.2,00,000 via IMPS in your savings a/c xx1234",
        channel="imps",
    )

    parsed = _stmt(
        [
            _txn(
                date="15/04/2026",
                amount="200000.00",
                direction="credit",
                ref="89901234567890",
                narration="IMPS Credit-Mr Sample Holder-ABCD0009 999-XX5678-999900000001-Selftransfer",
                channel="imps",
            )
        ],
        account_holder_name="Sample Holder Account",
    )

    recon = reconcile_bank_statement(parsed, [db_txn], account_id=1)

    # Refused — the only token overlap is the account holder's own name,
    # which is excluded from the distinctive-token set. Falls into missing
    # so the human can resolve it manually via cleanup.
    assert recon["matched"] == [], recon
    assert len(recon["missing"]) == 1


def test_upi_token_overlap_with_distinctive_counterparty_matches():
    """When both refs differ, channel is UPI on both sides, and the
    counterparties share at least one distinctive token (not the account
    holder, not a banking stopword), accept the match. Covers UPI cases
    where the UTR happens to be missing from the narration but the
    counterparty name is unambiguous."""
    db_txn = StubDbTxn(
        id=99,
        transaction_date=datetime.date(2026, 4, 14),
        amount=Decimal("500.00"),
        direction="credit",
        reference_number="UTR-EMAIL",
        counterparty="SAMPLE MERCHANT",
        raw_description="UPI credit from SAMPLE MERCHANT",
        channel="upi",
    )

    parsed = _stmt(
        [
            _txn(
                date="14/04/2026",
                amount="500.00",
                direction="credit",
                ref="STMT-INTERNAL",
                narration="UPI Credit-SAMPLE MERCHANT-sample.merchant014@okaxis-Payment via wallet",
                channel="upi",
            )
        ],
        account_holder_name="Sample Holder Account",
    )

    recon = reconcile_bank_statement(parsed, [db_txn], account_id=1)

    assert len(recon["matched"]) == 1, recon
    assert recon["matched"][0]["db_txn_id"] == 99


def test_ambiguous_multiple_compatible_candidates_refused():
    """If two unmatched DB rows on the same date+amount+direction both
    pass the compatibility filter (e.g. same channel, both could plausibly
    be the stmt row's counterpart), we must not silently pick the first
    one. Refuse and leave the stmt row in missing so the human/operator
    can resolve."""
    db_a = StubDbTxn(
        id=301,
        transaction_date=datetime.date(2026, 4, 14),
        amount=Decimal("1000.00"),
        direction="debit",
        reference_number=None,
        counterparty="MERCHANT A",
        raw_description="UPI to MERCHANT A",
        channel="upi",
    )
    db_b = StubDbTxn(
        id=302,
        transaction_date=datetime.date(2026, 4, 14),
        amount=Decimal("1000.00"),
        direction="debit",
        reference_number=None,
        counterparty="MERCHANT B",
        raw_description="UPI to MERCHANT B",
        channel="upi",
    )

    # Stmt row has no ref either; date+amount+direction matches both.
    # Without distinguishing evidence, we must refuse.
    parsed = _stmt(
        [
            _txn(
                date="14/04/2026",
                amount="1000.00",
                direction="debit",
                ref=None,
                narration="UPI Debit to unknown",
                channel="upi",
            )
        ]
    )

    recon = reconcile_bank_statement(parsed, [db_a, db_b], account_id=1)

    assert recon["matched"] == [], recon
    assert len(recon["missing"]) == 1


def test_ambiguous_disambiguates_by_distinctive_narration():
    """When two DB rows are candidates but only one has its UTR
    appearing in the stmt narration, we should pick that unique one
    rather than refusing — narration evidence breaks the tie."""
    db_a = StubDbTxn(
        id=401,
        transaction_date=datetime.date(2026, 4, 14),
        amount=Decimal("500.00"),
        direction="credit",
        reference_number="UTR-A",
        counterparty="ALICE",
        raw_description="UPI from ALICE",
        channel="upi",
    )
    db_b = StubDbTxn(
        id=402,
        transaction_date=datetime.date(2026, 4, 14),
        amount=Decimal("500.00"),
        direction="credit",
        reference_number="UTR-B",
        counterparty="BOB",
        raw_description="UPI from BOB",
        channel="upi",
    )

    parsed = _stmt(
        [
            _txn(
                date="14/04/2026",
                amount="500.00",
                direction="credit",
                ref="STMT-XYZ",
                narration="UPI-Credit-UTR-A-ALICE-something",
                channel="upi",
            )
        ]
    )

    recon = reconcile_bank_statement(parsed, [db_a, db_b], account_id=1)

    assert len(recon["matched"]) == 1, recon
    assert recon["matched"][0]["db_txn_id"] == 401


def test_stmt_ref_db_noref_fuzzy_date_still_matches():
    """Regression: when stmt has a ref but the DB candidate has no ref,
    there is no ref *disagreement* — so the ±1 day timezone fuzz that
    we keep for ref-less rows should still apply. Earlier draft of the
    fix gated on ``stmt_ref`` alone and accidentally locked this case
    to exact-date, breaking matches that the old code (and the
    real-world dataset) relied on."""
    db_txn = StubDbTxn(
        id=12,
        transaction_date=datetime.date(2026, 4, 14),
        amount=Decimal("250.00"),
        direction="credit",
        reference_number=None,  # email parser missed the ref
        counterparty="ALICE",
    )

    parsed = _stmt(
        [
            _txn(
                date="15/04/2026",  # +1 day off (timezone slop)
                amount="250.00",
                direction="credit",
                ref="STMT-REF",
                narration="UPI Credit-ALICE-ref STMT-REF",
                channel="upi",
            )
        ]
    )

    recon = reconcile_bank_statement(parsed, [db_txn], account_id=1)

    assert len(recon["matched"]) == 1, recon
    assert recon["matched"][0]["db_txn_id"] == 12


def test_disagreeing_refs_with_fuzzy_date_refused_even_with_substring_evidence():
    """Once both refs differ AND the date is off, substring/token evidence
    is no longer enough — refuse. The per-candidate check must apply even
    when the call site allows ±1 because some candidate has no ref."""
    db_with_ref = StubDbTxn(
        id=200,
        transaction_date=datetime.date(2026, 4, 13),
        amount=Decimal("1000.00"),
        direction="debit",
        reference_number="DB-REF",
        raw_description="UPI debit ref STMT-REF to MERCHANT",
        channel="upi",
    )
    db_without_ref = StubDbTxn(
        id=201,
        transaction_date=datetime.date(2026, 4, 14),
        amount=Decimal("1000.00"),
        direction="debit",
        reference_number=None,
        counterparty="OTHER MERCHANT",
        raw_description="UPI debit OTHER MERCHANT",
        channel="upi",
    )

    parsed = _stmt(
        [
            _txn(
                date="14/04/2026",
                amount="1000.00",
                direction="debit",
                ref="STMT-REF",
                narration="UPI Debit MERCHANT",
                channel="upi",
            )
        ]
    )

    # The exact-date candidate (db 201) has no ref → compatible. The
    # ±1 day candidate (db 200) has a different ref + substring evidence,
    # but ±1 with both-refs-disagree should be refused. Result: db 201
    # matches; db 200 does not.
    recon = reconcile_bank_statement(
        parsed, [db_with_ref, db_without_ref], account_id=1
    )

    assert len(recon["matched"]) == 1, recon
    assert recon["matched"][0]["db_txn_id"] == 201

    # Alone, the ±1 day candidate with a disagreeing ref must stay unmatched.
    recon = reconcile_bank_statement(parsed, [db_with_ref], account_id=1)

    assert recon["matched"] == [], recon
    assert len(recon["missing"]) == 1


def test_substring_match_requires_word_boundary_and_min_length():
    """``stmt_ref in cand_raw`` is too permissive: a short or non-bounded
    ref can be an accidental substring of unrelated content (a date, a
    longer txn id, a phone number). The substring rule must require
    word-boundary alignment and a minimum length to count as evidence."""

    # Case A: stmt_ref is a 4-digit number that happens to appear inside
    # an unrelated longer numeric string in the DB raw_description.
    # Should NOT count as a match.
    db_short = StubDbTxn(
        id=500,
        transaction_date=datetime.date(2026, 4, 14),
        amount=Decimal("100.00"),
        direction="debit",
        reference_number="OTHER-REF",
        raw_description="UPI debit txn id 12345678901234 something",
        channel="upi",
    )
    parsed_short = _stmt(
        [
            _txn(
                date="14/04/2026",
                amount="100.00",
                direction="debit",
                ref="3456",  # appears in 12345678901234 but not at word boundary
                narration="some narration",
                channel="upi",
            )
        ]
    )
    recon = reconcile_bank_statement(parsed_short, [db_short], account_id=1)
    assert recon["matched"] == [], (
        "short ref appearing as embedded substring must not count as evidence"
    )

    # Case B: stmt_ref is a 12-digit id that appears at a word boundary
    # in the DB raw_description. SHOULD count as a match.
    db_bounded = StubDbTxn(
        id=501,
        transaction_date=datetime.date(2026, 4, 14),
        amount=Decimal("100.00"),
        direction="debit",
        reference_number="OTHER-REF",
        raw_description="UPI debit ref 123456789012 to MERCHANT",
        channel="upi",
    )
    parsed_bounded = _stmt(
        [
            _txn(
                date="14/04/2026",
                amount="100.00",
                direction="debit",
                ref="123456789012",
                narration="some narration",
                channel="upi",
            )
        ]
    )
    recon = reconcile_bank_statement(parsed_bounded, [db_bounded], account_id=1)
    assert len(recon["matched"]) == 1, recon
