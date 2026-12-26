"""Card-identity and contention guards on the CC-statement reconciler.

``reconcile_statement`` has no reference numbers: the card is its only hard
signal, and everything else it buckets on (date, amount, direction) is
shared by unrelated transactions. Both failure directions cost real data —
matching across two different cards mis-assigns one row and silently never
imports the other, while refusing two spellings of the same card imports a
duplicate. So the card is an identity question (``core.masks``, compared
positionally, wildcards absorbing what a mask cannot see), never a last-4
lookup, and absent data is not evidence of a conflict.

The same candidate sets that answer "could this statement row be this DB
row?" for the picker also answer "did this unmatched row merely lose a
race?" for the importer. A row that could have claimed a DB candidate and
got none is held back; a row whose candidate set is *empty* must still
import — these tests drive the real importer and assert on row count in
both directions.
"""

from decimal import Decimal
from types import SimpleNamespace
from typing import Literal, cast

import pytest
from cc_parser.parsers.models import Transaction as CcTransaction
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from financial_dashboard.db import (
    Account,
    Card,
    Receivable,
    ReceivableLink,
    StatementUpload,
    Transaction,
)
from financial_dashboard.services.statements import cc as cc_module
from financial_dashboard.services.statements.held_row_review import (
    HeldRowChoice,
    review_held_rows,
)
from financial_dashboard.services.statement_settlement import (
    Reconciliation,
    answer,
    ask_about_held_rows,
    held_rows,
    row_digest,
)
from financial_dashboard.services.statements.cc import (
    card_holder_name,
    enrich_matched_transactions,
    reconciliation_to_json,
    import_missing_cc_txns,
    load_account_card_masks,
    parse_cc_date,
    reconcile_statement,
)
from scripts.backfill_statement_narration import backfill_narrations
from tests.conftest import new_test_engine

ACCOUNT_ID = 1
CARD_NUMBER = "4111XXXXXXXX9012"
ADDON_1 = "4111XXXXXXXX1111"
ADDON_2 = "4111XXXXXXXX2222"

NARRATION = "SWIGGY LIMITED           BANGALORE   IN"


@pytest.fixture
async def session_factory(monkeypatch):
    engine, holder = new_test_engine()
    maker = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    monkeypatch.setattr(cc_module, "async_session", maker)
    yield maker
    await engine.dispose()
    holder.close()


def _stmt_txn(
    *,
    date: str,
    amount: str,
    narration: str,
    direction: Literal["debit", "credit"] = "debit",
    person: str | None = None,
    counterparty: str | None = None,
) -> CcTransaction:
    return CcTransaction(
        date=date,
        narration=narration,
        amount=amount,
        card_number=CARD_NUMBER,
        person=person,
        transaction_type=direction,
        counterparty=counterparty,
    )


def _parsed(transactions: list[CcTransaction]):
    """The slice of a cc-parser ``ParsedStatement`` the reconciler and the
    importer actually read."""
    return SimpleNamespace(
        bank="hdfc",
        transactions=transactions,
        payments_refunds=[],
        payments_refunds_total="0.00",
        card_summaries=[],
        possible_adjustment_pairs=[],
        overall_total="0.00",
        overall_reward_points="0",
        reconciliation=SimpleNamespace(reconciled=None),
    )


async def _seed_account(maker) -> None:
    async with maker() as session:
        session.add(
            Account(
                id=ACCOUNT_ID,
                bank="hdfc",
                label="HDFC Credit Card",
                type="credit_card",
                account_number=CARD_NUMBER,
            )
        )
        await session.commit()


async def _seed_txn(maker, **overrides) -> int:
    """Insert one DB transaction — a card-alert email row for a ₹450 purchase
    on the statement's card, unless overridden."""
    fields = {
        "account_id": ACCOUNT_ID,
        "bank": "hdfc",
        "email_type": "transaction",
        "direction": "debit",
        "amount": Decimal("450.00"),
        "currency": "INR",
        "transaction_date": parse_cc_date("07/04/2026"),
        "counterparty": "MERCHANT A",
        "raw_description": "MERCHANT A",
        "channel": "card",
        "card_mask": "9012",
    }
    fields.update(overrides)
    async with maker() as session:
        txn = Transaction(**fields)
        session.add(txn)
        await session.commit()
        return txn.id


async def _reconcile(maker, parsed) -> dict:
    async with maker() as session:
        db_txns = list(
            (
                await session.execute(
                    select(Transaction).where(Transaction.account_id == ACCOUNT_ID)
                )
            )
            .scalars()
            .all()
        )
        # Loaded the way the real callers load it, so a test cannot pass by
        # feeding the reconciler a card list production would never build.
        card_masks = await load_account_card_masks(session, ACCOUNT_ID)
    return reconcile_statement(parsed, db_txns, ACCOUNT_ID, card_masks)


async def _import(maker, parsed, recon, due_date=None) -> tuple[list, list]:
    """Runs ``import_missing_cc_txns`` for a test upload.

    Returns the imported transactions and all database rows.
    """
    async with maker() as session:
        upload = StatementUpload(
            account_id=ACCOUNT_ID,
            bank="hdfc",
            filename="statement.pdf",
            file_path="/nonexistent/statement.pdf",
            status="parsed",
            due_date=due_date,
        )
        session.add(upload)
        await session.flush()
        account = await session.get(Account, ACCOUNT_ID)
        imported = await import_missing_cc_txns(session, upload, parsed, account, recon)
        await session.commit()

    async with maker() as session:
        rows = list((await session.execute(select(Transaction))).scalars().all())
    return imported, rows


@pytest.mark.parametrize(
    ("db_mask", "matches"),
    [
        # Two cards sharing a last-4: the visible BIN digits conflict, so a
        # flatten-to-digits rule would wrongly match here.
        pytest.param("5100XXXXXXXX9012", False, id="shared-last4-different-bin"),
        # A short mask is blind, not empty: XX34 still conflicts on a shown digit.
        pytest.param("XX34", False, id="short-mask-conflicts-on-visible-digit"),
        # XX12 agrees everywhere it shows a digit — unknown, not a conflict.
        pytest.param("XX12", True, id="partial-mask-is-unknown"),
    ],
)
@pytest.mark.anyio
async def test_db_card_mask_decides_pairing_or_holdback(
    session_factory, db_mask, matches
):
    """One DB row whose card mask agrees or conflicts with the statement's
    card (``4111XXXXXXXX9012``), compared positionally.

    A conflict refuses the *pairing* but is never read as "the transaction is
    absent": the row is held back as ambiguous, not imported. A compatible
    mask pairs, and nothing is imported. Either way the table must not grow.
    """
    await _seed_account(session_factory)
    txn_id = await _seed_txn(session_factory, card_mask=db_mask)

    parsed = _parsed(
        [_stmt_txn(date="07/04/2026", amount="450.00", narration=NARRATION)]
    )
    recon = await _reconcile(session_factory, parsed)

    if matches:
        assert [entry["db_txn_id"] for entry in recon["matched"]] == [txn_id]
        assert recon["missing"] == []
    else:
        assert recon["matched"] == []
        assert [entry["ambiguous"] for entry in recon["missing"]] == [True]

    imported, rows = await _import(session_factory, parsed, recon)

    assert imported == []
    assert [row.id for row in rows] == [txn_id]
    if not matches:
        assert "ambiguous" in recon["missing"][0]["import_error"]
        assert rows[0].counterparty == "MERCHANT A"


@pytest.mark.anyio
async def test_an_addon_cards_transaction_matches_the_primarys_statement(
    session_factory,
):
    """The card question is asked of the account, not of the statement header.

    The DB holds the add-on card's purchase; the statement lists it stamped
    with the *header* mask (the primary's), as banks overwhelmingly do. Read
    per-row that header is a card conflict, the candidate set empties, and the
    purchase is re-imported as a confidently-wrong duplicate. An account
    answers to every card it holds, so the row must match.
    """
    await _seed_account(session_factory)
    async with session_factory() as session:
        session.add(
            Card(
                account_id=ACCOUNT_ID,
                card_mask="4111XXXXXXXX7788",
                label="Sample Person",
            )
        )
        await session.commit()
    addon_txn_id = await _seed_txn(session_factory, card_mask="4111XXXXXXXX7788")

    parsed = _parsed(
        [
            _stmt_txn(
                date="07/04/2026",
                amount="450.00",
                narration=NARRATION,
                person="ADDON 7788",
            )
        ]
    )
    recon = await _reconcile(session_factory, parsed)

    assert len(recon["matched"]) == 1
    assert recon["matched"][0]["db_txn_id"] == addon_txn_id
    assert recon["missing"] == []

    await enrich_matched_transactions(recon)
    imported, rows = await _import(session_factory, parsed, recon)

    assert imported == []
    assert [(row.id, row.card_holder) for row in rows] == [
        (addon_txn_id, "Sample Person")
    ]


@pytest.mark.anyio
async def test_a_card_on_another_account_is_still_not_this_accounts_card(
    session_factory,
):
    """Only the account's own cards count. A mask from another account's card
    refuses the pairing, and the statement row is held back."""
    await _seed_account(session_factory)
    async with session_factory() as session:
        session.add(
            Account(
                id=2,
                bank="hdfc",
                label="HDFC Credit Card 2",
                type="credit_card",
                account_number="5100XXXXXXXX0002",
            )
        )
        session.add(Card(account_id=2, card_mask="5100XXXXXXXX3344", label="Other"))
        await session.commit()
    other_id = await _seed_txn(
        session_factory,
        card_mask="5100XXXXXXXX3344",
        counterparty="MERCHANT ON OTHER ACCOUNT",
        raw_description="MERCHANT ON OTHER ACCOUNT",
    )

    parsed = _parsed(
        [_stmt_txn(date="07/04/2026", amount="450.00", narration=NARRATION)]
    )
    recon = await _reconcile(session_factory, parsed)

    assert recon["matched"] == []
    assert [entry["ambiguous"] for entry in recon["missing"]] == [True]

    imported, rows = await _import(session_factory, parsed, recon)

    assert imported == []
    assert [row.id for row in rows] == [other_id]
    other = next(row for row in rows if row.id == other_id)
    assert other.counterparty == "MERCHANT ON OTHER ACCOUNT"


@pytest.mark.anyio
async def test_an_account_recording_no_cards_does_not_refuse_everything(
    session_factory,
):
    """An empty card list means "no cards known", not "no cards match" —
    reading it the other way would refuse every row on the statement and
    import the lot as duplicates."""
    async with session_factory() as session:
        session.add(
            Account(
                id=ACCOUNT_ID,
                bank="hdfc",
                label="HDFC Credit Card",
                type="credit_card",
                account_number=None,
            )
        )
        await session.commit()
    txn_id = await _seed_txn(session_factory, card_mask="4111XXXXXXXX9012")

    parsed = _parsed(
        [_stmt_txn(date="07/04/2026", amount="450.00", narration=NARRATION)]
    )
    recon = await _reconcile(session_factory, parsed)

    assert len(recon["matched"]) == 1
    assert recon["matched"][0]["db_txn_id"] == txn_id

    imported, rows = await _import(session_factory, parsed, recon)

    assert imported == []
    assert [row.id for row in rows] == [txn_id]


@pytest.mark.anyio
async def test_the_same_card_matches_and_an_unknown_card_does_not_block(
    session_factory,
):
    """The card rule must not over-refuse. A matching last-four still pairs,
    and a DB row whose card is simply unknown stays claimable — absent data is
    not evidence of a conflict. Neither row may be imported a second time."""
    await _seed_account(session_factory)
    same_card_id = await _seed_txn(session_factory, card_mask="9012")
    unknown_card_id = await _seed_txn(
        session_factory, amount=Decimal("770.00"), card_mask=None
    )

    parsed = _parsed(
        [
            _stmt_txn(date="07/04/2026", amount="450.00", narration=NARRATION),
            _stmt_txn(date="07/04/2026", amount="770.00", narration="OTHER SHOP"),
        ]
    )
    recon = await _reconcile(session_factory, parsed)

    assert sorted(entry["db_txn_id"] for entry in recon["matched"]) == sorted(
        [same_card_id, unknown_card_id]
    )
    assert recon["missing"] == []

    imported, rows = await _import(session_factory, parsed, recon)

    assert imported == []
    assert len(rows) == 2


@pytest.mark.anyio
async def test_a_voided_row_is_no_candidate_so_the_line_imports(session_factory):
    """A voided charge never posts. A same-amount statement line is then a new
    charge: it must import, not pair with the voided row or wait as ambiguous.
    A row the statement imported did post. It stays a candidate even when
    voided by mistake, so a reprocess does not import it twice."""
    await _seed_account(session_factory)
    voided_id = await _seed_txn(session_factory, voided=True)

    parsed = _parsed(
        [_stmt_txn(date="07/04/2026", amount="450.00", narration=NARRATION)]
    )
    recon = await _reconcile(session_factory, parsed)

    assert recon["matched"] == []
    assert [entry["ambiguous"] for entry in recon["missing"]] == [False]

    imported, rows = await _import(session_factory, parsed, recon)

    assert len(imported) == 1
    assert sorted(row.voided for row in rows) == [False, True]
    assert voided_id in [row.id for row in rows]

    async with session_factory() as session:
        (await session.get(Transaction, imported[0].id)).voided = True
        await session.commit()
    again = await _reconcile(session_factory, parsed)
    assert [entry["db_txn_id"] for entry in again["matched"]] == [imported[0].id]
    assert again["missing"] == []


@pytest.mark.anyio
async def test_statement_side_collision_is_not_imported_as_a_duplicate(
    session_factory,
):
    """Contention runs both ways; counting only the DB side misses half of it.

    ONE DB row (MERCHANT A) and TWO statement rows, ordered B then A. The
    greedy matcher hands A's DB row to B — a DB-side-only ambiguity check
    calls that unambiguous, and A's own row would import as a duplicate. Nor
    may B's win be committed: it won on statement order, which is not
    evidence, and enrichment would rewrite A's row to say MERCHANT B. Both
    are held back and the row count does not grow.
    """
    await _seed_account(session_factory)
    a_id = await _seed_txn(
        session_factory, amount=Decimal("100.00"), counterparty="MERCHANT A"
    )

    parsed = _parsed(
        [
            _stmt_txn(date="07/04/2026", amount="100.00", narration="MERCHANT B"),
            _stmt_txn(date="07/04/2026", amount="100.00", narration="MERCHANT A"),
        ]
    )
    recon = await _reconcile(session_factory, parsed)

    assert recon["matched"] == []
    assert [entry["narration"] for entry in recon["missing"]] == [
        "MERCHANT B",
        "MERCHANT A",
    ]
    assert [entry["ambiguous"] for entry in recon["missing"]] == [True, True]

    imported, rows = await _import(session_factory, parsed, recon)

    assert imported == []
    for entry in recon["missing"]:
        assert entry["imported"] is False
        assert "ambiguous" in entry["import_error"]
    assert [row.id for row in rows] == [a_id]


@pytest.mark.anyio
async def test_statement_rows_two_days_apart_still_contend_for_the_row_between_them(
    session_factory,
):
    """Rivalry is about reaching the same DB row, not about sitting near each
    other: rows on 06 and 08 Apr both reach the 07 Apr DB row through the
    ±1-day window, so neither the loser's import nor the winner's
    order-decided pairing may be committed."""
    await _seed_account(session_factory)
    a_id = await _seed_txn(
        session_factory, amount=Decimal("100.00"), counterparty="MERCHANT A"
    )

    parsed = _parsed(
        [
            _stmt_txn(date="06/04/2026", amount="100.00", narration="MERCHANT B"),
            _stmt_txn(date="08/04/2026", amount="100.00", narration="MERCHANT A"),
        ]
    )
    recon = await _reconcile(session_factory, parsed)

    assert recon["matched"] == []
    assert [entry["narration"] for entry in recon["missing"]] == [
        "MERCHANT B",
        "MERCHANT A",
    ]
    assert [entry["ambiguous"] for entry in recon["missing"]] == [True, True]

    imported, rows = await _import(session_factory, parsed, recon)

    assert imported == []
    assert [row.id for row in rows] == [a_id]


@pytest.mark.parametrize(
    ("alerts", "lines", "pairing", "held", "new_rows"),
    [
        pytest.param(
            [("07/04/2026", ADDON_1), ("08/04/2026", ADDON_2)],
            [("07/04/2026", ADDON_1), ("08/04/2026", ADDON_2)],
            {0: 0, 1: 1},
            [],
            0,
            id="both-stored",
        ),
        pytest.param(
            [("07/04/2026", ADDON_1)],
            [("07/04/2026", ADDON_1), ("08/04/2026", ADDON_2)],
            {0: 0},
            [False],
            1,
            id="one-stored",
        ),
        pytest.param(
            [("07/04/2026", ADDON_1), ("09/04/2026", ADDON_1)],
            [("08/04/2026", ADDON_1), ("06/04/2026", CARD_NUMBER)],
            {0: 0},
            [True],
            0,
            id="header-mask-with-a-free-alert",
        ),
    ],
)
@pytest.mark.anyio
async def test_distinct_addon_cards_disambiguate_contended_rows(
    session_factory, alerts, lines, pairing, held, new_rows
):
    """Two same-amount rows a day apart, each on its own add-on card, are not
    rivals. Each DB row's card mask pairs it with exactly one statement row, so
    the ``+/-1``-day windows overlap yet the cards resolve the contention and
    both rows match instead of being demoted.

    When only the first card's row is stored, kept matches hold every row the
    second line can reach. No row can hold it, so it imports. A line that
    prints the primary card's header mask can be either add-on alert. While an
    alert in its group is free, it is held, not imported. A reprocess adds
    nothing. Without this check, a purchase is dropped or stored twice."""
    await _seed_account(session_factory)
    async with session_factory() as session:
        session.add(Card(account_id=ACCOUNT_ID, card_mask=ADDON_1, label="Add-on 1"))
        session.add(Card(account_id=ACCOUNT_ID, card_mask=ADDON_2, label="Add-on 2"))
        await session.commit()

    alert_ids = [
        await _seed_txn(
            session_factory,
            amount=Decimal("100.00"),
            transaction_date=parse_cc_date(day),
            counterparty="MERCHANT X",
            card_mask=mask,
        )
        for day, mask in alerts
    ]
    parsed = _parsed(
        [
            CcTransaction(
                date=day,
                narration=f"MERCHANT X BANGALORE {n}",
                amount="100.00",
                card_number=card,
                transaction_type="debit",
            )
            for n, (day, card) in enumerate(lines)
        ]
    )
    recon = await _reconcile(session_factory, parsed)

    assert {entry["stmt_idx"]: entry["db_txn_id"] for entry in recon["matched"]} == {
        idx: alert_ids[n] for idx, n in pairing.items()
    }
    assert [entry["ambiguous"] for entry in recon["missing"]] == held

    imported, rows = await _import(session_factory, parsed, recon)
    assert len(imported) == new_rows
    again = await _reconcile(session_factory, parsed)
    _imported, rows_again = await _import(session_factory, parsed, again)
    assert len(rows) == len(rows_again) == len(alerts) + new_rows


@pytest.mark.anyio
async def test_ambiguous_short_suffix_does_not_confirm_a_card(session_factory):
    """A statement mask that matches two of the account's cards singles out
    neither, so it cannot prune a rival on the other card. Both rows stay
    conservatively demoted rather than one falsely claiming a match."""
    await _seed_account(session_factory)
    async with session_factory() as session:
        # A second card sharing the last four digits, distinguished only by BIN,
        # so "XX9012" below denotes either card.
        session.add(
            Card(account_id=ACCOUNT_ID, card_mask="5100XXXXXXXX9012", label="Other BIN")
        )
        await session.commit()

    await _seed_txn(
        session_factory,
        amount=Decimal("100.00"),
        transaction_date=parse_cc_date("07/04/2026"),
        counterparty="MERCHANT X",
        card_mask="4111XXXXXXXX9012",
    )
    await _seed_txn(
        session_factory,
        amount=Decimal("100.00"),
        transaction_date=parse_cc_date("08/04/2026"),
        counterparty="MERCHANT X",
        card_mask="5100XXXXXXXX9012",
    )

    parsed = _parsed(
        [
            CcTransaction(
                date="07/04/2026",
                narration="CHARGE A",
                amount="100.00",
                card_number="XX9012",
                transaction_type="debit",
            ),
            CcTransaction(
                date="08/04/2026",
                narration="CHARGE B",
                amount="100.00",
                card_number="5100XXXXXXXX9012",
                transaction_type="debit",
            ),
        ]
    )
    recon = await _reconcile(session_factory, parsed)

    assert recon["matched"] == []
    assert [entry["ambiguous"] for entry in recon["missing"]] == [True, True]


@pytest.mark.anyio
async def test_new_rows_with_no_db_candidate_still_import(session_factory):
    """The ordinary-miss guarantee: two same-day, same-amount statement rows
    with nothing in the DB to claim have empty candidate sets, so neither is
    contended and both import. Refusing them would silently drop real
    spending from the ledger. An add-on number takes the label of the
    account's card with those digits; a card on another account does not
    count."""
    await _seed_account(session_factory)
    await _seed_txn(session_factory)  # unrelated ₹450 row
    async with session_factory() as session:
        session.add(Account(id=2, bank="hdfc", label="Other", type="credit_card"))
        session.add_all(
            [
                Card(account_id=2, card_mask="XXXX9999", label="Other Person"),
                Card(
                    account_id=ACCOUNT_ID, card_mask="XXXX7788", label="Sample Person"
                ),
            ]
        )
        await session.commit()

    parsed = _parsed(
        [
            _stmt_txn(
                date="07/04/2026",
                amount="999.00",
                narration="NEW MERCHANT ONE",
                person="PRIMARY HOLDER",
            ),
            _stmt_txn(
                date="07/04/2026",
                amount="999.00",
                narration="NEW MERCHANT TWO",
                person="ADDON HOLDER",
            ),
            _stmt_txn(
                date="07/04/2026",
                amount="999.00",
                narration="NEW MERCHANT THREE",
                person="addon 7788",
            ),
            _stmt_txn(
                date="07/04/2026",
                amount="999.00",
                narration="NEW MERCHANT FOUR",
                person="ADDON 9999",
            ),
        ]
    )
    recon = await _reconcile(session_factory, parsed)
    assert recon["matched"] == []
    assert [entry["ambiguous"] for entry in recon["missing"]] == [False] * 4

    imported, rows = await _import(session_factory, parsed, recon)

    assert sorted((txn.counterparty, txn.card_holder) for txn in imported) == [
        ("NEW MERCHANT FOUR", "Addon 9999"),
        ("NEW MERCHANT ONE", "Primary Holder"),
        ("NEW MERCHANT THREE", "Sample Person"),
        ("NEW MERCHANT TWO", "Addon Holder"),
    ]
    assert len(rows) == 5


async def _seed_cc_account(
    maker, *, account_id: int, account_number: str | None
) -> None:
    async with maker() as session:
        session.add(
            Account(
                id=account_id,
                bank="hdfc",
                label=f"HDFC Credit Card {account_id}",
                type="credit_card",
                account_number=account_number,
                active=True,
            )
        )
        await session.commit()


@pytest.mark.parametrize(
    ("account_numbers", "stmt_card", "expected_id"),
    [
        # Two cards sharing a last-4 and a statement mask that hides the BIN:
        # nothing can choose, so nothing is chosen.
        pytest.param(
            ["5100XXXXXXXX9012", "4111XXXXXXXX9012"],
            "XXXX XXXX XXXX 9012",
            None,
            id="shared-last4-refused",
        ),
        # Exactly one account answers. Separators and a lowercase x on the
        # stored mask are cosmetic and must not shift the digits.
        pytest.param(
            ["5100XXXXXXXX9012", "4111-xxxx xxxx-7788"],
            "4111XXXXXXXX7788",
            2,
            id="sole-match-non-canonical-stored-mask",
        ),
        # A visible BIN resolves the shared last-4 — the evidence a last-4
        # lookup throws away.
        pytest.param(
            ["5100XXXXXXXX9012", "4111XXXXXXXX9012"],
            "4111XXXXXXXX9012",
            2,
            id="visible-bin-resolves-shared-last4",
        ),
        # Flattened to digits, "1234XXXXXXXX" would read as the suffix of an
        # account ending 1234 — one clean, completely wrong hit that the
        # multiplicity refusal never gets a chance to save.
        pytest.param(
            ["5100XXXXXXXX1234"],
            "1234XXXXXXXX",
            None,
            id="bin-lookalike-suffix-refused",
        ),
        # An account recording no mask never wins a statement no other
        # account claims — silence is not a wildcard. Zero matches is zero.
        pytest.param(
            ["5100XXXXXXXX9012", None],
            "XXXX XXXX XXXX 7788",
            None,
            id="silent-account-does-not-absorb",
        ),
        # ...and it is not a rival either: it must not block the account that
        # does match.
        pytest.param(
            ["4111XXXXXXXX9012", None],
            "XXXX XXXX XXXX 9012",
            1,
            id="silent-account-does-not-block",
        ),
    ],
)
@pytest.mark.anyio
async def test_find_account_selects_by_positional_mask(
    session_factory, account_numbers, stmt_card, expected_id
):
    """``_find_account`` routes an *entire* statement, so it selects an
    account iff exactly one answers to the statement's mask, compared
    positionally. Accounts are seeded with ids 1..n from ``account_numbers``.
    """
    for idx, number in enumerate(account_numbers, start=1):
        await _seed_cc_account(session_factory, account_id=idx, account_number=number)

    parsed = SimpleNamespace(card_number=stmt_card)
    account = await cc_module._find_account("hdfc", parsed)

    if expected_id is None:
        assert account is None
    else:
        assert account is not None
        assert account.id == expected_id


@pytest.mark.anyio
async def test_find_account_aggregates_conflicts_across_both_routes(session_factory):
    """Account 1 records a card ending ``5566`` as its account_number;
    account 2 records one in the cards table. Each route alone sees a single
    clean hit, so stopping at the first route to produce something would hide
    the conflict — this is two accounts and no answer."""
    await _seed_cc_account(
        session_factory, account_id=1, account_number="4111XXXXXXXX5566"
    )
    await _seed_cc_account(
        session_factory, account_id=2, account_number="5100XXXXXXXX0002"
    )
    async with session_factory() as session:
        session.add(Card(account_id=2, card_mask="XXXX XXXX XXXX 5566", label="Addon"))
        await session.commit()

    parsed = SimpleNamespace(card_number="XXXX XXXX XXXX 5566")

    assert await cc_module._find_account("hdfc", parsed) is None


@pytest.mark.parametrize(
    ("persons", "stored_holder", "winner"),
    [
        pytest.param(("SAME HOLDER", "SAME HOLDER"), None, 0, id="same-holder"),
        pytest.param(
            ("ADDON HOLDER", "PRIMARY HOLDER"),
            "Primary Holder",
            1,
            id="other-holder",
        ),
    ],
)
@pytest.mark.anyio
async def test_a_second_identical_autopay_line_is_a_second_payment(
    session_factory, persons, stored_holder, winner
):
    """Two identical autopay lines reach one stored row that both lines name.

    A statement never prints a payment twice, so both lines are real. One
    line pairs with the stored row, and the other imports as a new row.
    Without this check, the second payment is dropped or held for a person. A
    stored row that names a cardholder pairs only with that holder's line, so
    the holder stays and the other holder's line imports.
    """
    await _seed_account(session_factory)
    a_id = await _seed_txn(
        session_factory,
        amount=Decimal("1000.00"),
        counterparty="SLICE AUTOPAY",
        card_holder=stored_holder,
    )

    parsed = _parsed(
        [
            _stmt_txn(
                date="07/04/2026",
                amount="1000.00",
                narration="SLICE AUTOPAY",
                person=person,
            )
            for person in persons
        ]
    )
    recon = await _reconcile(session_factory, parsed)

    assert [(e["stmt_idx"], e["db_txn_id"]) for e in recon["matched"]] == [
        (winner, a_id)
    ]
    assert [entry["ambiguous"] for entry in recon["missing"]] == [False]

    await enrich_matched_transactions(recon)
    imported, rows = await _import(session_factory, parsed, recon)

    assert len(imported) == 1
    assert {row.id: row.card_holder for row in rows} == {
        a_id: card_holder_name(persons[winner]),
        imported[0].id: card_holder_name(persons[1 - winner]),
    }


@pytest.mark.parametrize(
    ("first", "second", "narrations"),
    [
        pytest.param(
            "SGST ON FEE",
            "CGST ON FEE",
            ("CGST ON FEE", "SGST ON FEE"),
            id="whole-word",
        ),
        pytest.param(
            "SAMPLE*SHOP IN",
            "SAMPLE FOOD",
            ("SAMPLE FOODMUMBAI", "SAMPLE*SHOP INMUMBAI"),
            id="city-glued-to-merchant",
        ),
        pytest.param(
            "SAMPLE*SHOPMART",
            "SAMPLE*SHOP",
            ("SAMPLE*SHOP", "SAMPLE*SHOPMART"),
            id="whole-word-outranks-glued-prefix",
        ),
    ],
)
@pytest.mark.anyio
async def test_counterparty_tiebreak_overrides_greedy_insertion_order(
    session_factory, first, second, narrations
):
    """The greedy pick pairs rows to candidates in DB insertion order, so it
    can cross the correct pairing. The group-injective counterparty assignment
    reassigns each row to the candidate whose counterparty it names — proving
    the tiebreak is not just greedy luck. A city glued onto a truncated
    merchant name still names the alert's counterparty. A whole-word name
    outranks a glued prefix. Nothing imports, and a second pass keeps the
    same pairing.
    """
    await _seed_account(session_factory)
    # DB insertion order is the reverse of the statement rows.
    first_id = await _seed_txn(
        session_factory,
        amount=Decimal("34.00"),
        counterparty=first,
        raw_description=first,
    )
    second_id = await _seed_txn(
        session_factory,
        amount=Decimal("34.00"),
        counterparty=second,
        raw_description=second,
    )

    parsed = _parsed(
        [
            _stmt_txn(date="07/04/2026", amount="34.00", narration=narration)
            for narration in narrations
        ]
    )
    for _ in range(2):
        recon = await _reconcile(session_factory, parsed)

        assert recon["missing"] == []
        assert {
            entry["stmt_idx"]: entry["db_txn_id"] for entry in recon["matched"]
        } == {0: second_id, 1: first_id}

        imported, rows = await _import(session_factory, parsed, recon)

        assert imported == []
        assert len(rows) == 2


@pytest.mark.anyio
async def test_a_missing_duplicate_row_spoils_the_counterparty_tiebreak(
    session_factory,
):
    """The tiebreak weighs the whole tie, not only the greedy winners.

    Two DB rows tie with no reference, but three statement rows name them: two
    say ``CGST ON FEE`` and one says ``SGST ON FEE``. The CGST candidate is
    named by two rows, so which one is really it stays genuinely ambiguous. The
    winners must not be kept matched just because the third row lost the greedy
    race — every row stays demoted.
    """
    await _seed_account(session_factory)
    await _seed_txn(
        session_factory,
        amount=Decimal("34.00"),
        counterparty="CGST ON FEE",
        raw_description="CGST ON FEE",
    )
    await _seed_txn(
        session_factory,
        amount=Decimal("34.00"),
        counterparty="SGST ON FEE",
        raw_description="SGST ON FEE",
    )

    parsed = _parsed(
        [
            _stmt_txn(date="07/04/2026", amount="34.00", narration="CGST ON FEE"),
            _stmt_txn(date="07/04/2026", amount="34.00", narration="SGST ON FEE"),
            _stmt_txn(date="07/04/2026", amount="34.00", narration="CGST ON FEE"),
        ]
    )
    recon = await _reconcile(session_factory, parsed)

    assert recon["matched"] == []
    assert [entry["ambiguous"] for entry in recon["missing"]] == [True, True, True]


@pytest.mark.parametrize(
    "db_order",
    [
        ("CGST ON FEE", "SGST ON FEE", "SGST"),
        ("CGST ON FEE", "SGST", "SGST ON FEE"),
    ],
)
@pytest.mark.anyio
async def test_an_unclaimed_tied_candidate_spoils_the_tiebreak(
    session_factory, db_order
):
    """A row that also names an unclaimed tied candidate stays ambiguous.

    Three DB rows tie with no reference: counterparties ``CGST ON FEE``,
    ``SGST ON FEE``, and the terser ``SGST``. Two statement rows name them.
    ``SGST ON FEE`` word-matches both ``SGST ON FEE`` and ``SGST``, so which
    candidate it is stays genuinely ambiguous — even though only two of the
    three candidates are ever claimed. The pair must stay demoted, and the
    outcome must not flip with DB insertion order.
    """
    await _seed_account(session_factory)
    for counterparty in db_order:
        await _seed_txn(
            session_factory,
            amount=Decimal("34.00"),
            counterparty=counterparty,
            raw_description=counterparty,
        )

    parsed = _parsed(
        [
            _stmt_txn(date="07/04/2026", amount="34.00", narration="CGST ON FEE"),
            _stmt_txn(date="07/04/2026", amount="34.00", narration="SGST ON FEE"),
        ]
    )
    recon = await _reconcile(session_factory, parsed)

    assert recon["matched"] == []
    assert [entry["ambiguous"] for entry in recon["missing"]] == [True, True]


@pytest.mark.parametrize(
    ("counterparty", "narration"),
    [
        pytest.param("CRED", "CREDIT MANTRA", id="latin-word"),
        pytest.param("CAFE", "CAFE\u0301TERIA CENTRAL", id="combining-accent"),
        pytest.param("SHOP", "SHOP\u200cLIFT CENTRAL", id="zero-width-non-joiner"),
        pytest.param("PAY*AB", "PAY*ABCD", id="short-glued-prefix"),
        pytest.param("SAMPLEMART", "SAMPLEMARTINI", id="one-word-glued-prefix"),
        pytest.param("SAMPLE FOOD", "MY SAMPLE FOODMUMBAI", id="glued-not-at-start"),
        pytest.param("SAMPLE FOOD", "SAMPLE FOOD1234", id="glued-tail-not-letters"),
    ],
)
@pytest.mark.anyio
async def test_counterparty_containment_needs_a_whole_word(
    session_factory, counterparty, narration
):
    """Containment matches a whole counterparty, not a fragment of a longer
    word. A combining mark, a matra, or a join control continues the word.
    A counterparty glued to one word counts only when it starts the narration,
    has 8 or more characters, and has an inner space or ``*``. The glued tail
    must be letters only.
    The first row singles out no candidate, so both rows stay demoted.
    """
    await _seed_account(session_factory)
    for name in (counterparty, "BOOKS"):
        await _seed_txn(
            session_factory,
            amount=Decimal("34.00"),
            counterparty=name,
            raw_description=name,
        )

    parsed = _parsed(
        [
            _stmt_txn(date="07/04/2026", amount="34.00", narration=narration),
            _stmt_txn(date="07/04/2026", amount="34.00", narration="BOOKS STORE"),
        ]
    )
    recon = await _reconcile(session_factory, parsed)

    assert recon["matched"] == []
    assert [entry["ambiguous"] for entry in recon["missing"]] == [True, True]


@pytest.mark.anyio
async def test_counterparty_tiebreak_ignores_a_different_card_namer(session_factory):
    """A row confirmed on a different card cannot be a candidate's transaction,
    so it must not spoil the tiebreak.

    Two same-card tax rows resolve by counterparty even though a third row on
    another card shares the amount and date and repeats one narration. Were the
    third row counted as a rival namer, the pair would demote on a card the
    candidates cannot belong to. Both rows the third line reaches are held by
    kept matches, so the third line is new.
    """
    await _seed_account(session_factory)
    async with session_factory() as session:
        session.add(
            Card(account_id=ACCOUNT_ID, card_mask="4111XXXXXXXX1111", label="Add-on 1")
        )
        session.add(
            Card(account_id=ACCOUNT_ID, card_mask="4111XXXXXXXX2222", label="Add-on 2")
        )
        await session.commit()

    cgst_id = await _seed_txn(
        session_factory,
        amount=Decimal("34.00"),
        counterparty="CGST ON FEE",
        raw_description="CGST ON FEE",
        card_mask="4111XXXXXXXX1111",
    )
    sgst_id = await _seed_txn(
        session_factory,
        amount=Decimal("34.00"),
        counterparty="SGST ON FEE",
        raw_description="SGST ON FEE",
        card_mask="4111XXXXXXXX1111",
    )

    parsed = _parsed(
        [
            CcTransaction(
                date="07/04/2026",
                narration="CGST ON FEE",
                amount="34.00",
                card_number="4111XXXXXXXX1111",
                transaction_type="debit",
            ),
            CcTransaction(
                date="07/04/2026",
                narration="SGST ON FEE",
                amount="34.00",
                card_number="4111XXXXXXXX1111",
                transaction_type="debit",
            ),
            CcTransaction(
                date="07/04/2026",
                narration="CGST ON FEE",
                amount="34.00",
                card_number="4111XXXXXXXX2222",
                transaction_type="debit",
            ),
        ]
    )
    recon = await _reconcile(session_factory, parsed)

    assert {entry["narration"]: entry["db_txn_id"] for entry in recon["matched"]} == {
        "CGST ON FEE": cgst_id,
        "SGST ON FEE": sgst_id,
    }
    assert [entry["stmt_idx"] for entry in recon["missing"]] == [2]
    assert recon["missing"][0]["ambiguous"] is False


@pytest.mark.anyio
async def test_two_candidates_without_narration_evidence_still_demote(session_factory):
    """The tiebreak only adds resolutions. Two DB rows tie with no reference
    and their counterparties appear in neither statement narration, so nothing
    singles a candidate out — the pair stays demoted rather than guessed.
    """
    await _seed_account(session_factory)
    await _seed_txn(
        session_factory,
        amount=Decimal("34.00"),
        counterparty="MERCHANT A",
        raw_description="MERCHANT A",
    )
    await _seed_txn(
        session_factory,
        amount=Decimal("34.00"),
        counterparty="MERCHANT B",
        raw_description="MERCHANT B",
    )

    parsed = _parsed(
        [
            _stmt_txn(date="07/04/2026", amount="34.00", narration="UNRELATED ONE"),
            _stmt_txn(date="07/04/2026", amount="34.00", narration="UNRELATED TWO"),
        ]
    )
    recon = await _reconcile(session_factory, parsed)

    assert recon["matched"] == []
    assert [entry["ambiguous"] for entry in recon["missing"]] == [True, True]


@pytest.mark.parametrize(
    ("alerts", "line_dates", "pairing", "new_rows"),
    [
        pytest.param(
            [("07/04/2026", None), ("07/04/2026", None)],
            ("07/04/2026", "07/04/2026"),
            {0: 0, 1: 1},
            0,
            id="same-day",
        ),
        pytest.param(
            [("08/04/2026", None), ("09/04/2026", None)],
            ("07/04/2026", "08/04/2026"),
            {0: 0, 1: 1},
            0,
            id="consecutive-days",
        ),
        pytest.param(
            [("07/04/2026", None)],
            ("07/04/2026", "07/04/2026", "07/04/2026"),
            {0: 0},
            2,
            id="more-lines-than-alerts",
        ),
        pytest.param(
            [("07/04/2026", None), ("07/04/2026", None), ("08/04/2026", None)],
            ("07/04/2026", "07/04/2026"),
            {0: 0, 1: 1},
            0,
            id="more-alerts-than-lines",
        ),
        pytest.param(
            [("07/04/2026", None), ("07/04/2026", "000000000001")],
            ("07/04/2026", "07/04/2026"),
            {},
            0,
            id="alert-with-reference",
        ),
    ],
)
@pytest.mark.anyio
async def test_equal_payments_with_blank_alerts_pair_in_date_order(
    session_factory, alerts, line_dates, pairing, new_rows
):
    """Equal card payments give equal lines and alerts that name nothing.

    Any pairing stores the same ledger, so the lines pair in date order. A
    statement never prints a purchase twice, so a line left over is a new row,
    and an alert left over stays as it is. A reprocess adds nothing. Without
    this check, a paired line is recorded again, or a real line is dropped. An
    alert with a reference can contradict a pairing. Then the lines wait for a
    person, and nothing is imported.
    """
    await _seed_account(session_factory)
    alert_ids = [
        await _seed_txn(
            session_factory,
            direction="credit",
            amount=Decimal("5000.00"),
            transaction_date=parse_cc_date(day),
            reference_number=reference,
            counterparty=None,
            raw_description=None,
            channel="upi",
            card_mask=None,
        )
        for day, reference in alerts
    ]
    parsed = _parsed([])
    parsed.payments_refunds = [
        _stmt_txn(
            date=day,
            amount="5,000.00",
            narration=f"UPI PAYMENT RECEIVED REF 00000000000{n}",
            direction="credit",
        )
        for n, day in enumerate(line_dates)
    ]

    recon = await _reconcile(session_factory, parsed)
    await enrich_matched_transactions(recon)
    imported, rows = await _import(session_factory, parsed, recon)

    assert {e["stmt_idx"]: e["db_txn_id"] for e in recon["matched"]} == {
        idx: alert_ids[n] for idx, n in pairing.items()
    }
    assert len(imported) == new_rows
    assert len(rows) == len(alerts) + new_rows
    if not pairing:
        assert all("ambiguous" in e["import_error"] for e in recon["missing"])

    again = await _reconcile(session_factory, parsed)
    await enrich_matched_transactions(again)
    _imported, rows_again = await _import(session_factory, parsed, again)
    assert len(rows_again) == len(rows)


@pytest.mark.anyio
async def test_a_reprocess_keeps_the_question_open(session_factory):
    """Verifies that reprocessing a statement keeps held rows open for user resolution.

    The alert is near the billed amount, so each line is held and recorded.

    Without this check, repeated processing drops unresolved rows and leaves duplicate
    records. Each held row keeps the copy of its own holder, and a copy with no
    holder takes the holder that a reprocess names. A copy that holds an add-on
    number takes the label that its card gets later, and a new label replaces
    an old one. A reprocess finds a copy by its narration when its
    counterparty differs.
    """
    await _seed_account(session_factory)
    await _seed_txn(session_factory, amount=Decimal("90.00"), counterparty="MERCHANT A")
    addon = ("ADDON 0000", "PRIMARY HOLDER")
    copies = []

    for persons, label in (
        (("PRIMARY HOLDER", None), None),
        (addon, None),
        (addon, "Old Label"),
        (addon, "Sample Person"),
    ):
        if label:
            async with session_factory() as session:
                card = await session.scalar(select(Card)) or Card(
                    account_id=ACCOUNT_ID, card_mask="XX0000"
                )
                card.label = label
                session.add(card)
                await session.commit()
        parsed = _parsed(
            [
                _stmt_txn(
                    date="07/04/2026",
                    amount="91.00",
                    narration="MERCHANT A 356",
                    counterparty="MERCHANT A",
                    person=p,
                )
                for p in persons
            ]
        )
        recon = await _reconcile(session_factory, parsed)
        _imported, rows = await _import(
            session_factory, parsed, recon, due_date="20/05/2026"
        )
        copies.append(
            {
                e["person"]: e["imported_txn_id"]
                for e in held_rows(cast(Reconciliation, recon))
            }
        )

    held = held_rows(cast(Reconciliation, recon))
    by_id = {row.id: row for row in rows}

    assert len(rows) == 3
    # The add-on row keeps its copy when its card gets a label.
    assert copies[1] == copies[2]
    assert sorted(
        (by_id[entry["imported_txn_id"]].card_holder, entry["person"]) for entry in held
    ) == [("Primary Holder", "PRIMARY HOLDER"), ("Sample Person", "ADDON 0000")]


@pytest.mark.anyio
async def test_a_line_a_parser_missed_before_is_recorded(session_factory):
    """Verifies that newly discovered statement lines import as distinct transactions.

    Without this protection, new lines reuse existing copies and miss legitimate
    purchases.
    """
    await _seed_account(session_factory)
    before = _parsed(
        [_stmt_txn(date="07/04/2026", amount="90.00", narration=NARRATION)]
    )
    after = _parsed(
        [
            _stmt_txn(date="07/04/2026", amount="90.00", narration=NARRATION),
            _stmt_txn(date="07/04/2026", amount="90.00", narration=NARRATION),
            _stmt_txn(date="07/04/2026", amount="90.00", narration=NARRATION),
        ]
    )

    recon = await _reconcile(session_factory, before)
    await _import(session_factory, before, recon)

    sizes = []
    for _ in range(3):
        recon = await _reconcile(session_factory, after)
        _imported, rows = await _import(session_factory, after, recon)
        sizes.append(len(rows))

    assert sizes == [3, 3, 3]


@pytest.mark.anyio
async def test_a_held_row_is_never_bound_to_a_neighbours_copy(session_factory):
    """Verifies that a held row binds only to a copy of its own line.

    An earlier statement recorded a refund of the same merchant and a purchase
    of another merchant, at this amount on this day. Without this check, a held
    line binds to one of them and the purchase is lost.
    """
    await _seed_account(session_factory)

    earlier = _parsed(
        [_stmt_txn(date="07/04/2026", amount="500.00", narration="OTHER SHOP PUNE")]
    )
    earlier.payments_refunds = [
        _stmt_txn(date="07/04/2026", amount="500.00", narration="SAMPLE FUEL PUNE")
    ]
    recon = await _reconcile(session_factory, earlier)
    _imported, before = await _import(session_factory, earlier, recon)

    await _seed_txn(
        session_factory,
        amount=Decimal("500.00"),
        counterparty="SAMPLE FUEL",
        raw_description="SAMPLE FUEL",
    )
    parsed = _parsed(
        [
            _stmt_txn(date="07/04/2026", amount="500.00", narration="SAMPLE FUEL PUNE"),
            _stmt_txn(
                date="07/04/2026", amount="500.00", narration="SAMPLE FUEL STN PUNE"
            ),
        ]
    )

    recon = await _reconcile(session_factory, parsed)
    imported, rows = await _import(session_factory, parsed, recon)

    assert [entry["ambiguous"] for entry in recon["missing"]] == [True, True]
    assert [entry["imported_txn_id"] for entry in recon["missing"]] == [None, None]
    assert imported == []
    assert len(rows) == len(before) + 1


@pytest.mark.anyio
async def test_a_fuel_surcharge_is_held_for_a_person(session_factory, monkeypatch):
    """Verifies that the reconciler holds surcharged transactions for user review when
    merchants match.

    Without this check, the reconciler does not hold the row or name the stored row
    as its candidate. The row is recorded, and Telegram offers the stored row. A
    prompt that fails is written to the upload's error, so a person sees it.
    An exact line keeps the stored row, but a second alert in the group is
    free, so the surcharged line is still held and asked about. A statement
    that does not reconcile holds the row, and the owner's import asks too.
    """
    await _seed_account(session_factory)
    stored_id, _free_id = [
        await _seed_txn(
            session_factory,
            amount=Decimal("2500.00"),
            transaction_date=parse_cc_date(day),
            counterparty="SAMPLE ENTERPRISES",
            raw_description=None,
        )
        for day in ("07/04/2026", "09/04/2026")
    ]
    parsed = _parsed(
        [
            _stmt_txn(date=day, amount=amount, narration="MW SAMPLE ENTERPRISES Pune")
            for day, amount in (("08/04/2026", "2,500.00"), ("06/04/2026", "2,529.00"))
        ]
    )
    parsed.reconciliation.reconciled = False

    recon = await _reconcile(session_factory, parsed)

    assert [entry["db_txn_id"] for entry in recon["matched"]] == [stored_id]
    assert recon["missing"][0]["ambiguous"] is True
    assert recon["missing"][0]["candidate_transaction_ids"] == [stored_id]

    imported, rows = await _import(session_factory, parsed, recon)
    assert (imported, len(rows)) == ([], 2)
    async with session_factory() as session:
        upload = await session.scalar(select(StatementUpload))
        upload.reconciliation_data = reconciliation_to_json(recon)
        await session.commit()
        upload_id = upload.id

    prompts = []

    async def send(payload, chat_id):
        prompts.append([candidate["id"] for candidate in payload["candidates"]])

    async def fail(payload, chat_id):
        raise RuntimeError("telegram down")

    monkeypatch.setattr("financial_dashboard.db.async_session", session_factory)
    monkeypatch.setattr(
        "financial_dashboard.services.reminders.async_session", session_factory
    )
    monkeypatch.setattr(
        "financial_dashboard.services.settings.get_telegram_chat_id", lambda: 1
    )
    monkeypatch.setattr(
        "financial_dashboard.services.telegram.send_settlement_prompt", send
    )
    async with session_factory() as session:
        review = await review_held_rows(
            session,
            "cc",
            upload_id,
            [HeldRowChoice(recon["missing"][0]["row_key"], "import")],
        )
    assert len(review.imported_ids) == 1
    assert prompts == [[stored_id]]

    monkeypatch.setattr(
        "financial_dashboard.services.telegram.send_settlement_prompt", fail
    )
    await ask_about_held_rows(upload_id)
    async with session_factory() as session:
        upload = await session.get(StatementUpload, upload_id)
        assert "prompt for held rows failed" in upload.error


@pytest.mark.anyio
async def test_a_folded_alert_is_never_handed_out_as_a_copy(session_factory):
    """Verifies that a folded card alert never counts as a statement's recorded copy.

    Without this rule, a later fold can delete the purchase itself.
    """
    await _seed_account(session_factory)
    alert_id = await _seed_txn(
        session_factory,
        amount=Decimal("2500.00"),
        counterparty="SAMPLE ENTERPRISES",
        raw_description=None,
        card_mask="1111",
    )
    parsed = _parsed(
        [
            _stmt_txn(
                date="07/04/2026",
                amount="2,529.00",
                narration="MW SAMPLE ENTERPRISES Pune",
            )
        ]
    )

    recon = await _reconcile(session_factory, parsed)
    await _import(session_factory, parsed, recon)
    async with session_factory() as session:
        upload = (
            await session.scalars(
                select(StatementUpload).order_by(StatementUpload.id.desc())
            )
        ).first()
        upload.reconciliation_data = reconciliation_to_json(recon)
        await session.commit()
        upload_id = upload.id

    [entry] = held_rows(cast(Reconciliation, recon))
    async with session_factory() as session:
        folded = await answer(
            session, upload_id, entry["stmt_idx"], row_digest(entry), alert_id
        )
    assert folded.outcome == "merged"

    recon = await _reconcile(session_factory, parsed)
    _imported, rows = await _import(session_factory, parsed, recon)

    assert alert_id in [row.id for row in rows]
    assert alert_id not in [entry.get("imported_txn_id") for entry in recon["missing"]]


@pytest.mark.anyio
async def test_another_merchant_is_a_second_purchase(session_factory):
    """Verifies that statement rows for different merchants import as distinct
    purchases.

    Without this check, unrelated purchases with similar amounts prompt unnecessary
    merges.
    """
    await _seed_account(session_factory)
    stored_id = await _seed_txn(
        session_factory,
        amount=Decimal("2500.00"),
        counterparty="SAMPLE PHARMACY",
        raw_description="SAMPLE PHARMACY",
    )
    parsed = _parsed(
        [_stmt_txn(date="07/04/2026", amount="2,529.00", narration=NARRATION)]
    )

    recon = await _reconcile(session_factory, parsed)
    imported, rows = await _import(session_factory, parsed, recon)

    assert recon["missing"][0]["ambiguous"] is False
    assert recon["missing"][0]["candidate_transaction_ids"] == []
    assert len(imported) == 1
    assert sorted(row.amount for row in rows) == [
        Decimal("2500.00"),
        Decimal("2529.00"),
    ]
    assert stored_id in [row.id for row in rows]


@pytest.mark.anyio
async def test_a_banded_row_does_not_outrank_an_exact_match_a_day_away(
    session_factory,
):
    """Verifies that exact amount matches take priority over nearby amounts from the
    same day.

    Without this rule, a nearby surcharge steals the match and leaves the real purchase
    unlinked.
    """
    await _seed_account(session_factory)
    near_id = await _seed_txn(session_factory, amount=Decimal("995.00"))
    exact_id = await _seed_txn(
        session_factory,
        amount=Decimal("1000.00"),
        transaction_date=parse_cc_date("06/04/2026"),
    )
    parsed = _parsed(
        [_stmt_txn(date="07/04/2026", amount="1,000.00", narration=NARRATION)]
    )

    recon = await _reconcile(session_factory, parsed)
    imported, rows = await _import(session_factory, parsed, recon)

    assert [entry["db_txn_id"] for entry in recon["matched"]] == [exact_id]
    amounts = {row.id: row.amount for row in rows}
    assert amounts == {near_id: Decimal("995.00"), exact_id: Decimal("1000.00")}
    assert imported == []


@pytest.mark.anyio
async def test_two_exact_matches_inside_the_band_both_match(session_factory):
    """Verifies that distinct transactions with exact matches pair directly when their
    amounts sit inside the band.

    Without this rule, contention demotes valid matches to ambiguous prompts.
    """
    await _seed_account(session_factory)
    low_id = await _seed_txn(
        session_factory, amount=Decimal("149.00"), counterparty="SAMPLE CAFE"
    )
    high_id = await _seed_txn(
        session_factory, amount=Decimal("150.00"), counterparty="SAMPLE CAFE"
    )
    parsed = _parsed(
        [
            _stmt_txn(date="07/04/2026", amount="149.00", narration="SAMPLE CAFE Pune"),
            _stmt_txn(
                date="07/04/2026", amount="150.00", narration="SAMPLE CAFE Mumbai"
            ),
        ]
    )

    recon = await _reconcile(session_factory, parsed)
    imported, rows = await _import(session_factory, parsed, recon)

    assert sorted(entry["db_txn_id"] for entry in recon["matched"]) == [
        low_id,
        high_id,
    ]
    assert recon["missing"] == []
    assert imported == []
    assert {row.id: row.amount for row in rows} == {
        low_id: Decimal("149.00"),
        high_id: Decimal("150.00"),
    }


@pytest.mark.anyio
async def test_a_foreign_alert_takes_the_statement_rupees(session_factory):
    """Verifies that a statement line pairs with the foreign-currency alert of
    its merchant, and that the alert row takes the rupee amount. An alert
    name that the statement narration continues takes the narration.

    Without this rule, the statement imports a second row for the same spend.
    """
    await _seed_account(session_factory)
    async with session_factory() as session:
        session.add(
            Card(account_id=ACCOUNT_ID, card_mask="4111XXXXXXXX7788", label="Add-on")
        )
        await session.commit()
    # The statement stamps the primary card on the add-on's line.
    alert_id = await _seed_txn(
        session_factory,
        amount=Decimal("30.00"),
        currency="USD",
        counterparty="SWIGGY LIMITED",
        card_mask="4111XXXXXXXX7788",
    )
    # A name inside a longer word is another merchant.
    other_id = await _seed_txn(
        session_factory,
        amount=Decimal("12.00"),
        currency="USD",
        counterparty="CAF",
    )
    # Punctuation is a word separator, so this alert pairs with "SAMPLEMAIL COM".
    mail_id = await _seed_txn(
        session_factory,
        amount=Decimal("20.00"),
        currency="USD",
        counterparty="SAMPLEMAIL.COM",
    )
    # An edge symbol is part of the name, so this alert is another merchant.
    rival_id = await _seed_txn(
        session_factory,
        amount=Decimal("20.00"),
        currency="USD",
        counterparty="SAMPLEMAIL*",
    )
    # A rupee amount set by hand pairs like a foreign alert, even when the
    # billed amount is outside the settlement band.
    manual_id = await _seed_txn(
        session_factory,
        amount=Decimal("950.00"),
        counterparty="SAMPLEHOST",
        amount_source="manual",
    )
    # The lower billed amount no longer pays the payable it settled.
    async with session_factory() as session:
        session.add(
            Receivable(
                kind="payable",
                person="Friend A",
                amount=Decimal("950.00"),
                status="settled",
                links=[ReceivableLink(transaction_id=manual_id, role="payment")],
            )
        )
        await session.commit()
    # A manual row that a line matched by amount cannot pair with a second
    # line too. The second line is a new charge and imports.
    matched_manual_id = await _seed_txn(
        session_factory,
        amount=Decimal("700.00"),
        counterparty="SAMPLESHOP",
        amount_source="manual",
    )
    parsed = _parsed(
        [
            _stmt_txn(date="07/04/2026", amount="2,529.00", narration=NARRATION),
            _stmt_txn(date="07/04/2026", amount="999.00", narration="SAMPLE CAFE"),
            _stmt_txn(date="07/04/2026", amount="1,650.00", narration="SAMPLEMAIL COM"),
            _stmt_txn(date="07/04/2026", amount="914.00", narration="SAMPLEHOST US"),
            _stmt_txn(
                date="07/04/2026", amount="700.00", narration="SHOP 42 SAMPLE MARKET"
            ),
            _stmt_txn(date="07/04/2026", amount="350.00", narration="SAMPLESHOP PAY"),
        ]
    )

    recon = await _reconcile(session_factory, parsed)
    imported, _rows = await _import(session_factory, parsed, recon)
    await enrich_matched_transactions(recon)
    again = await _reconcile(session_factory, parsed)

    assert sorted(entry["db_txn_id"] for entry in recon["matched"]) == [
        alert_id,
        mail_id,
        manual_id,
        matched_manual_id,
    ]
    # A line with no foreign candidate is new and imports.
    assert [entry["ambiguous"] for entry in recon["missing"]] == [False, False]
    assert [txn.amount for txn in imported] == [Decimal("999.00"), Decimal("350.00")]
    async with session_factory() as session:
        rows = {
            row.id: (row.amount, row.currency)
            for row in (await session.scalars(select(Transaction))).all()
        }
        sources = {
            row.id: row.amount_source
            for row in (await session.scalars(select(Transaction))).all()
        }
        names = {
            row.id: row.counterparty
            for row in (await session.scalars(select(Transaction))).all()
        }
        status = await session.scalar(select(Receivable.status))
    assert rows[alert_id] == (Decimal("2529.00"), "INR")
    assert rows[other_id] == (Decimal("12.00"), "USD")
    assert rows[mail_id] == (Decimal("1650.00"), "INR")
    assert rows[rival_id] == (Decimal("20.00"), "USD")
    assert rows[manual_id] == (Decimal("914.00"), "INR")
    assert rows[matched_manual_id] == (Decimal("700.00"), "INR")
    assert sources[manual_id] == sources[matched_manual_id] == "bank"
    assert status == "open"
    # A cut alert name takes the full narration. Any other name stays.
    assert names[alert_id] == NARRATION.strip()
    assert names[manual_id] == "SAMPLEHOST US"
    assert names[mail_id] == "SAMPLEMAIL.COM"
    assert names[matched_manual_id] == "SAMPLESHOP"
    assert len(rows) == 8
    # A reprocess pairs the converted row by amount and imports nothing.
    assert sorted(entry["db_txn_id"] for entry in again["matched"]) == sorted(
        [alert_id, mail_id, manual_id, matched_manual_id] + [txn.id for txn in imported]
    )
    assert again["missing"] == []


@pytest.mark.anyio
async def test_a_printed_foreign_amount_picks_the_alert(session_factory):
    """Verifies that a line that prints its foreign amount pairs only with an
    alert of that currency and amount, and that a reprocess adds no row.

    The amount tells apart two charges at one shop on nearby days. It also lets
    a cut alert name pair. An equal amount at another merchant does not pair,
    and nor does another amount or currency at the same merchant.
    """
    await _seed_account(session_factory)
    alerts = [
        ("SAMPLE MART PLAZA", "31.00", "SGD", "07/04/2026", "bank"),
        ("SAMPLE MART PLAZA", "45.00", "SGD", "08/04/2026", "bank"),
        ("SAMPLE GARDEN TEA CAF", "12.00", "SGD", "07/04/2026", "bank"),
        ("SAMPLEHOST", "950.00", "INR", "07/04/2026", "manual"),
        ("SAMPLE BAR", "9.00", "SGD", "07/04/2026", "bank"),
        ("SAMPLE BAR", "14.00", "THB", "07/04/2026", "bank"),
    ]
    alert_ids = [
        await _seed_txn(
            session_factory,
            counterparty=name,
            amount=Decimal(amount),
            currency=currency,
            transaction_date=parse_cc_date(date),
            amount_source=amount_source,
        )
        for name, amount, currency, date, amount_source in alerts
    ]
    parsed = _parsed(
        [
            _stmt_txn(
                date=date,
                amount=amount,
                narration=f"{merchant} {printed}",
                counterparty=merchant,
            )
            for date, amount, merchant, printed in [
                (
                    "07/04/2026",
                    "2,170.00",
                    "SAMPLE MART PLAZA, Townsville",
                    "SGD 31.00",
                ),
                (
                    "08/04/2026",
                    "3,150.00",
                    "SAMPLE MART PLAZA, Townsville",
                    "SGD 45.00",
                ),
                (
                    "07/04/2026",
                    "840.00",
                    "SAMPLE GARDEN TEA CAFE, Townsville",
                    "SGD 12.00",
                ),
                ("07/04/2026", "1,020.00", "SAMPLEHOST, Townsville", "SGD 14.50"),
                ("07/04/2026", "630.00", "OTHER SHOP, Townsville", "SGD 9.00"),
                ("07/04/2026", "980.00", "SAMPLE BAR, Townsville", "SGD 14.00"),
            ]
        ]
    )

    recon = await _reconcile(session_factory, parsed)
    imported, _rows = await _import(session_factory, parsed, recon)
    await enrich_matched_transactions(recon)
    again = await _reconcile(session_factory, parsed)
    reimported, rows = await _import(session_factory, parsed, again)

    stored = {row.id: (row.counterparty, row.amount, row.currency) for row in rows}
    assert [stored[alert_id] for alert_id in alert_ids] == [
        ("SAMPLE MART PLAZA, Townsville", Decimal("2170.00"), "INR"),
        ("SAMPLE MART PLAZA, Townsville", Decimal("3150.00"), "INR"),
        ("SAMPLE GARDEN TEA CAFE, Townsville", Decimal("840.00"), "INR"),
        ("SAMPLEHOST, Townsville", Decimal("1020.00"), "INR"),
        ("SAMPLE BAR", Decimal("9.00"), "SGD"),
        ("SAMPLE BAR", Decimal("14.00"), "THB"),
    ]
    assert [row.amount for row in imported] == [Decimal("630.00"), Decimal("980.00")]
    assert reimported == []


@pytest.mark.anyio
async def test_a_parsed_counterparty_names_the_row_and_the_narration_stays_raw(
    session_factory,
):
    """A statement line with a parsed counterparty names the row by it.

    The matched cut alert name takes the counterparty, not the narration with
    its rail prefix. An older cut name that still has the rail prefix takes it
    too. The imported line takes the counterparty and keeps the raw narration.
    """
    await _seed_account(session_factory)
    alert_id = await _seed_txn(session_factory, counterparty="SAMPLE STO")
    old_id = await _seed_txn(
        session_factory, amount=Decimal("300.00"), counterparty="Upi-other Sh"
    )
    parsed = _parsed(
        [
            _stmt_txn(
                date="07/04/2026",
                amount="450.00",
                narration="UPI-SAMPLE STORE",
                counterparty="SAMPLE STORE",
            ),
            _stmt_txn(
                date="07/04/2026",
                amount="300.00",
                narration="UPI-OTHER SHOP",
                counterparty="OTHER SHOP",
            ),
            _stmt_txn(
                date="07/04/2026",
                amount="999.00",
                narration="SAMPLESHOP 356",
                counterparty="SAMPLESHOP",
            ),
        ]
    )

    recon = await _reconcile(session_factory, parsed)
    await enrich_matched_transactions(recon)
    imported, _rows = await _import(session_factory, parsed, recon)

    async with session_factory() as session:
        alert = await session.get(Transaction, alert_id)
        old = await session.get(Transaction, old_id)
        assert alert is not None and old is not None
        assert (alert.counterparty, old.counterparty) == ("SAMPLE STORE", "OTHER SHOP")
    assert [(t.counterparty, t.raw_description) for t in imported] == [
        ("SAMPLESHOP", "SAMPLESHOP 356")
    ]


@pytest.mark.anyio
async def test_the_backfill_gives_a_cut_name_the_last_narration(session_factory):
    """Verifies that the backfill writes a stored narration only on apply.

    Two statements matched one cut alert name, and the later narration is
    longer. A dry run writes nothing. One apply gives the last narration, and
    a second apply changes nothing.
    """
    await _seed_account(session_factory)
    txn_id = await _seed_txn(session_factory, counterparty="SAMPLE SW")
    async with session_factory() as session:
        for narration in ("SAMPLE SW SHOP", "SAMPLE*SW SHOP PUNE"):
            parsed = _parsed(
                [_stmt_txn(date="07/04/2026", amount="450.00", narration=narration)]
            )
            session.add(
                StatementUpload(
                    account_id=ACCOUNT_ID,
                    bank="hdfc",
                    filename="statement.pdf",
                    file_path="/nonexistent/statement.pdf",
                    reconciliation_data=reconciliation_to_json(
                        await _reconcile(session_factory, parsed)
                    ),
                )
            )
        await session.commit()

    async def name() -> str | None:
        async with session_factory() as session:
            return (await session.get(Transaction, txn_id)).counterparty

    async with session_factory() as session:
        dry = await backfill_narrations(session, apply=False)
    assert await name() == "SAMPLE SW"
    async with session_factory() as session:
        applied = await backfill_narrations(session, apply=True)
    async with session_factory() as session:
        again = await backfill_narrations(session, apply=True)

    assert [(c.old, c.new) for c in dry] == [("SAMPLE SW", "SAMPLE*SW SHOP PUNE")]
    assert applied == dry
    assert await name() == "SAMPLE*SW SHOP PUNE"
    assert again == []


@pytest.mark.parametrize(
    ("alerts", "lines", "paired"),
    [
        pytest.param(
            [("13.00", "EUR", "07/04/2026"), ("13.00", " eur ", "07/04/2026")],
            [("07/04/2026", "1,300.00")] * 2,
            True,
            id="interchangeable",
        ),
        pytest.param(
            [("13.00", "EUR", "07/04/2026"), ("26.00", "EUR", "07/04/2026")],
            [("07/04/2026", "1,300.00")] * 2,
            False,
            id="unequal-amounts",
        ),
        pytest.param(
            [("13.00", "EUR", "07/04/2026"), ("13.00", "EUR", "09/04/2026")],
            [("06/04/2026", "1,300.00"), ("08/04/2026", "1,300.00")],
            False,
            id="overlapping-lines",
        ),
        pytest.param(
            [("1005.00", "INR", "07/04/2026"), ("13.00", "EUR", "07/04/2026")],
            [("07/04/2026", "1,000.00"), ("07/04/2026", "1,300.00")],
            False,
            id="held-rupee-line-contends",
        ),
        pytest.param(
            [("1300.00", "INR", "07/04/2026"), ("13.00", "EUR", "07/04/2026")],
            [("07/04/2026", "1,300.00"), ("07/04/2026", "2,600.00")],
            False,
            id="matched-rupee-line-contends",
        ),
        pytest.param(
            [("1300.00", " inr ", "07/04/2026")],
            [("07/04/2026", "2,600.00")],
            False,
            id="rupee-row-with-loose-currency",
        ),
    ],
)
@pytest.mark.anyio
async def test_alike_foreign_alerts_pair_only_when_certain(
    session_factory, alerts, lines, paired
):
    """Verifies that lines and alerts of one merchant pair only when every line
    that can name an alert agrees on the pairing, and that a reprocess adds no row.

    Without this rule, a line can take the rupee amount of another spend.
    """
    await _seed_account(session_factory)
    alert_ids = [
        await _seed_txn(
            session_factory,
            amount=Decimal(amount),
            currency=currency,
            transaction_date=parse_cc_date(date),
            counterparty="SAMPLE BAR",
        )
        for amount, currency, date in alerts
    ]
    foreign_ids = [
        txn_id
        for txn_id, alert in zip(alert_ids, alerts)
        if alert[1].strip().upper() != "INR"
    ]
    parsed = _parsed(
        [
            _stmt_txn(date=date, amount=amount, narration="SAMPLE BAR")
            for date, amount in lines
        ]
    )

    recon = await _reconcile(session_factory, parsed)

    paired_ids = [e["db_txn_id"] for e in recon["matched"] if "foreign_amount" in e]
    await _import(session_factory, parsed, recon)
    await enrich_matched_transactions(recon)
    again = await _reconcile(session_factory, parsed)
    reimported, rows = await _import(session_factory, parsed, again)

    # An uncertain line pairs with nothing and imports as before.
    assert sorted(paired_ids) == (foreign_ids if paired else [])
    stored = {row.id: (row.amount, row.currency) for row in rows}
    if paired:
        assert {stored[i] for i in foreign_ids} == {(Decimal("1300.00"), "INR")}
    else:
        # An unpaired alert keeps its own amount and currency.
        assert [stored[i] for i in alert_ids] == [
            (Decimal(amount), currency) for amount, currency, _date in alerts
        ]
    # A reprocess imports nothing more.
    assert reimported == []
