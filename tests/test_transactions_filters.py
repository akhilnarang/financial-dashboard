import datetime
import html
import re
from decimal import Decimal
from urllib.parse import parse_qs, urlsplit

import pytest
from sqlalchemy import null, select

from financial_dashboard.db.models import Card, Transaction, TransactionTag
from tests.conftest import MISSING_ACCOUNT_ID, ensure_account

pytestmark = pytest.mark.anyio

# Every seeded row is dated, so undated=1 only matches a row that sets it NULL.
DATED = datetime.date(2026, 6, 15)


async def _seed(session):
    rows = [
        Transaction(
            bank="hdfc",
            email_type="x",
            direction="debit",
            amount=Decimal("100"),
            category="groceries",
            currency="INR",
            transaction_date=DATED,
        ),
        Transaction(
            bank="hdfc",
            email_type="x",
            direction="credit",
            amount=Decimal("500"),
            category="repayment",
            counterparty="MOM",
            currency="INR",
            transaction_date=DATED,
        ),
        Transaction(
            bank="hdfc",
            email_type="x",
            direction="debit",
            amount=Decimal("10"),
            category="self_transfer",
            currency="INR",
            transaction_date=DATED,
        ),
        Transaction(
            bank="hdfc",
            email_type="x",
            direction="debit",
            amount=Decimal("7"),
            category="unknown",
            currency="INR",
            transaction_date=DATED,
        ),
        Transaction(
            bank="hdfc",
            email_type="x",
            direction="debit",
            amount=Decimal("9"),
            category=None,
            currency="INR",
            transaction_date=DATED,
        ),
        Transaction(
            bank="hdfc",
            email_type="x",
            direction="debit",
            amount=Decimal("3"),
            category="dining",
            currency="USD",
            transaction_date=DATED,
        ),
    ]
    session.add_all(rows)
    await session.flush()


def _count_rows(html: str) -> int:
    # Each rendered row links to /transactions/<id>/detail, and nothing else on
    # the page does, so this is a stable per-row marker.
    return html.count("/detail")


def _transaction_rows_html(page: str) -> str:
    """Limit amount assertions to rows, excluding the new totals cards."""
    match = re.search(r"<tbody>(.*?)</tbody>", page, flags=re.DOTALL)
    assert match is not None
    return match.group(1)


async def _seed_null_currency(session):
    """A row whose currency really is SQL NULL — the branch INR_OR_NULL exists for.

    ``Transaction.currency`` carries ``default="INR"``, so constructing the row with
    ``currency=None`` stores the string ``"INR"``: the fixture would seed an ordinary
    rupee row and every assertion below it would pass without the NULL branch ever
    being reached. ``null()`` is what forces the real SQL NULL, and the value is read
    back out of the database rather than off the instance, so the fixture cannot go
    back to seeding an ``"INR"`` row without this failing.
    """
    row = Transaction(
        bank="hdfc",
        email_type="x",
        direction="debit",
        amount=Decimal("11"),
        category="dining",
        currency=null(),
        transaction_date=DATED,
    )
    session.add(row)
    await session.flush()
    stored = (
        await session.execute(
            select(Transaction.currency).where(Transaction.id == row.id)
        )
    ).scalar_one()
    assert stored is None, f"the fixture stored {stored!r}, not NULL"


async def test_non_inr_zero_lists_inr_and_null_currency_rows(client, session):
    await _seed(session)
    await _seed_null_currency(session)
    r = await client.get("/transactions?non_inr=0")
    assert r.status_code == 200
    # The 5 INR seed rows plus the NULL-currency one; the USD row is excluded.
    assert _count_rows(r.text) == 6
    assert "3.00" not in _transaction_rows_html(r.text)  # the USD dining row

    foreign = await client.get("/transactions?non_inr=1")
    assert _count_rows(foreign.text) == 1  # the USD row alone

    # An omitted non_inr is no filter: USD and NULL dining rows both list.
    r = await client.get("/transactions?category=dining")
    assert _count_rows(r.text) == 2


async def test_currency_filter_selects_rows_and_preserves_links(client, session):
    await _seed(session)
    await _seed_null_currency(session)
    session.add(
        Transaction(
            bank="hdfc",
            email_type="x",
            direction="debit",
            amount=Decimal("4"),
            category="dining",
            currency="EUR",
            transaction_date=DATED,
        )
    )
    await session.flush()

    usd = await client.get("/transactions?currency=USD")
    assert usd.status_code == 200
    assert _count_rows(usd.text) == 1
    assert "3.00" in _transaction_rows_html(usd.text)
    assert re.search(
        r'<select name="currency" id="currency-filter">.*?<option value="USD" selected>',
        usd.text,
        flags=re.DOTALL,
    )
    assert 'class="filter-clear"' in usd.text
    hrefs = [html.unescape(h) for h in re.findall(r'href="([^"]+)"', usd.text)]
    sort_link = next(h for h in hrefs if "sort=amount" in h)
    preset_link = re.search(r'<a href="([^"]+)" class="date-preset[^>]*>', usd.text)
    assert preset_link is not None
    for link in (sort_link, preset_link.group(1)):
        assert parse_qs(urlsplit(link).query).get("currency") == ["USD"]

    inr = await client.get("/transactions?currency=inr")
    inr_rows = _transaction_rows_html(inr.text)
    assert _count_rows(inr.text) == 6
    assert "11.00" in inr_rows
    assert "3.00" not in inr_rows
    assert "4.00" not in inr_rows

    eur = await client.get("/transactions?currency=EUR")
    eur_rows = _transaction_rows_html(eur.text)
    assert _count_rows(eur.text) == 1
    assert "4.00" in eur_rows
    assert "3.00" not in eur_rows
    assert "11.00" not in eur_rows


async def test_tag_filter_selects_tagged_rows_and_renders_pills(client, session):
    transactions = [
        Transaction(
            bank="hdfc",
            email_type="x",
            direction="debit",
            amount=Decimal("21"),
            category="dining",
            currency="INR",
            transaction_date=DATED,
        ),
        Transaction(
            bank="hdfc",
            email_type="x",
            direction="debit",
            amount=Decimal("22"),
            category="dining",
            currency="INR",
            transaction_date=DATED,
        ),
        Transaction(
            bank="hdfc",
            email_type="x",
            direction="debit",
            amount=Decimal("23"),
            category="dining",
            currency="INR",
            transaction_date=DATED,
        ),
    ]
    session.add_all(transactions)
    await session.flush()
    first, second, third = transactions
    session.add_all(
        [
            TransactionTag(transaction_id=first.id, tag="2026-trip"),
            TransactionTag(transaction_id=first.id, tag="reimbursable"),
            TransactionTag(transaction_id=second.id, tag="2026-trip"),
            TransactionTag(transaction_id=third.id, tag="work"),
        ]
    )
    await session.commit()

    page = await client.get("/transactions?tag=2026-trip")
    assert page.status_code == 200
    assert _count_rows(page.text) == 2
    rows = _transaction_rows_html(page.text)
    assert "21.00" in rows
    assert "22.00" in rows
    assert "23.00" not in rows
    assert re.search(
        r'<select name="tag" id="tag-filter">.*?<option value="2026-trip" selected>#2026-trip</option>',
        page.text,
        flags=re.DOTALL,
    )
    assert 'class="filter-clear"' in page.text
    hrefs = [html.unescape(h) for h in re.findall(r'href="([^"]+)"', page.text)]
    sort_link = next(h for h in hrefs if "sort=amount" in h)
    preset_link = re.search(r'<a href="([^"]+)" class="date-preset[^>]*>', page.text)
    assert preset_link is not None
    for link in (sort_link, preset_link.group(1)):
        assert parse_qs(urlsplit(link).query).get("tag") == ["2026-trip"]
    assert re.search(r'<a href="/transactions\?tag=2026-trip" class="tag-pill"', rows)
    assert "#2026-trip</a>" in rows

    upper = await client.get("/transactions?tag=2026-TRIP")
    assert upper.status_code == 200
    assert _count_rows(upper.text) == 2

    hashed = await client.get("/transactions?tag=%232026-trip")
    assert hashed.status_code == 200
    assert _count_rows(hashed.text) == 2

    detail = await client.get(f"/transactions/{first.id}/detail")
    assert detail.status_code == 200
    assert re.search(
        r'<input id="detail-tags-\d+"[^>]*value="2026-trip, reimbursable"',
        detail.text,
    )


async def test_provisional_lists_only_unconfirmed_screenshot_rows(client, session):
    """Only a bare, live screenshot row waits for a bank source to confirm it."""
    await _seed(session)
    for amount, source, voided in (
        ("41", "screenshot", False),
        ("42", "screenshot+sms", False),
        ("43", "screenshot", True),
    ):
        session.add(
            Transaction(
                bank="sbi",
                email_type="upi_screenshot",
                direction="credit",
                amount=Decimal(amount),
                source=source,
                voided=voided,
                currency="INR",
                transaction_date=DATED,
            )
        )
    await session.flush()

    r = await client.get("/transactions?provisional=1")
    rows = _transaction_rows_html(r.text)
    assert _count_rows(r.text) == 1
    assert "41.00" in rows
    assert "Provisional" in rows
    assert 'aria-label="Clear filters"' in r.text

    every = _transaction_rows_html((await client.get("/transactions")).text)
    # The confirmed row and the voided row have no badge.
    assert every.count(">Provisional<") == 1


# ---------------------------------------------------------------------------
# ?scope= — the account perimeter a cashflow figure was drawn over.
#
# The report is bank-scoped, so every one of its drill-throughs has to be able to
# say so, or the rows behind a figure's link are not the rows it counted. The
# three scopes partition the table, so each test below seeds a row in *every*
# scope: each is a decoy for the other two, and an unfiltered listing cannot pass.
# ---------------------------------------------------------------------------

DEBIT_CARD_ACCOUNT_ID = 3
UNKNOWN_TYPE_ACCOUNT_ID = 4


async def _add(
    session,
    *,
    amount,
    account_id,
    category="groceries",
    direction="debit",
    counterparty=None,
):
    session.add(
        Transaction(
            bank="hdfc",
            email_type="x",
            direction=direction,
            amount=Decimal(amount),
            category=category,
            counterparty=counterparty,
            currency="INR",
            transaction_date=DATED,
            account_id=account_id,
        )
    )
    await session.flush()


async def _seed_every_scope(session):
    """One row in each scope, each with an amount no other row shares.

    A debit card is bank money moving immediately, so it is *bank* scope even
    though nothing in prod is typed that way yet; an account type nothing
    recognizes and a link to an account row that does not exist are both
    *unaccounted*, which is the complement and cannot be reached any other way
    (``Account.type`` is non-null in the ORM).
    """
    await _add(
        session,
        amount="1000",
        account_id=await ensure_account(session, 1, "bank_account"),
    )
    await _add(
        session,
        amount="2000",
        account_id=await ensure_account(session, DEBIT_CARD_ACCOUNT_ID, "debit_card"),
    )
    await _add(
        session,
        amount="3000",
        account_id=await ensure_account(session, 2, "credit_card"),
    )
    await _add(
        session,
        amount="4000",
        account_id=await ensure_account(session, UNKNOWN_TYPE_ACCOUNT_ID, "wallet"),
    )
    await _add(session, amount="5000", account_id=MISSING_ACCOUNT_ID)
    await _add(session, amount="6000", account_id=None)


async def test_the_three_scopes_partition_the_table(client, session):
    """Every row is in exactly one scope: the three listings add up to all of them.

    A row in two scopes is a row two figures could both count, which is the double
    count the cash basis exists to avoid; a row in none is money the page drops.
    """
    await _seed_every_scope(session)
    everything = _count_rows((await client.get("/transactions")).text)
    # A debit card is bank cash. Unknown-type, dangling and unlinked rows are
    # unaccounted.
    expected = {
        "bank": {"1,000.00", "2,000.00"},
        "card": {"3,000.00"},
        "unaccounted": {"4,000.00", "5,000.00", "6,000.00"},
    }
    every_amount = set().union(*expected.values())
    counted = 0
    for scope, amounts in expected.items():
        r = await client.get(f"/transactions?scope={scope}")
        rows = _transaction_rows_html(r.text)
        assert _count_rows(r.text) == len(amounts)
        for amount in every_amount:
            assert (amount in rows) == (amount in amounts), f"{scope}: {amount}"
        counted += len(amounts)
    assert counted == everything == 6


async def test_an_unknown_scope_is_rejected_rather_than_silently_ignored(
    client, session
):
    """A typo in a scope must not fall back to listing every account.

    That is the failure the whole param exists to prevent: a figure's link that
    quietly widens to every row while still sitting under a bank-only number.
    """
    await _seed_every_scope(session)
    r = await client.get("/transactions?scope=banck")
    assert r.status_code == 422


async def test_internal_under_bank_scope_is_self_transfers_alone(client, session):
    """The one composite filter whose meaning changes with the scope.

    Over the bank a card bill IS the expense — the day the money leaves — so the
    internal footnote counts self-transfers alone and its link must list exactly
    those. The unscoped filter keeps both slugs, because over every account the
    bill settles swipes that view already counted.
    """
    bank = await ensure_account(session, 1, "bank_account")
    card = await ensure_account(session, 2, "credit_card")
    await _add(session, amount="10", account_id=bank, category="self_transfer")
    await _add(session, amount="20", account_id=bank, category="credit_card_payment")
    await _add(session, amount="30", account_id=card, category="self_transfer")
    await _add(session, amount="40", account_id=bank, category="rent")

    scoped = await client.get("/transactions?internal=1&scope=bank")
    assert _count_rows(scoped.text) == 1
    assert "10.00" in scoped.text
    assert "20.00" not in scoped.text, (
        "a card bill is expense over the bank, not internal"
    )
    assert "30.00" not in scoped.text  # a card row is out of the bank scope entirely

    # No scope: today's meaning, preserved. Both slugs, on every account.
    unscoped = await client.get("/transactions?internal=1")
    assert _count_rows(unscoped.text) == 3
    for amount in ("10.00", "20.00", "30.00"):
        assert amount in unscoped.text
    assert "40.00" not in unscoped.text


async def test_paging_and_sorting_keep_every_drill_filter(client, session):
    """Page 2 and a re-sorted page list the same rows as page 1.

    A blank counterparty is a real filter, so it must survive even though it is
    falsy. A scope dropped from a link would widen the listing to every account.
    """
    bank = await ensure_account(session, 1, "bank_account")
    card = await ensure_account(session, 2, "credit_card")
    for i in range(55):
        session.add(
            Transaction(
                bank="hdfc",
                email_type="x",
                direction="credit",
                amount=Decimal(50 + i),
                category="repayment",
                # Both blank spellings belong to the same "(no counterparty)" group.
                counterparty=None if i % 2 else "",
                card_holder="Addon Holder",
                currency="INR",
                transaction_date=DATED,
                account_id=bank,
            )
        )
    await session.flush()
    # Decoys: a named counterparty, another category, a card row, and no holder.
    repayment = {"category": "repayment", "direction": "credit"}
    await _add(session, amount="999", account_id=bank, counterparty="MOM", **repayment)
    await _add(session, amount="998", account_id=bank)
    await _add(session, amount="997", account_id=card, **repayment)
    await _add(session, amount="996", account_id=bank, counterparty="", **repayment)

    query = (
        "/transactions?category=repayment&counterparty=&scope=bank"
        "&card_holder=Addon+Holder"
    )
    r = await client.get(query)
    assert r.status_code == 200
    assert _count_rows(r.text) == 50  # a full first page, so pagination renders

    hrefs = [html.unescape(h) for h in re.findall(r'href="([^"]+)"', r.text)]
    page_two = await client.get(next(h for h in hrefs if "page=2" in h))
    assert _count_rows(page_two.text) == 5  # 55 matching rows - a full page of 50
    # The link sorts by amount descending, so a lost filter puts the decoys first.
    by_amount = await client.get(next(h for h in hrefs if "sort=amount" in h))
    assert _count_rows(by_amount.text) == 50
    for listing in (page_two.text, by_amount.text):
        for decoy in ("999.00", "998.00", "997.00", "996.00"):
            assert decoy not in _transaction_rows_html(listing)


async def test_listed_accounts_and_cards_select_their_rows(client, session):
    """The assistant's report links here with several ids, so the page must list
    the rows on any listed account or card, and a card narrows its account."""
    savings = await ensure_account(session, 501, "bank_account")
    credit = await ensure_account(session, 502, "credit_card")
    other = await ensure_account(session, 503, "bank_account")
    session.add_all(
        [
            Card(id=601, account_id=credit, card_mask="XXXX0001", label="Primary"),
            Card(id=602, account_id=credit, card_mask="XXXX0002", label="Add-on"),
        ]
    )
    await session.flush()
    for account_id, card_id, counterparty in (
        (savings, None, "SAMPLE GROCER"),
        (credit, 601, "SAMPLE CAFE"),
        (credit, 602, "SAMPLE FOODS"),
        (other, None, "SAMPLE DECOY"),
    ):
        session.add(
            Transaction(
                bank="hdfc",
                email_type="x",
                direction="debit",
                amount=Decimal("100"),
                counterparty=counterparty,
                account_id=account_id,
                card_id=card_id,
                transaction_date=DATED,
            )
        )
    await session.flush()

    both = await client.get(f"/transactions?account_id={savings}&account_id={credit}")
    card_of_account = await client.get(f"/transactions?account_id={credit}&card_id=601")
    card_and_other_account = await client.get(
        f"/transactions?account_id={savings}&card_id=601"
    )
    # q finds text in a row, as the assistant's search does.
    by_text = await client.get("/transactions?q=sample%20foods")
    # A corrected date keeps every listed id.
    corrected = await client.get(
        f"/transactions?account_id={savings}&account_id={credit}&date_to=2026-06-31",
        follow_redirects=True,
    )

    assert _count_rows(both.text) == 3
    assert "SAMPLE DECOY" not in _transaction_rows_html(both.text)
    assert _count_rows(corrected.text) == 3
    assert _count_rows(card_of_account.text) == 1
    assert _count_rows(card_and_other_account.text) == 2
    assert "SAMPLE GROCER" in _transaction_rows_html(card_and_other_account.text)
    assert _count_rows(by_text.text) == 1
    assert "SAMPLE FOODS" in _transaction_rows_html(by_text.text)


async def test_counterparty_search_filters_literally_and_preserves_links(
    client, session
):
    account_id = await ensure_account(session, 701, "bank_account")
    for _ in range(49):
        await _add(
            session,
            amount="18",
            account_id=account_id,
            counterparty="Klook filler",
        )
    await _add(
        session,
        amount="11",
        account_id=account_id,
        counterparty="KlookTravelTechnologyU",
    )
    await _add(session, amount="12", account_id=account_id, counterparty="KLOOKTravel")
    await _add(session, amount="13", account_id=account_id, counterparty="OTHER SHOP")
    await _add(session, amount="14", account_id=account_id, counterparty="100% CAFE")
    await _add(session, amount="15", account_id=account_id, counterparty="1000 CAFE")
    await _add(session, amount="16", account_id=account_id, counterparty="A_B")
    await _add(session, amount="17", account_id=account_id, counterparty="AxB")

    page = await client.get("/transactions?counterparty_search=klook")
    assert page.status_code == 200
    assert _count_rows(page.text) == 50
    paged = await client.get("/transactions?counterparty_search=KlookTravelTechnologyU")
    assert _count_rows(paged.text) == 1
    assert "KlookTravelTechnologyU" in _transaction_rows_html(paged.text)
    assert "OTHER SHOP" not in _transaction_rows_html(page.text)
    assert 'id="counterparty-search"' in page.text
    assert 'value="klook"' in page.text
    assert 'class="filter-clear"' in page.text

    hrefs = [html.unescape(h) for h in re.findall(r'href="([^"]+)"', page.text)]
    sort_link = next(h for h in hrefs if "sort=amount" in h)
    page_link = next(h for h in hrefs if "page=2" in h)
    for link in (page_link, sort_link):
        assert parse_qs(urlsplit(link).query).get("counterparty_search") == ["klook"]
    preset_link = re.search(r'<a href="([^"]+)" class="date-preset[^>]*>', page.text)
    assert preset_link is not None
    assert parse_qs(urlsplit(html.unescape(preset_link.group(1))).query).get(
        "counterparty_search"
    ) == ["klook"]

    percent = await client.get("/transactions?counterparty_search=%25")
    assert _count_rows(percent.text) == 1
    assert "100% CAFE" in _transaction_rows_html(percent.text)
    underscore = await client.get("/transactions?counterparty_search=_")
    assert _count_rows(underscore.text) == 1
    assert "A_B" in _transaction_rows_html(underscore.text)

    exact = await client.get("/transactions?counterparty=KlookTravelTechnologyU")
    assert _count_rows(exact.text) == 1
    assert "KlookTravelTechnologyU" in _transaction_rows_html(exact.text)
