"""The filters, totals and order of the transactions page.

The web page, its links and the assistant's transaction report share these, so
a report and the page that its link opens list the same rows.
"""

import datetime
from decimal import Decimal
from typing import Literal, NamedTuple
from urllib.parse import urlencode

from pydantic import BaseModel, ConfigDict
from sqlalchemy import ColumnElement, Select, and_, case, func, or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from financial_dashboard.db import Card, Transaction
from financial_dashboard.services.cashflow.buckets import internal_slugs_for_scope
from financial_dashboard.services.cashflow.report import (
    BLANK_CATEGORY,
    BLANK_COUNTERPARTY,
    INR_OR_NULL,
    NON_INR,
    NOT_VOIDED,
    UNCATEGORIZED,
    is_blank_counterparty,
)
from financial_dashboard.services.cashflow.scope import Scope, scope_predicate
from financial_dashboard.services.fx_rates import inr_values
from financial_dashboard.services.transaction_reads import (
    build_transaction_filter_clauses,
    normalized_currency,
)

SortKey = Literal["amount", "bank", "category", "counterparty", "date"]
SortOrder = Literal["asc", "desc"]

SORT_COLUMNS = {
    "amount": Transaction.amount,
    "bank": Transaction.bank,
    "category": Transaction.category,
    "counterparty": Transaction.counterparty,
    "date": Transaction.transaction_date,
}


class TransactionTotals(NamedTuple):
    """The count and the sums of the filtered rows.

    The sums are in rupees. When every live row is in one other currency, the
    sums are in that currency. Otherwise a foreign-currency row adds its
    approximate rupee value at the ECB rate of its day. A row without a rate
    is left out and counted. A voided row moved no money.

    Attributes:
        count: The number of filtered rows.
        credits: The sum of the credits.
        debits: The sum of the debits.
        net: Credits minus debits.
        foreign_count: The live rows not in the sum currency, which the sums
            leave out.
        currency: The currency of the sums.
        approx_credits: The foreign-currency credits that the sums add at
            their approximate rupee value.
        approx_debits: The same for the debits.
    """

    count: int
    credits: Decimal
    debits: Decimal
    net: Decimal
    foreign_count: int
    currency: str = "INR"
    approx_credits: int = 0
    approx_debits: int = 0

    @property
    def approx_count(self) -> int:
        """Count the foreign-currency rows that the sums add approximately.

        Returns:
            The approximate credits plus the approximate debits.
        """
        return self.approx_credits + self.approx_debits


class TransactionFilters(BaseModel):
    """The filters of the transactions page, as its URL query names them.

    The page, its links and the assistant's transaction report use this one
    model, so a report and the page that its link opens list the same rows.
    Every field is optional, and an empty model selects every row.

    Attributes:
        bank: The bank, matched without case.
        account_ids: Rows on any of these accounts.
        card_ids: Rows with any of these cards. A listed card narrows its own
            listed account to that card.
        direction: ``debit`` or ``credit``.
        currency: The currency code.
        date_from: The first date.
        date_to: The last date.
        category: The category slug.
        counterparty: The exact counterparty. A blank text selects the rows
            with no counterparty.
        counterparty_search: A case-insensitive literal substring of the
            counterparty.
        card_holder: The cardholder that the card statement names.
        uncategorized: Only rows outside the known category buckets.
        category_null: Only rows with no category.
        internal: Only internal-movement rows for the scope.
        non_inr: True for foreign rows, False for rupee rows, None for both.
        undated: Only live rows with no date.
        excluded: True for rows out of the cashflow, False for rows in it,
            None for both.
        provisional: Only screenshot rows that no bank source confirms yet.
        scope: The account perimeter of a cashflow figure.
        q: Text to find in the row's text fields.
        amount: The exact amount.
        source: The exact row source.
        review_status: The category review status.
        reference: A payment reference.
        tag: The tag that a row carries.
    """

    model_config = ConfigDict(frozen=True)

    bank: str | None = None
    account_ids: tuple[int, ...] = ()
    card_ids: tuple[int, ...] = ()
    direction: str | None = None
    currency: str | None = None
    date_from: datetime.date | None = None
    date_to: datetime.date | None = None
    category: str | None = None
    counterparty: str | None = None
    counterparty_search: str | None = None
    card_holder: str | None = None
    uncategorized: bool = False
    category_null: bool = False
    internal: bool = False
    non_inr: bool | None = None
    undated: bool = False
    excluded: bool | None = None
    provisional: bool = False
    scope: Scope | None = None
    q: str | None = None
    amount: Decimal | None = None
    source: str | None = None
    review_status: str | None = None
    reference: str | None = None
    tag: str | None = None

    def clauses(self) -> list[ColumnElement[bool]]:
        """Return the SQL clauses that select the filtered rows.

        Returns:
            Clauses to AND together on ``Transaction``.
        """
        return [
            *build_transaction_filter_clauses(
                bank=self.bank,
                direction=self.direction,
                currency=self.currency,
                date_from=self.date_from,
                date_to=self.date_to,
                category=self.category,
                amount=self.amount,
                source=self.source,
                review_status=self.review_status,
                reference=self.reference,
                tag=self.tag,
                search=self.q,
                counterparty_search=self.counterparty_search,
                excluded=self.excluded,
            ),
            *self._identity_clauses(),
            *self._state_clauses(),
        ]

    def _identity_clauses(self) -> list[ColumnElement[bool]]:
        """Return clauses for the accounts, cards, counterparty and flags.

        Returns:
            Clauses for the web-only identity and category filters.
        """
        clauses: list[ColumnElement[bool]] = []
        if self.account_ids or self.card_ids:
            clauses.append(self._account_or_card())
        if self.counterparty is not None:
            clauses.append(
                BLANK_COUNTERPARTY
                if is_blank_counterparty(self.counterparty)
                else Transaction.counterparty == self.counterparty
            )
        if self.card_holder:
            clauses.append(Transaction.card_holder == self.card_holder)
        if self.uncategorized:
            clauses.append(UNCATEGORIZED)
        if self.category_null:
            # Narrower than uncategorized: only the rows with no category, so a
            # report line that counts them links to exactly those rows.
            clauses.append(BLANK_CATEGORY)
        if self.internal:
            # The account scope decides which slugs are internal: over the bank a
            # card bill is money that leaves it.
            clauses.append(
                Transaction.category.in_(tuple(internal_slugs_for_scope(self.scope)))
            )
        return clauses

    def _state_clauses(self) -> list[ColumnElement[bool]]:
        """Return clauses for the currency, date and scope filters.

        Returns:
            Clauses for the remaining boolean, date and scope flags.
        """
        clauses: list[ColumnElement[bool]] = []
        if self.non_inr is True:
            clauses.append(NON_INR)
        elif self.non_inr is False:
            clauses.append(INR_OR_NULL)
        if self.undated:
            clauses.extend((Transaction.transaction_date.is_(None), NOT_VOIDED))
        if self.provisional:
            # A bank match appends its source, so a bare "screenshot" is unconfirmed.
            clauses.extend((Transaction.source == "screenshot", NOT_VOIDED))
        if (account_scope := scope_predicate(self.scope)) is not None:
            clauses.append(account_scope)
        return clauses

    def _account_or_card(self) -> ColumnElement[bool]:
        """Select the rows on a listed account or with a listed card.

        A listed card narrows its own account to that card, so choosing an
        account and then one of its cards lists that card's rows.

        Returns:
            One clause for the listed accounts and cards.
        """
        on_card = Transaction.card_id.in_(self.card_ids)
        if not self.account_ids:
            return on_card
        on_account = Transaction.account_id.in_(self.account_ids)
        if not self.card_ids:
            return on_account
        narrowed = select(Card.account_id).where(Card.id.in_(self.card_ids))
        return or_(
            on_card,
            and_(on_account, Transaction.account_id.not_in(narrowed)),
        )

    def query(
        self,
    ) -> list[tuple[str, str]]:  # convention: allow tuple-signature (urlencode pairs)
        """Return the URL query pairs of the transactions page for these filters.

        Returns:
            The pairs in the order the page shows them. Each listed id is its
            own pair. A blank counterparty stays, because it narrows the rows.
        """
        pairs: list[tuple[str, str | None]] = [
            ("bank", self.bank),
            *(("account_id", str(value)) for value in self.account_ids),
            *(("card_id", str(value)) for value in self.card_ids),
            ("direction", self.direction),
            ("currency", self.currency),
            ("date_from", self.date_from.isoformat() if self.date_from else None),
            ("date_to", self.date_to.isoformat() if self.date_to else None),
            ("category", self.category),
            ("counterparty", self.counterparty),
            ("counterparty_search", self.counterparty_search),
            ("card_holder", self.card_holder),
            ("uncategorized", _flag(self.uncategorized)),
            ("category_null", _flag(self.category_null)),
            ("internal", _flag(self.internal)),
            ("non_inr", _three_way(self.non_inr)),
            ("undated", _flag(self.undated)),
            ("excluded", _three_way(self.excluded)),
            ("provisional", _flag(self.provisional)),
            ("scope", self.scope),
            ("q", self.q),
            ("amount", None if self.amount is None else str(self.amount)),
            ("source", self.source),
            ("review_status", self.review_status),
            ("reference", self.reference),
            ("tag", self.tag),
        ]
        return [
            (key, value)
            for key, value in pairs
            if value is not None and (value != "" or key == "counterparty")
        ]


def _flag(value: bool) -> str | None:
    """Return the "1" that an on/off filter takes in the URL.

    Args:
        value: The filter.

    Returns:
        "1" when the filter is on, or None for no parameter.
    """
    return "1" if value else None


def _three_way(value: bool | None) -> str | None:
    """Return the "1" or "0" that a three-way filter takes in the URL.

    Args:
        value: True, False, or None for no filter.

    Returns:
        "1", "0", or None for no parameter.
    """
    return None if value is None else _flag(value) or "0"


def transactions_path(
    filters: TransactionFilters, sort: SortKey = "date", order: SortOrder = "desc"
) -> str:
    """Return the path of the transactions page that lists the filtered rows.

    Args:
        filters: The filters.
        sort: The sort column.
        order: The sort order.

    Returns:
        The path and query, such as ``/transactions?account_id=1&sort=date``.
    """
    return f"/transactions?{urlencode([*filters.query(), ('sort', sort), ('order', order)])}"


def ordered(stmt: Select, sort: SortKey, order: SortOrder) -> Select:
    """Order a transaction query as the transactions page does.

    Args:
        stmt: The query.
        sort: The sort column.
        order: The sort order. The id breaks ties, so pages do not overlap.

    Returns:
        The ordered query.
    """
    column = SORT_COLUMNS[sort]
    if order == "asc":
        return stmt.order_by(column.asc().nullslast(), Transaction.id.asc())
    return stmt.order_by(column.desc().nullslast(), Transaction.id.desc())


async def transaction_totals(session: AsyncSession, stmt: Select) -> TransactionTotals:
    """Count the filtered rows and sum their credits and debits.

    Args:
        session: The open database session.
        stmt: The filtered query, before order and page.

    Returns:
        The row count and the totals.
    """
    filtered = stmt.subquery()
    count = (await session.execute(select(func.count()).select_from(filtered))).one()[0]
    currency = normalized_currency(filtered.c.currency)
    live = (
        filtered.c.voided.is_not(True),
        filtered.c.direction.in_(("credit", "debit")),
    )
    sums = {
        code: (Decimal(str(credits or 0)), Decimal(str(debits or 0)), rows)
        for code, credits, debits, rows in await session.execute(
            select(
                currency,
                func.sum(case((filtered.c.direction == "credit", filtered.c.amount))),
                func.sum(case((filtered.c.direction == "debit", filtered.c.amount))),
                func.count(),
            )
            .where(*live)
            .group_by(currency)
        )
    }
    code = next(iter(sums)) if len(sums) == 1 else "INR"
    credits, debits, _ = sums.get(code, (Decimal(0), Decimal(0), 0))
    foreign_count = sum(rows for other, (_, _, rows) in sums.items() if other != code)
    approx_credits = approx_debits = 0
    if foreign_count:
        foreign = (
            await session.scalars(
                select(Transaction).where(
                    Transaction.id.in_(
                        select(filtered.c.id).where(*live, currency != code)
                    )
                )
            )
        ).all()
        foreign_count = len(foreign)
        values = await inr_values(session, foreign)
        for txn in foreign:
            if (value := values.get(txn.id)) is None:
                continue
            if txn.direction == "credit":
                credits += value
                approx_credits += 1
            else:
                debits += value
                approx_debits += 1
    return TransactionTotals(
        count=count,
        credits=credits,
        debits=debits,
        net=credits - debits,
        foreign_count=foreign_count - approx_credits - approx_debits,
        currency=code,
        approx_credits=approx_credits,
        approx_debits=approx_debits,
    )
