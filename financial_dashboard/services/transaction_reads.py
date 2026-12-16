"""Bounded, redacted transaction queries for the JSON API."""

import datetime
from decimal import Decimal
from typing import NamedTuple

from sqlalchemy import (
    ColumnElement,
    SQLColumnExpression,
    func,
    inspect as sa_inspect,
    or_,
    select,
)
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import defer, joinedload, raiseload, selectinload

from financial_dashboard.core.masks import display_mask
from financial_dashboard.db import (
    Account,
    BankStatementUpload,
    Email,
    SmsMessage,
    StatementUpload,
    Transaction,
    TransactionTag,
)
from financial_dashboard.schemas import transactions as transaction_schemas
from financial_dashboard.services.cashflow.report import EXCLUDED, INCLUDED
from financial_dashboard.services.cc_disambiguation import (
    should_auto_reconcile_statement,
)
from financial_dashboard.services.read_helpers import bound_text, order_batch
from financial_dashboard.services.transaction_tags import clean_tag_query

_DETAIL_TEXT_LIMIT = 50_000
_LIST_TEXT_LIMIT = 1_000


class SourceLinks(NamedTuple):
    """The sources that a transaction came from."""

    email: transaction_schemas.TransactionSourceLink | None
    sms: transaction_schemas.TransactionSourceLink | None
    statement: transaction_schemas.TransactionStatementLink | None


def _escape_like(value: str) -> str:
    """Escape LIKE wildcard characters in a search value.

    Args:
        value: The text to escape.

    Returns:
        The text with backslash, percent, and underscore escaped.
    """
    for char in ("\\", "%", "_"):
        value = value.replace(char, "\\" + char)
    return value


def normalized_currency(
    column: SQLColumnExpression[str | None] = Transaction.currency,
) -> ColumnElement[str]:
    """Return the normalized currency expression for a transaction.

    Args:
        column: Currency column, such as ``Transaction.currency`` or a subquery
            column.

    Returns:
        The upper-cased, trimmed currency, with a blank or missing value mapped
        to ``INR``.
    """
    return func.coalesce(func.nullif(func.upper(func.trim(column)), ""), "INR")


def _currency_clause(currency: str | None) -> ColumnElement[bool] | None:
    """Return the clause that selects rows for a currency filter.

    Args:
        currency: A currency code, or None for no currency filter.

    Returns:
        One clause, or None when the filter is blank.
    """
    if currency is None or not (normalized := currency.strip().upper()):
        return None
    return normalized_currency() == normalized


def _tag_clause(tag: str | None) -> ColumnElement[bool] | None:
    """Return the clause that selects rows with a tag.

    Args:
        tag: A tag, or None for no tag filter.

    Returns:
        One clause, or None when the tag is blank.
    """
    if (cleaned := clean_tag_query(tag)) is None:
        return None
    return Transaction.tags.any(TransactionTag.tag == cleaned)


def _text_search_clauses(
    search: str | None,
    counterparty_search: str | None,
) -> list[ColumnElement[bool]]:
    """Build the case-insensitive text search clauses.

    Args:
        search: Text to find in the row's text fields.
        counterparty_search: Text to find in the counterparty.

    Returns:
        The search clauses, or an empty list for blank values.
    """
    clauses: list[ColumnElement[bool]] = []
    if counterparty_search is not None and counterparty_search.strip():
        term = _escape_like(counterparty_search.strip().lower())
        clauses.append(
            func.lower(Transaction.counterparty).like(f"%{term}%", escape="\\")
        )
    if search is not None and search.strip():
        term = _escape_like(search.strip().lower())
        clauses.append(
            or_(
                *(
                    func.lower(column).like(f"%{term}%", escape="\\")
                    for column in (
                        Transaction.bank,
                        Transaction.counterparty,
                        Transaction.reference_number,
                        Transaction.channel,
                        Transaction.category,
                        Transaction.note,
                        Transaction.raw_description,
                    )
                )
            )
        )
    return clauses


def build_transaction_filter_clauses(
    *,
    transaction_id: int | None = None,
    transaction_ids: list[int] | None = None,
    account_id: int | None = None,
    card_id: int | None = None,
    email_id: int | None = None,
    sms_message_id: int | None = None,
    statement_upload_id: int | None = None,
    bank_statement_upload_id: int | None = None,
    date_from: datetime.date | None = None,
    date_to: datetime.date | None = None,
    direction: str | None = None,
    currency: str | None = None,
    amount: Decimal | None = None,
    bank: str | None = None,
    email_type: str | None = None,
    source: str | None = None,
    category: str | None = None,
    categories: list[str] | None = None,
    review_status: str | None = None,
    reference_number: str | None = None,
    reference: str | None = None,
    tag: str | None = None,
    search: str | None = None,
    counterparty_search: str | None = None,
    excluded: bool | None = None,
) -> list:
    """Build the shared, allowlisted transaction filter population.

    Both the public API reader and the assistant reader use this function so
    exact filters and cashflow exclusion semantics cannot drift.

    Args:
        transaction_id: Keep only the transaction with this id.
        transaction_ids: Keep only transactions with one of these ids.
        account_id: Keep only transactions of this account.
        card_id: Keep only transactions of this card.
        email_id: Keep only transactions that this email delivered.
        sms_message_id: Keep only transactions that this SMS delivered.
        statement_upload_id: Keep only transactions imported from this credit card
            statement.
        bank_statement_upload_id: Keep only transactions imported from this bank
            statement.
        date_from: Keep only transactions dated on or after this date.
        date_to: Keep only transactions dated on or before this date.
        direction: Keep only debits or only credits.
        amount: Keep only transactions with exactly this amount.
        bank: Keep only transactions of this bank. The match ignores case.
        email_type: Keep only transactions with this parser type.
        source: Keep only transactions with this source.
        category: Keep only transactions with this category.
        categories: Keep only transactions with one of these categories.
        review_status: Keep only transactions with this review status.
        reference_number: Keep only transactions with exactly this reference.
        reference: Another name for ``reference_number``. It is used when that one is
            None.
        tag: Keep only transactions that carry this tag.
        search: Text to find in the bank, counterparty, reference, channel, category,
            note or narration. The match ignores case.
        excluded: True keeps only rows excluded from the cashflow. False keeps only
            included rows. None keeps both.

    Returns:
        The SQL filter expressions. All must hold.
    """
    clauses = []
    equality_filters = (
        (Transaction.id, transaction_id),
        (Transaction.account_id, account_id),
        (Transaction.card_id, card_id),
        (Transaction.email_id, email_id),
        (Transaction.sms_message_id, sms_message_id),
        (Transaction.statement_upload_id, statement_upload_id),
        (Transaction.bank_statement_upload_id, bank_statement_upload_id),
        (Transaction.amount, amount),
    )
    clauses.extend(
        column == value for column, value in equality_filters if value is not None
    )
    if transaction_ids is not None:
        clauses.append(Transaction.id.in_(transaction_ids))
    if date_from is not None:
        clauses.append(Transaction.transaction_date >= date_from)
    if date_to is not None:
        clauses.append(Transaction.transaction_date <= date_to)
    text_filters = (
        (Transaction.direction, direction),
        (Transaction.email_type, email_type),
        (Transaction.source, source),
        (Transaction.category, category),
        (Transaction.review_status, review_status),
        (Transaction.reference_number, reference_number or reference),
    )
    clauses.extend(
        column == value.strip() for column, value in text_filters if value is not None
    )
    if categories:
        clauses.append(
            Transaction.category.in_([value.strip() for value in categories])
        )
    if bank is not None:
        clauses.append(func.lower(Transaction.bank) == bank.strip().lower())
    clauses.extend(_text_search_clauses(search, counterparty_search))
    if (currency_clause := _currency_clause(currency)) is not None:
        clauses.append(currency_clause)
    if (tag_clause := _tag_clause(tag)) is not None:
        clauses.append(tag_clause)
    if excluded is True:
        clauses.append(EXCLUDED)
    elif excluded is False:
        clauses.append(INCLUDED)
    return clauses


def transaction_read(row: Transaction) -> transaction_schemas.TransactionRead:
    """Map one ORM transaction to its redacted summary schema.

    Args:
        row: The transaction to map.

    Returns:
        The summary that the JSON API returns for the row.
    """
    return transaction_schemas.TransactionRead(
        id=row.id,
        bank=row.bank,
        email_type=row.email_type,
        direction=row.direction,
        amount=row.amount,
        currency=row.currency,
        transaction_date=row.transaction_date,
        transaction_time=row.transaction_time,
        counterparty=row.counterparty,
        card_mask=display_mask(row.card_mask),
        card_holder=row.card_holder,
        account_mask=display_mask(row.account_mask),
        reference_number=row.reference_number,
        channel=row.channel,
        balance=row.balance,
        account_id=row.account_id,
        card_id=row.card_id,
        email_id=row.email_id,
        sms_message_id=row.sms_message_id,
        statement_upload_id=row.statement_upload_id,
        bank_statement_upload_id=row.bank_statement_upload_id,
        source=row.source,
        category=row.category,
        category_method=row.category_method,
        exclude_from_cashflow=row.exclude_from_cashflow,
        voided=row.voided,
        review_status=row.review_status,
        tags=[]
        if "tags" in sa_inspect(row).unloaded
        else [tag.tag for tag in row.tags],
        created_at=row.created_at,
        enriched_at=row.enriched_at,
    )


def transaction_list_item(
    row: Transaction, limit: int = _LIST_TEXT_LIMIT
) -> transaction_schemas.TransactionListItem:
    """Add bounded description and note text to the summary schema.

    Args:
        row: The transaction to map.
        limit: Maximum characters kept for each text field.

    Returns:
        The summary with description and note text.
    """
    raw_description, raw_description_truncated = bound_text(row.raw_description, limit)
    note, note_truncated = bound_text(row.note, limit)
    return transaction_schemas.TransactionListItem(
        **transaction_read(row).model_dump(),
        raw_description=raw_description,
        raw_description_truncated=raw_description_truncated,
        note=note,
        note_truncated=note_truncated,
    )


def _filters(
    *,
    transaction_id: int | None,
    account_id: int | None,
    card_id: int | None,
    email_id: int | None,
    sms_message_id: int | None,
    statement_upload_id: int | None,
    bank_statement_upload_id: int | None,
    date_from: datetime.date | None,
    date_to: datetime.date | None,
    direction: str | None,
    currency: str | None,
    amount: Decimal | None,
    bank: str | None,
    email_type: str | None,
    source: str | None,
    categories: list[str] | None,
    review_status: str | None,
    reference_number: str | None,
    tag: str | None,
    search: str | None,
    counterparty_search: str | None,
    excluded: bool | None,
) -> list:
    """Build clauses for optional transaction filters."""
    return build_transaction_filter_clauses(
        transaction_id=transaction_id,
        account_id=account_id,
        card_id=card_id,
        email_id=email_id,
        sms_message_id=sms_message_id,
        statement_upload_id=statement_upload_id,
        bank_statement_upload_id=bank_statement_upload_id,
        date_from=date_from,
        date_to=date_to,
        direction=direction,
        currency=currency,
        amount=amount,
        bank=bank,
        email_type=email_type,
        source=source,
        categories=categories,
        review_status=review_status,
        reference_number=reference_number,
        tag=tag,
        search=search,
        counterparty_search=counterparty_search,
        excluded=excluded,
    )


async def list_transactions(
    session: AsyncSession,
    *,
    limit: int,
    offset: int,
    transaction_id: int | None,
    account_id: int | None,
    card_id: int | None,
    email_id: int | None,
    sms_message_id: int | None,
    statement_upload_id: int | None,
    bank_statement_upload_id: int | None,
    date_from: datetime.date | None,
    date_to: datetime.date | None,
    direction: str | None,
    currency: str | None = None,
    amount: Decimal | None,
    bank: str | None,
    email_type: str | None,
    source: str | None,
    categories: list[str] | None,
    review_status: str | None,
    reference_number: str | None,
    tag: str | None = None,
    search: str | None = None,
    counterparty_search: str | None = None,
    excluded: bool | None = None,
) -> transaction_schemas.TransactionListResponse:
    """Return one stable transaction page matching optional filters.

    Args:
        session: The database session to read from.
        limit: The maximum number of transactions in the page.
        offset: The number of matching transactions to skip.
        transaction_id: Keep only the transaction with this id.
        account_id: Keep only transactions of this account.
        card_id: Keep only transactions of this card.
        email_id: Keep only transactions that this email delivered.
        sms_message_id: Keep only transactions that this SMS delivered.
        statement_upload_id: Keep only transactions imported from this credit card
            statement.
        bank_statement_upload_id: Keep only transactions imported from this bank
            statement.
        date_from: Keep only transactions dated on or after this date.
        date_to: Keep only transactions dated on or before this date.
        direction: Keep only debits or only credits.
        amount: Keep only transactions with exactly this amount.
        bank: Keep only transactions of this bank. The match ignores case.
        email_type: Keep only transactions with this parser type.
        source: Keep only transactions with this source.
        categories: Keep only transactions with one of these categories.
        review_status: Keep only transactions with this review status.
        reference_number: Keep only transactions with exactly this reference.
        tag: Keep only transactions that carry this tag.
        search: Text to find in the main text fields. The match ignores case.
        excluded: True keeps only rows excluded from the cashflow. False keeps only
            included rows. None keeps both.

    Returns:
        The page of transaction summaries with the total count of matches.
    """
    clauses = _filters(
        transaction_id=transaction_id,
        account_id=account_id,
        card_id=card_id,
        email_id=email_id,
        sms_message_id=sms_message_id,
        statement_upload_id=statement_upload_id,
        bank_statement_upload_id=bank_statement_upload_id,
        date_from=date_from,
        date_to=date_to,
        direction=direction,
        currency=currency,
        amount=amount,
        bank=bank,
        email_type=email_type,
        source=source,
        categories=categories,
        review_status=review_status,
        reference_number=reference_number,
        tag=tag,
        search=search,
        counterparty_search=counterparty_search,
        excluded=excluded,
    )
    with session.no_autoflush:
        total_count = await session.scalar(
            select(func.count(Transaction.id))
            .where(*clauses)
            .execution_options(autoflush=False)
        )
        rows = (
            (
                await session.execute(
                    select(Transaction)
                    .options(
                        raiseload(Transaction.account),
                        raiseload(Transaction.card),
                        selectinload(Transaction.tags),
                        defer(Transaction.review_reason),
                    )
                    .where(*clauses)
                    .order_by(Transaction.id.desc())
                    .offset(offset)
                    .limit(limit)
                    .execution_options(autoflush=False)
                )
            )
            .unique()
            .scalars()
            .all()
        )

    items = [transaction_list_item(row) for row in rows]
    return transaction_schemas.TransactionListResponse(
        items=items,
        returned_count=len(items),
        total_count=total_count or 0,
        limit=limit,
        offset=offset,
    )


async def _source_links(
    session: AsyncSession,
    row: Transaction,
) -> SourceLinks:
    """Project source provenance without loading raw source payloads."""
    email_link: transaction_schemas.TransactionSourceLink | None = None
    if row.email_id is not None:
        email = (
            await session.execute(
                select(Email.id, Email.status, Email.received_at).where(
                    Email.id == row.email_id
                )
            )
        ).one_or_none()
        if email is not None:
            email_link = transaction_schemas.TransactionSourceLink(
                id=email.id,
                status=email.status,
                timestamp=email.received_at,
            )

    sms_link: transaction_schemas.TransactionSourceLink | None = None
    if row.sms_message_id is not None:
        sms = (
            await session.execute(
                select(SmsMessage.id, SmsMessage.status, SmsMessage.received_at).where(
                    SmsMessage.id == row.sms_message_id
                )
            )
        ).one_or_none()
        if sms is not None:
            sms_link = transaction_schemas.TransactionSourceLink(
                id=sms.id,
                status=sms.status,
                timestamp=sms.received_at,
            )

    statement_link: transaction_schemas.TransactionStatementLink | None = None
    if row.statement_upload_id is not None:
        statement = (
            await session.execute(
                select(
                    StatementUpload.id,
                    StatementUpload.status,
                    StatementUpload.account_id,
                ).where(StatementUpload.id == row.statement_upload_id)
            )
        ).one_or_none()
        if statement is not None:
            statement_link = transaction_schemas.TransactionStatementLink(
                id=statement.id,
                kind="cc",
                status=statement.status,
                account_id=statement.account_id,
            )
    elif row.bank_statement_upload_id is not None:
        statement = (
            await session.execute(
                select(
                    BankStatementUpload.id,
                    BankStatementUpload.status,
                    BankStatementUpload.account_id,
                ).where(BankStatementUpload.id == row.bank_statement_upload_id)
            )
        ).one_or_none()
        if statement is not None:
            statement_link = transaction_schemas.TransactionStatementLink(
                id=statement.id,
                kind="bank",
                status=statement.status,
                account_id=statement.account_id,
            )

    return SourceLinks(email_link, sms_link, statement_link)


async def get_transaction_detail(
    session: AsyncSession,
    transaction_id: int,
) -> transaction_schemas.TransactionDetailResponse | None:
    """Return one transaction with bounded detail and provenance links.

    Args:
        session: The database session to read from.
        transaction_id: The id of the transaction.

    Returns:
        The transaction with its categorization data, its account and card,
        and links to its sources. None when the transaction does not exist.
    """
    with session.no_autoflush:
        row = await session.scalar(
            select(Transaction)
            .options(
                joinedload(Transaction.account).raiseload(Account.cards),
                joinedload(Transaction.card),
                selectinload(Transaction.tags),
            )
            .where(Transaction.id == transaction_id)
            .execution_options(autoflush=False)
        )
        if row is None:
            return None
        email, sms, statement = await _source_links(session, row)

    summary = transaction_list_item(row, _DETAIL_TEXT_LIMIT)
    account = row.account
    card = row.card
    return transaction_schemas.TransactionDetailResponse(
        **summary.model_dump(),
        category_confidence=row.category_confidence,
        category_model=row.category_model,
        category_input_hash=row.category_input_hash,
        category_vocab_version=row.category_vocab_version,
        categorized_at=row.categorized_at,
        review_reason=row.review_reason,
        attachment_path=row.attachment_path,
        has_attachment=row.attachment_path is not None,
        last_notified_at=row.last_notified_at,
        notify_attempts=row.notify_attempts,
        notified_channel=row.notified_channel,
        account=transaction_schemas.TransactionAccountLink(
            id=account.id,
            bank=account.bank,
            label=account.label,
            type=account.type,
        )
        if account is not None
        else None,
        card=transaction_schemas.TransactionCardLink(
            id=card.id,
            label=card.label,
            card_mask=display_mask(card.card_mask),
            is_primary=bool(card.is_primary),
        )
        if card is not None
        else None,
        email=email,
        sms=sms,
        statement=statement,
        may_affect_cc_payment_state=bool(
            account is not None
            and account.type == "credit_card"
            and should_auto_reconcile_statement(row)
        ),
    )


async def get_transactions_by_ids(
    session: AsyncSession,
    ids: list[int],
) -> transaction_schemas.TransactionBatchResponse:
    """Return summaries in requested ID order and report missing IDs.

    Args:
        session: The database session to read from.
        ids: The transaction ids, in the order the caller wants.

    Returns:
        The summaries of the transactions that exist, and the ids that do not.
    """
    with session.no_autoflush:
        rows = (
            (
                await session.execute(
                    select(Transaction)
                    .options(
                        raiseload(Transaction.account),
                        raiseload(Transaction.card),
                        selectinload(Transaction.tags),
                        defer(Transaction.raw_description),
                        defer(Transaction.note),
                        defer(Transaction.review_reason),
                    )
                    .where(Transaction.id.in_(ids))
                    .execution_options(autoflush=False)
                )
            )
            .unique()
            .scalars()
            .all()
        )
    ordered = order_batch(ids, {row.id: transaction_read(row) for row in rows})
    return transaction_schemas.TransactionBatchResponse(
        items=ordered.items,
        missing_ids=ordered.missing_ids,
    )
