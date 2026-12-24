import datetime
from decimal import Decimal
from typing import Annotated, Literal

from pydantic import BaseModel, Field, SecretStr

from financial_dashboard.schemas.common import DatabaseIdBatch

STATEMENT_PASSWORD_MAX_LENGTH = 12


class StatementAccountLink(BaseModel):
    id: int
    bank: str
    label: str
    type: str


class StatementReadBase(BaseModel):
    id: int
    account_id: int
    email_id: int | None
    bank: str
    filename: str
    filename_truncated: bool
    status: str
    parsed_transaction_count: int | None
    matched_count: int | None
    missing_count: int | None
    imported_count: int | None
    error: str | None
    error_truncated: bool
    created_at: datetime.datetime | None
    account: StatementAccountLink | None


class CcStatementRead(StatementReadBase):
    source_kind: str
    card_mask: str | None
    statement_name: str | None
    statement_name_truncated: bool
    due_date: str | None
    total_amount_due: str | None
    minimum_amount_due: str | None
    payment_status: str | None
    payment_paid_at: datetime.datetime | None
    payment_paid_amount: Decimal | None
    payment_last_reminded_at: datetime.datetime | None


class BankStatementRead(StatementReadBase):
    account_mask: str | None
    account_holder_name: str | None
    account_holder_name_truncated: bool
    opening_balance: str | None
    closing_balance: str | None
    statement_period_start: str | None
    statement_period_end: str | None


class CcStatementListResponse(BaseModel):
    items: Annotated[list[CcStatementRead], Field(max_length=100)]
    returned_count: Annotated[int, Field(ge=0, le=100)]
    total_count: Annotated[int, Field(ge=0)]
    limit: Annotated[int, Field(ge=1, le=100)]
    offset: Annotated[int, Field(ge=0)]


class BankStatementListResponse(BaseModel):
    items: Annotated[list[BankStatementRead], Field(max_length=100)]
    returned_count: Annotated[int, Field(ge=0, le=100)]
    total_count: Annotated[int, Field(ge=0)]
    limit: Annotated[int, Field(ge=1, le=100)]
    offset: Annotated[int, Field(ge=0)]


class StatementReconciliationSummary(BaseModel):
    status: Literal["absent", "parsed", "too_large", "malformed"]
    matched_transaction_ids: Annotated[list[int], Field(max_length=100)]
    matched_transaction_ids_truncated: bool
    imported_transaction_ids: Annotated[list[int], Field(max_length=100)]
    imported_transaction_ids_truncated: bool
    ambiguous_entry_count: int | None
    import_error_entry_count: int | None


class CcStatementDetailResponse(CcStatementRead):
    reconciliation: StatementReconciliationSummary


class BankStatementDetailResponse(BankStatementRead):
    reconciliation: StatementReconciliationSummary


class CcStatementPaymentUpdate(BaseModel):
    """A manual change of the payment status of a CC statement."""

    action: Literal["mark_paid", "mark_unpaid"]


class CcStatementSettledPayment(BaseModel):
    """A credit transaction that pays the statement."""

    transaction_id: int
    date: datetime.date | None
    amount: Decimal
    counterparty: str


class CcStatementPendingPayment(BaseModel):
    """A provisional payment SMS that no credit in the ledger pays yet."""

    sms_id: int
    date: datetime.date | None
    amount: Decimal
    card_mask: str
    available_limit: Decimal | None


class CcStatementPaymentsResponse(BaseModel):
    """The payment state of one CC statement.

    ``pending`` lists the SMS that the settle route can make credits of.
    ``is_active`` is False for a statement that a newer one replaced. Only the
    active statement takes a status change or a settle.
    """

    statement_id: int
    account_id: int
    is_active: bool
    due_date: str | None
    total_amount_due: str | None
    payment_status: str | None
    payment_paid_amount: Decimal | None
    payment_paid_at: datetime.datetime | None
    remaining: Decimal | None
    settled: list[CcStatementSettledPayment]
    pending: list[CcStatementPendingPayment]


class CcStatementSettleResponse(BaseModel):
    """The credit that pays a settled SMS."""

    transaction_id: int | None
    already_settled: bool


class StatementBatchRequest(BaseModel):
    ids: DatabaseIdBatch


class StatementReparseRequest(BaseModel):
    """Options for one statement reparse. The password is not persisted.

    ``import_unreconciled`` imports new rows even when the statement does not
    reconcile.
    """

    password: Annotated[
        SecretStr,
        Field(max_length=STATEMENT_PASSWORD_MAX_LENGTH),
    ] = SecretStr("")
    import_unreconciled: bool = False


class HeldRowDecision(BaseModel):
    """One decision on one held statement row.

    ``import`` creates the row. ``ignore`` marks it as not a real transaction.
    ``unhold`` undoes an ignore.
    """

    key: Annotated[str, Field(min_length=1, max_length=64)]
    action: Literal["import", "ignore", "unhold"]


class HeldRowRead(BaseModel):
    key: str
    state: Literal["held", "ignored", "imported"]
    date: str
    amount: str
    direction: str
    narration: str | None
    transaction_id: int | None


class StatementDeleteResponse(BaseModel):
    """Result of a statement delete. A dry run changes nothing.

    Attributes:
        dry_run: True when nothing changed.
        kind: The statement kind: cc or bank.
        statement_id: The ID of the statement.
        deleted: True when the statement and its PDF are gone.
        unlinked_transactions: The transactions that lose the link. They stay.
    """

    dry_run: bool
    kind: Literal["cc", "bank"]
    statement_id: int
    deleted: bool
    unlinked_transactions: Annotated[int, Field(ge=0)]


class HeldRowsResponse(BaseModel):
    """Review state of the new rows of one statement.

    ``unreconciled`` is true when the parsed rows do not reconcile the
    statement totals. ``held_count`` counts rows still to decide.
    """

    statement_id: int
    kind: Literal["cc", "bank"]
    unreconciled: bool
    held_count: int
    ignored_count: int
    rows: Annotated[list[HeldRowRead], Field(max_length=5_000)]


class CcStatementBatchResponse(BaseModel):
    items: Annotated[list[CcStatementRead], Field(max_length=100)]
    missing_ids: Annotated[list[int], Field(max_length=100)]


class BankStatementBatchResponse(BaseModel):
    items: Annotated[list[BankStatementRead], Field(max_length=100)]
    missing_ids: Annotated[list[int], Field(max_length=100)]


class StatementParsedRow(BaseModel):
    index: Annotated[int, Field(ge=0)]
    section: Literal["transactions", "payments_refunds"]
    date: Annotated[str, Field(max_length=32)]
    amount: Annotated[str, Field(max_length=64)]
    direction: Annotated[str, Field(max_length=16)]
    narration: Annotated[str | None, Field(max_length=1_000)]
    card_mask: Annotated[str | None, Field(max_length=8)]
    person: Annotated[str | None, Field(max_length=256)]
    reference_number: Annotated[str | None, Field(max_length=256)]
    channel: Annotated[str | None, Field(max_length=64)]
    balance: Annotated[str | None, Field(max_length=64)]


class StatementParsePreviewResponse(BaseModel):
    statement_id: int
    kind: Literal["cc", "bank"]
    account_id: int
    parser_bank: Annotated[str, Field(max_length=64)]
    card_mask: Annotated[str | None, Field(max_length=8)]
    account_mask: Annotated[str | None, Field(max_length=8)]
    statement_period_start: Annotated[str | None, Field(max_length=32)]
    statement_period_end: Annotated[str | None, Field(max_length=32)]
    opening_balance: Annotated[str | None, Field(max_length=64)]
    closing_balance: Annotated[str | None, Field(max_length=64)]
    parsed_row_count: Annotated[int, Field(ge=0)]
    rows: Annotated[list[StatementParsedRow], Field(max_length=100)]
    rows_truncated: bool


class StatementReconciliationEntry(BaseModel):
    statement_row_index: int | None
    date: Annotated[str | None, Field(max_length=32)]
    amount: Annotated[str | None, Field(max_length=64)]
    direction: Annotated[str | None, Field(max_length=16)]
    narration: Annotated[str | None, Field(max_length=1_000)]
    reference_number: Annotated[str | None, Field(max_length=256)]
    matched_transaction_id: int | None
    ambiguous: bool
    candidate_transaction_ids: Annotated[list[int], Field(max_length=20)]
    candidate_count: Annotated[int, Field(ge=0)]
    candidate_ids_truncated: bool
    decision_reason: Annotated[str, Field(max_length=64)]
    gates: Annotated[list[str], Field(max_length=10)]
    imported: bool
    imported_transaction_id: int | None
    import_error: Annotated[str | None, Field(max_length=1_000)]


class StatementReconciliationLists(BaseModel):
    matched_count: Annotated[int, Field(ge=0)]
    missing_count: Annotated[int, Field(ge=0)]
    ambiguous_count: Annotated[int, Field(ge=0)]
    matched: Annotated[list[StatementReconciliationEntry], Field(max_length=100)]
    matched_truncated: bool
    missing: Annotated[list[StatementReconciliationEntry], Field(max_length=100)]
    missing_truncated: bool
    ambiguous: Annotated[list[StatementReconciliationEntry], Field(max_length=100)]
    ambiguous_truncated: bool


class StatementReconciliationPreviewResponse(StatementReconciliationLists):
    statement_id: int
    kind: Literal["cc", "bank"]
    account_id: int
    candidate_scope: Literal["date_buffer_plus_statement_references"]
    date_from: datetime.date
    date_to: datetime.date
    extra_count: Annotated[int, Field(ge=0)]
    extra_transaction_ids: Annotated[list[int], Field(max_length=100)]
    extra_transaction_ids_truncated: bool


class StatementReprocessFailedResponse(BaseModel):
    """Result of reading the failed emails again as statements.

    Attributes:
        processed: The number of emails that gave a statement.
    """

    processed: Annotated[int, Field(ge=0)]


class CcStatementUploadResponse(StatementReconciliationLists):
    """Result of one credit card statement upload. A dry run writes nothing."""

    dry_run: bool
    account_id: int
    upload_id: int | None
    status: str
    error: str | None
    bank: str | None
    card_mask: str | None
    due_date: str | None
    total_amount_due: str | None
    imported_count: Annotated[int, Field(ge=0)]


class BankStatementUploadResponse(StatementReconciliationLists):
    """Result of one bank statement upload. A dry run writes nothing."""

    dry_run: bool
    account_id: int
    upload_id: int | None
    status: str
    error: str | None
    statement_period_start: str | None
    statement_period_end: str | None
    opening_balance: str | None
    closing_balance: str | None
    imported_count: Annotated[int, Field(ge=0)]
