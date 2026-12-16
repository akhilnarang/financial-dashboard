import datetime
from decimal import Decimal
from typing import Annotated, Literal, Self

from pydantic import BaseModel, Field, StringConstraints, model_validator

from financial_dashboard.schemas.common import DatabaseId, DatabaseIdBatch
from financial_dashboard.services.categorization.slugs import UserCategoryBucket
from financial_dashboard.services.transaction_tags import MAX_TAGS_PER_TRANSACTION


class TransactionNoteUpdate(BaseModel):
    note: str = ""


class TransactionNoteResponse(BaseModel):
    ok: bool
    note: str | None = None


class TransactionCategoryUpdate(BaseModel):
    category: str = ""


class TransactionCategoryResponse(BaseModel):
    ok: bool
    category: str | None = None


class TransactionExcludeUpdate(BaseModel):
    """Set the flag to a given value, not a toggle. A repeated request lands the
    same state. It does not flip the state back."""

    exclude_from_cashflow: bool


class TransactionExcludeResponse(BaseModel):
    ok: bool
    exclude_from_cashflow: bool = False


class TransactionVoidUpdate(BaseModel):
    """Set the flag to a given value, not a toggle."""

    voided: bool


class TransactionVoidResponse(BaseModel):
    ok: bool
    voided: bool = False


class TransactionRelinkUpdate(BaseModel):
    """Request body for manual relink. Either field may be null to clear
    the corresponding link. If only ``card_id`` is given, the service
    derives ``account_id`` from the card's owning account."""

    account_id: DatabaseId | None = None
    card_id: DatabaseId | None = None


class TransactionRelinkResponse(BaseModel):
    ok: bool
    account_id: int | None = None
    card_id: int | None = None
    account_label: str | None = None
    card_label: str | None = None
    statement_marked_paid: bool = False


class TransactionRead(BaseModel):
    id: int
    bank: str
    email_type: str
    direction: str
    amount: Decimal
    currency: str | None
    transaction_date: datetime.date | None
    transaction_time: datetime.time | None
    counterparty: str | None
    card_mask: str | None
    card_holder: str | None
    account_mask: str | None
    reference_number: str | None
    channel: str | None
    balance: Decimal | None
    account_id: int | None
    card_id: int | None
    email_id: int | None
    sms_message_id: int | None
    statement_upload_id: int | None
    bank_statement_upload_id: int | None
    source: str | None
    category: str | None
    category_method: str | None
    exclude_from_cashflow: bool = False
    voided: bool = False
    review_status: str | None
    tags: list[str] = Field(default_factory=list)
    created_at: datetime.datetime | None
    enriched_at: datetime.datetime | None


class TransactionListItem(TransactionRead):
    raw_description: str | None
    raw_description_truncated: bool
    note: str | None
    note_truncated: bool


class TransactionListResponse(BaseModel):
    items: Annotated[list[TransactionListItem], Field(max_length=100)]
    returned_count: Annotated[int, Field(ge=0, le=100)]
    total_count: Annotated[int, Field(ge=0)]
    limit: Annotated[int, Field(ge=1, le=100)]
    offset: Annotated[int, Field(ge=0)]


class TransactionAccountLink(BaseModel):
    id: int
    bank: str
    label: str
    type: str


class TransactionCardLink(BaseModel):
    id: int
    label: str | None
    card_mask: str | None
    is_primary: bool


class TransactionSourceLink(BaseModel):
    id: int
    status: str | None
    timestamp: datetime.datetime | None


class TransactionStatementLink(BaseModel):
    id: int
    kind: str
    status: str
    account_id: int


class TransactionDetailResponse(TransactionListItem):
    attachment_path: str | None
    has_attachment: bool
    category_confidence: float | None
    category_model: str | None
    category_input_hash: str | None
    category_vocab_version: int | None
    categorized_at: datetime.datetime | None
    review_reason: str | None
    last_notified_at: datetime.datetime | None
    notify_attempts: int | None
    notified_channel: str | None
    account: TransactionAccountLink | None
    card: TransactionCardLink | None
    email: TransactionSourceLink | None
    sms: TransactionSourceLink | None
    statement: TransactionStatementLink | None
    may_affect_cc_payment_state: bool


class TransactionBatchRequest(BaseModel):
    ids: DatabaseIdBatch


class TransactionBatchResponse(BaseModel):
    items: Annotated[list[TransactionRead], Field(max_length=100)]
    missing_ids: Annotated[list[int], Field(max_length=100)]


class TransactionTagsUpdate(BaseModel):
    """Tags to set on one transaction."""

    tags: list[str] = Field(default_factory=list, max_length=MAX_TAGS_PER_TRANSACTION)


class TransactionTagsResponse(BaseModel):
    """The stored tags after an update."""

    ok: bool = True
    tags: list[str]


class TransactionBulkTagRequest(BaseModel):
    """One tag to add to or remove from many transactions.

    The tag can have a leading ``#``. Thus the text can be one character
    longer than a stored tag.
    """

    ids: DatabaseIdBatch
    tag: str = Field(min_length=1, max_length=65)


class TransactionBulkTagResponse(BaseModel):
    """How many transactions the bulk tag change updated."""

    ok: bool = True
    tag: str
    updated_count: int


MergeOverride = Literal["references", "dates", "currency"]


class TransactionMergePair(BaseModel):
    """One duplicate to fold into a keeper. Keep the alert row; drop the statement row.

    An override lifts the named refusal for a pair a person checked by hand.
    The reason goes into the audit record and must be set.
    """

    keep_id: DatabaseId
    duplicate_id: DatabaseId
    override: list[MergeOverride] = []
    reason: Annotated[str, StringConstraints(strip_whitespace=True, max_length=500)] = (
        ""
    )

    @model_validator(mode="after")
    def require_override_reason(self) -> Self:
        """Refuse an override that gives no reason.

        Returns:
            The validated pair.
        """
        if self.override and not self.reason:
            raise ValueError("an override needs a reason")
        return self


class TransactionMergeBatchRequest(BaseModel):
    """Pairs to merge. The batch applies all pairs or none. Dry run is the default."""

    pairs: Annotated[list[TransactionMergePair], Field(min_length=1, max_length=50)]
    dry_run: bool = True


class CcPaymentStateChange(BaseModel):
    """Paid sum and status of the card cycle the merge recomputed."""

    statement_upload_id: int
    paid_before: Decimal | None
    paid_after: Decimal | None
    status_before: str | None
    status_after: str | None


class TransactionMergeReport(BaseModel):
    """What one merge did. Conflicts list what the merge kept as is."""

    keep_id: int
    duplicate_id: int
    keeper_before: TransactionRead
    keeper_after: TransactionRead
    moved_references: dict[str, int]
    conflicts: list[str]
    cc_payment_state: CcPaymentStateChange | None
    overrides: list[MergeOverride]


class TransactionMergeResponse(BaseModel):
    """The merge reports. A dry run shows the result without writing it."""

    dry_run: bool
    merges: list[TransactionMergeReport]


class TransactionDeleteBatchRequest(BaseModel):
    """Phantom statement rows to delete. The batch deletes all rows or none.

    Dry run is the default. The reason goes into the audit record.
    """

    ids: DatabaseIdBatch
    reason: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=500)
    ]
    dry_run: bool = True


class TransactionDeleteReport(BaseModel):
    """One deleted row as it was, and the cleaned reference count per table."""

    transaction: TransactionRead
    cleaned_references: dict[str, int]


class TransactionDeleteResponse(BaseModel):
    """The delete reports. A dry run shows the result without writing it."""

    dry_run: bool
    deletions: list[TransactionDeleteReport]


class TransactionApplyChange(BaseModel):
    """One row change. An absent field stays unchanged.

    An empty ``category`` clears the category. A null or empty ``note`` clears
    the note. ``amount`` and ``currency`` fix a row by hand, for example a
    foreign-currency charge whose rupee amount the bank shows before the
    statement.
    """

    id: DatabaseId
    category: Annotated[str, Field(max_length=128)] | None = None
    note: str | None = None
    exclude_from_cashflow: bool | None = None
    voided: bool | None = None
    amount: Annotated[Decimal, Field(gt=0, max_digits=12, decimal_places=2)] | None = (
        None
    )
    currency: Annotated[str, StringConstraints(pattern=r"^[A-Z]{3}$")] | None = None

    @model_validator(mode="after")
    def require_a_field(self) -> Self:
        """Refuse a change that sets no field, or sets a non-note field to null.

        Returns:
            The validated change.
        """
        fields = self.model_fields_set - {"id"}
        if not fields:
            raise ValueError("a change must set at least one field")
        if None in self.model_dump(exclude_unset=True, exclude={"id", "note"}).values():
            raise ValueError("only note can be null")
        return self


class TransactionApplyRequest(BaseModel):
    """Changes to apply as one unit. Dry run is the default."""

    changes: Annotated[
        list[TransactionApplyChange], Field(min_length=1, max_length=500)
    ]
    dry_run: bool = True

    @model_validator(mode="after")
    def require_unique_ids(self) -> Self:
        """Refuse a request that names one row twice.

        Returns:
            The validated request.
        """
        ids = [change.id for change in self.changes]
        if len(ids) != len(set(ids)):
            raise ValueError("ids must be unique")
        return self


TransactionFieldValue = str | bool | int | float | Decimal | None


class TransactionFieldDiff(BaseModel):
    before: TransactionFieldValue
    after: TransactionFieldValue


class TransactionApplyRow(BaseModel):
    id: int
    changes: dict[str, TransactionFieldDiff]


class TransactionApplyResponse(BaseModel):
    dry_run: bool
    changed: list[TransactionApplyRow]
    unchanged: list[int]


class CategoryRead(BaseModel):
    """One category slug and its bank-scope cashflow bucket."""

    slug: str
    label: str
    active: bool
    bucket: str


class CategoryCreate(BaseModel):
    """A user category. The slug is normalized as a manual category is."""

    slug: str = Field(min_length=1, max_length=100)
    bucket: UserCategoryBucket = "expense"


class CategoryListResponse(BaseModel):
    items: list[CategoryRead]
