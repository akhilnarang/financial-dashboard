import datetime
from decimal import Decimal
from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

BankName = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=64)
]
AccountLabel = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=128)
]
AccountType = Literal["bank_account", "credit_card", "debit_card"]


class AccountCardRead(BaseModel):
    id: int
    label: str | None
    is_primary: bool
    active: bool
    card_mask: str | None


class AccountRead(BaseModel):
    id: int
    bank: str
    label: str
    type: str
    active: bool
    account_mask: str | None
    cards: Annotated[list[AccountCardRead], Field(max_length=50)]
    cards_truncated: bool


class AccountListResponse(BaseModel):
    items: Annotated[list[AccountRead], Field(max_length=100)]
    returned_count: Annotated[int, Field(ge=0, le=100)]
    total_count: Annotated[int, Field(ge=0)]
    limit: Annotated[int, Field(ge=1, le=100)]
    offset: Annotated[int, Field(ge=0)]


class AccountBalanceSnapshotRead(BaseModel):
    snapshot_id: int
    category: str
    as_of_date: datetime.date
    value: Decimal
    currency: str


class AccountDetailResponse(AccountRead):
    transaction_count: Annotated[int, Field(ge=0)]
    cc_statement_count: Annotated[int, Field(ge=0)]
    bank_statement_count: Annotated[int, Field(ge=0)]
    latest_balance_snapshots: Annotated[
        list[AccountBalanceSnapshotRead], Field(max_length=50)
    ]


class _NoNullFields(BaseModel):
    """A partial update. A field that is sent must not be null unless allowed."""

    model_config = ConfigDict(extra="forbid")
    _nullable: frozenset[str] = frozenset()

    @model_validator(mode="after")
    def _refuse_null(self) -> Self:
        """Refuse null for a field that the row cannot hold empty.

        Returns:
            The model.

        Raises:
            ValueError: A sent field is null and the row needs a value.
        """
        for field in self.model_fields_set - self._nullable:
            if getattr(self, field) is None:
                raise ValueError(f"{field} must not be null")
        return self


class AccountCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    bank: BankName
    label: AccountLabel
    type: AccountType
    account_number: Annotated[str | None, Field(max_length=64)] = None


class AccountUpdate(_NoNullFields):
    """The account fields to change. A field that is not sent stays.

    ``statement_password`` is never returned. Null or an empty string clears it.
    A value of only spaces keeps it, as the web form does.
    """

    _nullable = frozenset(
        {"account_number", "statement_password", "statement_password_hint"}
    )

    bank: BankName | None = None
    label: AccountLabel | None = None
    type: AccountType | None = None
    account_number: Annotated[str | None, Field(max_length=64)] = None
    statement_password: Annotated[str | None, Field(max_length=256)] = None
    statement_password_hint: Annotated[str | None, Field(max_length=256)] = None


class CardCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    card_mask: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=32)
    ]
    label: Annotated[str, Field(max_length=64)] = ""
    is_primary: bool = False
    is_family: bool = False


class CardUpdate(_NoNullFields):
    """The card fields to change. A field that is not sent stays."""

    label: Annotated[str | None, Field(max_length=64)] = None
    is_primary: bool | None = None
    is_family: bool | None = None


class RowDeleteResponse(BaseModel):
    """The result of an account or card delete. A dry run changes nothing.

    Attributes:
        dry_run: True when nothing changed.
        deleted: True when the row is gone.
        unlinked_transactions: The transactions that lose the link. They stay.
    """

    dry_run: bool
    deleted: bool
    unlinked_transactions: Annotated[int, Field(ge=0)]
