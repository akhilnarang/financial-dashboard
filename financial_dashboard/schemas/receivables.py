"""Request and response bodies for the receivables ledger."""

import datetime
from decimal import Decimal
from typing import Annotated, Self

from pydantic import BaseModel, Field, StringConstraints, model_validator

from financial_dashboard.db.enums import (
    PersonIdentifierKind,
    ReceivableKind,
    ReceivableRole,
    ReceivableStatus,
)
from financial_dashboard.schemas.common import DatabaseId

Amount = Annotated[Decimal, Field(gt=0, max_digits=12, decimal_places=2)]
Person = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=200)
]
Note = Annotated[str, Field(max_length=2000)]
LinkIds = Annotated[list[DatabaseId], Field(max_length=100)]


class ReceivableCreate(BaseModel):
    kind: ReceivableKind = ReceivableKind.receivable
    person: Person
    amount: Amount
    note: Note | None = None
    charge_transaction_ids: LinkIds = []
    payment_transaction_ids: LinkIds = []


class ReceivableUpdate(BaseModel):
    """Change only the fields the body names. A null note clears the note."""

    amount: Amount | None = None
    note: Note | None = None
    status: ReceivableStatus | None = None
    person: Person | None = None
    kind: ReceivableKind | None = None

    @model_validator(mode="after")
    def reject_null(self) -> Self:
        """Refuse a null amount, status or person, and any kind.

        Returns:
            The validated update.
        """
        if "kind" in self.model_fields_set:
            raise ValueError("kind is set at create time")
        if None in self.model_dump(exclude_unset=True, exclude={"note"}).values():
            raise ValueError("only note can be null")
        return self


class ReceivableLinkCreate(BaseModel):
    transaction_id: DatabaseId
    role: ReceivableRole


class ReceivableRead(BaseModel):
    id: int
    kind: ReceivableKind
    person: str
    amount: Decimal
    note: str | None
    status: ReceivableStatus
    created_at: datetime.datetime
    closed_at: datetime.datetime | None
    paid: Decimal
    outstanding: Decimal
    charge_transaction_ids: list[int]
    payment_transaction_ids: list[int]


class ReceivableListResponse(BaseModel):
    items: list[ReceivableRead]


class PersonIdentifierCreate(BaseModel):
    person: Person
    kind: PersonIdentifierKind
    value: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=200)
    ]


class PersonIdentifierRead(BaseModel):
    person: str
    kind: PersonIdentifierKind
    value: str


class PersonIdentifierListResponse(BaseModel):
    items: list[PersonIdentifierRead]
