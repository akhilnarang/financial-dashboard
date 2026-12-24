import datetime
from decimal import Decimal

from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from financial_dashboard.db.enums import ManualCategory, ManualKind

Money = Annotated[Decimal, Field(max_digits=16, decimal_places=2)]


class SourceBalance(BaseModel):
    label: str
    category: str
    kind: str
    value: Decimal
    as_of_date: datetime.date
    stale: bool
    unreconciled: bool = False


class HoldingBreakdown(BaseModel):
    asset_class: str
    label: str
    value: Decimal


class CategoryGroup(BaseModel):
    category: str
    kind: str
    total: Decimal
    rows: list[SourceBalance]


class TrendPoint(BaseModel):
    month: str
    value: Decimal


class NetWorthSummary(BaseModel):
    net_worth: Decimal
    total_assets: Decimal
    total_liabilities: Decimal
    groups: list[CategoryGroup]
    investment_breakdown: list[HoldingBreakdown]
    has_stale: bool
    as_of: datetime.date


class ManualValueRead(BaseModel):
    snapshot_id: int
    as_of_date: datetime.date
    value: Decimal


class ManualItemRead(BaseModel):
    """A manual asset or liability with its values, newest first."""

    id: int
    name: str
    kind: str
    category: str
    notes: str | None
    active: bool
    values: list[ManualValueRead]


class ManualValueWrite(BaseModel):
    model_config = ConfigDict(extra="forbid")

    value: Money
    as_of_date: datetime.date


class ManualItemCreate(ManualValueWrite):
    name: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=128)
    ]
    kind: ManualKind
    category: ManualCategory = ManualCategory.other
    notes: Annotated[str, Field(max_length=2000)] | None = None


class ManualValueDeleteResponse(BaseModel):
    """The result of a value delete. A dry run changes nothing.

    Attributes:
        dry_run: True when nothing changed.
        deleted: True when the value is gone.
    """

    dry_run: bool
    deleted: bool
