import datetime
from typing import Annotated, ClassVar, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SecretStr,
    StringConstraints,
    ValidationInfo,
    field_validator,
)

from financial_dashboard.db.enums import EmailKind

Provider = Literal["gmail", "fastmail"]
ShortText = Annotated[str, Field(max_length=256)]
Name = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=128)
]


class SourceTestResponse(BaseModel):
    ok: bool
    message: str | None = None
    error: str | None = None


class _Patch(BaseModel):
    """A partial update. Only the fields in ``_nullable`` accept null.

    The check runs per field, so an error never echoes the other fields.
    """

    model_config = ConfigDict(extra="forbid")
    _nullable: ClassVar[frozenset[str]] = frozenset()

    @field_validator("*", mode="after")
    @classmethod
    def _refuse_null[T](cls, value: T, info: ValidationInfo) -> T:
        """Refuse null for a field that the row cannot hold empty.

        Args:
            value: The sent value.
            info: The name of the field.

        Returns:
            The value.

        Raises:
            ValueError: The value is null and the row needs a value.
        """
        if value is None and info.field_name not in cls._nullable:
            raise ValueError("must not be null")
        return value


class RuleRead(BaseModel):
    """A fetch rule. ``email_kind`` null lets the pipeline detect the kind."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    provider: str
    source_id: int | None
    bank: str
    sender: str | None
    subject: str | None
    folder: str | None
    email_kind: str | None
    enabled: bool | None
    auto_managed: bool


class RuleCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    bank: Name
    sender: ShortText | None = None
    subject: ShortText | None = None
    folder: ShortText | None = None
    source_id: Annotated[int, Field(ge=1)] | None = None
    provider: Provider | None = None
    email_kind: EmailKind | None = None


class RuleUpdate(_Patch):
    """The rule fields to change. A field that is not sent stays."""

    _nullable = frozenset({"sender", "subject", "folder", "source_id", "email_kind"})

    bank: Name | None = None
    sender: ShortText | None = None
    subject: ShortText | None = None
    folder: ShortText | None = None
    source_id: Annotated[int, Field(ge=1)] | None = None
    provider: Provider | None = None
    email_kind: EmailKind | None = None
    enabled: bool | None = None


class SourceRead(BaseModel):
    """An email source. The stored credentials are never returned."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    provider: str
    label: str
    account_identifier: str | None
    active: bool | None
    last_synced_at: datetime.datetime | None
    last_error: str | None


class SourceCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    provider: Provider
    label: Name
    account_identifier: ShortText | None = None
    # A secret has no limits here, so a 422 never echoes it. The route checks it.
    credential_value: SecretStr


class SourceUpdate(_Patch):
    """The source fields to change. A field that is not sent stays.

    The provider cannot change, as on the web form. A new ``credential_value``
    replaces the stored credentials.
    """

    _nullable = frozenset({"account_identifier"})

    label: Name | None = None
    account_identifier: ShortText | None = None
    credential_value: SecretStr | None = None
    active: bool | None = None


class ConfigDeleteResponse(BaseModel):
    """The result of a rule or source delete. A dry run changes nothing.

    Attributes:
        dry_run: True when nothing changed.
        deleted: True when the row is gone.
        unlinked_rules: The rules that lose the link to a deleted source.
    """

    dry_run: bool
    deleted: bool
    unlinked_rules: Annotated[int, Field(ge=0)] = 0
