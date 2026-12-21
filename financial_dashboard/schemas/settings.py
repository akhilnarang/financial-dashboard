from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, JsonValue


class SettingRead(BaseModel):
    """One setting. A secret has no value, only ``is_set``."""

    key: str
    category: str
    label: str
    description: str
    type: str
    value: str | None
    is_set: bool
    choices: list[str]


class SettingsPatch(BaseModel):
    """The settings to change. A setting that is not sent stays.

    A boolean is a JSON boolean, a number a number or a numeric string, a
    list a list of numbers, and text a string. An empty secret clears it.
    """

    model_config = ConfigDict(extra="forbid")

    values: Annotated[dict[str, JsonValue], Field(min_length=1, max_length=100)]


class SettingsPatchResponse(BaseModel):
    changed: list[str]
    settings: list[SettingRead]
