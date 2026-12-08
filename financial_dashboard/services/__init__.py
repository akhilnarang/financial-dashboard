"""Domain services."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .fetch import FetchService

__all__ = ["FetchService"]


def __getattr__(name: str) -> type[FetchService]:
    if name == "FetchService":
        from .fetch import FetchService

        return FetchService
    raise AttributeError(name)
