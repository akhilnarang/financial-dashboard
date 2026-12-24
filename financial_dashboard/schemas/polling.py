from typing import Any

from pydantic import BaseModel


class PollStatusResponse(BaseModel):
    state: str
    started_at: str | None = None
    finished_at: str | None = None
    last_stats: dict[str, Any] | None = None
    last_error: str | None = None
    progress: dict[str, Any] | None = None


class PollTriggerResponse(BaseModel):
    """The result of a manual poll request.

    Attributes:
        started: True when this request started a poll. False when a poll
            runs already or the fetch service does not run.
    """

    started: bool
