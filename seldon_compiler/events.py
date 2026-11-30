"""Versioned compiler progress events; persistence is supplied by the caller."""

from datetime import datetime
from typing import Any, Literal

from pydantic import Field

from .contracts import Contract


class SearchEvent(Contract):
    version: Literal["search-event-v1"] = "search-event-v1"
    kind: Literal[
        "candidate", "scheduled", "started", "deferred", "completed", "rejected", "unavailable"
    ]
    candidate: str
    phase: str
    reason: str
    program: dict[str, Any] | None = None
    measurement: dict[str, Any] | None = None
    parent: str | None = None
    creation_method: str | None = None
    retry_status: Literal["pending", "exhausted", "recovered"] | None = None
    retry_attempt: int | None = Field(default=None, ge=1)
    retry_limit: int | None = Field(default=None, ge=1)
    retry_at: datetime | None = None
