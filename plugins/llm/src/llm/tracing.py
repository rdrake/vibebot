"""Request tracing for LLM plugin."""

from __future__ import annotations

import logging
import uuid
from contextvars import ContextVar

request_id: ContextVar[str] = ContextVar("request_id", default="")


def generate_request_id() -> str:
    """Generate a short unique request ID (8 hex chars)."""
    return uuid.uuid4().hex[:8]


class TraceFilter(logging.Filter):
    """Logging filter that prepends the current request ID to log messages.

    The plugin and the service each install one, on the same logger unless
    ``individualLogfiles`` is on, and every ``@reload`` adds two more. So the
    record remembers that it has its ID.
    """

    def filter(self, record: logging.LogRecord) -> bool:
        rid = request_id.get()
        if rid and not hasattr(record, "request_id"):
            record.request_id = rid
            record.msg = f"[{rid}] {record.msg}"
        return True
