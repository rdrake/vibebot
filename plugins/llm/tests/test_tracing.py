"""Tests for request tracing module."""

from __future__ import annotations

import logging
import re

from llm.tracing import TraceFilter, generate_request_id, request_id


class TestGenerateRequestId:
    """Tests for generate_request_id()."""

    def test_returns_8_hex_chars(self) -> None:
        """GIVEN nothing WHEN generate_request_id THEN returns 8 hex characters."""
        rid = generate_request_id()
        assert len(rid) == 8
        assert re.fullmatch(r"[0-9a-f]{8}", rid)


class TestTraceFilter:
    """Tests for TraceFilter logging filter."""

    def test_prepends_id_when_set(self) -> None:
        """GIVEN request_id is set WHEN filter runs THEN message is prefixed with [id]."""
        trace_filter = TraceFilter()
        record = logging.LogRecord(
            name="test",
            level=logging.INFO,
            pathname="",
            lineno=0,
            msg="hello world",
            args=(),
            exc_info=None,
        )

        token = request_id.set("abc12345")
        try:
            result = trace_filter.filter(record)
            assert result is True
            assert record.msg == "[abc12345] hello world"
        finally:
            request_id.reset(token)

    def test_leaves_message_unchanged_when_empty(self) -> None:
        """GIVEN request_id is default (empty) WHEN filter runs THEN message unchanged."""
        trace_filter = TraceFilter()
        record = logging.LogRecord(
            name="test",
            level=logging.INFO,
            pathname="",
            lineno=0,
            msg="hello world",
            args=(),
            exc_info=None,
        )

        result = trace_filter.filter(record)
        assert result is True
        assert record.msg == "hello world"

    def test_a_second_filter_does_not_repeat_the_id(self) -> None:
        """The plugin and the service share a logger, and each installs one."""
        record = logging.LogRecord("test", logging.INFO, "", 0, "hello", (), None)
        token = request_id.set("abc12345")
        try:
            TraceFilter().filter(record)
            TraceFilter().filter(record)
        finally:
            request_id.reset(token)
        assert record.msg == "[abc12345] hello"
