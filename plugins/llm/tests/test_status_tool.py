"""The check_service_status tool: schema shape, visibility, and handler."""

from __future__ import annotations

import json

import pytest
from llm import assistant, status_monitor, statuspage
from llm.profile import PROFILE_CHAT, PROFILE_REMIND_ACTION

from .conftest import make_completion_response

CLAUDE = "https://status.claude.com"
GITHUB = "https://www.githubstatus.com"
CF = "https://www.cloudflarestatus.com"


def green_snapshot(fetched_at: float = 1000.0, *, incidents=()) -> statuspage.Snapshot:
    """Mirrors test_status_poller.py's helper of the same name."""
    return statuspage.Snapshot(
        page_name="Claude",
        page_url="https://status.claude.com",
        indicator="minor" if incidents else "none",
        description="Partial System Outage" if incidents else "All Systems Operational",
        components={"Claude API (api.anthropic.com)": "operational"},
        incidents={i.id: i for i in incidents},
        fetched_at=fetched_at,
    )


class TestToolSchema:
    def test_visible_in_chat_and_remind_action_only(self):
        spec = assistant.ASSISTANT_TOOL_REGISTRY["check_service_status"]
        assert spec.visible_in == frozenset({PROFILE_CHAT, PROFILE_REMIND_ACTION})

    def test_requires_only_llm_ask(self):
        spec = assistant.ASSISTANT_TOOL_REGISTRY["check_service_status"]
        assert spec.capability == "llm.ask"
        assert spec.require_account is False


class TestHandler:
    def _executor(self, status_fn):
        from unittest.mock import MagicMock

        return assistant.AssistantToolExecutor(
            db=MagicMock(),
            context=MagicMock(),
            nick="tester",
            channel="#test",
            status_fn=status_fn,
        )

    def test_returns_the_payload_as_json(self):
        payload = {"indicator": "none", "description": "All Systems Operational"}
        ex = self._executor(lambda **_: payload)
        assert json.loads(ex._tool_check_service_status({})) == payload

    def test_unavailable_when_not_wired(self):
        ex = self._executor(None)
        result = json.loads(ex._tool_check_service_status({}))
        assert "error" in result

    def test_callback_failure_becomes_an_error_envelope(self):
        def boom(**_):
            raise RuntimeError("no cache")

        ex = self._executor(boom)
        result = json.loads(ex._tool_check_service_status({}))
        assert "error" in result

    def test_forwards_the_service_argument(self):
        """service is now a real, schema-defined argument: it must reach the
        callback, not be dropped like an actually-unrecognised extra."""
        captured = {}

        def spy(**kwargs):
            captured.update(kwargs)
            return {"indicator": "none"}

        ex = self._executor(spy)
        ex._tool_check_service_status({"service": "anthropic"})
        assert captured["service"] == "anthropic"

    def test_blank_or_absent_service_normalizes_to_none(self):
        captured = {}

        def spy(**kwargs):
            captured.update(kwargs)
            return {"indicator": "none"}

        ex = self._executor(spy)
        ex._tool_check_service_status({"service": "   "})
        assert captured["service"] is None

        ex._tool_check_service_status({})
        assert captured["service"] is None

    def test_defaults_include_history_to_false(self):
        captured = {}

        def spy(**kwargs):
            captured.update(kwargs)
            return {"indicator": "none"}

        ex = self._executor(spy)
        ex._tool_check_service_status({})
        assert captured["include_history"] is False

    def test_passes_include_history_true_through(self):
        captured = {}

        def spy(**kwargs):
            captured.update(kwargs)
            return {"indicator": "none"}

        ex = self._executor(spy)
        ex._tool_check_service_status({"include_history": True})
        assert captured["include_history"] is True

    def _captured_include_history(self, raw):
        captured = {}

        def spy(**kwargs):
            captured.update(kwargs)
            return {"indicator": "none"}

        ex = self._executor(spy)
        ex._tool_check_service_status({"include_history": raw})
        return captured["include_history"]

    def test_stringified_true_values_parse_as_true(self):
        """Models sometimes emit stringified tool arguments (documented gap);
        bool("false") is truthy in Python, so this must be parsed, not cast."""
        for raw in ("true", "True", "TRUE", "1", "yes", "Yes"):
            assert self._captured_include_history(raw) is True, raw

    def test_stringified_false_values_parse_as_false(self):
        for raw in ("false", "False", "0", "", "no"):
            assert self._captured_include_history(raw) is False, raw

    def test_none_and_absent_parse_as_false(self):
        assert self._captured_include_history(None) is False


def incident(incident_id="inc1") -> statuspage.IncidentView:
    return statuspage.IncidentView(
        id=incident_id,
        name="Elevated error rates on Claude Opus 4.5",
        status="investigating",
        impact="minor",
        affected_components=("Claude API (api.anthropic.com)",),
        started_at=None,
        created_at=None,
        latest_update_body="We are investigating.",
        latest_update_at=None,
    )


class TestToolWiringGate:
    """status_fn must be wired when statusPageUrls is configured — with it
    empty, status awareness is fully disabled, so the tool must not occupy a
    chat-surface slot at all."""

    def _run(self, mocker, make_service, *, status_page_urls: list[str]):
        from llm.assistant import AssistantToolExecutor
        from llm.profile import PROFILE_CHAT

        service, plugin = make_service(statusPageUrls=status_page_urls)
        mocker.patch(
            "llm.service.provider.chat",
            return_value=make_completion_response("hi"),
        )
        # AssistantToolExecutor is imported locally inside assistant_completion
        # (service.py ~4744), so the patch target is the defining module, not
        # llm.service's (nonexistent) module-level attribute.
        executor_spy = mocker.patch(
            "llm.assistant.AssistantToolExecutor", wraps=AssistantToolExecutor
        )

        service.assistant_completion(
            prompt="hi",
            nick="tester",
            channel="#test",
            db=mocker.MagicMock(),
            context=mocker.MagicMock(),
            bot_nick="VibeBot",
            route_profile=PROFILE_CHAT,
        )

        return executor_spy, plugin

    def test_wired_when_status_page_url_is_configured(self, mocker, make_service):
        """status_fn is now functools.partial(StatusPages.payload, pages=...)
        (the frozen-mapping binding from decision 5), so identity with the
        bare callback no longer holds — assert the partial wraps the real
        callback and freezes the resolved mapping instead."""
        executor_spy, plugin = self._run(
            mocker, make_service, status_page_urls=["https://status.claude.com"]
        )
        status_fn = executor_spy.call_args.kwargs["status_fn"]
        assert status_fn is not None
        assert status_fn.func == plugin.status_pages.payload
        assert status_fn.keywords == {"pages": {"status.claude.com": "https://status.claude.com"}}

    def test_absent_when_status_page_url_is_empty(self, mocker, make_service):
        executor_spy, _plugin = self._run(mocker, make_service, status_page_urls=[])
        kwargs = executor_spy.call_args.kwargs
        assert kwargs["status_fn"] is None


class TestToolSchemaGateOnConfig:
    """The schema itself, not just status_fn, must not occupy a chat-surface
    slot when the feature is unconfigured — an offered tool that can only
    answer 'not configured' still costs prompt tokens on every completion."""

    def _tool_names(self, mocker, make_service, *, status_page_urls: list[str]) -> set[str]:
        from llm.profile import PROFILE_CHAT

        service, plugin = make_service(statusPageUrls=status_page_urls)
        completion = mocker.patch(
            "llm.service.provider.chat",
            return_value=make_completion_response("hi"),
        )

        service.assistant_completion(
            prompt="hi",
            nick="tester",
            channel="#test",
            db=mocker.MagicMock(),
            context=mocker.MagicMock(),
            bot_nick="VibeBot",
            route_profile=PROFILE_CHAT,
        )

        tools = completion.call_args.kwargs.get("tools") or []
        return {(t.get("function", t) or {}).get("name") for t in tools}

    def test_absent_from_tool_list_when_status_page_url_is_empty(self, mocker, make_service):
        names = self._tool_names(mocker, make_service, status_page_urls=[])
        assert "check_service_status" not in names

    def test_present_in_tool_list_when_status_page_url_is_set(self, mocker, make_service):
        names = self._tool_names(
            mocker, make_service, status_page_urls=["https://status.claude.com"]
        )
        assert "check_service_status" in names


class TestServiceEnum:
    def test_enum_lists_configured_names(self):
        from llm.assistant import get_tools_for_profile
        from llm.service import _with_status_context

        patched = _with_status_context(
            get_tools_for_profile("chat"),
            {"Claude": "https://status.claude.com", "CF": "https://www.cloudflarestatus.com"},
        )
        fn = next(t["function"] for t in patched if t["function"]["name"] == "check_service_status")
        assert fn["parameters"]["properties"]["service"]["enum"] == ["Claude", "CF"]

    def test_module_schema_is_not_mutated_at_any_depth(self):
        """The shipped two-level copy shares `parameters` and `properties`, so
        writing a property into them would corrupt the process-wide schema.

        The base schema (assistant.py) carries a bare `service` property with
        no `enum` — that's the static part every build starts from — so the
        risk this guards is narrower than "service" being absent entirely:
        it's the `enum` a build injects leaking into that shared object and
        surviving into the next `get_tools_for_profile` call that never asked
        for it.
        """
        from llm.assistant import get_tools_for_profile
        from llm.service import _with_status_context

        def props():
            fn = next(
                t["function"]
                for t in get_tools_for_profile("chat")
                if t["function"]["name"] == "check_service_status"
            )
            return dict(fn["parameters"]["properties"])

        before = props()
        assert "enum" not in before["service"]
        for _ in range(3):
            _with_status_context(
                get_tools_for_profile("chat"),
                {"Claude": "https://status.claude.com"},
            )
        assert props() == before
        assert "enum" not in props()["service"]

    def test_no_pages_omits_the_property_entirely(self):
        from llm.assistant import get_tools_for_profile
        from llm.service import _with_status_context

        patched = _with_status_context(get_tools_for_profile("chat"), {})
        fn = next(t["function"] for t in patched if t["function"]["name"] == "check_service_status")
        assert "service" not in fn["parameters"]["properties"]

        # The pop-branch (no pages) must not mutate the shared base schema
        # in place: a two-level copy would let props.pop("service", ...)
        # strip it from the module-level object permanently, invisible
        # unless something re-reads the base schema after this call in the
        # same process — so do that re-read here.
        base_fn = next(
            t["function"]
            for t in get_tools_for_profile("chat")
            if t["function"]["name"] == "check_service_status"
        )
        assert "service" in base_fn["parameters"]["properties"]


class TestToolPayloadOwnership:
    def test_tool_payload_does_not_advance_lifecycle_state(self, status):
        """The tool path is a NEW writer to shared state; Task 5's tests do
        not cover it."""
        status.announcer.run()  # cold start, seeds empty
        before = dict(status.announcer.state)  # shallow copy: catches a per-source rewrite

        status.snapshot = green_snapshot(2000.0, incidents=[incident()])
        status.now = 2000.0  # clear the 30s fetch floor

        status.pages.payload()

        assert status.announcer.state == before, "the tool path must not write lifecycle state"


class TestToolPayloadStaleness:
    """The refresh/staleness branches payload() takes around the
    read cache: cold, fresh, and stale-with-failed-refresh."""

    def test_cold_start_with_no_cache_returns_error_envelope(self, status):
        status.pages.snapshots = {}
        status.fetch_error = statuspage.FetchError("unreachable")

        payload = status.pages.payload()

        service = payload["services"][0]
        assert "error" in service
        assert "indicator" not in service, "must never read as 'all systems operational'"

    def test_fresh_cache_is_served_without_a_stale_marker(self, status):
        status.pages.snapshots = {CLAUDE: green_snapshot(1000.0)}
        status.now = 1000.0

        payload = status.pages.payload()

        service = payload["services"][0]
        assert "stale" not in service
        assert "error" not in service
        assert "error" not in payload
        assert service["indicator"] == "none"

    def test_stale_cache_with_failing_refresh_is_marked_stale_and_keeps_data(self, status):
        status.pages.snapshots = {CLAUDE: green_snapshot(0.0)}
        status.now = status_monitor.STALE_AFTER + 1  # past the staleness floor
        status.pages.last_fetch = {}  # clear the 30s floor
        status.fetch_error = statuspage.FetchError("unreachable")

        payload = status.pages.payload()

        service = payload["services"][0]
        assert service["stale"] is True
        assert "error" in service
        assert service["indicator"] == "none", "last-known data must survive alongside the error"


def history_entry(entry_id="inc1") -> statuspage.HistoryEntry:
    from datetime import UTC, datetime

    return statuspage.HistoryEntry(
        id=entry_id,
        name="Elevated error rates on Claude Opus 4.5",
        status="resolved",
        impact="minor",
        started_at=datetime(2026, 8, 5, 13, 55, tzinfo=UTC),
        resolved_at=datetime(2026, 8, 5, 15, 10, tzinfo=UTC),
    )


class TestStatusHistoryPayload:
    """history(): lazy fetch, TTL cache, failure-tolerant,
    never touches the announcer's state or the page cache."""

    def test_cache_hit_inside_ttl_does_not_refetch(self, status, mocker):
        fetch = mocker.patch("llm.status_monitor.statuspage.fetch_incidents")
        status.pages.history_cache = {CLAUDE: (history_entry(),)}
        status.pages.history_at = {CLAUDE: 1000.0}
        status.now = 1000.0 + status_monitor.HISTORY_TTL - 1

        result = status.pages.history(CLAUDE)

        fetch.assert_not_called()
        assert result[0]["name"] == "Elevated error rates on Claude Opus 4.5"

    def test_expiry_refetches(self, status, mocker):
        fake_result = mocker.Mock(payload={"page": {}, "incidents": []})
        fetch = mocker.patch(
            "llm.status_monitor.statuspage.fetch_incidents", return_value=fake_result
        )
        status.pages.history_cache = {CLAUDE: (history_entry(),)}
        status.pages.history_at = {CLAUDE: 1000.0}
        status.now = 1000.0 + status_monitor.HISTORY_TTL + 1

        status.pages.history(CLAUDE)

        fetch.assert_called_once()

    def test_fetch_failure_returns_stale_cache_without_raising(self, status, mocker):
        mocker.patch(
            "llm.status_monitor.statuspage.fetch_incidents",
            side_effect=statuspage.FetchError("down"),
        )
        status.pages.history_cache = {CLAUDE: (history_entry(),)}
        status.pages.history_at = {CLAUDE: 0.0}
        status.now = 1000.0 + status_monitor.HISTORY_TTL + 1

        result = status.pages.history(CLAUDE)

        assert result[0]["name"] == "Elevated error rates on Claude Opus 4.5"

    def test_invalid_payload_on_fetch_is_swallowed_like_any_other_failure(self, status, mocker):
        fake_result = mocker.Mock(payload={"not": "a valid history payload"})
        mocker.patch("llm.status_monitor.statuspage.fetch_incidents", return_value=fake_result)
        status.pages.history_cache = {}
        status.pages.history_at = {}
        status.now = 1000.0

        result = status.pages.history(CLAUDE)

        assert result == []

    def test_does_not_touch_status_state_or_read_cache(self, status, mocker):
        fake_result = mocker.Mock(payload={"page": {}, "incidents": []})
        mocker.patch("llm.status_monitor.statuspage.fetch_incidents", return_value=fake_result)
        # Shallow copies, not the same object: a per-source rewrite
        # (`state[source] = ...`) replaces a value at an
        # existing key rather than replacing the dict, so an identity check
        # on the outer dict cannot see it.
        before_state = dict(status.announcer.state)
        before_read_cache = dict(status.pages.snapshots)
        status.pages.history_cache = {}
        status.pages.history_at = {}
        status.now = 1000.0

        status.pages.history(CLAUDE)

        assert status.announcer.state == before_state
        assert status.pages.snapshots == before_read_cache

    def test_failure_stamps_backoff_and_a_second_immediate_call_does_not_refetch(
        self, status, mocker
    ):
        """Without this, three 'when did it last go down' questions during an
        outage each pay a 30s-timeout fetch while holding an executor permit."""
        fetch = mocker.patch(
            "llm.status_monitor.statuspage.fetch_incidents",
            side_effect=statuspage.FetchError("down"),
        )
        status.pages.history_cache = {}
        status.pages.history_at = {}
        status.pages.history_failed_at = {}
        status.now = 1000.0

        first = status.pages.history(CLAUDE)
        assert first == []
        assert status.pages.history_failed_at[CLAUDE] == 1000.0
        fetch.assert_called_once()

        status.now = 1000.0 + status_monitor.HISTORY_RETRY - 1
        second = status.pages.history(CLAUDE)

        # Still just the one call: the backoff window has not elapsed.
        fetch.assert_called_once()
        assert second == []

    def test_backoff_still_serves_the_last_history_read(self, status, mocker):
        """During the retry backoff the bot falls back to the cached history."""
        fetch = mocker.patch("llm.status_monitor.statuspage.fetch_incidents")
        status.pages.history_cache = {CLAUDE: (history_entry(),)}
        status.pages.history_at = {CLAUDE: 0.0}
        status.now = 1000.0 + status_monitor.HISTORY_TTL + 1
        status.pages.history_failed_at = {CLAUDE: status.now - 1}

        result = status.pages.history(CLAUDE)

        fetch.assert_not_called()
        assert result[0]["name"] == "Elevated error rates on Claude Opus 4.5"

    def test_retries_after_the_backoff_window_elapses(self, status, mocker):
        fetch = mocker.patch(
            "llm.status_monitor.statuspage.fetch_incidents",
            side_effect=statuspage.FetchError("down"),
        )
        status.pages.history_cache = {}
        status.pages.history_at = {}
        status.pages.history_failed_at = {}
        status.now = 1000.0

        status.pages.history(CLAUDE)
        fetch.assert_called_once()

        status.now = 1000.0 + status_monitor.HISTORY_RETRY + 1
        status.pages.history(CLAUDE)

        assert fetch.call_count == 2

    def test_success_clears_the_failure_stamp(self, status, mocker):
        fake_result = mocker.Mock(payload={"page": {}, "incidents": []})
        mocker.patch("llm.status_monitor.statuspage.fetch_incidents", return_value=fake_result)
        status.pages.history_cache = {}
        status.pages.history_at = {}
        # Past the backoff window (retry=120), or this call would itself be
        # skipped as still-backing-off and never reach the fetch.
        status.pages.history_failed_at = {CLAUDE: 1000.0 - status_monitor.HISTORY_RETRY - 1}
        status.now = 1000.0

        status.pages.history(CLAUDE)

        assert status.pages.history_failed_at[CLAUDE] == 0.0


class TestStatusToolPayloadIncludeHistory:
    def test_include_history_false_has_no_recent_incidents_key(self, status):
        status.pages.snapshots = {CLAUDE: green_snapshot(1000.0)}
        status.now = 1000.0

        payload = status.pages.payload(include_history=False)

        service = payload["services"][0]
        assert "recent_incidents" not in service
        assert service["indicator"] == "none"

    def test_include_history_true_includes_recent_incidents(self, status, mocker):
        status.pages.snapshots = {CLAUDE: green_snapshot(1000.0)}
        status.now = 1000.0
        status.pages.history_cache = {CLAUDE: (history_entry(),)}
        status.pages.history_at = {CLAUDE: 1000.0}

        payload = status.pages.payload(include_history=True)

        service = payload["services"][0]
        assert "recent_incidents" in service
        assert service["recent_incidents"][0]["name"] == "Elevated error rates on Claude Opus 4.5"
        assert service["indicator"] == "none", "current status is always present"


class TestAggregatePayload:
    def test_every_entry_is_identified_by_configured_host(self, status):
        """page_name is third-party and absent before a first successful fetch;
        the configured host is operator truth and always present."""
        status.registry["statusPageUrls"] = [CLAUDE, GITHUB]
        status.pages.snapshots = {CLAUDE: green_snapshot(status.now)}

        payload = status.pages.payload()

        hosts = [e["source"] for e in payload["services"]]
        assert hosts == ["status.claude.com", "www.githubstatus.com"]

    def test_partial_failure_still_answers_for_the_healthy_source(self, status):
        status.registry["statusPageUrls"] = [CLAUDE, GITHUB]
        status.pages.snapshots = {CLAUDE: green_snapshot(status.now)}
        status.fetch_error = statuspage.FetchError("unreachable")

        payload = status.pages.payload()

        claude, github = payload["services"]
        assert claude["indicator"] == "none"
        assert "error" not in claude
        assert "error" in github
        assert "error" not in payload, "a partial failure is not a tool failure"

    def test_total_failure_sets_a_top_level_error(self, status):
        """service.py:5557 treats any top-level dict without "error" as a
        successful tool call, so an all-failed services list would be recorded
        as success."""
        status.registry["statusPageUrls"] = [CLAUDE, GITHUB]
        status.pages.snapshots = {}
        status.pages.refresh = lambda source, deadline=None: None

        payload = status.pages.payload()

        assert "error" in payload
        assert all("error" in e for e in payload["services"])

    def test_no_configured_sources_is_an_error(self, status):
        status.registry["statusPageUrls"] = []
        assert "error" in status.pages.payload()

    def test_the_untrusted_note_appears_once_not_per_service(self, status):
        status.registry["statusPageUrls"] = [CLAUDE, GITHUB]
        status.pages.snapshots = {
            CLAUDE: green_snapshot(status.now),
            GITHUB: green_snapshot(status.now),
        }

        payload = status.pages.payload()

        assert payload["note"]
        assert all("note" not in e for e in payload["services"])

    def test_snapshot_age_is_never_negative_for_a_source_refreshed_mid_fanout(self, status):
        """A cold source's own fetch can burn real time before its snapshot
        lands. If `now` were captured once before the whole fan-out (the
        prior bug), that source's fetched_at would land after the captured
        `now` and snapshot_age_sec would go negative."""
        status.registry["statusPageUrls"] = [CLAUDE]
        status.pages.snapshots = {}
        status.pages.last_fetch = {}

        real_fetch_snapshot = status.pages.fetch  # fixture's fake_fetch

        def slow_fetch(source, *, deadline=None):
            status.now += 20  # the clock moves while this source's fetch is "in flight"
            return real_fetch_snapshot(source, deadline=deadline)

        status.pages.fetch = slow_fetch

        payload = status.pages.payload()

        assert payload["services"][0]["snapshot_age_sec"] >= 0


class TestToolBudget:
    def test_a_slow_source_returns_stale_rather_than_blocking(self, status):
        status.registry["statusPageUrls"] = [CLAUDE, GITHUB]
        status.pages.snapshots = {
            CLAUDE: green_snapshot(0.0),  # ancient, forces a refresh
            GITHUB: green_snapshot(0.0),
        }
        status.now = 100000.0

        def slow(source, *, deadline=None):
            status.fetched.append(source)
            status.mono += 19.0
            return green_snapshot(status.now)

        status.pages.fetch = slow
        payload = status.pages.payload()

        assert status.fetched == [CLAUDE], "second refresh must be skipped"
        github = payload["services"][1]
        assert github["stale"] is True
        assert "error" in github

    def test_history_is_skipped_for_sources_past_the_budget(self, status, mocker):
        """223 KB per source, sequentially, inside the asking request's permit."""
        status.registry["statusPageUrls"] = [CLAUDE, GITHUB]
        status.pages.snapshots = {
            CLAUDE: green_snapshot(status.now),
            GITHUB: green_snapshot(status.now),
        }

        def slow_history(source, **kwargs):
            status.mono += 19.0  # burns almost the whole 20s call budget
            raise statuspage.FetchError("too slow")

        fetch = mocker.patch(
            "llm.status_monitor.statuspage.fetch_incidents", side_effect=slow_history
        )

        payload = status.pages.payload(include_history=True)

        assert fetch.call_count == 1, "GitHub's history must not be attempted"
        assert payload["services"][0]["recent_incidents"] == []
        assert payload["services"][1]["recent_incidents"] == []


class TestDescriptionInjection:
    def test_configured_hosts_reach_the_description(self):
        from llm.assistant import get_tools_for_profile
        from llm.service import _with_status_context

        tools = get_tools_for_profile("chat")
        patched = _with_status_context(
            tools,
            {"Claude": "https://status.claude.com", "GitHub": "https://www.githubstatus.com"},
        )
        desc = next(
            t["function"]["description"]
            for t in patched
            if t["function"]["name"] == "check_service_status"
        )
        assert "status.claude.com" in desc
        assert "www.githubstatus.com" in desc

    def test_the_shared_schema_is_never_mutated(self):
        """ToolSpec.as_tool() returns a fresh outer dict but hands back the
        SHARED module-level schema object, so an in-place edit would corrupt it
        process-wide and re-append on every completion."""
        from llm.assistant import get_tools_for_profile
        from llm.service import _with_status_context

        before = next(
            t["function"]["description"]
            for t in get_tools_for_profile("chat")
            if t["function"]["name"] == "check_service_status"
        )
        for _ in range(3):
            _with_status_context(
                get_tools_for_profile("chat"), {"Claude": "https://status.claude.com"}
            )
        after = next(
            t["function"]["description"]
            for t in get_tools_for_profile("chat")
            if t["function"]["name"] == "check_service_status"
        )
        assert before == after

    def test_other_tools_pass_through_untouched(self):
        from llm.assistant import get_tools_for_profile
        from llm.service import _with_status_context

        tools = get_tools_for_profile("chat")
        patched = _with_status_context(tools, {"Claude": "https://status.claude.com"})
        assert len(patched) == len(tools)
        names = {t["function"]["name"] for t in patched}
        assert names == {t["function"]["name"] for t in tools}
        # Whole schemas, not just names: another tool given the status-page
        # description or a `service` enum would mislead the model on it.
        for before, after in zip(tools, patched, strict=True):
            if before["function"]["name"] != "check_service_status":
                assert after == before

    def test_the_enum_is_added_without_dropping_the_base_schema(self):
        """The patch adds a `service` enum; it must not replace the schema
        it copies. include_history is how the model asks for past incidents."""
        from llm.assistant import get_tools_for_profile
        from llm.service import _with_status_context

        patched = _with_status_context(
            get_tools_for_profile("chat"), {"Claude": "https://status.claude.com"}
        )
        params = next(
            t["function"]["parameters"]
            for t in patched
            if t["function"]["name"] == "check_service_status"
        )
        assert params["type"] == "object"
        assert params["properties"]["include_history"]["type"] == "boolean"
        assert params["properties"]["service"]["type"] == "string"
        assert params["properties"]["service"]["enum"] == ["Claude"]


class TestServiceSelection:
    @pytest.fixture(autouse=True)
    def _two_pages(self, status):
        status.registry["statusPageUrls"] = [
            "Claude=https://status.claude.com",
            "CF=https://www.cloudflarestatus.com",
        ]

    def test_omitted_service_returns_every_polled_source(self, status):
        status.pages.snapshots = {
            "https://status.claude.com": green_snapshot(status.now),
            "https://www.cloudflarestatus.com": green_snapshot(status.now),
        }
        payload = status.pages.payload()
        assert [e["source"] for e in payload["services"]] == [
            "status.claude.com",
            "www.cloudflarestatus.com",
        ]

    def test_named_polled_page_returns_only_that_one(self, status):
        status.pages.snapshots = {"https://status.claude.com": green_snapshot(status.now)}
        payload = status.pages.payload(service="Claude")
        assert len(payload["services"]) == 1
        assert payload["services"][0]["source"] == "status.claude.com"

    def test_named_polled_page_is_read_from_the_poller_cache(self, status):
        """A source with a fresh read cache is answered from that cache."""
        status.pages.snapshots = {"https://status.claude.com": green_snapshot(status.now)}
        status.pages.payload(service="Claude")
        assert len(status.fetched) == 0, "a fresh polled cache must not be fetched"

    def test_unresolvable_service_errors_but_still_returns_polled_data(self, status):
        """service.py records any dict without "error" as a SUCCESSFUL tool
        call, so a bare note would let the model summarise unrelated healthy
        services as the requested one's state."""
        status.pages.snapshots = {"https://status.claude.com": green_snapshot(status.now)}
        payload = status.pages.payload(service="Nope")
        assert "error" in payload
        assert "Nope" in payload["error"]
        assert payload["services"], "polled data should still ride along"

    def test_service_resolution_uses_the_frozen_mapping_when_given(self, status):
        """The enum and the dispatcher must be one snapshot; config changing
        mid-completion must not reroute an already-issued call."""
        frozen = {"CF": "https://www.cloudflarestatus.com"}
        status.registry["statusPageUrls"] = ["CF=https://other.example.com"]
        payload = status.pages.payload(service="CF", pages=frozen)
        assert payload["services"][0]["source"] == "www.cloudflarestatus.com"

    def test_named_page_fetch_failure_sets_top_level_error(self, status):
        """service.py records any dict without "error" as a SUCCESSFUL tool
        call, so the single-page branch that stops the model narrating a dead
        page as answered needs its own guard, not just the unresolvable-name
        branch's."""
        status.fetch_error = statuspage.FetchError("boom")
        payload = status.pages.payload(service="CF")
        assert "error" in payload
        assert "error" in payload["services"][0]

    def test_named_polled_page_stale_cache_sets_top_level_error(self, status):
        status.pages.snapshots = {"https://status.claude.com": green_snapshot(0.0)}
        status.now = status_monitor.STALE_AFTER + 1  # past the staleness floor
        status.pages.last_fetch = {}  # clear the 30s fetch floor
        status.fetch_error = statuspage.FetchError("boom")  # refresh attempt fails

        payload = status.pages.payload(service="Claude")

        assert payload["services"][0]["stale"] is True
        assert "error" in payload

    def test_unresolvable_service_appends_to_an_unreadable_aggregate_error(self, status):
        """When every polled page is unreadable, the aggregate already set
        its own diagnostic ("No configured status page could be read.").
        `payload["services"]` is still truthy (a list of all-error entries),
        so the unresolved-name branch must append its message rather than
        overwrite — overwriting would claim "the services listed are the
        ones that are", which is false: none of them are. [Finding 3]"""
        # One page: the fake's error is one-shot, so it can fail only one.
        status.registry["statusPageUrls"] = ["Claude=https://status.claude.com"]
        status.fetch_error = statuspage.FetchError("boom")
        payload = status.pages.payload(service="Nope")
        assert "Nope" in payload["error"]
        assert "No configured status page could be read." in payload["error"], (
            "the aggregate's own diagnostic must survive, not be overwritten"
        )
        assert "services listed are the ones that are" not in payload["error"]

    def test_unresolvable_service_with_no_polled_sources_does_not_claim_a_list(self, status):
        """statusPageUrls emptied between the schema build and the dispatch.
        The aggregate recursion then returns no "services" key at all, so the
        "the services listed are the ones that are" phrasing must not be
        glued on beside a list that doesn't exist."""
        status.registry["statusPageUrls"] = []
        payload = status.pages.payload(service="Nope")
        assert "services" not in payload
        assert "services listed" not in payload["error"]
