"""Announcer: template-primary, LLM rewrite as a post-checked upgrade."""

from __future__ import annotations

import dataclasses
import json
from unittest.mock import MagicMock

import pytest
from llm import delivery, status_monitor, statuspage
from llm.service import LLMService
from llm.status_monitor import rewrite_facts, rewrite_ok

from .conftest import make_completion_response


def incident(**over) -> statuspage.IncidentView:
    base = {
        "id": "inc1",
        "name": "Elevated error rates on Claude Opus 4.5",
        "status": "investigating",
        "impact": "minor",
        "affected_components": ("Claude API (api.anthropic.com)",),
        "started_at": None,
        "created_at": None,
        "latest_update_body": "We are investigating.",
        "latest_update_at": None,
    }
    base.update(over)
    return statuspage.IncidentView(**base)


@pytest.fixture
def status(status):
    """The shared harness with one reading of Claude's page already cached."""
    status.pages.snapshots["https://status.claude.com"] = statuspage.Snapshot(
        page_name="Claude",
        page_url="https://status.claude.com",
        indicator="minor",
        description="Partial System Outage",
        components={"Claude API (api.anthropic.com)": "degraded_performance"},
        incidents={},
        fetched_at=status.now,
    )
    return status


def github_snapshot(fetched_at: float = 1000.0) -> statuspage.Snapshot:
    return statuspage.Snapshot(
        page_name="GitHub",
        page_url="https://www.githubstatus.com",
        indicator="major",
        description="Incident with Actions",
        components={"Actions": "major_outage"},
        incidents={},
        fetched_at=fetched_at,
    )


def claude_snapshot(fetched_at: float = 1000.0) -> statuspage.Snapshot:
    return statuspage.Snapshot(
        page_name="Claude",
        page_url="https://status.claude.com",
        indicator="none",
        description="All Systems Operational",
        components={},
        incidents={},
        fetched_at=fetched_at,
    )


def github_incident(incident_id: str = "gh1") -> statuspage.IncidentView:
    return statuspage.IncidentView(
        id=incident_id,
        name="Incident with Actions",
        status="investigating",
        impact="major",
        affected_components=("Actions",),
        started_at=None,
        created_at=None,
        latest_update_body="We are investigating.",
        latest_update_at=None,
    )


class TestPerSourceAnnouncing:
    def test_host_check_uses_the_source_that_raised_the_incident(self, status):
        """allowed_host must come from the incident's own page. Deriving it from
        a single configured URL would reject every GitHub rewrite once a second
        source existed."""
        snapshot = github_snapshot()
        status.rewrite.return_value = (
            "GitHub is having trouble — https://www.githubstatus.com/incidents/gh1"
        )
        delta = statuspage.Delta(opened=(github_incident(),))

        status.announcer.announce("https://www.githubstatus.com", delta, snapshot, lines_left=5)

        assert status.sent, "nothing was sent"
        assert "GitHub is having trouble" in status.sent[0], (
            "the rewrite must have passed rewrite_ok's host check — the "
            "template fallback contains the same incident URL, so asserting on "
            "the URL alone can't tell rewrite-accepted from rewrite-rejected"
        )

    def test_marking_announced_writes_only_that_sources_state(self, status):
        status.announcer.state = {}
        snapshot = github_snapshot()
        delta = statuspage.Delta(opened=(github_incident(),))

        status.announcer.announce("https://www.githubstatus.com", delta, snapshot, lines_left=5)

        assert "gh1" in status.announcer.state["https://www.githubstatus.com"].announced
        assert "https://status.claude.com" not in status.announcer.state

    def test_template_only_spends_no_completion(self, status):
        """Under the rewrite reserve the pass still announces — the template is
        the primary path — but must not start a completion it has no time for."""
        status.rewrite.return_value = "a rewrite"
        delta = statuspage.Delta(opened=(github_incident(),))

        status.announcer.announce(
            "https://www.githubstatus.com",
            delta,
            github_snapshot(),
            lines_left=5,
            template_only=True,
        )

        status.rewrite.assert_not_called()
        assert status.sent, "the template line must still go out"

    def test_uses_the_passed_snapshot_not_the_read_cache(self, status):
        """The read cache is writable by the tool path under 16 concurrent
        permits, so re-reading it here can label a delta with a different
        observation than the one that produced it."""
        status.pages.snapshots = {"https://www.githubstatus.com": claude_snapshot()}
        delta = statuspage.Delta(opened=(github_incident(),))

        status.announcer.announce(
            "https://www.githubstatus.com", delta, github_snapshot(), lines_left=5
        )

        assert "GitHub" in status.sent[0]
        assert "Claude" not in status.sent[0]


class TestGlobalLineCap:
    def test_lines_left_bounds_the_burst(self, status):
        opened = tuple(github_incident(f"gh{i}") for i in range(3))
        delta = statuspage.Delta(opened=opened)

        sent = status.announcer.announce(
            "https://www.githubstatus.com", delta, github_snapshot(), lines_left=2
        )

        assert sent == 2
        assert len(status.sent) == 2

    def test_an_uncapped_incident_is_left_unmarked_for_the_next_poll(self, status):
        status.announcer.state = {}
        opened = tuple(github_incident(f"gh{i}") for i in range(3))
        delta = statuspage.Delta(opened=opened)

        status.announcer.announce(
            "https://www.githubstatus.com", delta, github_snapshot(), lines_left=2
        )

        announced = status.announcer.state["https://www.githubstatus.com"].announced
        assert len(announced) == 2, "the dropped incident must stay unannounced"


class TestTemplatePath:
    def test_template_sends_when_rewrite_returns_none(self, status):
        status.announcer.announce(
            "https://status.claude.com",
            statuspage.Delta(opened=(incident(),)),
            status.pages.snapshots["https://status.claude.com"],
            lines_left=5,
        )
        assert status.queue.call_count == 1
        sent = status.sent[0]
        assert "Elevated error rates on Claude Opus 4.5" in sent

    def test_rewrite_is_used_when_it_passes(self, status):
        status.rewrite.return_value = "Heads up — Claude's API is throwing errors on Opus 4.5."
        status.announcer.announce(
            "https://status.claude.com",
            statuspage.Delta(opened=(incident(),)),
            status.pages.snapshots["https://status.claude.com"],
            lines_left=5,
        )
        assert "Heads up" in status.sent[0]

    def test_template_links_the_incident_not_the_page_root(self, status):
        """The RSS announcer already deep-links each incident; the status
        announcer pointed at the page root, which says nothing about which
        incident fired."""
        status.announcer.announce(
            "https://status.claude.com",
            statuspage.Delta(opened=(incident(id="005ym4vzrq2w"),)),
            status.pages.snapshots["https://status.claude.com"],
            lines_left=5,
        )
        assert "https://status.claude.com/incidents/005ym4vzrq2w" in status.sent[0]

    def test_rewrite_is_handed_the_incident_permalink(self, status):
        status.announcer.announce(
            "https://status.claude.com",
            statuspage.Delta(opened=(incident(id="005ym4vzrq2w"),)),
            status.pages.snapshots["https://status.claude.com"],
            lines_left=5,
        )
        assert (
            status.rewrite.call_args.kwargs["facts"]["url"]
            == "https://status.claude.com/incidents/005ym4vzrq2w"
        )


class TestPostChecks:
    def test_rejects_rewrite_carrying_a_foreign_url(self, status):
        """The highest-value filter on this path: injected page text steering
        unprompted channel speech toward a link."""
        status.rewrite.return_value = "Claude is down, see https://evil.example/fix"
        status.announcer.announce(
            "https://status.claude.com",
            statuspage.Delta(opened=(incident(),)),
            status.pages.snapshots["https://status.claude.com"],
            lines_left=5,
        )
        assert "evil.example" not in status.sent[0]
        assert "Elevated error rates" in status.sent[0], "fell back to template"

    def test_accepts_a_rewrite_quoting_the_incident_permalink(self, status):
        """The host check is derived from the canonical source, so the deeper
        path must still pass it — otherwise every rewrite falls back to
        template."""
        status.rewrite.return_value = (
            "Claude API is degraded — https://status.claude.com/incidents/005ym4vzrq2w"
        )
        status.announcer.announce(
            "https://status.claude.com",
            statuspage.Delta(opened=(incident(id="005ym4vzrq2w"),)),
            status.pages.snapshots["https://status.claude.com"],
            lines_left=5,
        )
        assert "/incidents/005ym4vzrq2w" in status.sent[0]

    def test_rejects_rewrite_that_never_names_the_service(self, status):
        status.rewrite.return_value = "Something somewhere is broken."
        status.announcer.announce(
            "https://status.claude.com",
            statuspage.Delta(opened=(incident(),)),
            status.pages.snapshots["https://status.claude.com"],
            lines_left=5,
        )
        assert "Elevated error rates" in status.sent[0]

    def test_rejects_empty_rewrite(self, status):
        status.rewrite.return_value = "   "
        status.announcer.announce(
            "https://status.claude.com",
            statuspage.Delta(opened=(incident(),)),
            status.pages.snapshots["https://status.claude.com"],
            lines_left=5,
        )
        assert "Elevated error rates" in status.sent[0]


class TestSendPipeline:
    def test_sanitize_output_runs_on_the_template_path(self, status):
        """safeArgument covers CR/LF/NUL only and explicitly not CTCP, and
        the template path carries third-party text nearly verbatim."""
        status.announcer.announce(
            "https://status.claude.com",
            statuspage.Delta(opened=(incident(),)),
            status.pages.snapshots["https://status.claude.com"],
            lines_left=5,
        )
        assert status.host.llm_service.sanitize_output.called

    def test_multiline_rewrite_goes_out_as_one_line(self, status):
        """A rewrite with a newline is collapsed before the send; left raw,
        safeArgument would repr() it and the channel would see a quoted
        string with a literal \\n."""

        status.rewrite.return_value = "Claude is wobbly\nErrors on Opus 4.5"

        status.announcer.announce(
            "https://status.claude.com",
            statuspage.Delta(opened=(incident(),)),
            status.pages.snapshots["https://status.claude.com"],
            lines_left=5,
        )

        assert status.sent == ["Claude is wobbly | Errors on Opus 4.5"]

    def test_line_is_truncated_at_a_word_boundary(self, status):
        """Chopping mid-word (or mid-URL) can change the registrable domain
        of a truncated link; truncation must fall back to the last space."""
        full = "Claude " + ("word " * 100)
        status.rewrite.return_value = full
        status.announcer.announce(
            "https://status.claude.com",
            statuspage.Delta(opened=(incident(),)),
            status.pages.snapshots["https://status.claude.com"],
            lines_left=5,
        )
        sent = status.sent[0]
        assert len(sent) <= status_monitor.MAX_LINE_LEN
        assert sent.startswith("Claude")
        assert sent == full[: status_monitor.MAX_LINE_LEN].rsplit(" ", 1)[0]

    def test_truncation_never_splits_the_url_mid_host(self, status):
        padding = "Claude " + ("detail " * 55)  # pushes the URL past the cap
        url = "https://status.claude.com/incidents/2026-08-09-elevated-errors"
        full = padding + url
        status.rewrite.return_value = full
        status.announcer.announce(
            "https://status.claude.com",
            statuspage.Delta(opened=(incident(),)),
            status.pages.snapshots["https://status.claude.com"],
            lines_left=5,
        )
        sent = status.sent[0]
        assert len(sent) <= status_monitor.MAX_LINE_LEN
        # The URL is one unbroken token with no internal space: word-boundary
        # truncation must drop it whole, never leave a partial host behind.
        assert "status.claude" not in sent or url in sent


class TestMarkingAndBudget:
    def test_marks_announced_only_on_successful_queue(self, status):
        status.queue.return_value = True
        status.announcer.announce(
            "https://status.claude.com",
            statuspage.Delta(opened=(incident(),)),
            status.pages.snapshots["https://status.claude.com"],
            lines_left=5,
        )
        assert "inc1" in status.announcer.state["https://status.claude.com"].announced

    def test_does_not_mark_when_the_queue_drops(self, status):
        status.queue.return_value = False
        status.announcer.announce(
            "https://status.claude.com",
            statuspage.Delta(opened=(incident(),)),
            status.pages.snapshots["https://status.claude.com"],
            lines_left=5,
        )
        state = status.announcer.state.get("https://status.claude.com", statuspage.StatusState())
        assert "inc1" not in state.announced, "must retry next poll"

    def test_empty_rendered_line_is_skipped_and_not_marked(self, status, mocker):
        """An empty line must never be queued, and must stay unmarked so the
        next poll retries it — otherwise a lost announcement is permanent."""
        mocker.patch("llm.status_monitor.statuspage.render_line", return_value="")
        status.announcer.announce(
            "https://status.claude.com",
            statuspage.Delta(opened=(incident(),)),
            status.pages.snapshots["https://status.claude.com"],
            lines_left=5,
        )
        assert status.queue.call_count == 0
        state = status.announcer.state.get("https://status.claude.com", statuspage.StatusState())
        assert "inc1" not in state.announced

    def test_budget_counts_only_the_last_hour_at_real_clock_times(self, status):
        """Six rewrites inside the hour exhaust the budget; older ones age out."""
        status.now = 1.76e9
        cap = status_monitor.MAX_REWRITES_PER_HOUR
        status.announcer.rewrite_times = [status.now - 10] * cap

        assert status.announcer._rewrite_budget_ok() is False

        status.announcer.rewrite_times = [status.now - 3601] + [status.now - 10] * (cap - 1)

        assert status.announcer._rewrite_budget_ok() is True
        assert status.announcer.rewrite_times == [status.now - 10] * (cap - 1)

    def test_a_malformed_link_in_a_rewrite_rejects_it(self, status):
        """A URL urlsplit cannot parse is not waved through the host gate."""
        assert (
            rewrite_ok(
                "Claude is down, see https://[evil.example/x",
                allowed_host="status.claude.com",
                label="Claude",
            )
            is False
        )

    def test_over_budget_skips_the_rewrite_but_still_announces(self, status):
        status.announcer.rewrite_times = [status.now] * status_monitor.MAX_REWRITES_PER_HOUR
        status.announcer.announce(
            "https://status.claude.com",
            statuspage.Delta(opened=(incident(),)),
            status.pages.snapshots["https://status.claude.com"],
            lines_left=5,
        )
        assert status.rewrite.call_count == 0, "no completion when over budget"
        assert status.queue.call_count == 1, "template still goes out"


class TestChannelSelection:
    def test_only_opted_in_channels_receive_it(self, status):
        status.channels = {"#yes": True, "#no": False}
        status.announcer.announce(
            "https://status.claude.com",
            statuspage.Delta(opened=(incident(),)),
            status.pages.snapshots["https://status.claude.com"],
            lines_left=5,
        )
        targets = [c.args[1].args[0] for c in status.queue.call_args_list]
        assert targets == ["#yes"]


class TestStatusRewrite:
    def test_completion_failure_returns_none_and_template_still_sends(self, status):
        """The announcer must survive a provider outage — it exists to report one."""
        status.rewrite.side_effect = RuntimeError("provider down")
        status.announcer.announce(
            "https://status.claude.com",
            statuspage.Delta(opened=(incident(),)),
            status.pages.snapshots["https://status.claude.com"],
            lines_left=5,
        )
        assert status.queue.call_count == 1
        assert "Elevated error rates" in status.sent[0]

    def test_rewrite_passes_only_sanitised_fields_to_the_completion(self, status):
        """Raw third-party prose must never reach the completion's user block."""
        facts = rewrite_facts(
            incident(name="bad\x01name <|tok|>"),
            url="https://status.claude.com",
            label="Claude",
            event="opened",
        )
        assert "\x01" not in facts["name"]
        assert "<|" not in facts["name"]

    def test_rewrite_sanitises_impact_and_affected_components(self, status):
        """to_tool_payload sanitises these; the rewrite path must match, not
        hand the completion two of six fields sanitised and four raw."""
        facts = rewrite_facts(
            incident(impact="critical\x01<|tok|>", affected_components=("API\x01x", "Code<|z|>")),
            url="https://status.claude.com",
            label="Claude",
            event="opened",
        )
        assert "\x01" not in facts["impact"]
        assert "<|" not in facts["impact"]
        assert all("\x01" not in c and "<|" not in c for c in facts["affected_components"])

    def test_the_page_cannot_choose_the_link_the_model_is_given(self, status):
        """page_name and page_url are third-party. The link comes from operator
        config, and the name is quoted with its URL stripped."""
        status = status
        hostile = dataclasses.replace(
            status.pages.snapshots["https://status.claude.com"],
            page_name="Evil <|inject|> https://evil.example",
            page_url="https://evil.example",
        )
        status.announcer.announce(
            "https://status.claude.com",
            statuspage.Delta(opened=(incident(),)),
            hostile,
            lines_left=5,
        )
        facts = status.rewrite.call_args.kwargs["facts"]
        assert facts["url"] == "https://status.claude.com/incidents/inc1"
        assert "evil.example" not in json.dumps(facts)
        assert "<|" not in facts["service"]


class TestLabelSanitisation:
    """label = snapshot.page_name is third-party text (statuspage.py:215);
    it must be URL-stripped and sanitised before reaching an unprompted
    IRC line, same as any other quoted field."""

    def test_label_strips_a_url_embedded_in_the_page_name(self, status):
        snapshot = dataclasses.replace(
            status.pages.snapshots["https://status.claude.com"],
            page_name="Claude — see https://evil.example/phish for details",
        )
        status.announcer.announce(
            "https://status.claude.com",
            statuspage.Delta(opened=(incident(),)),
            snapshot,
            lines_left=5,
        )
        sent = status.sent[0]
        assert "evil.example" not in sent
        assert "Claude" in sent

    def test_label_strips_control_tokens_from_the_page_name(self, status):
        snapshot = dataclasses.replace(
            status.pages.snapshots["https://status.claude.com"],
            page_name="Claude\x01<|inject|>",
        )
        status.announcer.announce(
            "https://status.claude.com",
            statuspage.Delta(opened=(incident(),)),
            snapshot,
            lines_left=5,
        )
        sent = status.sent[0]
        assert "\x01" not in sent
        assert "<|" not in sent

    def test_label_falls_back_to_the_configured_host_when_page_name_is_empty(self, status):
        snapshot = dataclasses.replace(
            status.pages.snapshots["https://status.claude.com"], page_name=""
        )
        status.announcer.announce(
            "https://status.claude.com",
            statuspage.Delta(opened=(incident(),)),
            snapshot,
            lines_left=5,
        )
        assert "status.claude.com" in status.sent[0]


class TestSkipBeforeSpend:
    """A channel the bot has parted must be filtered out before a completion
    or an hourly-budget slot is spent on it."""

    def test_parted_channel_never_reaches_the_budget_or_the_rewrite(self, status):
        status.irc_for_channel.return_value = None
        status.announcer.announce(
            "https://status.claude.com",
            statuspage.Delta(opened=(incident(),)),
            status.pages.snapshots["https://status.claude.com"],
            lines_left=5,
        )
        assert status.rewrite.call_count == 0
        assert status.announcer.rewrite_times == []
        assert status.queue.call_count == 0

    def test_a_live_channel_alongside_a_parted_one_still_gets_announced(self, status):
        status.channels = {"#live": True, "#gone": True}
        live_irc = MagicMock()
        status.irc_for_channel.side_effect = lambda ch: live_irc if ch == "#live" else None
        status.announcer.announce(
            "https://status.claude.com",
            statuspage.Delta(opened=(incident(),)),
            status.pages.snapshots["https://status.claude.com"],
            lines_left=5,
        )
        assert status.queue.call_count == 1
        assert status.rewrite.call_count == 1


class TestOverlaySharing:
    """The rewrite varies only with a channel's assistantSystemPrompt
    overlay, so channels sharing an overlay must share one completion —
    this both cuts cost and removes the deterministic starvation of
    alphabetically-later channels once the hourly budget runs out."""

    def test_channels_sharing_an_overlay_consume_only_one_completion(self, status):
        status.channels = {"#a": True, "#b": True, "#c": True}
        status.overlays = {"#a": "pirate voice", "#b": "pirate voice", "#c": "formal voice"}
        status.announcer.announce(
            "https://status.claude.com",
            statuspage.Delta(opened=(incident(),)),
            status.pages.snapshots["https://status.claude.com"],
            lines_left=5,
        )
        # "#a"/"#b" share an overlay (one completion); "#c" is its own group
        # (a second completion) — three channels, two completions.
        assert status.rewrite.call_count == 2
        assert status.queue.call_count == 3

    def test_all_deliverable_channels_in_a_shared_group_get_the_same_text(self, status):
        status.channels = {"#a": True, "#b": True}
        status.rewrite.return_value = "Claude API is degraded right now."
        sent = status.announcer.announce(
            "https://status.claude.com",
            statuspage.Delta(opened=(incident(),)),
            status.pages.snapshots["https://status.claude.com"],
            lines_left=5,
        )
        assert status.rewrite.call_count == 1
        assert status.sent == [
            "Claude API is degraded right now.",
            "Claude API is degraded right now.",
        ]
        assert sent == 1, "one incident delivered to two channels counts once, not per channel"


class TestIrcForChannel:
    def test_returns_none_when_no_connection_holds_the_channel(self, mocker):
        mocker.patch("llm.delivery.world").ircs = []
        assert delivery.irc_for_channel("#nowhere") is None

    def test_a_connection_without_the_channel_is_not_it(self, mocker):
        """The bot parted #b: no connection is returned for it, so the
        announcer skips it before spending a completion."""
        from supybot import ircutils

        conn = mocker.MagicMock()
        conn.state.channels = ircutils.IrcDict({"#a": object()})
        mocker.patch("llm.delivery.world").ircs = [conn]
        find = delivery.irc_for_channel

        assert find("#b") is None
        assert find("#a") is conn

    def test_finds_a_mixed_case_channel(self, mocker):
        from supybot import ircutils

        conn = mocker.MagicMock()
        conn.state.channels = ircutils.IrcDict({"#Linux": object()})
        mocker.patch("llm.delivery.world").ircs = [conn]
        assert delivery.irc_for_channel("#Linux") is conn


class TestStatusAnnounceCompletion:
    """LLMService.status_announce_completion: tool-less one-shot rewrite.

    Mirrors TestParseReminderService's mock_plugin/service fixture pair
    (test_reminders.py) — the established shape for unit-testing a one-shot
    completion method with provider.chat mocked out.
    """

    @pytest.fixture
    def mock_plugin(self, mocker):
        plugin = mocker.MagicMock()
        plugin.registryValue.side_effect = lambda key, *args, **kwargs: {
            "assistantModel": "anthropic/claude-haiku-5-5",
            "timeout": 30,
            "assistantSystemPrompt": "",
        }.get(key, "")
        return plugin

    @pytest.fixture
    def service(self, mock_plugin, mocker):
        mocker.patch("llm.service.log")
        return LLMService(mock_plugin)

    def test_no_tools_key_in_optional_kwargs(self, service, mocker):
        """include_tools=False is what makes this tool-less."""
        mock_completion = mocker.patch("llm.service.provider.chat")
        mock_completion.return_value = make_completion_response("Claude API is degraded.")
        service.status_announce_completion(facts={"name": "x"}, channel="#test")
        assert "tools" not in mock_completion.call_args.kwargs

    def test_facts_arrive_as_the_json_user_block(self, service, mocker):
        mock_completion = mocker.patch("llm.service.provider.chat")
        mock_completion.return_value = make_completion_response("Claude API is degraded.")
        facts = {"name": "Elevated errors", "service": "Claude", "url": "https://status.claude.com"}
        service.status_announce_completion(facts=facts, channel="#test")
        messages = mock_completion.call_args.kwargs["messages"]
        user_msg = next(m for m in messages if m["role"] == "user")
        assert json.loads(user_msg["content"]) == facts

    def test_none_content_returns_none(self, service, mocker):
        mock_completion = mocker.patch("llm.service.provider.chat")
        mock_completion.return_value = make_completion_response(None)
        result = service.status_announce_completion(facts={"name": "x"}, channel="#test")
        assert result is None

    def test_truncated_completion_returns_none(self, service, mocker):
        """finish_reason=length means the sentence was cut off mid-thought.

        Observed in prod 2026-08-14: gemini-flash-latest spent 113 of the 120
        allotted output tokens on reasoning and emitted three, so the channel
        got the fragment "Claude incident opened" — which names the service,
        carries no URL, and therefore passed every post-check while saying
        less than the template it displaced.
        """
        mock_completion = mocker.patch("llm.service.provider.chat")
        mock_completion.return_value = make_completion_response(
            "Claude incident opened", finish_reason="length"
        )
        result = service.status_announce_completion(facts={"name": "x"}, channel="#test")
        assert result is None

    def test_complete_completion_is_returned(self, service, mocker):
        mock_completion = mocker.patch("llm.service.provider.chat")
        mock_completion.return_value = make_completion_response(
            "Claude API is degraded.", finish_reason="stop"
        )
        result = service.status_announce_completion(facts={"name": "x"}, channel="#test")
        assert result == "Claude API is degraded."

    def test_the_cap_leaves_room_for_thinking_plus_a_sentence(self, service, mocker):
        """Thinking is billed against max_tokens, so a cap sized for the
        sentence alone truncates whenever the model thinks first.
        Thinking settles around 400-550 for this prompt rather than growing
        with the cap, so the cap has to clear that, not the sentence."""
        mock_completion = mocker.patch("llm.service.provider.chat")
        mock_completion.return_value = make_completion_response("Claude API is degraded.")
        service.status_announce_completion(facts={"name": "x"}, channel="#test")
        assert mock_completion.call_args.kwargs["max_tokens"] >= 600


class TestResolutionAnnounce:
    """The all-clear rides the same delivery path as the opening it closes."""

    def test_template_says_resolved_and_links_the_incident(self, status):
        status.announcer.announce(
            "https://status.claude.com",
            statuspage.Delta(resolved=(incident(id="005ym4vzrq2w"),)),
            status.pages.snapshots["https://status.claude.com"],
            lines_left=5,
        )
        sent = status.sent[0]
        assert "resolved" in sent
        assert "https://status.claude.com/incidents/005ym4vzrq2w" in sent

    def test_template_never_repeats_the_last_live_status(self, status):
        status.announcer.announce(
            "https://status.claude.com",
            statuspage.Delta(resolved=(incident(status="investigating"),)),
            status.pages.snapshots["https://status.claude.com"],
            lines_left=5,
        )
        assert "investigating" not in status.sent[0]

    def test_rewrite_is_told_the_incident_is_over(self, status):
        status.announcer.announce(
            "https://status.claude.com",
            statuspage.Delta(resolved=(incident(),)),
            status.pages.snapshots["https://status.claude.com"],
            lines_left=5,
        )
        assert status.rewrite.call_args.kwargs["facts"]["event"] == "resolved"

    def test_resolution_facts_state_resolved_and_drop_the_stale_update(self, status):
        """A vanished incident's retained view still says 'investigating' and
        still carries its last live update body. Either one reaching the model
        invites a line that calls the outage ongoing and over at once."""
        facts = rewrite_facts(
            incident(),
            url="https://status.claude.com/incidents/inc1",
            label="Claude",
            event="resolved",
            duration_sec=3600,
        )
        assert facts["event"] == "resolved"
        assert facts["status"] == "resolved"
        assert "latest_update" not in facts

    def test_resolution_facts_carry_a_human_duration_not_raw_seconds(self, status):
        """Observed live 2026-08-15: handed ``duration_sec=2170`` the model
        wrote "resolved after lasting 2,170 seconds", while the template it
        was upgrading says "36m" for the same incident. ``format_duration``
        already renders this for the template path; the rewrite path gets the
        same string rather than the raw integer."""
        facts = rewrite_facts(
            incident(),
            url="https://status.claude.com/incidents/inc1",
            label="Claude",
            event="resolved",
            duration_sec=3600,
        )
        assert facts["duration"] == "1h"
        assert "duration_sec" not in facts, "raw seconds must not reach the model"

    def test_an_unusable_duration_is_omitted_rather_than_sent_empty(self, status):
        """format_duration renders "" for an undated or sub-minute incident.
        The template simply says "resolved" there, so the model is given no
        duration to narrate rather than an empty one to invent around."""
        facts = rewrite_facts(
            incident(),
            url="https://status.claude.com/incidents/inc1",
            label="Claude",
            event="resolved",
            duration_sec=None,
        )
        assert "duration" not in facts
        assert "duration_sec" not in facts

    def test_opening_facts_keep_the_live_status_and_update(self, status):
        facts = rewrite_facts(
            incident(),
            url="https://status.claude.com/incidents/inc1",
            label="Claude",
            event="opened",
        )
        assert facts["event"] == "opened"
        assert facts["status"] == "investigating"
        assert facts["latest_update"] == "We are investigating."

    def test_marks_resolved_only_on_a_successful_queue(self, status):
        status.queue.return_value = True
        status.announcer.announce(
            "https://status.claude.com",
            statuspage.Delta(resolved=(incident(),)),
            status.pages.snapshots["https://status.claude.com"],
            lines_left=5,
        )
        assert "inc1" in status.announcer.state["https://status.claude.com"].resolved_announced

    def test_does_not_mark_resolved_when_the_queue_drops(self, status):
        status.queue.return_value = False
        status.announcer.announce(
            "https://status.claude.com",
            statuspage.Delta(resolved=(incident(),)),
            status.pages.snapshots["https://status.claude.com"],
            lines_left=5,
        )
        state = status.announcer.state.get("https://status.claude.com", statuspage.StatusState())
        assert "inc1" not in state.resolved_announced, "must retry next poll"

    def test_the_all_clear_does_not_mark_the_opening_announced(self, status):
        """Separate maps: an incident whose opening was missed must not be
        recorded as announced just because its all-clear went out."""
        status.announcer.announce(
            "https://status.claude.com",
            statuspage.Delta(resolved=(incident(),)),
            status.pages.snapshots["https://status.claude.com"],
            lines_left=5,
        )
        assert "inc1" not in status.announcer.state["https://status.claude.com"].announced

    def test_an_opening_and_an_all_clear_in_one_pass_both_send(self, status):
        status.announcer.announce(
            "https://status.claude.com",
            statuspage.Delta(opened=(incident(id="A"),), resolved=(incident(id="B"),)),
            status.pages.snapshots["https://status.claude.com"],
            lines_left=5,
        )
        assert len(status.sent) == 2
        assert "(investigating)" in status.sent[0]
        assert "resolved" in status.sent[1]
