"""Tests that call actual plugin command methods (not reimplementations).

These tests exercise the real ask, code, draw, forget, usage,
and remind methods on a properly-initialised LLM plugin instance
with mocked dependencies.

Unlike the _call_ask / _call_code / _call_draw helpers in test_plugin.py
which reimplement command logic, these tests invoke the actual methods so
regressions in the real command code are caught.
"""

from __future__ import annotations

import time
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import TYPE_CHECKING

import pytest
from llm.assistant import PENDING_TASK_TOOLS
from llm.context import Role
from llm.identity import Caller, Identity
from llm.persistence import UsageBreakdown, UsageRank, UsageSummary
from llm.plugin import LLM, PreflightResult
from llm.service import AssistantResult, ReminderParseResult, Spend

from .conftest import (
    assistant_result,
    make_registry_side_effect,
    make_reminder_row,
    put_reminder,
    reminder_names,
)

if TYPE_CHECKING:
    from pytest_mock import MockerFixture

# ---------------------------------------------------------------------------
# ask
# ---------------------------------------------------------------------------


class TestCommandPathPermit:
    """Verify command paths acquire the global LLMExecutor permit."""

    def test_ask_acquires_permit(self, plugin_env, mocker: MockerFixture):
        plugin, mock_irc, mock_msg = plugin_env
        plugin.llm_service.detect_images.return_value = []
        plugin.llm_service.assistant_completion.side_effect = None
        plugin.llm_service.assistant_completion.return_value = AssistantResult(
            content="ok",
            grounding_used=False,
            spend=Spend(prompt_tokens=1, completion_tokens=1, cost=0.0),
            model="m",
        )
        spy = mocker.spy(plugin._llm_executor, "permit")
        plugin.ask(mock_irc, mock_msg, ["hello"])
        spy.assert_called_once()


class TestAskCommand:
    """Tests for the real LLM.ask method."""

    def test_ask_routes_through_assistant_completion(self, plugin_env):
        """GIVEN ask WHEN executed THEN it uses the shared assistant_completion facade."""
        plugin, mock_irc, mock_msg = plugin_env
        plugin.llm_service.detect_images.return_value = []
        plugin.llm_service.assistant_completion.side_effect = None
        plugin.llm_service.assistant_completion.return_value = AssistantResult(
            content="Hello from unified assistant",
            grounding_used=False,
            spend=Spend(prompt_tokens=10, completion_tokens=5, cost=0.001),
            model="gpt-4",
        )

        plugin.ask(mock_irc, mock_msg, ["hello"])

        plugin.llm_service.assistant_completion.assert_called_once()
        kwargs = plugin.llm_service.assistant_completion.call_args.kwargs
        assert kwargs["route_profile"] == "chat"
        assert kwargs["entry_route"] == "ask"
        mock_irc.reply.assert_called_once_with("Hello from unified assistant", prefixNick=False)

    @pytest.mark.parametrize(
        ("caps", "expected"), [({"llm.ask"}, False), ({"llm.ask", "owner"}, True)]
    )
    def test_only_an_owner_caller_reaches_the_tools_as_owner(
        self, plugin_env, mocker: MockerFixture, caps: set[str], expected: bool
    ):
        """Only bot owners may reach other users' reminders and tasks.

        The tool executor trusts the is_owner flag, so it must come from the
        caller's 'owner' capability and nothing else.
        """
        plugin, mock_irc, mock_msg = plugin_env
        mocker.patch("llm.plugin.ircdb.checkCapability", side_effect=lambda _p, cap: cap in caps)
        plugin.llm_service.detect_images.return_value = []
        plugin.llm_service.assistant_completion.return_value = assistant_result(content="ok")

        plugin.ask(mock_irc, mock_msg, ["hello"])

        assert plugin.llm_service.assistant_completion.call_args.kwargs["is_owner"] is expected

    def test_ask_stores_context_on_success(self, plugin_env, mocker: MockerFixture):
        """GIVEN a successful completion WHEN ask is called THEN conversation context is stored."""
        plugin, mock_irc, mock_msg = plugin_env
        plugin.llm_service.detect_images.return_value = []
        plugin.llm_service.assistant_completion.return_value = assistant_result(
            content="response text",
            prompt_tokens=10,
            completion_tokens=5,
            cost=0.001,
            model="gpt-4",
        )

        plugin.ask(mock_irc, mock_msg, ["hello"])

        # Context should have both user and assistant messages
        messages = plugin.context.get_messages("!testnick", "#test")
        assert len(messages) == 2
        assert messages[0]["role"] == "user"
        assert messages[1]["role"] == "assistant"
        assert messages[1]["content"] == "response text"

    def test_ask_logs_usage(self, plugin_env, mocker: MockerFixture):
        """GIVEN completion with cost WHEN ask completes THEN usage is logged in db."""
        plugin, mock_irc, mock_msg = plugin_env
        plugin.llm_service.detect_images.return_value = []
        plugin.llm_service.assistant_completion.return_value = assistant_result(
            content="ok",
            prompt_tokens=100,
            completion_tokens=50,
            cost=0.005,
            model="gpt-4",
        )

        plugin.ask(mock_irc, mock_msg, ["hello"])

        plugin.db.log_usage.assert_called_once_with(
            "!testnick",
            "#test",
            "ask",
            "gpt-4",
            100,
            50,
            0.005,
            prompt="hello",
            status="success",
            error_detail="",
        )

    def test_ask_skips_znc_playback(self, plugin_env, mocker: MockerFixture):
        """GIVEN a message older than startup WHEN ask called THEN no reply is sent."""
        plugin, mock_irc, mock_msg = plugin_env
        mock_msg.time = plugin.startup_time - 100  # before startup

        plugin.ask(mock_irc, mock_msg, ["hello"])

        mock_irc.reply.assert_not_called()

    def test_ask_sends_action_for_me_response(self, plugin_env, mocker: MockerFixture):
        """GIVEN LLM responds with /me WHEN ask called THEN sends IRC action."""
        plugin, mock_irc, mock_msg = plugin_env
        plugin.llm_service.detect_images.return_value = []
        plugin.llm_service.assistant_completion.return_value = assistant_result(
            content="/me shrugs",
            grounding_used=False,
            prompt_tokens=10,
            completion_tokens=5,
            cost=0.001,
            model="gpt-4",
        )

        mock_action = mocker.patch("llm.plugin.ircmsgs.action")

        plugin.ask(mock_irc, mock_msg, ["how", "are", "you?"])

        mock_irc.reply.assert_not_called()
        mock_action.assert_called_once_with("#test", "shrugs")
        mock_irc.queueMsg.assert_called_once_with(mock_action.return_value)

    def test_ask_reminder_mutation_with_empty_text_suppresses_reply(
        self, plugin_env, mocker: MockerFixture
    ):
        """GIVEN successful set_reminder + empty post-tool text WHEN ask called THEN no irc.reply, but usage logged."""
        plugin, mock_irc, mock_msg = plugin_env
        plugin.llm_service.detect_images.return_value = []
        plugin.llm_service.assistant_completion.side_effect = None
        plugin.llm_service.assistant_completion.return_value = AssistantResult(
            content="",
            grounding_used=False,
            spend=Spend(prompt_tokens=20, completion_tokens=2, cost=0.0002),
            model="gpt-4",
            last_successful_tool="set_reminder",
            final_text_after_tools="",
        )

        plugin.ask(mock_irc, mock_msg, ["remind", "me", "in", "1m"])

        # Reaction is the user-visible ack; no duplicate reply.
        mock_irc.reply.assert_not_called()
        mock_irc.queueMsg.assert_not_called()
        # Suppression isn't an error path.
        mock_irc.error.assert_not_called()
        # Usage still logged so the suppressed path isn't free.
        plugin.db.log_usage.assert_called_once()

    def test_ask_reminder_mutation_with_text_is_still_suppressed(
        self, plugin_env, mocker: MockerFixture
    ):
        """GIVEN successful set_reminder + follow-up text WHEN ask called THEN nothing is sent.

        The reaction is the only ack. Observed 2026-09-25: gemini narrated
        its own silence ("An empty response is submitted to stay quiet...").
        """
        plugin, mock_irc, mock_msg = plugin_env
        plugin.llm_service.detect_images.return_value = []
        plugin.llm_service.assistant_completion.side_effect = None
        follow_up = (
            "An empty response is submitted to stay quiet, as the user is "
            "acknowledged via reaction."
        )
        plugin.llm_service.assistant_completion.return_value = AssistantResult(
            content=follow_up,
            grounding_used=False,
            spend=Spend(prompt_tokens=20, completion_tokens=12, cost=0.0003),
            model="gpt-4",
            last_successful_tool="set_reminder",
            final_text_after_tools=follow_up,
        )

        plugin.ask(mock_irc, mock_msg, ["remind", "me", "in", "1m"])

        mock_irc.reply.assert_not_called()
        mock_irc.error.assert_not_called()

    def test_ask_non_reminder_tool_with_empty_text_does_not_suppress(
        self, plugin_env, mocker: MockerFixture
    ):
        """GIVEN non-mutation tool + empty text WHEN ask called THEN falls through to empty-response error."""
        plugin, mock_irc, mock_msg = plugin_env
        plugin.llm_service.detect_images.return_value = []
        plugin.llm_service.assistant_completion.side_effect = None
        plugin.llm_service.assistant_completion.return_value = AssistantResult(
            content="",
            grounding_used=False,
            spend=Spend(prompt_tokens=15, completion_tokens=0, cost=0.0001),
            model="gpt-4",
            last_successful_tool="search_web",
            final_text_after_tools="",
        )

        plugin.ask(mock_irc, mock_msg, ["what", "is", "happening"])

        mock_irc.reply.assert_not_called()
        mock_irc.error.assert_called_once()

    def test_ask_no_tool_called_with_empty_text_falls_through_to_error(
        self, plugin_env, mocker: MockerFixture
    ):
        """GIVEN no tool call + empty text WHEN ask called THEN empty-response error fires."""
        plugin, mock_irc, mock_msg = plugin_env
        plugin.llm_service.detect_images.return_value = []
        plugin.llm_service.assistant_completion.side_effect = None
        plugin.llm_service.assistant_completion.return_value = AssistantResult(
            content="",
            grounding_used=False,
            spend=Spend(prompt_tokens=10, completion_tokens=0, cost=0.0001),
            model="gpt-4",
            last_successful_tool=None,
            final_text_after_tools="",
        )

        plugin.ask(mock_irc, mock_msg, ["hello"])

        mock_irc.reply.assert_not_called()
        mock_irc.error.assert_called_once()

    def test_ask_action_stores_context_with_star_prefix(self, plugin_env, mocker: MockerFixture):
        """GIVEN LLM responds with /me WHEN ask called THEN context stores * BotNick text."""
        plugin, mock_irc, mock_msg = plugin_env
        plugin.llm_service.detect_images.return_value = []
        plugin.llm_service.assistant_completion.return_value = assistant_result(
            content="/me thinks about it",
            grounding_used=False,
            prompt_tokens=10,
            completion_tokens=5,
            cost=0.001,
            model="gpt-4",
        )

        mocker.patch("llm.plugin.ircmsgs.action")
        plugin.ask(mock_irc, mock_msg, ["hmm"])

        messages = plugin.context.get_messages("!testnick", "#test")
        assert len(messages) == 2
        assert messages[1]["role"] == "assistant"
        assert messages[1]["content"] == "* testbot thinks about it"

    def test_ask_action_with_grounding_icon(self, plugin_env, mocker: MockerFixture):
        """GIVEN /me response with grounding WHEN ask called THEN action includes globe icon."""
        plugin, mock_irc, mock_msg = plugin_env
        plugin.llm_service.detect_images.return_value = []
        plugin.llm_service.assistant_completion.return_value = assistant_result(
            content="/me looks it up",
            grounding_used=True,
            prompt_tokens=10,
            completion_tokens=5,
            cost=0.001,
            model="gpt-4",
        )

        mock_action = mocker.patch("llm.plugin.ircmsgs.action")
        plugin.ask(mock_irc, mock_msg, ["search", "for", "it"])

        mock_action.assert_called_once_with("#test", "\U0001f310 looks it up")

    def test_an_action_too_long_for_one_line_pastebins_as_an_action(
        self, plugin_env, mocker: MockerFixture
    ):
        """A /me that overflows the wire budget goes out as a /me teaser + URL.

        Sent raw it was one oversized PRIVMSG the server cut off mid-sentence.
        The CTCP wrapper counts against the budget like the text does.
        """
        plugin, mock_irc, mock_msg = plugin_env
        mocker.patch("llm.plugin.conf.get", return_value=100)
        plugin.llm_service.detect_images.return_value = []
        plugin.llm_service.save_markdown_to_http.return_value = "https://e.co/x.html"
        plugin.llm_service.summarize_for_irc.return_value = "Teaser."
        body = " ".join(["rummages through the archive"] * 10)
        plugin.llm_service.assistant_completion.return_value = assistant_result(
            content=f"/me {body}", grounding_used=True, model="gpt-4"
        )

        plugin.ask(mock_irc, mock_msg, ["dig", "it", "up"])

        plugin.llm_service.save_markdown_to_http.assert_called_once_with(
            f"\U0001f310 {body}", title="Teaser.", style="answer"
        )
        sent = mock_irc.queueMsg.call_args.args[0]
        assert sent.args == (
            "#test",
            "\x01ACTION \U0001f310 Teaser. - Full answer: https://e.co/x.html\x01",
        )
        assert len(sent.args[1].encode()) <= 100

    @pytest.mark.parametrize("over", [0, 1])
    def test_an_action_pastebins_exactly_when_its_ctcp_line_overflows(
        self, over, plugin_env, mocker: MockerFixture
    ):
        """A /me whose wrapped line is exactly the budget goes whole; one byte more pastebins."""
        plugin, mock_irc, mock_msg = plugin_env
        mocker.patch("llm.plugin.conf.get", return_value=100)
        plugin.llm_service.detect_images.return_value = []
        plugin.llm_service.save_markdown_to_http.return_value = "https://e.co/x.html"
        plugin.llm_service.summarize_for_irc.return_value = "Teaser."
        body = "x" * (100 - len("\x01ACTION \x01") + over)
        plugin.llm_service.assistant_completion.return_value = assistant_result(
            content=f"/me {body}", model="gpt-4"
        )

        plugin.ask(mock_irc, mock_msg, ["go"])

        sent = mock_irc.queueMsg.call_args.args[0].args[1]
        if over:
            assert sent == "\x01ACTION Teaser. - Full answer: https://e.co/x.html\x01"
        else:
            plugin.llm_service.save_markdown_to_http.assert_not_called()
            assert sent == f"\x01ACTION {body}\x01"

    def test_ask_bare_me_not_treated_as_action(self, plugin_env, mocker: MockerFixture):
        """GIVEN LLM responds with '/me' with no trailing text WHEN ask called THEN uses reply."""
        plugin, mock_irc, mock_msg = plugin_env
        plugin.llm_service.detect_images.return_value = []
        plugin.llm_service.assistant_completion.return_value = assistant_result(
            content="/me",
            grounding_used=False,
            prompt_tokens=10,
            completion_tokens=5,
            cost=0.001,
            model="gpt-4",
        )

        plugin.ask(mock_irc, mock_msg, ["test"])

        mock_irc.reply.assert_called_once_with("/me", prefixNick=False)

    def test_ask_star_botname_treated_as_action(self, plugin_env, mocker: MockerFixture):
        """GIVEN LLM responds with '* BotNick ...' WHEN ask called THEN sent as IRC action."""
        plugin, mock_irc, mock_msg = plugin_env
        plugin.llm_service.detect_images.return_value = []
        plugin.llm_service.assistant_completion.return_value = assistant_result(
            content="* testbot nudges a pair of glasses toward you",
            grounding_used=False,
            prompt_tokens=10,
            completion_tokens=5,
            cost=0.001,
            model="gpt-4",
        )

        mock_action = mocker.patch("llm.plugin.ircmsgs.action")
        plugin.ask(mock_irc, mock_msg, ["test"])

        mock_action.assert_called_once_with("#test", "nudges a pair of glasses toward you")


# ---------------------------------------------------------------------------
# code
# ---------------------------------------------------------------------------


class TestPendingTaskGate:
    """``pendingTasksEnabled`` gates the reminder/scheduled tool surface."""

    def test_enabled_excludes_nothing(self, plugin_env, mocker: MockerFixture):
        plugin, _mock_irc, _mock_msg = plugin_env
        registry = make_registry_side_effect({"pendingTasksEnabled": True})
        plugin.registryValue = mocker.MagicMock(side_effect=registry)
        assert plugin._pending_task_excludes("#test") == frozenset()

    def test_ask_passes_exclusion_to_assistant_completion(self, plugin_env):
        """The chat entry route threads the gate into assistant_completion."""
        plugin, mock_irc, mock_msg = plugin_env
        plugin.llm_service.detect_images.return_value = []
        plugin.llm_service.assistant_completion.return_value = assistant_result(
            content="ok",
            prompt_tokens=1,
            completion_tokens=1,
            cost=0.0,
            model="m",
        )

        plugin.ask(mock_irc, mock_msg, ["hello"])

        kwargs = plugin.llm_service.assistant_completion.call_args.kwargs
        assert kwargs["exclude_tools"] == PENDING_TASK_TOOLS


class TestSendLongReply:
    """Tests for _send_long_reply — single-line-or-pastebin-teaser helper.

    The bot never paginates: replies that fit one IRC line go via irc.reply
    as-is; anything multi-line (or that wraps past one wire-line) is saved
    to the HTTP pastebin and the channel sees one teaser+URL line.
    """

    def test_short_text_uses_irc_reply(self, plugin_env):
        """GIVEN one-line short text WHEN sent THEN goes via irc.reply, no pastebin."""
        plugin, mock_irc, mock_msg = plugin_env

        plugin._send_long_reply(mock_irc, mock_msg, "hello world")

        mock_irc.reply.assert_called_once_with("hello world", prefixNick=False)
        plugin.llm_service.save_markdown_to_http.assert_not_called()

    def test_short_text_dropped_when_closing(self, plugin_env):
        """GIVEN the executor is closing WHEN a single-line reply is sent THEN
        it is serialized through _safe_reply and dropped (no raw irc.reply)."""
        plugin, mock_irc, mock_msg = plugin_env
        plugin._llm_executor.shutdown()

        plugin._send_long_reply(mock_irc, mock_msg, "hello world")

        mock_irc.reply.assert_not_called()

    def test_single_logical_line_with_blank_padding_uses_irc_reply(self, plugin_env):
        """Padding blank lines around one real line collapse to a single irc.reply."""
        plugin, mock_irc, mock_msg = plugin_env

        plugin._send_long_reply(mock_irc, mock_msg, "\n\nhello\n\n")

        mock_irc.reply.assert_called_once_with("hello", prefixNick=False)
        plugin.llm_service.save_markdown_to_http.assert_not_called()

    def test_multiline_text_pastebins_and_sends_teaser(self, plugin_env, mocker):
        """GIVEN \\n in text WHEN sent THEN whole text goes to pastebin and one teaser+URL line is replied."""
        plugin, mock_irc, mock_msg = plugin_env
        plugin.llm_service.save_markdown_to_http.return_value = "https://example.com/llm/full.html"
        plugin.llm_service.summarize_for_irc.return_value = "Three short lines about A, B, and C."

        plugin._send_long_reply(mock_irc, mock_msg, "line one\nline two\nline three")

        # The summary doubles as the page <title>, reused at no extra cost.
        plugin.llm_service.save_markdown_to_http.assert_called_once_with(
            "line one\nline two\nline three",
            title="Three short lines about A, B, and C.",
            style="answer",
        )
        mock_irc.reply.assert_called_once_with(
            "Three short lines about A, B, and C. - Full answer: https://example.com/llm/full.html",
            prefixNick=False,
        )

    def test_long_wrapped_single_line_pastebins(self, plugin_env, mocker):
        """A single logical line that wraps past one wire-line still pastebins."""
        plugin, mock_irc, mock_msg = plugin_env
        # Force a 100-byte wrap budget. 250 chars of payload wrap into 3
        # wire-lines, but 100 still leaves room for "<teaser> - Full answer: <url>".
        mocker.patch("llm.plugin.conf.get", return_value=100)
        plugin.llm_service.save_markdown_to_http.return_value = "https://e.co/x.html"
        plugin.llm_service.summarize_for_irc.return_value = "Long line."

        long_line = "alpha " * 50  # ~300 chars
        plugin._send_long_reply(mock_irc, mock_msg, long_line)

        plugin.llm_service.save_markdown_to_http.assert_called_once_with(
            long_line, title="Long line.", style="answer"
        )
        mock_irc.reply.assert_called_once_with(
            "Long line. - Full answer: https://e.co/x.html",
            prefixNick=False,
        )

    def test_long_reply_uses_fallback_teaser_when_summary_fails(self, plugin_env, mocker):
        """GIVEN summarize returns None THEN first non-blank line is used as the teaser."""
        plugin, mock_irc, mock_msg = plugin_env
        long_text = "\n".join(
            [
                "### Abbreviated History of Liberia",
                "- 1822: Founded by freed US slaves.",
                "- 1847: Declared independence.",
            ]
        )
        plugin.llm_service.save_markdown_to_http.return_value = "https://example.com/llm/full.html"
        plugin.llm_service.summarize_for_irc.return_value = None

        plugin._send_long_reply(mock_irc, mock_msg, long_text)

        mock_irc.reply.assert_called_once_with(
            "Abbreviated History of Liberia - Full answer: https://example.com/llm/full.html",
            prefixNick=False,
        )

    def test_long_reply_drops_url_when_pastebin_save_fails(self, plugin_env, mocker):
        """GIVEN save returns None THEN reply is a teaser only — no broken URL."""
        plugin, mock_irc, mock_msg = plugin_env
        long_text = "\n".join(f"line {i}" for i in range(1, 5))
        plugin.llm_service.save_markdown_to_http.return_value = None
        plugin.llm_service.summarize_for_irc.return_value = "Four short lines."

        plugin._send_long_reply(mock_irc, mock_msg, long_text)

        mock_irc.reply.assert_called_once_with("Four short lines.", prefixNick=False)

    def test_long_reply_caps_teaser_to_link_budget(self, plugin_env, mocker):
        """GIVEN a tight IRC line budget WHEN linked THEN teaser leaves room for the URL."""
        plugin, mock_irc, mock_msg = plugin_env
        mocker.patch("llm.plugin.conf.get", return_value=80)
        long_text = "\n".join(f"line {i}" for i in range(1, 8))
        url = "https://example.com/llm/full.html"
        suffix = f" - Full answer: {url}"
        plugin.llm_service.save_markdown_to_http.return_value = url
        plugin.llm_service.summarize_for_irc.return_value = (
            "Liberia has a much longer summary than the available budget allows."
        )

        plugin._send_long_reply(mock_irc, mock_msg, long_text)

        # The summary is generated once at the configured width (default 220) so
        # it can also serve as the page <title>; the IRC teaser is then trimmed to
        # the link budget. The cap is verified by the final_reply assertions below.
        plugin.llm_service.summarize_for_irc.assert_called_once_with(
            long_text, channel="#test", max_chars=220
        )
        final_reply = mock_irc.reply.call_args.args[0]
        assert len(final_reply) <= 80
        assert final_reply.endswith(suffix)


class TestSendLongReplyMultiline:
    """Short overflows go out as one draft/multiline batch instead of a paste.

    Only when the cap is negotiated and the reply wraps to at most
    ``_MULTILINE_MAX_LINES`` wire-lines; anything longer still pastebins.
    """

    @pytest.fixture
    def env(self, plugin_env, mocker: MockerFixture):
        from supybot import conf, ircutils

        plugin, mock_irc, mock_msg = plugin_env
        mock_irc.state.capabilities_ack = {"draft/multiline", "message-tags"}
        mock_irc.state.capabilities_ls = {"draft/multiline": "max-bytes=16384,max-lines=100"}
        mock_irc.isChannel = ircutils.isChannel
        mock_irc.stripChannelPrefix = lambda s: s
        mock_irc.network = "afternet"
        mocker.patch.object(conf.supybot.protocols.irc.experimentalExtensions, "value", True)
        mocker.patch.object(plugin, "_reply_mores_length", return_value=100)
        plugin.llm_service.save_markdown_to_http.return_value = "https://e.co/x.html"
        plugin.llm_service.summarize_for_irc.return_value = "Teaser."
        return plugin, mock_irc, mock_msg

    @staticmethod
    def _batch(mock_irc):
        mock_irc.queueBatch.assert_called_once()
        return mock_irc.queueBatch.call_args.args[0]

    def test_a_wrap_never_starts_a_wire_line_with_a_command_prefix(self, env):
        """A bot without draft/multiline sees each batch line as a PRIVMSG, so
        a continuation starting ``.kick`` would run as a command. The joined
        text must still equal the original reply."""
        plugin, mock_irc, mock_msg = env
        text = "a" * 97 + " .kick bob and some more words to wrap"

        plugin._send_long_reply(mock_irc, mock_msg, text)

        lines = [m for m in self._batch(mock_irc) if m.command == "PRIVMSG"]
        assert len(lines) == 2
        assert not lines[1].args[1].startswith(".")
        assert "".join(m.args[1] for m in lines) == text

    def test_wrapped_line_batches_with_concat(self, env):
        """GIVEN one line wrapping to 2 wire-lines WHEN sent THEN one batch, the
        continuation tagged multiline-concat, and no paste or summary call."""
        plugin, mock_irc, mock_msg = env
        text = "alpha " * 30  # 180 bytes -> 2 chunks at a 100-byte budget

        plugin._send_long_reply(mock_irc, mock_msg, text)

        batch = self._batch(mock_irc)
        assert [m.command for m in batch] == ["BATCH", "PRIVMSG", "PRIVMSG", "BATCH"]
        assert batch[0].args[1:] == ("draft/multiline", "#test")
        name = batch[0].args[0][1:]
        assert batch[-1].args == ("-" + name,)
        assert batch[1].server_tags == {"batch": name}
        assert batch[2].server_tags == {"batch": name, "draft/multiline-concat": None}
        assert all(m.args[0] == "#test" for m in batch[1:3])
        assert "".join(m.args[1] for m in batch[1:3]).split() == text.split()
        mock_irc.reply.assert_not_called()
        plugin.llm_service.save_markdown_to_http.assert_not_called()
        plugin.llm_service.summarize_for_irc.assert_not_called()

    def test_distinct_lines_are_not_concatenated(self, env):
        """Separate logical lines stay separate lines on the receiving end."""
        plugin, mock_irc, mock_msg = env

        plugin._send_long_reply(mock_irc, mock_msg, "first point\n\nsecond point")

        batch = self._batch(mock_irc)
        lines = batch[1:-1]
        assert [m.args[1] for m in lines] == ["first point", "second point"]
        assert all("draft/multiline-concat" not in m.server_tags for m in lines)

    def test_reply_tag_moves_to_batch_opener(self, env):
        """Client tags belong on the BATCH command, never on the lines inside it."""
        plugin, mock_irc, mock_msg = env
        mock_msg.server_tags = {"msgid": "abc123"}

        plugin._send_long_reply(mock_irc, mock_msg, "one\ntwo")

        batch = self._batch(mock_irc)
        # Limnoria sends the ratified +reply beside +draft/reply.
        assert batch[0].server_tags == {"+reply": "abc123", "+draft/reply": "abc123"}
        assert all(set(m.server_tags) <= {"batch", "draft/multiline-concat"} for m in batch[1:])

    def test_three_lines_still_batch(self, env):
        """Replies up to 3 IRC lines go inline: exactly three is a batch."""
        plugin, mock_irc, mock_msg = env

        assert plugin._send_long_reply(mock_irc, mock_msg, "a\nb\nc") is True

        batch = self._batch(mock_irc)
        assert [m.args[1] for m in batch[1:-1]] == ["a", "b", "c"]
        plugin.llm_service.save_markdown_to_http.assert_not_called()

    def test_batched_reply_counts_as_delivered(self, env):
        """A queued batch is a delivered reply: the turn is stored and booked
        as a success, not as an undelivered error."""
        plugin, mock_irc, mock_msg = env
        result = AssistantResult(content="one\ntwo", spend=Spend.ZERO)

        stored, delivered = plugin._dispatch_assistant_reply(
            mock_irc, mock_msg, result, caller=Caller.from_msg(mock_msg), response="one\ntwo"
        )

        assert (stored, delivered) == ("one\ntwo", True)
        mock_irc.queueBatch.assert_called_once()

    def test_over_cap_still_pastebins(self, env):
        """GIVEN 4 wire-lines against a cap of 3 WHEN sent THEN teaser + URL."""
        plugin, mock_irc, mock_msg = env

        plugin._send_long_reply(mock_irc, mock_msg, "a\nb\nc\nd")

        mock_irc.queueBatch.assert_not_called()
        mock_irc.reply.assert_called_once_with(
            "Teaser. - Full answer: https://e.co/x.html", prefixNick=False
        )

    def test_not_negotiated_pastebins(self, env):
        plugin, mock_irc, mock_msg = env
        mock_irc.state.capabilities_ack = {"message-tags"}

        plugin._send_long_reply(mock_irc, mock_msg, "one\ntwo")

        mock_irc.queueBatch.assert_not_called()
        plugin.llm_service.save_markdown_to_http.assert_called_once()

    def test_single_line_still_plain_reply(self, env):
        plugin, mock_irc, mock_msg = env

        plugin._send_long_reply(mock_irc, mock_msg, "hello")

        mock_irc.queueBatch.assert_not_called()
        mock_irc.reply.assert_called_once_with("hello", prefixNick=False)

    def test_dropped_when_closing(self, env):
        plugin, mock_irc, mock_msg = env
        plugin._llm_executor.shutdown()

        plugin._send_long_reply(mock_irc, mock_msg, "one\ntwo")

        mock_irc.queueBatch.assert_not_called()
        plugin.llm_service.save_markdown_to_http.assert_not_called()


# ---------------------------------------------------------------------------
# draw
# ---------------------------------------------------------------------------


class TestDrawCommand:
    """Tests for the real LLM.draw method (thin wrapper over assistant facade)."""

    def _make_draw_result(self, **overrides):
        """Build a AssistantResult with sensible defaults for draw tests."""
        defaults = {
            "content": "Here is your image: http://img.example/gen.png",
            "grounding_used": False,
            "model": "dall-e-3",
        }
        spend = {"prompt_tokens": 5, "completion_tokens": 0, "cost": 0.02}
        for key in spend:
            if key in overrides:
                spend[key] = overrides.pop(key)
        defaults.update(overrides)
        defaults["spend"] = Spend(**spend)
        return AssistantResult(**defaults)  # ty: ignore[invalid-argument-type]

    def test_draw_routes_through_assistant_completion(self, plugin_env, mocker: MockerFixture):
        """@draw calls assistant_completion with draw profile."""
        plugin, mock_irc, mock_msg = plugin_env
        mock_irc.state.nickToAccount.return_value = "test_account"
        plugin.llm_service.assistant_completion.side_effect = None
        plugin.llm_service.assistant_completion.return_value = self._make_draw_result()

        plugin.draw(mock_irc, mock_msg, ["a", "sunset"])

        plugin.llm_service.assistant_completion.assert_called_once()
        kwargs = plugin.llm_service.assistant_completion.call_args.kwargs
        assert kwargs["route_profile"] == "draw"
        assert kwargs["entry_route"] == "draw"

    def test_draw_grounds_in_canon_when_referenced(self, plugin_env, mocker: MockerFixture):
        """@draw of canon layers the lore block onto the draw overlay so the
        image depicts the real cast."""
        plugin, mock_irc, mock_msg = plugin_env
        mock_irc.state.nickToAccount.return_value = "test_account"
        plugin.llm_service.assistant_completion.side_effect = None
        plugin.llm_service.assistant_completion.return_value = self._make_draw_result()
        mocker.patch.object(
            plugin, "_verse_context_for", return_value="Established characters:\n- Archie: windbag"
        )

        plugin.draw(mock_irc, mock_msg, ["the", "stinky", "lads"])

        sp = plugin.llm_service.assistant_completion.call_args.kwargs["system_prompt"]
        assert sp is not None and "Archie: windbag" in sp

    def test_draw_no_grounding_without_canon(self, plugin_env, mocker: MockerFixture):
        """No canon reference → system_prompt stays None (default draw prompt)."""
        plugin, mock_irc, mock_msg = plugin_env
        mock_irc.state.nickToAccount.return_value = "test_account"
        plugin.llm_service.assistant_completion.side_effect = None
        plugin.llm_service.assistant_completion.return_value = self._make_draw_result()
        mocker.patch.object(plugin, "_verse_context_for", return_value=None)

        plugin.draw(mock_irc, mock_msg, ["a", "sunset"])

        assert plugin.llm_service.assistant_completion.call_args.kwargs["system_prompt"] is None

    def test_canon_grounding_survives_a_profile_with_no_overlay_key(
        self, plugin_env, mocker: MockerFixture
    ):
        """The media profiles set overlay_setting=None, and None is not a name.

        Limnoria's registryValue calls registry.split(name), which raises
        TypeError on None — so handing a profile's None overlay_setting
        straight to registryValue turns every canon-referencing @draw in a
        verse channel into an error reply instead of a picture. The plain
        MagicMock every other test uses swallows that (it accepts None
        happily), so this one enforces the real contract.
        """
        from llm.profile import PROFILE_DRAW

        plugin, _mock_irc, _mock_msg = plugin_env
        permissive = plugin.registryValue.side_effect

        def strict(name, *args):
            if not isinstance(name, str):
                raise TypeError("expected string or bytes-like object")
            return permissive(name, *args)

        plugin.registryValue = mocker.MagicMock(side_effect=strict)

        for profile_id in (PROFILE_DRAW,):
            overlay = plugin._verse_grounded_overlay(profile_id, "#test", "CANON: the lads")
            assert overlay == "CANON: the lads"

    def test_draw_requires_account(self, plugin_env, mocker: MockerFixture):
        """@draw still requires authenticated account."""
        plugin, mock_irc, mock_msg = plugin_env
        # nickToAccount returns None (default in plugin_env)

        plugin.draw(mock_irc, mock_msg, ["a", "cat"])

        mock_irc.error.assert_called_once()
        plugin.llm_service.assistant_completion.assert_not_called()

    def test_draw_passes_recent_context(self, plugin_env, mocker: MockerFixture):
        """@draw fetches history with the max-age window set on the context calls."""
        plugin, mock_irc, mock_msg = plugin_env
        mock_irc.state.nickToAccount.return_value = "test_account"
        plugin.llm_service.assistant_completion.side_effect = None
        plugin.llm_service.assistant_completion.return_value = self._make_draw_result()

        plugin.context = mocker.MagicMock()
        plugin.context.get_messages.return_value = [{"role": "user", "content": "hi"}]
        plugin.context.get_channel_messages.return_value = []

        plugin.draw(mock_irc, mock_msg, ["a", "sunset"])

        get_msgs_kwargs = plugin.context.get_messages.call_args.kwargs
        assert get_msgs_kwargs["max_age_seconds"] == 60
        get_ch_kwargs = plugin.context.get_channel_messages.call_args.kwargs
        assert get_ch_kwargs["max_age_seconds"] == 60

        assistant_kwargs = plugin.llm_service.assistant_completion.call_args.kwargs
        assert assistant_kwargs["history"] == [{"role": "user", "content": "hi"}]
        assert assistant_kwargs["memories"] == []

    def test_draw_logs_usage(self, plugin_env, mocker: MockerFixture):
        """GIVEN draw with cost WHEN draw completes THEN usage is logged."""
        plugin, mock_irc, mock_msg = plugin_env
        mock_irc.state.nickToAccount.return_value = "test_account"
        plugin.llm_service.assistant_completion.side_effect = None
        plugin.llm_service.assistant_completion.return_value = self._make_draw_result(
            prompt_tokens=10,
            completion_tokens=0,
            cost=0.04,
            model="dall-e-3",
        )

        plugin.draw(mock_irc, mock_msg, ["a", "cat"])

        plugin.db.log_usage.assert_called_once_with(
            "test_account",
            "#test",
            "draw",
            "dall-e-3",
            10,
            0,
            0.04,
            prompt="a cat",
            status="success",
            error_detail="",
        )

    def test_draw_logs_usage_even_with_zero_cost(self, plugin_env, mocker: MockerFixture):
        """GIVEN draw with zero cost/tokens WHEN draw succeeds THEN usage is still logged."""
        plugin, mock_irc, mock_msg = plugin_env
        mock_irc.state.nickToAccount.return_value = "test_account"
        plugin.llm_service.assistant_completion.side_effect = None
        plugin.llm_service.assistant_completion.return_value = self._make_draw_result(
            prompt_tokens=0,
            completion_tokens=0,
            cost=0.0,
            model="dall-e-3",
        )

        plugin.draw(mock_irc, mock_msg, ["test"])

        plugin.db.log_usage.assert_called_once_with(
            "test_account",
            "#test",
            "draw",
            "dall-e-3",
            0,
            0,
            0.0,
            prompt="test",
            status="success",
            error_detail="",
        )

    def test_draw_logs_usage_on_content_blocked(self, plugin_env, mocker: MockerFixture):
        """GIVEN draw content blocked WHEN draw completes THEN usage logged with status=content_blocked."""
        plugin, mock_irc, mock_msg = plugin_env
        mock_irc.state.nickToAccount.return_value = "test_account"
        plugin.llm_service.assistant_completion.side_effect = None
        plugin.llm_service.assistant_completion.return_value = self._make_draw_result(
            content="Error: content blocked",
            error="Error: content blocked",
            prompt_tokens=0,
            completion_tokens=0,
            cost=0.0,
        )

        plugin.draw(mock_irc, mock_msg, ["test"])

        plugin.db.log_usage.assert_called_once_with(
            "test_account",
            "#test",
            "draw",
            "dall-e-3",
            0,
            0,
            0.0,
            prompt="test",
            status="content_blocked",
            error_detail="Error: content blocked",
        )

    def test_draw_logs_usage_on_generic_error(self, plugin_env, mocker: MockerFixture):
        """GIVEN draw that errors (non-content) WHEN draw completes THEN usage logged with status=error."""
        plugin, mock_irc, mock_msg = plugin_env
        mock_irc.state.nickToAccount.return_value = "test_account"
        plugin.llm_service.assistant_completion.side_effect = None
        plugin.llm_service.assistant_completion.return_value = self._make_draw_result(
            content="Error: timeout exceeded",
            error="Error: timeout exceeded",
            prompt_tokens=0,
            completion_tokens=0,
            cost=0.0,
        )

        plugin.draw(mock_irc, mock_msg, ["test"])

        plugin.db.log_usage.assert_called_once_with(
            "test_account",
            "#test",
            "draw",
            "dall-e-3",
            0,
            0,
            0.0,
            prompt="test",
            status="error",
            error_detail="Error: timeout exceeded",
        )

    def test_draw_stores_context_on_success(self, plugin_env, mocker: MockerFixture):
        """GIVEN draw succeeds WHEN executed THEN personal and channel context stored."""
        plugin, mock_irc, mock_msg = plugin_env
        mock_irc.state.nickToAccount.return_value = "test_account"
        plugin.llm_service.assistant_completion.side_effect = None
        plugin.llm_service.assistant_completion.return_value = self._make_draw_result()

        plugin.draw(mock_irc, mock_msg, ["a", "sunset"])

        messages = plugin.context.get_messages("test_account", "#test")
        assert len(messages) == 2
        assert messages[0]["role"] == "user"
        assert messages[0]["content"] == "a sunset"
        assert messages[1]["role"] == "assistant"

    def test_draw_does_not_store_context_on_error(self, plugin_env, mocker: MockerFixture):
        """GIVEN draw returns error WHEN executed THEN no context stored."""
        plugin, mock_irc, mock_msg = plugin_env
        mock_irc.state.nickToAccount.return_value = "test_account"
        plugin.llm_service.assistant_completion.side_effect = None
        plugin.llm_service.assistant_completion.return_value = self._make_draw_result(
            content="Error: something went wrong",
            error="Error: something went wrong",
        )

        plugin.draw(mock_irc, mock_msg, ["bad", "prompt"])

        messages = plugin.context.get_messages("test_account", "#test")
        assert len(messages) == 0

    def test_draw_preserves_preflight(self, plugin_env, mocker: MockerFixture):
        """GIVEN draw WHEN preflight blocks THEN assistant_completion is not called."""
        plugin, mock_irc, mock_msg = plugin_env
        mocker.patch.object(
            plugin,
            "_run_preflight",
            return_value=mocker.MagicMock(blocked=True),
        )

        plugin.draw(mock_irc, mock_msg, ["test"])

        plugin.llm_service.assistant_completion.assert_not_called()
        mock_irc.reply.assert_not_called()


# ---------------------------------------------------------------------------
# _dispatch_assistant_reply cross-command behaviour
# ---------------------------------------------------------------------------


class TestDispatchAssistantReply:
    """Cross-command tests for the three critical behaviours in _dispatch_assistant_reply.

    These tests cover ask, code, and draw together so any regression in the
    shared helper is caught regardless of which entry point triggered it.
    """

    # ------------------------------------------------------------------
    # grounding-icon prefix — all three commands
    # ------------------------------------------------------------------

    @pytest.mark.parametrize("command", ["ask", "draw"])
    def test_grounding_icon_prefixed_consistently(self, command, plugin_env, mocker: MockerFixture):
        """GIVEN grounding_used=True and a normal text reply WHEN each command is called THEN sent line starts with GROUNDING_ICON."""
        plugin, mock_irc, mock_msg = plugin_env

        # draw requires an authenticated account
        mock_irc.state.nickToAccount.return_value = "test_account"
        plugin.llm_service.detect_images.return_value = []

        plugin.llm_service.assistant_completion.side_effect = None
        plugin.llm_service.assistant_completion.return_value = AssistantResult(
            content="some reply",
            grounding_used=True,
            spend=Spend(prompt_tokens=5, completion_tokens=3, cost=0.001),
            model="gpt-4",
        )

        getattr(plugin, command)(mock_irc, mock_msg, ["hello"])

        reply_text = mock_irc.reply.call_args[0][0]
        assert reply_text.startswith("\U0001f310"), (
            f"{command}: expected grounding icon prefix, got {reply_text!r}"
        )
        assert "some reply" in reply_text

    def test_live_data_reply_carries_the_antenna_after_the_globe(
        self, plugin_env, mocker: MockerFixture
    ):
        """A reply built on a live data feed is marked 📡, after 🌐 when both apply."""
        plugin, mock_irc, mock_msg = plugin_env
        plugin.llm_service.detect_images.return_value = []
        plugin.llm_service.assistant_completion.side_effect = None
        plugin.llm_service.assistant_completion.return_value = AssistantResult(
            content="freezing level 11,500 ft",
            spend=Spend.ZERO,
            grounding_used=True,
            live_data_used=True,
            model="anthropic/claude-haiku-5-5",
        )

        plugin.ask(mock_irc, mock_msg, ["freezing level at KBOS?"])

        assert mock_irc.reply.call_args[0][0].startswith("\U0001f310 \U0001f4e1 freezing level")

    def test_advised_grounded_reply_shows_both_icons_advisor_first(
        self, plugin_env, mocker: MockerFixture
    ):
        """A turn that consulted the advisor carries ⚡, ahead of 🌐 when both apply."""
        plugin, mock_irc, mock_msg = plugin_env
        plugin.llm_service.detect_images.return_value = []
        plugin.llm_service.assistant_completion.side_effect = None
        plugin.llm_service.assistant_completion.return_value = AssistantResult(
            content="some reply",
            spend=Spend.ZERO,
            grounding_used=True,
            advisor_used=True,
            model="anthropic/claude-haiku-5-5",
        )

        plugin.ask(mock_irc, mock_msg, ["hello"])

        reply_text = mock_irc.reply.call_args[0][0]
        assert reply_text.startswith("⚡ \U0001f310"), reply_text
        assert "some reply" in reply_text

    @pytest.mark.parametrize("command", ["ask", "draw"])
    def test_reworded_image_icon_prefixed_consistently(
        self, command, plugin_env, mocker: MockerFixture
    ):
        """GIVEN a delivered image whose prompt the rewriter changed THEN the
        reply carries the reworded icon, the same way grounding does.

        Without it the user gets a picture that may not match what they asked
        for and no hint as to why.
        """
        plugin, mock_irc, mock_msg = plugin_env
        mock_irc.state.nickToAccount.return_value = "test_account"
        plugin.llm_service.detect_images.return_value = []
        plugin.llm_service.assistant_completion.side_effect = None
        plugin.llm_service.assistant_completion.return_value = AssistantResult(
            content="https://img.example/cat.png",
            spend=Spend.ZERO,
            image_reworded=True,
            model="xai/grok-imagine-image",
        )

        getattr(plugin, command)(mock_irc, mock_msg, ["draw a cat"])

        reply_text = mock_irc.reply.call_args[0][0]
        assert reply_text.startswith("\U0001f501"), (
            f"{command}: expected reworded icon prefix, got {reply_text!r}"
        )
        assert "https://img.example/cat.png" in reply_text

    def test_a_first_try_image_gets_no_icon(self, plugin_env, mocker: MockerFixture):
        """The icon means something only if the ordinary case is bare."""
        plugin, mock_irc, mock_msg = plugin_env
        mock_irc.state.nickToAccount.return_value = "test_account"
        plugin.llm_service.detect_images.return_value = []
        plugin.llm_service.assistant_completion.side_effect = None
        plugin.llm_service.assistant_completion.return_value = AssistantResult(
            content="https://img.example/cat.png",
            spend=Spend.ZERO,
            model="xai/grok-imagine-image",
        )

        plugin.draw(mock_irc, mock_msg, ["a cat"])

        assert mock_irc.reply.call_args[0][0] == "https://img.example/cat.png"

    def test_both_signals_chain_rather_than_choosing(self, plugin_env, mocker: MockerFixture):
        """A grounded answer that also drew a reworded image raised both."""
        plugin, mock_irc, mock_msg = plugin_env
        mock_irc.state.nickToAccount.return_value = "test_account"
        plugin.llm_service.detect_images.return_value = []
        plugin.llm_service.assistant_completion.side_effect = None
        plugin.llm_service.assistant_completion.return_value = AssistantResult(
            content="https://img.example/cat.png",
            spend=Spend.ZERO,
            grounding_used=True,
            image_reworded=True,
            model="xai/grok-imagine-image",
        )

        plugin.ask(mock_irc, mock_msg, ["what does a cat look like, draw it"])

        reply_text = mock_irc.reply.call_args[0][0]
        assert reply_text.startswith("\U0001f310 \U0001f501")

    def test_grounding_icon_survives_on_a_pastebinned_answer(self, plugin_env):
        """A grounded answer too long for one line keeps 🌐 on the channel line.

        The teaser is a fresh summary of the answer, so an icon glued onto the
        answer text only reached the paste; the channel never saw the globe.
        """
        plugin, mock_irc, mock_msg = plugin_env
        plugin.llm_service.detect_images.return_value = []
        plugin.llm_service.save_markdown_to_http.return_value = "https://e.co/x.html"
        plugin.llm_service.summarize_for_irc.return_value = "Teaser."
        plugin.llm_service.assistant_completion.side_effect = None
        plugin.llm_service.assistant_completion.return_value = AssistantResult(
            content="line one\nline two\nline three",
            grounding_used=True,
            spend=Spend.ZERO,
            model="gpt-4",
        )

        plugin.ask(mock_irc, mock_msg, ["what's new"])

        mock_irc.reply.assert_called_once_with(
            "\U0001f310 Teaser. - Full answer: https://e.co/x.html", prefixNick=False
        )
        # The summary (also the page <title>) is made from the answer alone.
        assert plugin.llm_service.summarize_for_irc.call_args.args[0] == (
            "line one\nline two\nline three"
        )

    def test_pastebin_fallback_teaser_carries_the_icon_once(self, plugin_env):
        """When summarizing fails the first line is the teaser — one icon, not two."""
        plugin, mock_irc, mock_msg = plugin_env
        plugin.llm_service.detect_images.return_value = []
        plugin.llm_service.save_markdown_to_http.return_value = "https://e.co/x.html"
        plugin.llm_service.summarize_for_irc.return_value = None
        plugin.llm_service.assistant_completion.side_effect = None
        plugin.llm_service.assistant_completion.return_value = AssistantResult(
            content="line one\nline two\nline three",
            grounding_used=True,
            spend=Spend.ZERO,
            model="gpt-4",
        )

        plugin.ask(mock_irc, mock_msg, ["what's new"])

        mock_irc.reply.assert_called_once_with(
            "\U0001f310 line one - Full answer: https://e.co/x.html", prefixNick=False
        )

    def test_icons_on_a_pastebinned_answer_come_out_of_the_byte_budget(
        self, plugin_env, mocker: MockerFixture
    ):
        """Under a tight budget the icons still lead and the URL still fits."""
        plugin, mock_irc, mock_msg = plugin_env
        mocker.patch("llm.plugin.conf.get", return_value=80)
        url = "https://example.com/llm/full.html"
        plugin.llm_service.detect_images.return_value = []
        plugin.llm_service.save_markdown_to_http.return_value = url
        plugin.llm_service.summarize_for_irc.return_value = (
            "A summary far longer than the eighty bytes this channel allows per line."
        )
        plugin.llm_service.assistant_completion.side_effect = None
        plugin.llm_service.assistant_completion.return_value = AssistantResult(
            content="\n".join(f"line {i}" for i in range(1, 8)),
            grounding_used=True,
            image_reworded=True,
            spend=Spend.ZERO,
            model="gpt-4",
        )

        plugin.ask(mock_irc, mock_msg, ["what's new"])

        line = mock_irc.reply.call_args.args[0]
        assert line.startswith("\U0001f310 \U0001f501 A summary")
        assert line.endswith(f" - Full answer: {url}")
        assert len(line.encode()) <= 80

    # ------------------------------------------------------------------
    # Reminder-mutation suppression (ask only)
    # ------------------------------------------------------------------

    def test_reminder_mutation_stores_context_note_not_empty_turn(
        self, plugin_env, mocker: MockerFixture
    ):
        """GIVEN a suppressed set_reminder ack WHEN ask called THEN the stored assistant turn is the context note, not an empty string."""
        plugin, mock_irc, mock_msg = plugin_env
        plugin.llm_service.detect_images.return_value = []
        plugin.llm_service.assistant_completion.side_effect = None
        plugin.llm_service.assistant_completion.return_value = AssistantResult(
            content="",
            spend=Spend.ZERO,
            model="gpt-4",
            last_successful_tool="set_reminder",
            final_text_after_tools="",
        )
        add_message = mocker.spy(plugin.context, "add_message")

        plugin.ask(mock_irc, mock_msg, ["remind", "me", "tomorrow"])

        # An empty assistant turn reads back as an unanswered request and the
        # model sets the same reminder again on the next message.
        stored = [
            call.args[3] for call in add_message.call_args_list if call.args[2] == Role.ASSISTANT
        ]
        assert stored == ["[reminder set]"]

    def test_reminder_mutation_note_carries_what_the_tool_reported(
        self, plugin_env, mocker: MockerFixture
    ):
        """GIVEN the set_reminder tool reported what is pending WHEN ask called THEN the stored note repeats it, so a later revision has an antecedent."""
        plugin, mock_irc, mock_msg = plugin_env
        plugin.llm_service.detect_images.return_value = []
        plugin.llm_service.assistant_completion.side_effect = None
        plugin.llm_service.assistant_completion.return_value = AssistantResult(
            content="",
            spend=Spend.ZERO,
            model="gpt-4",
            last_successful_tool="set_reminder",
            last_tool_message="Righto. (now pending: smell cheese in 60s)",
            final_text_after_tools="",
        )
        add_message = mocker.spy(plugin.context, "add_message")

        plugin.ask(mock_irc, mock_msg, ["remind", "me", "to", "smell", "cheese", "in", "60s"])

        stored = [
            call.args[3] for call in add_message.call_args_list if call.args[2] == Role.ASSISTANT
        ]
        assert stored == ["[reminder set: Righto. (now pending: smell cheese in 60s)]"]

    # ------------------------------------------------------------------
    # verse_storybook suppression — async link is the only reply
    # ------------------------------------------------------------------

    def test_verse_storybook_empty_reply_suppressed_not_errored(
        self, plugin_env, mocker: MockerFixture
    ):
        """GIVEN last_successful_tool == verse_storybook and empty final text /
        response WHEN _dispatch_assistant_reply runs THEN it sends nothing and
        does NOT emit the empty-response error (the background job posts the
        illustrated-page link asynchronously)."""
        plugin, mock_irc, mock_msg = plugin_env
        result = AssistantResult(
            content="",
            grounding_used=False,
            spend=Spend(prompt_tokens=12, completion_tokens=0, cost=0.0),
            model="gpt-4",
            last_successful_tool="verse_storybook",
            final_text_after_tools="",
        )

        response, should_log = plugin._dispatch_assistant_reply(
            mock_irc,
            mock_msg,
            result,
            caller=Caller(Identity("testnick", None), "#test"),
            response="",
        )

        # No message and crucially NO empty-response error to the channel.
        mock_irc.reply.assert_not_called()
        mock_irc.queueMsg.assert_not_called()
        mock_irc.error.assert_not_called()
        assert should_log is True

    # ------------------------------------------------------------------
    # Action rebinding — stored response carries "* botnick text"
    # ------------------------------------------------------------------

    def test_action_dropped_and_log_skipped_when_closing(self, plugin_env, mocker: MockerFixture):
        """GIVEN the executor is closing WHEN _dispatch_assistant_reply emits an
        action THEN the send is serialized through _safe_queue (dropped) and the
        helper reports should_log=False so shutdown does not store/log."""
        plugin, mock_irc, mock_msg = plugin_env
        plugin._llm_executor.shutdown()
        mocker.patch("llm.plugin.ircmsgs.action", return_value=mocker.sentinel.action_msg)

        result = AssistantResult(
            content="/me waves",
            grounding_used=False,
            spend=Spend(prompt_tokens=1, completion_tokens=1, cost=0.0),
            model="gpt-4",
        )

        response, should_log = plugin._dispatch_assistant_reply(
            mock_irc,
            mock_msg,
            result,
            caller=Caller(Identity("testnick", None), "#test"),
            response="/me waves",
        )

        mock_irc.queueMsg.assert_not_called()
        assert should_log is False


# ---------------------------------------------------------------------------
# forget
# ---------------------------------------------------------------------------


class TestForgetCommand:
    """Tests for the real LLM.forget method."""

    def test_forget_clears_existing_context(self, plugin_env):
        """GIVEN user has context WHEN forget called THEN context cleared and confirmed."""
        plugin, mock_irc, mock_msg = plugin_env

        # Pre-populate context
        plugin.context.add_message("!testnick", "#test", "user", "hi")
        plugin.context.add_message("!testnick", "#test", "assistant", "hello")

        plugin.forget(mock_irc, mock_msg, [])

        mock_irc.reply.assert_called_once()
        reply_text = mock_irc.reply.call_args[0][0]
        assert "cleared" in reply_text.lower() or "fresh" in reply_text.lower()

        # Context should be empty
        assert len(plugin.context.get_messages("!testnick", "#test")) == 0

    def test_forget_clears_shared_channel_context(self, plugin_env):
        """GIVEN channel context has stale bot text WHEN forget called THEN channel context cleared."""
        plugin, mock_irc, mock_msg = plugin_env

        stale = "Search down again. No nefarious2 release news since 2026-05-02 check."
        plugin.context.add_channel_message("#test", "testnick", "user", "search latest nefarious")
        plugin.context.add_channel_message("#test", "testbot", "assistant", stale)

        plugin.forget(mock_irc, mock_msg, [])

        assert plugin.context.get_channel_messages("#test") == []

    def test_forget_defaults_to_current_channel(self, plugin_env):
        """GIVEN user in a channel WHEN forget called without args THEN clears current channel."""
        plugin, mock_irc, mock_msg = plugin_env

        # Add context for the current channel (#test from fixture)
        plugin.context.add_message("!testnick", "#test", "user", "hello")
        plugin.context.add_message("!testnick", "#test", "assistant", "hi")
        assert len(plugin.context.get_messages("!testnick", "#test")) == 2

        # Also add context for another channel (should not be affected)
        plugin.context.add_message("!testnick", "#other", "user", "keep me")

        plugin.forget(mock_irc, mock_msg, [])

        # Current channel context should be cleared
        assert len(plugin.context.get_messages("!testnick", "#test")) == 0
        # Other channel context should be untouched
        assert len(plugin.context.get_messages("!testnick", "#other")) == 1

    def test_forget_in_a_pm_clears_the_pm_thread(self, plugin_env):
        """Bare @forget in a PM clears the caller's PM conversation."""
        plugin, mock_irc, mock_msg = plugin_env
        mock_msg.args = ("testbot", "@forget")
        mock_msg.channel = None
        plugin.context.add_message("!testnick", "testnick", "user", "secret plans")

        plugin.forget(mock_irc, mock_msg, [])

        assert plugin.context.get_messages("!testnick", "testnick") == []
        assert mock_irc.reply.call_args[0][0] == "Context cleared."

    def test_forget_named_channel_clears_only_your_thread_there(self, plugin_env):
        """@forget #other from #test clears the caller's #other thread, and
        cannot wipe #other's shared history from outside it."""
        plugin, mock_irc, mock_msg = plugin_env
        plugin.context.add_message("!testnick", "#other", "user", "my thread")
        plugin.context.add_channel_message("#other", "bob", "user", "their chat")
        plugin.context.add_channel_message("#test", "bob", "user", "here")

        plugin.forget(mock_irc, mock_msg, ["#other"])

        assert plugin.context.get_messages("!testnick", "#other") == []
        assert len(plugin.context.get_channel_messages("#other")) == 1
        assert len(plugin.context.get_channel_messages("#test")) == 1

    def test_forget_from_a_pm_cannot_wipe_a_channel(self, plugin_env):
        plugin, mock_irc, mock_msg = plugin_env
        mock_msg.args = ("testbot", "@forget #other")
        mock_msg.channel = None
        plugin.context.add_channel_message("#other", "bob", "user", "their chat")

        plugin.forget(mock_irc, mock_msg, ["#other"])

        assert len(plugin.context.get_channel_messages("#other")) == 1


# ---------------------------------------------------------------------------
# usage
# ---------------------------------------------------------------------------


class TestUsageExecutorField:
    """Verify the global %usage output exposes executor running/queued/max."""

    def test_global_usage_executor_field_under_load(
        self, plugin_env, mocker: MockerFixture
    ) -> None:
        """Field reflects actual executor counters."""
        import threading
        import time

        plugin, irc, msg = plugin_env
        msg.channel = None
        mocker.patch(
            "llm.plugin.ircdb.checkCapability",
            side_effect=lambda prefix, cap: cap.startswith("llm.") or cap == "admin",
        )
        plugin.db.get_usage_summary.return_value = UsageSummary(
            total_requests=0, total_prompt_tokens=0, total_completion_tokens=0, total_cost=0.0
        )
        plugin.db.get_usage_by_nick.return_value = []
        plugin.db.get_usage_by_channel.return_value = []

        release = threading.Event()
        plugin._llm_executor.submit("hold", release.wait, 5)
        deadline = time.monotonic() + 1.0
        while time.monotonic() < deadline and plugin._llm_executor.running() < 1:
            time.sleep(0.02)
        try:
            plugin.usage(irc, msg, [])
            replies = " ".join(str(call.args[0]) for call in irc.reply.call_args_list)
            assert "executor: 1/0/16" in replies
        finally:
            release.set()


class TestUsageCommand:
    """Tests for the real LLM.usage method (dual-mode: channel + PM)."""

    # -- PM mode (global stats, admin only) --

    def test_usage_pm_shows_today_and_month_stats(self, plugin_env, mocker: MockerFixture):
        """GIVEN admin via PM WHEN usage called THEN response includes today and monthly stats."""
        mocker.patch(
            "llm.plugin.ircdb.checkCapability",
            side_effect=lambda prefix, cap: cap.startswith("llm.") or cap == "admin",
        )
        plugin, mock_irc, mock_msg = plugin_env
        mock_msg.channel = None  # PM mode
        plugin.db.get_usage_summary.return_value = UsageSummary(
            total_requests=10,
            total_prompt_tokens=1000,
            total_completion_tokens=500,
            total_cost=0.05,
        )
        plugin.db.get_usage_by_nick.return_value = [
            UsageBreakdown(
                name="!testnick",
                total_requests=5,
                total_prompt_tokens=500,
                total_completion_tokens=250,
                total_cost=0.03,
            )
        ]
        plugin.db.get_usage_by_channel.return_value = [
            UsageBreakdown(
                name="#test",
                total_requests=10,
                total_prompt_tokens=1000,
                total_completion_tokens=500,
                total_cost=0.05,
            )
        ]

        plugin.usage(mock_irc, mock_msg, [])

        mock_irc.reply.assert_called_once()
        reply_text = mock_irc.reply.call_args[0][0]
        assert "Today:" in reply_text
        assert "This month:" in reply_text
        assert "Top users:" in reply_text
        # An unauthenticated user's storage key shows as the nick.
        assert "Top users: testnick $0.0300" in reply_text
        assert "!testnick" not in reply_text
        assert "Top channels:" in reply_text
        assert "Context:" in reply_text
        assert "conversations" in reply_text
        # Sent privately
        assert mock_irc.reply.call_args.kwargs.get("private") is True

    @staticmethod
    def _freeze_utc(mocker: MockerFixture, frozen):
        from datetime import datetime

        class _Frozen(datetime):
            @classmethod
            def now(cls, tz=None):  # noqa: ARG003
                return frozen

        mocker.patch("llm.plugin.datetime", _Frozen)

    def test_usage_pm_windows_are_utc_midnight_and_the_first(
        self, plugin_env, mocker: MockerFixture
    ):
        """Today starts at 00:00 UTC and this month at 00:00 UTC on the 1st."""
        from datetime import UTC, datetime

        mocker.patch(
            "llm.plugin.ircdb.checkCapability",
            side_effect=lambda prefix, cap: cap.startswith("llm.") or cap == "admin",
        )
        plugin, mock_irc, mock_msg = plugin_env
        mock_msg.channel = None
        self._freeze_utc(mocker, datetime(2026, 10, 17, 0, 30, tzinfo=UTC))
        plugin.db.get_usage_summary.return_value = UsageSummary(0, 0, 0, 0.0)
        plugin.db.get_usage_by_nick.return_value = []
        plugin.db.get_usage_by_channel.return_value = []

        plugin.usage(mock_irc, mock_msg, [])

        since = [c.kwargs["since"] for c in plugin.db.get_usage_summary.call_args_list]
        assert since == [
            datetime(2026, 10, 17, tzinfo=UTC).timestamp(),
            datetime(2026, 10, 1, tzinfo=UTC).timestamp(),
        ]

    def test_usage_this_month_on_the_first_counts_from_midnight(
        self, plugin_env, mocker: MockerFixture
    ):
        from datetime import UTC, datetime

        from llm.persistence import UsageRank

        plugin, mock_irc, mock_msg = plugin_env
        self._freeze_utc(mocker, datetime(2026, 10, 1, 5, 0, tzinfo=UTC))
        plugin.db.get_usage_summary_for_channel.return_value = UsageSummary(0, 0, 0, 0.0)
        plugin.db.get_usage_summary_for_nick.return_value = UsageSummary(0, 0, 0, 0.0)
        plugin.db.get_channel_rank.return_value = UsageRank(rank=1, total=1)
        plugin.db.get_nick_rank.return_value = UsageRank(rank=1, total=1)

        plugin.usage(mock_irc, mock_msg, [])

        assert plugin.db.get_usage_summary_for_channel.call_args.kwargs["since"] == (
            datetime(2026, 10, 1, tzinfo=UTC).timestamp()
        )

    def test_usage_pm_requires_admin(self, plugin_env, mocker: MockerFixture):
        """GIVEN non-admin via PM WHEN usage called THEN error is returned."""
        plugin, mock_irc, mock_msg = plugin_env
        mock_msg.channel = None  # PM mode

        mocker.patch("llm.plugin.ircdb.checkCapability", return_value=False)
        plugin.usage(mock_irc, mock_msg, [])

        mock_irc.error.assert_called_once()
        error_text = mock_irc.error.call_args[0][0]
        assert "admin" in error_text.lower()

    # -- Channel mode (personal + channel stats, any user) --

    def test_usage_channel_shows_channel_and_personal_stats(self, plugin_env):
        """GIVEN user in channel WHEN usage called THEN shows channel and personal stats."""
        from llm.persistence import UsageRank

        plugin, mock_irc, mock_msg = plugin_env
        # msg.channel is already "#test" from fixture
        plugin.db.get_usage_summary_for_channel.return_value = UsageSummary(
            total_requests=45,
            total_prompt_tokens=5000,
            total_completion_tokens=2500,
            total_cost=0.0292,
        )
        plugin.db.get_usage_summary_for_nick.return_value = UsageSummary(
            total_requests=12,
            total_prompt_tokens=1200,
            total_completion_tokens=600,
            total_cost=0.0139,
        )
        plugin.db.get_channel_rank.return_value = UsageRank(rank=1, total=5)
        plugin.db.get_nick_rank.return_value = UsageRank(rank=1, total=8)

        plugin.usage(mock_irc, mock_msg, [])

        mock_irc.reply.assert_called_once()
        reply_text = mock_irc.reply.call_args[0][0]
        # Channel stats
        assert "#test this month:" in reply_text
        assert "45 requests" in reply_text
        assert "rank 1/5 channels" in reply_text
        # Personal stats
        assert "You:" in reply_text
        assert "12 requests" in reply_text
        assert "rank 1/8 users" in reply_text
        # Context info
        assert "Context:" in reply_text
        # Not sent privately
        assert mock_irc.reply.call_args.kwargs.get("private") is not True
        assert mock_irc.reply.call_args.kwargs.get("prefixNick") is False

    def test_usage_this_month_excludes_older_spend(self, plugin_env, test_db, mocker):
        """ "This month" counts spend since the 1st, not all-time spend."""
        plugin, mock_irc, mock_msg = plugin_env
        real_db, plugin.db = plugin.db, test_db
        try:
            test_db.log_usage("!testnick", "#test", "ask", "m", 10, 10, 1.0, prompt="old")
            with test_db._write_txn() as conn:
                conn.execute("UPDATE usage SET timestamp = timestamp - 40 * 86400")
            test_db.log_usage("!testnick", "#test", "ask", "m", 10, 10, 0.01, prompt="new")

            plugin.usage(mock_irc, mock_msg, [])
        finally:
            plugin.db = real_db

        reply_text = mock_irc.reply.call_args[0][0]
        assert reply_text.startswith("#test this month: $0.0100 (1 requests")
        assert "You: $0.0100 (1 requests" in reply_text

    def test_usage_context_expiry_uses_the_channel_timeout(self, plugin_env, test_db):
        """A per-channel contextTimeoutMinutes override is the one applied."""
        plugin, mock_irc, mock_msg = plugin_env
        base = make_registry_side_effect()
        plugin.registryValue.side_effect = lambda key, *a: (
            10 if key == "contextTimeoutMinutes" and a == ("#test",) else base(key, *a)
        )
        plugin.context.add_message("!testnick", "#test", "user", "hi")
        real_db, plugin.db = plugin.db, test_db
        try:
            plugin.usage(mock_irc, mock_msg, [])
        finally:
            plugin.db = real_db

        assert mock_irc.reply.call_args[0][0].endswith("Context: 1/20 msgs, expires in 9m")

    def test_usage_channel_works_without_admin(self, plugin_env, mocker: MockerFixture):
        """GIVEN non-admin in channel WHEN usage called THEN stats shown (no error)."""
        from llm.persistence import UsageRank

        plugin, mock_irc, mock_msg = plugin_env
        plugin.db.get_usage_summary_for_channel.return_value = UsageSummary(0, 0, 0, 0.0)
        plugin.db.get_usage_summary_for_nick.return_value = UsageSummary(0, 0, 0, 0.0)
        plugin.db.get_channel_rank.return_value = UsageRank(rank=0, total=0)
        plugin.db.get_nick_rank.return_value = UsageRank(rank=0, total=0)

        # No admin capability needed — should still work
        mocker.patch("llm.plugin.ircdb.checkCapability", return_value=False)
        plugin.usage(mock_irc, mock_msg, [])

        mock_irc.reply.assert_called_once()
        mock_irc.error.assert_not_called()

    def test_usage_channel_zero_data_graceful(self, plugin_env):
        """GIVEN no usage data WHEN usage called in channel THEN shows zeros without rank."""
        from llm.persistence import UsageRank

        plugin, mock_irc, mock_msg = plugin_env
        plugin.db.get_usage_summary_for_channel.return_value = UsageSummary(0, 0, 0, 0.0)
        plugin.db.get_usage_summary_for_nick.return_value = UsageSummary(0, 0, 0, 0.0)
        plugin.db.get_channel_rank.return_value = UsageRank(rank=0, total=0)
        plugin.db.get_nick_rank.return_value = UsageRank(rank=0, total=0)

        plugin.usage(mock_irc, mock_msg, [])

        reply_text = mock_irc.reply.call_args[0][0]
        assert "#test this month: $0.0000" in reply_text
        assert "You: $0.0000" in reply_text
        # rank should not appear when rank=0
        assert "rank" not in reply_text
        # Context should show empty when no messages
        assert "Context: empty" in reply_text

    def test_usage_channel_shows_context_message_count(self, plugin_env):
        """GIVEN user with active context WHEN usage called THEN shows message count and expiry."""
        from llm.persistence import UsageRank

        plugin, mock_irc, mock_msg = plugin_env
        plugin.db.get_usage_summary_for_channel.return_value = UsageSummary(10, 500, 250, 0.01)
        plugin.db.get_usage_summary_for_nick.return_value = UsageSummary(5, 250, 125, 0.005)
        plugin.db.get_channel_rank.return_value = UsageRank(rank=1, total=3)
        plugin.db.get_nick_rank.return_value = UsageRank(rank=1, total=5)

        # Add some messages to the user's context
        plugin.context.add_message("!testnick", "#test", "user", "Hello")
        plugin.context.add_message("!testnick", "#test", "assistant", "Hi there")

        plugin.usage(mock_irc, mock_msg, [])

        reply_text = mock_irc.reply.call_args[0][0]
        assert "Context: 2/" in reply_text
        assert "msgs" in reply_text
        assert "expires in" in reply_text

    # -- Target nick mode --

    def test_usage_strips_irc_status_prefix_from_nick(self, plugin_env, mocker: MockerFixture):
        """GIVEN nick with @ prefix WHEN usage called THEN prefix stripped before lookup."""
        from llm.persistence import UsageRank

        plugin, mock_irc, mock_msg = plugin_env
        plugin.db.get_usage_summary_for_nick.return_value = UsageSummary(7, 800, 400, 0.01)
        plugin.db.get_nick_rank.return_value = UsageRank(rank=1, total=5)

        plugin.usage(mock_irc, mock_msg, ["@Larry"])

        # Should query for Larry's key, not "@Larry"
        assert plugin.db.get_usage_summary_for_nick.call_args[0][0] == "!Larry"
        assert "Larry" in mock_irc.reply.call_args[0][0]

    def test_usage_handles_nick_with_brackets(self, plugin_env, mocker: MockerFixture):
        """GIVEN nick with brackets WHEN usage called THEN raw arg parsed correctly."""
        from llm.persistence import UsageRank

        plugin, mock_irc, mock_msg = plugin_env
        plugin.db.get_usage_summary_for_nick.return_value = UsageSummary(3, 300, 150, 0.005)
        plugin.db.get_nick_rank.return_value = UsageRank(rank=1, total=4)

        plugin.usage(mock_irc, mock_msg, ["Rubin[F]"])

        # Should query DB with the full bracket nick
        assert plugin.db.get_usage_summary_for_nick.call_args[0][0] == "!Rubin[F]"
        assert "Rubin[F]" in mock_irc.reply.call_args[0][0]

    def test_usage_resolves_target_nick_to_account(self, plugin_env, mocker: MockerFixture):
        """GIVEN target nick with NickServ account WHEN usage called THEN queries by account."""
        from llm.persistence import UsageRank

        plugin, mock_irc, mock_msg = plugin_env
        # Target nick "OldNick" resolves to account "RealAccount"
        mock_irc.state.nickToAccount = mocker.MagicMock(return_value="RealAccount")
        plugin.db.get_usage_summary_for_nick.return_value = UsageSummary(5, 500, 250, 0.01)
        plugin.db.get_nick_rank.return_value = UsageRank(rank=2, total=6)

        plugin.usage(mock_irc, mock_msg, ["OldNick"])

        # DB should be queried with the account name
        assert plugin.db.get_usage_summary_for_nick.call_args[0][0] == "RealAccount"
        # But display should still show the original nick typed
        reply_text = mock_irc.reply.call_args[0][0]
        assert "OldNick" in reply_text

    def test_usage_with_nick_in_channel(self, plugin_env, mocker: MockerFixture):
        """GIVEN nick target in channel WHEN usage called THEN shows that nick's channel stats."""
        from llm.persistence import UsageRank

        plugin, mock_irc, mock_msg = plugin_env
        plugin.db.get_usage_summary_for_nick.return_value = UsageSummary(
            total_requests=7,
            total_prompt_tokens=800,
            total_completion_tokens=400,
            total_cost=0.0100,
        )
        plugin.db.get_nick_rank.return_value = UsageRank(rank=3, total=10)

        plugin.usage(mock_irc, mock_msg, ["othernick"])

        mock_irc.reply.assert_called_once()
        reply_text = mock_irc.reply.call_args[0][0]
        assert "othernick" in reply_text
        assert "in #test" in reply_text
        assert "7 requests" in reply_text
        assert "rank 3/10 users" in reply_text
        # Scoped to current channel
        plugin.db.get_usage_summary_for_nick.assert_called_once()
        call_kwargs = plugin.db.get_usage_summary_for_nick.call_args
        assert call_kwargs[0][0] == "!othernick"
        assert call_kwargs[1]["channel"] == "#test"

    def test_usage_with_nick_via_pm(self, plugin_env, mocker: MockerFixture):
        """GIVEN nick target via PM WHEN usage called THEN shows that nick's global stats."""
        from llm.persistence import UsageRank

        plugin, mock_irc, mock_msg = plugin_env
        mock_msg.channel = None  # PM mode
        plugin.db.get_usage_summary_for_nick.return_value = UsageSummary(
            total_requests=20,
            total_prompt_tokens=2000,
            total_completion_tokens=1000,
            total_cost=0.0500,
        )
        plugin.db.get_nick_rank.return_value = UsageRank(rank=1, total=5)

        plugin.usage(mock_irc, mock_msg, ["othernick"])

        reply_text = mock_irc.reply.call_args[0][0]
        assert "othernick" in reply_text
        assert "in #" not in reply_text  # no channel scope
        assert "20 requests" in reply_text

    # -- Target channel mode --

    def test_usage_with_channel_target(self, plugin_env, mocker: MockerFixture):
        """GIVEN channel target WHEN usage called THEN shows that channel's stats."""
        from llm.persistence import UsageRank

        plugin, mock_irc, mock_msg = plugin_env
        plugin.db.get_usage_summary_for_channel.return_value = UsageSummary(
            total_requests=100,
            total_prompt_tokens=10000,
            total_completion_tokens=5000,
            total_cost=0.1234,
        )
        plugin.db.get_channel_rank.return_value = UsageRank(rank=2, total=8)

        mocker.patch("llm.plugin.ircutils.isChannel", return_value=True)
        plugin.usage(mock_irc, mock_msg, ["#other"])

        reply_text = mock_irc.reply.call_args[0][0]
        assert "#other this month:" in reply_text
        assert "100 requests" in reply_text
        assert "rank 2/8 channels" in reply_text
        plugin.db.get_usage_summary_for_channel.assert_called_once()
        assert plugin.db.get_usage_summary_for_channel.call_args[0][0] == "#other"


# ---------------------------------------------------------------------------
# remind
# ---------------------------------------------------------------------------


class TestRemindSetCommand:
    """Tests for the real LLM.remind method (set subcommand)."""

    def test_remind_schedules_reminder_on_success(self, plugin_env, mocker: MockerFixture):
        """GIVEN valid reminder WHEN remind called THEN reminder is scheduled and persisted."""
        plugin, mock_irc, mock_msg = plugin_env
        plugin.llm_service.parse_reminder.return_value = ReminderParseResult(
            action="schedule",
            seconds=1800,
            message="check the build",
            confirmation="Reminder set for 30 minutes from now.",
            note=None,
        )

        mock_add_event = mocker.patch("llm.plugin.schedule.addEvent")
        plugin.remind(mock_irc, mock_msg, ["in 30m check the build"])

        # Should arm the one agenda wakeup at the reminder's time
        mock_add_event.assert_called_once()
        assert mock_add_event.call_args.kwargs["name"] == "llm_agenda_wakeup"
        # Should persist to database
        plugin.db.save_reminder.assert_called_once()
        # Should reply with confirmation
        reply_text = mock_irc.reply.call_args[0][0]
        assert "Reminder set" in reply_text

    def test_remind_includes_note_in_reply(self, plugin_env, mocker: MockerFixture):
        """GIVEN reminder with timezone note WHEN remind called THEN reply includes note."""
        plugin, mock_irc, mock_msg = plugin_env
        plugin.llm_service.parse_reminder.return_value = ReminderParseResult(
            action="schedule",
            seconds=3600,
            message="meeting",
            confirmation="Reminder set for 1 hour from now.",
            note="Assuming UTC timezone",
        )

        mocker.patch("llm.plugin.schedule.addEvent")
        plugin.remind(mock_irc, mock_msg, ["in 1h meeting"])

        reply_text = mock_irc.reply.call_args[0][0]
        assert "Assuming UTC timezone" in reply_text

    def test_remind_rejects_too_short_duration(self, plugin_env, mocker: MockerFixture):
        """GIVEN duration < 10 seconds WHEN remind called THEN error is returned."""
        plugin, mock_irc, mock_msg = plugin_env
        plugin.llm_service.parse_reminder.return_value = ReminderParseResult(
            action="schedule",
            seconds=5,
            message="test",
            confirmation="ok",
        )

        plugin.remind(mock_irc, mock_msg, ["in 5s test"])

        mock_irc.error.assert_called_once()
        error_text = mock_irc.error.call_args[0][0]
        assert "10 seconds" in error_text

    def test_remind_accepts_the_same_date_next_year(self, plugin_env, mocker: MockerFixture):
        """GIVEN a reminder a year out, later in the day WHEN remind called THEN it is set."""
        plugin, mock_irc, mock_msg = plugin_env
        now = datetime(2026, 11, 26, 9, 0, tzinfo=UTC).timestamp()
        mocker.patch("llm.plugin.time.time", return_value=now)
        fire = datetime(2027, 11, 26, 23, 0, tzinfo=UTC).timestamp()
        plugin.llm_service.parse_reminder.return_value = ReminderParseResult(
            action="schedule",
            seconds=int(fire - now),
            message="test",
            confirmation="Reminder set for next year.",
        )
        mocker.patch("llm.plugin.schedule.addEvent")

        plugin.remind(mock_irc, mock_msg, ["next year at 11pm test"])

        mock_irc.error.assert_not_called()
        assert "Reminder set" in mock_irc.reply.call_args[0][0]

    def test_remind_rejects_more_than_a_year_out(self, plugin_env, mocker: MockerFixture):
        """GIVEN a reminder the day after the same date next year WHEN remind called THEN error."""
        plugin, mock_irc, mock_msg = plugin_env
        now = datetime(2026, 11, 26, 9, 0, tzinfo=UTC).timestamp()
        mocker.patch("llm.plugin.time.time", return_value=now)
        fire = datetime(2027, 11, 27, 0, 0, tzinfo=UTC).timestamp()
        plugin.llm_service.parse_reminder.return_value = ReminderParseResult(
            action="schedule",
            seconds=int(fire - now),
            message="test",
            confirmation="ok",
        )

        plugin.remind(mock_irc, mock_msg, ["in 367d test"])

        mock_irc.error.assert_called_once()
        assert "a year" in mock_irc.error.call_args[0][0]

    def test_remind_rejects_none_seconds(self, plugin_env, mocker: MockerFixture):
        """GIVEN parse result has seconds=None WHEN remind called THEN error is returned."""
        plugin, mock_irc, mock_msg = plugin_env
        plugin.llm_service.parse_reminder.return_value = ReminderParseResult(
            action="schedule",
            seconds=None,
            message="test",
            confirmation="ok",
        )

        plugin.remind(mock_irc, mock_msg, ["test"])

        reply_text = mock_irc.error.call_args[0][0]
        assert "could not determine" in reply_text.lower()

    def test_remind_handles_schedule_failure(self, plugin_env, mocker: MockerFixture):
        """GIVEN the reminder cannot be stored WHEN remind called THEN error is reported."""
        plugin, mock_irc, mock_msg = plugin_env
        plugin.llm_service.parse_reminder.return_value = ReminderParseResult(
            action="schedule",
            seconds=60,
            message="test",
            confirmation="ok",
        )

        plugin.db.save_reminder.side_effect = RuntimeError("database locked")
        plugin.remind(mock_irc, mock_msg, ["in 1m test"])

        mock_irc.error.assert_called_once()


# ---------------------------------------------------------------------------
# remind list
# ---------------------------------------------------------------------------


class TestRemindListCommand:
    """Tests for the real LLM.remind method (list subcommand)."""

    def test_remind_list_shows_pending_reminders(self, plugin_env):
        """GIVEN user has reminders WHEN remind list called THEN formatted list is shown."""
        plugin, mock_irc, mock_msg = plugin_env
        put_reminder(
            plugin,
            make_reminder_row(
                event_name="llm_remind_100_1",
                nick="testnick",
                channel="#test",
                message="check build",
            ),
        )
        put_reminder(
            plugin,
            make_reminder_row(
                event_name="llm_remind_100_2",
                nick="testnick",
                channel="#test",
                message="call Bob",
            ),
        )

        plugin.remind(mock_irc, mock_msg, ["list"])

        reply_text = mock_irc.reply.call_args[0][0]
        assert "#1:" in reply_text or "#2:" in reply_text
        assert "check build" in reply_text
        assert "call Bob" in reply_text

    def test_remind_list_shows_no_pending_message(self, plugin_env):
        """GIVEN user has no reminders WHEN remind list called THEN reports none."""
        plugin, mock_irc, mock_msg = plugin_env

        plugin.remind(mock_irc, mock_msg, ["list"])

        reply_text = mock_irc.reply.call_args[0][0]
        assert "no pending" in reply_text.lower()

    def test_remind_no_args_defaults_to_list(self, plugin_env):
        """GIVEN no arguments WHEN remind called THEN defaults to list."""
        plugin, mock_irc, mock_msg = plugin_env

        plugin.remind(mock_irc, mock_msg, [])

        reply_text = mock_irc.reply.call_args[0][0]
        assert "no pending" in reply_text.lower()

    def test_remind_list_only_shows_own_reminders(self, plugin_env):
        """GIVEN reminders from different users WHEN remind list called THEN only shows own."""
        plugin, mock_irc, mock_msg = plugin_env
        put_reminder(
            plugin,
            make_reminder_row(
                event_name="llm_remind_100_1",
                nick="testnick",
                channel="#test",
                message="my reminder",
            ),
        )
        put_reminder(
            plugin,
            make_reminder_row(
                event_name="llm_remind_100_2",
                nick="otheruser",
                channel="#test",
                message="not mine",
            ),
        )

        plugin.remind(mock_irc, mock_msg, ["list"])

        reply_text = mock_irc.reply.call_args[0][0]
        assert "my reminder" in reply_text
        assert "not mine" not in reply_text


# ---------------------------------------------------------------------------
# remind delete
# ---------------------------------------------------------------------------


class TestRemindDeleteCommand:
    """Tests for the real LLM.remind method (delete subcommand)."""

    def test_remind_delete_cancels_own_reminder(self, plugin_env, mocker: MockerFixture):
        """GIVEN user owns a reminder WHEN remind delete called THEN reminder is cancelled."""
        plugin, mock_irc, mock_msg = plugin_env
        event_name = "llm_remind_100_42"
        put_reminder(
            plugin,
            make_reminder_row(
                event_name=event_name,
                nick="testnick",
                channel="#test",
                message="my reminder",
            ),
        )

        plugin.remind(mock_irc, mock_msg, ["delete 42"])

        # Deleting the row is the cancel: nothing else holds the schedule.
        assert event_name not in reminder_names(plugin)
        plugin.db.delete_reminder.assert_called_once_with(event_name)
        # Should confirm
        reply_text = mock_irc.reply.call_args[0][0]
        assert "cancelled" in reply_text.lower()

    def test_remind_delete_rejects_nonexistent_reminder(self, plugin_env):
        """GIVEN no matching reminder WHEN remind delete called THEN error is reported."""
        plugin, mock_irc, mock_msg = plugin_env

        plugin.remind(mock_irc, mock_msg, ["delete 999"])

        mock_irc.error.assert_called_once()
        error_text = mock_irc.error.call_args[0][0]
        assert "no matching" in error_text.lower()

    def test_remind_delete_rejects_other_users_reminder(self, plugin_env):
        """GIVEN reminder owned by another user WHEN remind delete called THEN error."""
        plugin, mock_irc, mock_msg = plugin_env
        put_reminder(
            plugin,
            make_reminder_row(
                event_name="llm_remind_100_5",
                nick="otheruser",
                channel="#test",
                message="their reminder",
            ),
        )

        plugin.remind(mock_irc, mock_msg, ["delete 5"])

        mock_irc.error.assert_called_once()

    def test_remind_del_shorthand_works(self, plugin_env, mocker: MockerFixture):
        """GIVEN user owns a reminder WHEN remind del called THEN reminder is cancelled."""
        plugin, mock_irc, mock_msg = plugin_env
        event_name = "llm_remind_100_42"
        put_reminder(
            plugin,
            make_reminder_row(
                event_name=event_name,
                nick="testnick",
                channel="#test",
                message="my reminder",
            ),
        )

        plugin.remind(mock_irc, mock_msg, ["del 42"])

        assert event_name not in reminder_names(plugin)
        reply_text = mock_irc.reply.call_args[0][0]
        assert "cancelled" in reply_text.lower()

    def test_remind_delete_multiple_ids(self, plugin_env, mocker: MockerFixture):
        """GIVEN user owns multiple reminders WHEN remind delete with multiple IDs THEN all cancelled."""
        plugin, mock_irc, mock_msg = plugin_env
        put_reminder(
            plugin,
            make_reminder_row(
                event_name="llm_remind_100_1",
                nick="testnick",
                channel="#test",
                message="first",
            ),
        )
        put_reminder(
            plugin,
            make_reminder_row(
                event_name="llm_remind_100_2",
                nick="testnick",
                channel="#test",
                message="second",
            ),
        )

        plugin.remind(mock_irc, mock_msg, ["delete 1 2"])

        reply_text = mock_irc.reply.call_args[0][0]
        assert "2 reminders" in reply_text.lower()


# ---------------------------------------------------------------------------
# remind clear
# ---------------------------------------------------------------------------


class TestRemindClearCommand:
    """Tests for the real LLM.remind method (clear subcommand)."""

    def test_remind_clear_removes_all_own_reminders(self, plugin_env, mocker: MockerFixture):
        """GIVEN user has reminders WHEN remind clear called THEN all are removed."""
        plugin, mock_irc, mock_msg = plugin_env
        put_reminder(
            plugin,
            make_reminder_row(
                event_name="llm_remind_100_1",
                nick="testnick",
                channel="#test",
                message="first",
            ),
        )
        put_reminder(
            plugin,
            make_reminder_row(
                event_name="llm_remind_100_2",
                nick="testnick",
                channel="#test",
                message="second",
            ),
        )
        put_reminder(
            plugin,
            make_reminder_row(
                event_name="llm_remind_100_3",
                nick="otheruser",
                channel="#test",
                message="not mine",
            ),
        )

        plugin.remind(mock_irc, mock_msg, ["clear"])

        reply_text = mock_irc.reply.call_args[0][0]
        assert "2 reminders" in reply_text.lower()
        # Other user's reminder should remain
        assert "llm_remind_100_3" in reminder_names(plugin)

    def test_remind_clear_reports_no_reminders(self, plugin_env):
        """GIVEN user has no reminders WHEN remind clear called THEN reports none."""
        plugin, mock_irc, mock_msg = plugin_env

        plugin.remind(mock_irc, mock_msg, ["clear"])

        reply_text = mock_irc.reply.call_args[0][0]
        assert "no reminders" in reply_text.lower()


# ---------------------------------------------------------------------------
# remind: the caller's own scheduled LLM tasks
# ---------------------------------------------------------------------------


def _fake_task(mocker, event_name: str, prompt: str, creator: str = "testnick"):
    """A real ScheduledLlmTaskRow.

    Deliberately not a MagicMock: a mock answers to any attribute, so a typo
    in a field name the command reads would pass silently.
    """
    from llm.persistence import ScheduledLlmTaskRow

    return ScheduledLlmTaskRow(
        id=1,
        event_name=event_name,
        creator_nick=creator,
        account=creator.upper(),
        channel="#test",
        network="testnet",
        wire_msg="",
        prompt=prompt,
        fire_at=time.time() + 3600,
        created_at=time.time(),
        recurrence_seconds=None,
        recurrence_rrule=None,
        chain_position=1,
        watch_mode=False,
    )


class TestRemindUserScheduledTasks:
    """``@remind`` reaches the caller's own scheduled tasks, not just reminders.

    Before this, the three pending-task tools were hidden from the chat
    profile and ``@remind`` read only the reminders dict, so a user could
    create a scheduled task in plain language and had no way to remove it.
    """

    def test_list_includes_own_scheduled_tasks(self, plugin_env, mocker: MockerFixture):
        """GIVEN a scheduled task WHEN remind list THEN it appears with a [task] marker."""
        plugin, mock_irc, mock_msg = plugin_env
        plugin.llm_service.list_scheduled_llm_tasks.return_value = [
            _fake_task(mocker, "llm_task_abc123", "check my open PRs"),
        ]

        plugin.remind(mock_irc, mock_msg, ["list"])

        reply_text = mock_irc.reply.call_args[0][0]
        assert "#abc123:" in reply_text
        assert "check my open PRs" in reply_text
        assert "[task]" in reply_text
        # The lookup must be scoped to the caller, or list leaks other users'
        # tasks. Without this a hardcoded/empty owner passes every other case.
        plugin.llm_service.list_scheduled_llm_tasks.assert_called_once_with(
            creator_nick="testnick", account=None
        )

    def test_list_truncates_a_long_task_prompt(self, plugin_env, mocker: MockerFixture):
        """A task prompt over 40 characters shows its opening and '...'."""
        plugin, mock_irc, mock_msg = plugin_env
        prompt = "c" * 40 + "TAIL-NOT-SHOWN" + "d" * 46
        plugin.llm_service.list_scheduled_llm_tasks.return_value = [
            _fake_task(mocker, "llm_task_abc123", prompt),
        ]

        plugin.remind(mock_irc, mock_msg, ["list"])

        mock_irc.error.assert_not_called()
        reply_text = mock_irc.reply.call_args[0][0]
        assert f"#abc123: {'c' * 40}... [task]" in reply_text
        assert "TAIL" not in reply_text

    def test_identified_caller_forwards_the_account(self, plugin_env, mocker: MockerFixture):
        """GIVEN an identified caller WHEN remind list/del THEN the account is used.

        Scheduled tasks are account-owned, so the account is the half of the
        identity that decides ownership; every other test here runs
        unauthenticated.
        """
        plugin, mock_irc, mock_msg = plugin_env
        mock_irc.state.nickToAccount = mocker.MagicMock(return_value="TESTACC")
        plugin.llm_service.cancel_scheduled_llm_task.return_value = mocker.MagicMock(status="ok")

        plugin.remind(mock_irc, mock_msg, ["list"])
        plugin.llm_service.list_scheduled_llm_tasks.assert_called_once_with(
            creator_nick="testnick", account="TESTACC"
        )

        plugin.remind(mock_irc, mock_msg, ["del abc123"])
        assert plugin.llm_service.cancel_scheduled_llm_task.call_args.kwargs["account"] == "TESTACC"

    def test_list_shows_reminders_and_tasks_together(self, plugin_env, mocker: MockerFixture):
        """GIVEN both kinds WHEN remind list THEN both are listed in one reply."""
        plugin, mock_irc, mock_msg = plugin_env
        put_reminder(
            plugin,
            make_reminder_row(
                event_name="llm_remind_100_1",
                nick="testnick",
                channel="#test",
                message="check build",
            ),
        )
        plugin.llm_service.list_scheduled_llm_tasks.return_value = [
            _fake_task(mocker, "llm_task_deadbeef", "summarise the news"),
        ]

        plugin.remind(mock_irc, mock_msg, ["list"])

        reply_text = mock_irc.reply.call_args[0][0]
        assert "check build" in reply_text
        assert "summarise the news" in reply_text

    def test_delete_cancels_task_by_bare_id(self, plugin_env, mocker: MockerFixture):
        """GIVEN the id shown by list WHEN remind del THEN the task is cancelled."""
        plugin, mock_irc, mock_msg = plugin_env
        plugin.llm_service.cancel_scheduled_llm_task.return_value = mocker.MagicMock(status="ok")

        plugin.remind(mock_irc, mock_msg, ["del abc123"])

        plugin.llm_service.cancel_scheduled_llm_task.assert_called_once()
        kwargs = plugin.llm_service.cancel_scheduled_llm_task.call_args.kwargs
        assert kwargs["event_name"] == "llm_task_abc123"
        assert kwargs["creator_nick"] == "testnick"
        assert "1 scheduled task" in mock_irc.reply.call_args[0][0]

    def test_delete_accepts_full_event_name(self, plugin_env, mocker: MockerFixture):
        """GIVEN the full llm_task_ name WHEN remind del THEN it is not double-prefixed."""
        plugin, mock_irc, mock_msg = plugin_env
        plugin.llm_service.cancel_scheduled_llm_task.return_value = mocker.MagicMock(status="ok")

        plugin.remind(mock_irc, mock_msg, ["del llm_task_abc123"])

        kwargs = plugin.llm_service.cancel_scheduled_llm_task.call_args.kwargs
        assert kwargs["event_name"] == "llm_task_abc123"

    def test_delete_reports_someone_elses_task_as_no_match(self, plugin_env, mocker: MockerFixture):
        """GIVEN the service refuses on ownership WHEN remind del THEN the user gets an error."""
        plugin, mock_irc, mock_msg = plugin_env
        plugin.llm_service.cancel_scheduled_llm_task.return_value = mocker.MagicMock(
            status="error", message="belongs to someone else"
        )

        plugin.remind(mock_irc, mock_msg, ["del abc123"])

        mock_irc.error.assert_called_once()
        assert "no matching" in mock_irc.error.call_args[0][0].lower()

    def test_delete_mixed_reminder_and_task(self, plugin_env, mocker: MockerFixture):
        """GIVEN one of each WHEN remind del with both ids THEN both are cancelled."""
        plugin, mock_irc, mock_msg = plugin_env
        put_reminder(
            plugin,
            make_reminder_row(
                event_name="llm_remind_100_7",
                nick="testnick",
                channel="#test",
                message="mine",
            ),
        )
        plugin.llm_service.cancel_scheduled_llm_task.return_value = mocker.MagicMock(status="ok")

        plugin.remind(mock_irc, mock_msg, ["del 7 abc123"])

        reply_text = mock_irc.reply.call_args[0][0]
        assert "1 reminder and 1 scheduled task" in reply_text

    def test_clear_also_cancels_scheduled_tasks(self, plugin_env, mocker: MockerFixture):
        """GIVEN a reminder and two tasks WHEN remind clear THEN all three go."""
        plugin, mock_irc, mock_msg = plugin_env
        put_reminder(
            plugin,
            make_reminder_row(
                event_name="llm_remind_100_1",
                nick="testnick",
                channel="#test",
                message="mine",
            ),
        )
        plugin.llm_service.list_scheduled_llm_tasks.return_value = [
            _fake_task(mocker, "llm_task_aaa", "one"),
            _fake_task(mocker, "llm_task_bbb", "two"),
        ]
        plugin.llm_service.cancel_scheduled_llm_task.return_value = mocker.MagicMock(status="ok")

        plugin.remind(mock_irc, mock_msg, ["clear"])

        assert plugin.llm_service.cancel_scheduled_llm_task.call_count == 2
        cancelled = {
            c.kwargs["event_name"]
            for c in plugin.llm_service.cancel_scheduled_llm_task.call_args_list
        }
        assert cancelled == {"llm_task_aaa", "llm_task_bbb"}
        assert "1 reminder and 2 scheduled tasks" in mock_irc.reply.call_args[0][0]

    def test_remind_requires_llm_ask(self, plugin_env, mocker: MockerFixture):
        """GIVEN a caller without llm.ask WHEN remind clear THEN nothing is cancelled.

        `@remind` reaches persisted, account-owned rows, so it is gated like
        `@ask`, `@code` and `@forget`. Locks the gate in: drop the
        checkCapability converter and this goes red.
        """
        plugin, mock_irc, mock_msg = plugin_env
        put_reminder(
            plugin,
            make_reminder_row(
                event_name="llm_remind_100_1",
                nick="testnick",
                channel="#test",
                message="mine",
            ),
        )
        mocker.patch("llm.plugin.ircdb.checkCapability", return_value=False)

        plugin.remind(mock_irc, mock_msg, ["clear"])

        assert "llm_remind_100_1" in reminder_names(plugin)
        plugin.db.delete_reminder.assert_not_called()
        plugin.llm_service.cancel_scheduled_llm_task.assert_not_called()

    def test_clear_reports_nothing_when_every_cancel_fails(self, plugin_env, mocker: MockerFixture):
        """GIVEN tasks that vanish mid-clear THEN the bot does not claim success.

        The listed tasks can fire between the snapshot and the cancel loop, in
        which case the service refuses every one and nothing is cleared.
        """
        plugin, mock_irc, mock_msg = plugin_env
        plugin.llm_service.list_scheduled_llm_tasks.return_value = [
            _fake_task(mocker, "llm_task_aaa", "one"),
        ]
        plugin.llm_service.cancel_scheduled_llm_task.return_value = mocker.MagicMock(
            status="error", message="No scheduled task with id llm_task_aaa."
        )

        plugin.remind(mock_irc, mock_msg, ["clear"])

        reply_text = mock_irc.reply.call_args[0][0]
        assert "Cleared ." not in reply_text
        assert "nothing left to clear" in reply_text.lower()

    def test_clear_counts_only_tasks_the_service_cancelled(self, plugin_env, mocker: MockerFixture):
        """GIVEN one cancel fails WHEN remind clear THEN the count reflects reality."""
        plugin, mock_irc, mock_msg = plugin_env
        plugin.llm_service.list_scheduled_llm_tasks.return_value = [
            _fake_task(mocker, "llm_task_aaa", "one"),
            _fake_task(mocker, "llm_task_bbb", "two"),
        ]
        plugin.llm_service.cancel_scheduled_llm_task.side_effect = [
            mocker.MagicMock(status="ok"),
            mocker.MagicMock(status="error", message="gone"),
        ]

        plugin.remind(mock_irc, mock_msg, ["clear"])

        assert "1 scheduled task" in mock_irc.reply.call_args[0][0]


# ---------------------------------------------------------------------------


class TestRemindAdminCommand:
    """Tests for the owner-only ``remind admin`` subcommand."""

    def _seed(self, plugin) -> None:
        put_reminder(
            plugin,
            make_reminder_row(
                event_name="llm_remind_aaaa_a1",
                nick="targetnick",
                channel="#test",
                message="target one",
            ),
        )
        put_reminder(
            plugin,
            make_reminder_row(
                event_name="llm_remind_aaaa_a2",
                nick="targetnick",
                channel="#test",
                message="target two",
                account="TargetAccount",
            ),
        )
        put_reminder(
            plugin,
            make_reminder_row(
                event_name="llm_remind_aaaa_a3",
                nick="someoneelse",
                channel="#test",
                message="not target",
            ),
        )

    def test_admin_requires_owner(self, plugin_env, mocker: MockerFixture):
        """Non-owner invoking remind admin gets an error and no state changes."""
        plugin, mock_irc, mock_msg = plugin_env
        self._seed(plugin)
        # Holds llm.ask (so the command's own capability gate passes) but not
        # owner — otherwise the wrap-level gate denies first and this stops
        # testing the admin check.
        mocker.patch(
            "llm.plugin.ircdb.checkCapability",
            side_effect=lambda prefix, cap, **kw: cap == "llm.ask",
        )

        plugin.remind(mock_irc, mock_msg, ["admin clear targetnick"])

        mock_irc.error.assert_called_once()
        assert "owner" in mock_irc.error.call_args[0][0].lower()
        assert "llm_remind_aaaa_a1" in reminder_names(plugin)
        assert "llm_remind_aaaa_a2" in reminder_names(plugin)

    def test_admin_list_shows_target_reminders(self, plugin_env, mocker: MockerFixture):
        """Owner running remind admin list <nick> sees that user's reminders."""
        plugin, mock_irc, mock_msg = plugin_env
        self._seed(plugin)
        mocker.patch("llm.plugin.ircdb.checkCapability", return_value=True)
        mocker.patch.object(plugin.db, "load_scheduled_llm_tasks_for_target", return_value=[])

        plugin.remind(mock_irc, mock_msg, ["admin list targetnick"])

        reply_text = mock_irc.reply.call_args[0][0]
        assert "target one" in reply_text
        assert "target two" in reply_text
        assert "not target" not in reply_text

    def test_admin_list_matches_account(self, plugin_env, mocker: MockerFixture):
        """Account name resolves the same rows as the nick."""
        plugin, mock_irc, mock_msg = plugin_env
        self._seed(plugin)
        mocker.patch("llm.plugin.ircdb.checkCapability", return_value=True)
        mocker.patch.object(plugin.db, "load_scheduled_llm_tasks_for_target", return_value=[])

        plugin.remind(mock_irc, mock_msg, ["admin list targetaccount"])

        reply_text = mock_irc.reply.call_args[0][0]
        assert "target two" in reply_text

    def test_admin_list_includes_scheduled_tasks(self, plugin_env, mocker: MockerFixture):
        """Owner list shows scheduled_llm_tasks alongside reminders."""
        plugin, mock_irc, mock_msg = plugin_env
        mocker.patch("llm.plugin.ircdb.checkCapability", return_value=True)
        fake_task = mocker.MagicMock(
            event_name="llm_task_abc",
            prompt="be annoying every 20s",
            creator_nick="targetnick",
            account=None,
        )
        mocker.patch.object(
            plugin.db, "load_scheduled_llm_tasks_for_target", return_value=[fake_task]
        )

        plugin.remind(mock_irc, mock_msg, ["admin list targetnick"])

        reply_text = mock_irc.reply.call_args[0][0]
        assert "task:llm_task_abc" in reply_text
        assert "be annoying" in reply_text

    def test_admin_list_truncates_a_long_task_prompt(self, plugin_env, mocker: MockerFixture):
        """A task prompt over 40 characters shows its opening and '...'."""
        plugin, mock_irc, mock_msg = plugin_env
        mocker.patch("llm.plugin.ircdb.checkCapability", return_value=True)
        prompt = "a" * 40 + "TAIL-NOT-SHOWN-" + "b" * 5
        fake_task = mocker.MagicMock(
            event_name="llm_task_abc", prompt=prompt, creator_nick="targetnick", account=None
        )
        mocker.patch.object(
            plugin.db, "load_scheduled_llm_tasks_for_target", return_value=[fake_task]
        )

        plugin.remind(mock_irc, mock_msg, ["admin list targetnick"])

        mock_irc.error.assert_not_called()
        reply_text = mock_irc.reply.call_args[0][0]
        assert f"task:llm_task_abc: {'a' * 40}..." in reply_text
        assert "TAIL" not in reply_text

    def test_admin_clear_removes_only_target_reminders(self, plugin_env, mocker: MockerFixture):
        """Clearing for a target leaves other users' reminders intact."""
        plugin, mock_irc, mock_msg = plugin_env
        self._seed(plugin)
        mocker.patch("llm.plugin.ircdb.checkCapability", return_value=True)
        mocker.patch.object(plugin.db, "load_scheduled_llm_tasks_for_target", return_value=[])

        plugin.remind(mock_irc, mock_msg, ["admin clear targetnick"])

        assert "llm_remind_aaaa_a1" not in reminder_names(plugin)
        assert "llm_remind_aaaa_a2" not in reminder_names(plugin)
        assert "llm_remind_aaaa_a3" in reminder_names(plugin)

    def test_admin_clear_cancels_scheduled_tasks_too(self, plugin_env, mocker: MockerFixture):
        """admin clear nukes scheduled_llm_tasks rows alongside reminders."""
        plugin, mock_irc, mock_msg = plugin_env
        mocker.patch("llm.plugin.ircdb.checkCapability", return_value=True)
        fake_task = mocker.MagicMock(event_name="llm_task_xyz", account=None)
        mocker.patch.object(
            plugin.db, "load_scheduled_llm_tasks_for_target", return_value=[fake_task]
        )
        delete_mock = mocker.patch.object(plugin.db, "delete_scheduled_llm_task")

        plugin.remind(mock_irc, mock_msg, ["admin clear fc42"])

        delete_mock.assert_called_once_with("llm_task_xyz")
        reply_text = mock_irc.reply.call_args[0][0]
        assert "1 entry" in reply_text

    def test_admin_del_removes_specific_reminder(self, plugin_env, mocker: MockerFixture):
        """Owner deletes one reminder of a target user by ID."""
        plugin, mock_irc, mock_msg = plugin_env
        self._seed(plugin)
        mocker.patch("llm.plugin.ircdb.checkCapability", return_value=True)
        mocker.patch.object(plugin.db, "get_scheduled_llm_task", return_value=None)

        plugin.remind(mock_irc, mock_msg, ["admin del targetnick a1"])

        assert "llm_remind_aaaa_a1" not in reminder_names(plugin)
        assert "llm_remind_aaaa_a2" in reminder_names(plugin)
        assert "llm_remind_aaaa_a3" in reminder_names(plugin)
        mock_irc.error.assert_not_called()
        mock_irc.reply.assert_called_once_with(
            "Cancelled 1 entry for targetnick.", prefixNick=False
        )

    def test_admin_unknown_action_is_a_usage_error_and_clears_nothing(
        self, plugin_env, mocker: MockerFixture
    ):
        """Only 'clear' wipes a user's rows: an owner's typo must not."""
        plugin, mock_irc, mock_msg = plugin_env
        self._seed(plugin)
        mocker.patch("llm.plugin.ircdb.checkCapability", return_value=True)
        fake_task = mocker.MagicMock(event_name="llm_task_xyz", account=None)
        mocker.patch.object(
            plugin.db, "load_scheduled_llm_tasks_for_target", return_value=[fake_task]
        )
        delete_task = mocker.patch.object(plugin.db, "delete_scheduled_llm_task")

        plugin.remind(mock_irc, mock_msg, ["admin show targetnick"])

        mock_irc.error.assert_called_once()
        assert "usage" in mock_irc.error.call_args[0][0].lower()
        assert {"llm_remind_aaaa_a1", "llm_remind_aaaa_a2", "llm_remind_aaaa_a3"} <= reminder_names(
            plugin
        )
        delete_task.assert_not_called()

    def test_admin_del_scheduled_task_by_event_name(self, plugin_env, mocker: MockerFixture):
        """Owner deletes a scheduled_llm_task by full event_name."""
        plugin, mock_irc, mock_msg = plugin_env
        mocker.patch("llm.plugin.ircdb.checkCapability", return_value=True)
        fake_row = mocker.MagicMock(creator_nick="fc42", account=None)
        mocker.patch.object(plugin.db, "get_scheduled_llm_task", return_value=fake_row)
        delete_mock = mocker.patch.object(plugin.db, "delete_scheduled_llm_task")

        plugin.remind(mock_irc, mock_msg, ["admin del fc42 llm_task_abc"])

        delete_mock.assert_called_once_with("llm_task_abc")

    def test_admin_del_unknown_id_errors(self, plugin_env, mocker: MockerFixture):
        """Unknown ID produces an error and leaves reminders untouched."""
        plugin, mock_irc, mock_msg = plugin_env
        self._seed(plugin)
        mocker.patch("llm.plugin.ircdb.checkCapability", return_value=True)
        mocker.patch.object(plugin.db, "get_scheduled_llm_task", return_value=None)

        plugin.remind(mock_irc, mock_msg, ["admin del targetnick zzzz"])

        mock_irc.error.assert_called_once()
        assert "llm_remind_aaaa_a1" in reminder_names(plugin)

    def test_admin_usage_error_when_args_missing(self, plugin_env, mocker: MockerFixture):
        """Bare ``remind admin`` returns a usage error."""
        plugin, mock_irc, mock_msg = plugin_env
        mocker.patch("llm.plugin.ircdb.checkCapability", return_value=True)

        plugin.remind(mock_irc, mock_msg, ["admin"])

        mock_irc.error.assert_called_once()
        assert "usage" in mock_irc.error.call_args[0][0].lower()


# ---------------------------------------------------------------------------
# Account-based identity
# ---------------------------------------------------------------------------


class TestAccountBasedIdentity:
    """Tests for NickServ account-based identity resolution across commands."""

    @pytest.fixture
    def account_env(self, plugin_env, mocker: MockerFixture):
        """Extend plugin_env so the calling user has a NickServ account."""
        plugin, mock_irc, mock_msg = plugin_env
        mock_irc.state.nickToAccount = mocker.MagicMock(return_value="MyAccount")
        return plugin, mock_irc, mock_msg

    # -- Usage logging under account --

    def test_ask_logs_usage_under_account(self, account_env, mocker: MockerFixture):
        """GIVEN user with NickServ account WHEN ask completes THEN usage logged under account."""
        plugin, mock_irc, mock_msg = account_env
        plugin.llm_service.detect_images.return_value = []
        plugin.llm_service.assistant_completion.return_value = assistant_result(
            content="ok",
            prompt_tokens=10,
            completion_tokens=5,
            cost=0.001,
            model="gpt-4",
        )

        plugin.ask(mock_irc, mock_msg, ["hello"])

        plugin.db.log_usage.assert_called_once_with(
            "MyAccount",
            "#test",
            "ask",
            "gpt-4",
            10,
            5,
            0.001,
            prompt="hello",
            status="success",
            error_detail="",
        )

    # -- Context storage under account --

    def test_ask_stores_context_under_account(self, account_env, mocker: MockerFixture):
        """GIVEN user with NickServ account WHEN ask completes THEN context stored under account."""
        plugin, mock_irc, mock_msg = account_env
        plugin.llm_service.detect_images.return_value = []
        plugin.llm_service.assistant_completion.return_value = assistant_result(
            content="response",
            prompt_tokens=10,
            completion_tokens=5,
            cost=0.001,
            model="gpt-4",
        )

        plugin.ask(mock_irc, mock_msg, ["hello"])

        # Context keyed by account, not nick
        messages = plugin.context.get_messages("MyAccount", "#test")
        assert len(messages) == 2
        assert messages[0]["role"] == "user"
        assert messages[1]["role"] == "assistant"

        # No context under the raw nick
        assert len(plugin.context.get_messages("testnick", "#test")) == 0

    # -- Usage query resolves calling user to account --

    def test_usage_channel_resolves_caller_to_account(self, account_env, mocker: MockerFixture):
        """GIVEN user with account WHEN usage called in channel THEN queries by account."""
        from llm.persistence import UsageRank

        plugin, mock_irc, mock_msg = account_env
        plugin.db.get_usage_summary_for_channel.return_value = UsageSummary(10, 1000, 500, 0.01)
        plugin.db.get_usage_summary_for_nick.return_value = UsageSummary(5, 500, 250, 0.005)
        plugin.db.get_channel_rank.return_value = UsageRank(rank=1, total=3)
        plugin.db.get_nick_rank.return_value = UsageRank(rank=1, total=5)

        plugin.usage(mock_irc, mock_msg, [])

        # Personal stats should query by account name
        plugin.db.get_usage_summary_for_nick.assert_called_once()
        assert plugin.db.get_usage_summary_for_nick.call_args[0][0] == "MyAccount"

    # -- Fallback when no account --

    def test_ask_falls_back_to_nick_on_keyerror(self, plugin_env, mocker: MockerFixture):
        """GIVEN nickToAccount raises KeyError WHEN ask completes THEN usage logged under nick."""
        plugin, mock_irc, mock_msg = plugin_env
        mock_irc.state.nickToAccount = mocker.MagicMock(side_effect=KeyError("unknown"))
        plugin.llm_service.detect_images.return_value = []
        plugin.llm_service.assistant_completion.return_value = assistant_result(
            content="ok",
            prompt_tokens=10,
            completion_tokens=5,
            cost=0.001,
            model="gpt-4",
        )

        plugin.ask(mock_irc, mock_msg, ["hello"])

        plugin.db.log_usage.assert_called_once_with(
            "!testnick",
            "#test",
            "ask",
            "gpt-4",
            10,
            5,
            0.001,
            prompt="hello",
            status="success",
            error_detail="",
        )

    def test_forget_clears_context_under_account(self, account_env):
        """GIVEN user with account has context WHEN forget called THEN account context cleared."""
        plugin, mock_irc, mock_msg = account_env

        # Pre-populate context under account name
        plugin.context.add_message("MyAccount", "#test", "user", "hi")
        plugin.context.add_message("MyAccount", "#test", "assistant", "hello")

        plugin.forget(mock_irc, mock_msg, [])

        reply_text = mock_irc.reply.call_args[0][0]
        assert "cleared" in reply_text.lower() or "fresh" in reply_text.lower()
        assert len(plugin.context.get_messages("MyAccount", "#test")) == 0

    # -- Nick squatter on an account's name --

    @pytest.mark.parametrize("channel", ["#test", None], ids=["channel", "pm"])
    def test_squatter_and_account_keep_separate_context(self, plugin_env, channel):
        """GIVEN account alice and an unauthenticated "alice", in a channel or a PM
        WHEN the account's turn is stored
        THEN the squatter's history is empty and the account's is not."""
        plugin, mock_irc, _ = plugin_env
        owner = Caller(Identity("alice", "alice"), channel)
        squatter = Caller(Identity("alice", None), channel)
        result = AssistantResult(content="ok", spend=Spend.ZERO, model="m")

        plugin._store_context_and_log_usage(owner, "ask", "my secret", "ok", result, mock_irc)

        assert len(plugin._gather_history(owner)[0]) == 2
        assert plugin._gather_history(squatter)[0] == []

    def test_channel_buffer_labels_lines_with_the_nick(self, plugin_env):
        """GIVEN an unauthenticated caller WHEN their turn is stored
        THEN the shared buffer shows their nick, and their own lines are
        excluded from their channel history."""
        plugin, mock_irc, _ = plugin_env
        caller = Caller(Identity("alice", None), "#test")
        result = AssistantResult(content="ok", spend=Spend.ZERO, model="m")

        plugin._store_context_and_log_usage(caller, "ask", "hello", "ok", result, mock_irc)

        speakers = [m["nick"] for m in plugin.context.get_channel_messages("#test")]
        assert "alice" in speakers
        assert "!alice" not in speakers
        assert all(m["nick"] != "alice" for m in plugin._gather_history(caller)[1])

    def test_squatter_has_its_own_rate_limit_bucket(self, plugin_env, mocker: MockerFixture):
        """GIVEN account testnick's ask bucket is full
        WHEN an unauthenticated "testnick" asks
        THEN the squatter isn't rate limited by the account's bucket."""
        plugin, mock_irc, mock_msg = plugin_env
        mock_irc.state.nickToAccount.return_value = None
        plugin.registryValue = mocker.MagicMock(
            side_effect=make_registry_side_effect(
                {
                    "askUnregRateLimitCount": 2,
                    "askUnregRateLimitWindow": 60,
                }
            )
        )
        now = time.time()
        for _ in range(3):
            plugin._record_rate_limit_hit("ask", Identity("testnick", "testnick").key, now - 1)
        mocker.patch(
            "llm.plugin.ircdb.checkCapability",
            side_effect=lambda prefix, cap: cap.startswith("llm."),
        )

        pf = plugin._run_preflight(mock_irc, mock_msg, "hello", "ask", require_account=False)

        assert not pf.blocked
        assert pf.caller.identity.key == "!testnick"

    def test_squatter_does_not_inherit_sticky_roleplay(self, plugin_env):
        """GIVEN account alice turned on sticky @rp WHEN an unauthenticated
        "alice" talks in the same channel THEN no roleplay session is live."""
        plugin, _, _ = plugin_env
        owner = PreflightResult(False, Caller(Identity("alice", "alice"), "#test"))
        squatter = PreflightResult(False, Caller(Identity("alice", None), "#test"))

        plugin._roleplay_sticky_set(owner, True)

        assert plugin._roleplay_sticky_active(owner) is True
        assert plugin._roleplay_sticky_active(squatter) is False

    def test_usage_for_logged_out_nick_reads_its_own_key(self, plugin_env):
        """GIVEN "alice" is logged out WHEN @usage alice
        THEN the squatter's key is queried and the reply says "alice"."""
        plugin, mock_irc, mock_msg = plugin_env
        mock_irc.state.nickToAccount.return_value = None
        plugin.db.get_usage_summary_for_nick.return_value = UsageSummary(1, 10, 5, 0.01)
        plugin.db.get_nick_rank.return_value = UsageRank(rank=1, total=1)

        plugin.usage(mock_irc, mock_msg, ["alice"])

        assert plugin.db.get_usage_summary_for_nick.call_args[0][0] == "!alice"
        reply = mock_irc.reply.call_args[0][0]
        assert reply.startswith("alice")
        assert "!alice" not in reply

    def test_usage_for_unseen_nick_reads_it_as_an_account(self, plugin_env):
        """GIVEN the bot hasn't seen "alice" (offline) WHEN @usage alice
        THEN the name is taken as an account."""
        plugin, mock_irc, mock_msg = plugin_env
        mock_irc.state.nickToAccount.side_effect = KeyError("alice")
        plugin.db.get_usage_summary_for_nick.return_value = UsageSummary(1, 10, 5, 0.01)
        plugin.db.get_nick_rank.return_value = UsageRank(rank=1, total=1)

        plugin.usage(mock_irc, mock_msg, ["alice"])

        assert plugin.db.get_usage_summary_for_nick.call_args[0][0] == "alice"


# ---------------------------------------------------------------------------
# Additional coverage: edge cases for usage, remind, code
# ---------------------------------------------------------------------------


class TestUsageEdgeCases:
    """Additional edge-case tests for usage command flows."""

    def test_usage_for_nick_with_zero_rank(self, plugin_env, mocker: MockerFixture):
        """GIVEN nick target with no usage WHEN usage called THEN rank is omitted."""
        from llm.persistence import UsageRank

        plugin, mock_irc, mock_msg = plugin_env
        plugin.db.get_usage_summary_for_nick.return_value = UsageSummary(0, 0, 0, 0.0)
        plugin.db.get_nick_rank.return_value = UsageRank(rank=0, total=5)

        plugin.usage(mock_irc, mock_msg, ["somenick"])

        reply_text = mock_irc.reply.call_args[0][0]
        assert "somenick" in reply_text
        assert "rank" not in reply_text


class TestRemindEdgeCases:
    """Additional edge-case tests for remind command."""

    def test_remind_uses_input_text_when_no_message(self, plugin_env, mocker: MockerFixture):
        """GIVEN parse result with no message WHEN remind called THEN uses original text."""
        plugin, mock_irc, mock_msg = plugin_env
        plugin.llm_service.parse_reminder.return_value = ReminderParseResult(
            action="schedule",
            seconds=60,
            message=None,  # No message extracted
            confirmation="Reminder set for 1 minute.",
        )

        mocker.patch("llm.plugin.schedule.addEvent")
        plugin.remind(mock_irc, mock_msg, ["in 1m something"])

        # The save_reminder call should use the original text as fallback
        save_call = plugin.db.save_reminder.call_args
        assert save_call[0][3] == "in 1m something"  # message arg = original text


class TestResolveTier:
    """Tests for _resolve_tier user classification."""

    @pytest.mark.parametrize(
        ("granted_caps", "account", "expected"),
        [
            # Capabilities are checked most-to-least privileged and short-circuit
            # before the account lookup, so account is irrelevant for cap-based tiers.
            ({"owner"}, None, "owner"),
            ({"admin", "trusted"}, None, "admin"),  # admin implies trusted
            ({"trusted"}, None, "trusted"),
            (set(), "some_account", "registered"),  # identified, no caps
            (set(), None, "unregistered"),  # unidentified, no caps
        ],
    )
    def test_resolve_tier(self, plugin_env, mocker: MockerFixture, granted_caps, account, expected):
        """GIVEN a user's capabilities/account WHEN _resolve_tier THEN the
        most-privileged matching tier is returned."""
        plugin, mock_irc, mock_msg = plugin_env
        mock_irc.state.nickToAccount.return_value = account
        mocker.patch(
            "llm.plugin.ircdb.checkCapability",
            side_effect=lambda prefix, cap: cap in granted_caps,
        )
        assert plugin._resolve_tier(mock_irc, mock_msg) == expected


class TestRateLimitIntegration:
    """Test that commands respect per-command, per-tier rate limits."""

    def test_draw_rate_limited_when_enforced(self, plugin_env, mocker: MockerFixture):
        """GIVEN rate limit exceeded and enforced WHEN draw called THEN blocked."""
        plugin, mock_irc, mock_msg = plugin_env
        mock_irc.state.nickToAccount.return_value = "test_account"

        # Override to enforce rate limits with low threshold
        plugin.registryValue = mocker.MagicMock(
            side_effect=lambda key, *a: {
                "drawRateLimitCount": 2,
                "drawRateLimitWindow": 60,
            }.get(key, "")
        )

        # Fill the bucket
        now = time.time()
        plugin._record_rate_limit_hit("draw", "test_account", now - 5)
        plugin._record_rate_limit_hit("draw", "test_account", now - 2)

        plugin.draw(mock_irc, mock_msg, ["test prompt"])

        mock_irc.error.assert_called_once()
        assert "Rate limit" in mock_irc.error.call_args[0][0]
        plugin.llm_service.assistant_completion.assert_not_called()

    def test_owner_exempt_from_rate_limits(self, plugin_env, mocker: MockerFixture):
        """GIVEN owner user over limit WHEN draw called THEN not blocked."""
        plugin, mock_irc, mock_msg = plugin_env
        mock_irc.state.nickToAccount.return_value = "owner_account"
        plugin.llm_service.assistant_completion.side_effect = None
        plugin.llm_service.assistant_completion.return_value = AssistantResult(
            content="Here is your image: http://img.example/gen.png",
            grounding_used=False,
            spend=Spend(prompt_tokens=5, completion_tokens=0, cost=0.02),
            model="dall-e-3",
        )

        plugin.registryValue = mocker.MagicMock(
            side_effect=make_registry_side_effect(
                {
                    "drawRateLimitCount": 1,
                    "drawRateLimitWindow": 60,
                }
            )
        )
        # Fill bucket way past limit
        now = time.time()
        for _ in range(10):
            plugin._record_rate_limit_hit("draw", "owner_account", now - 1)

        # Mock: user is owner
        mocker.patch(
            "llm.plugin.ircdb.checkCapability",
            side_effect=lambda prefix, cap: True,  # owner has all caps
        )
        plugin.draw(mock_irc, mock_msg, ["test prompt"])

        mock_irc.error.assert_not_called()
        plugin.llm_service.assistant_completion.assert_called_once()

    def test_trusted_gets_relaxed_limits(self, plugin_env, mocker: MockerFixture):
        """GIVEN trusted user within trusted limit but over registered limit WHEN draw called THEN allowed."""
        plugin, mock_irc, mock_msg = plugin_env
        mock_irc.state.nickToAccount.return_value = "trusted_account"
        plugin.llm_service.assistant_completion.side_effect = None
        plugin.llm_service.assistant_completion.return_value = AssistantResult(
            content="Here is your image: http://img.example/gen.png",
            grounding_used=False,
            spend=Spend(prompt_tokens=5, completion_tokens=0, cost=0.02),
            model="dall-e-3",
        )

        plugin.registryValue = mocker.MagicMock(
            side_effect=make_registry_side_effect(
                {
                    "drawRateLimitCount": 2,  # registered: 2
                    "drawRateLimitWindow": 60,
                    "drawTrustedRateLimitCount": 10,  # trusted: 10
                    "drawTrustedRateLimitWindow": 60,
                }
            )
        )
        # 5 hits — over registered limit (2), under trusted limit (10)
        now = time.time()
        for _ in range(5):
            plugin._record_rate_limit_hit("draw", "trusted_account", now - 1)

        mocker.patch(
            "llm.plugin.ircdb.checkCapability",
            side_effect=lambda prefix, cap: cap == "trusted" or cap.startswith("llm."),
        )
        plugin.draw(mock_irc, mock_msg, ["test prompt"])

        mock_irc.error.assert_not_called()
        plugin.llm_service.assistant_completion.assert_called_once()

    def test_ask_rate_limited_for_unregistered(self, plugin_env, mocker: MockerFixture):
        """GIVEN unregistered user over unreg limit WHEN ask called THEN blocked."""
        plugin, mock_irc, mock_msg = plugin_env
        mock_irc.state.nickToAccount.return_value = None

        plugin.registryValue = mocker.MagicMock(
            side_effect=make_registry_side_effect(
                {
                    "askUnregRateLimitCount": 2,
                    "askUnregRateLimitWindow": 60,
                }
            )
        )
        now = time.time()
        # Unregistered users' bucket is their unauthenticated storage key
        nick = "!testnick"
        for _ in range(3):
            plugin._record_rate_limit_hit("ask", nick, now - 1)

        mocker.patch(
            "llm.plugin.ircdb.checkCapability",
            side_effect=lambda prefix, cap: cap.startswith("llm."),
        )
        plugin.ask(mock_irc, mock_msg, ["hello"])

        mock_irc.error.assert_called_once()
        assert "Rate limit" in mock_irc.error.call_args[0][0]

    def test_zero_count_disables_rate_limit(self, plugin_env, mocker: MockerFixture):
        """GIVEN trusted tier with count=0 WHEN ask called many times THEN never blocked."""
        plugin, mock_irc, mock_msg = plugin_env
        mock_irc.state.nickToAccount.return_value = "trusted_account"
        plugin.llm_service.detect_images.return_value = []
        plugin.llm_service.assistant_completion.return_value = assistant_result(
            content="hello",
            prompt_tokens=5,
            completion_tokens=10,
            cost=0.001,
            model="gpt-4",
        )

        plugin.registryValue = mocker.MagicMock(
            side_effect=make_registry_side_effect(
                {
                    "askTrustedRateLimitCount": 0,  # 0 = disabled
                    "askTrustedRateLimitWindow": 60,
                }
            )
        )
        now = time.time()
        for _ in range(100):
            plugin._record_rate_limit_hit("ask", "trusted_account", now - 1)

        mocker.patch(
            "llm.plugin.ircdb.checkCapability",
            side_effect=lambda prefix, cap: cap == "trusted" or cap.startswith("llm."),
        )
        plugin.ask(mock_irc, mock_msg, ["hello"])

        mock_irc.error.assert_not_called()
        mock_irc.reply.assert_called_once()


# ---------------------------------------------------------------------------
# instruct
# ---------------------------------------------------------------------------


class TestInstructCommand:
    """Tests for the %instruct command."""

    @pytest.fixture(autouse=True)
    def _authenticated(self, plugin_env) -> None:
        plugin_env[1].state.nickToAccount.return_value = "testnick"

    def test_instruct_sets_instruction(self, plugin_env):
        """GIVEN text WHEN instruct called THEN saves to DB and confirms."""
        plugin, mock_irc, mock_msg = plugin_env
        plugin.instruct(mock_irc, mock_msg, ["You are Captain Picard."])
        plugin.db.save_instruction.assert_called_once_with("testnick", "You are Captain Picard.")
        mock_irc.reply.assert_called_once()
        assert "set" in mock_irc.reply.call_args.args[0].lower()

    def test_instruct_no_args_shows_current(self, plugin_env):
        """GIVEN no text and existing instruction WHEN instruct called THEN shows it."""
        plugin, mock_irc, mock_msg = plugin_env
        plugin.db.get_instruction.return_value = "You are Picard."
        plugin.instruct(mock_irc, mock_msg, [])
        mock_irc.reply.assert_called_once()
        assert "Picard" in mock_irc.reply.call_args.args[0]

    def test_instruct_no_args_and_none_set_says_how(self, plugin_env):
        plugin, mock_irc, mock_msg = plugin_env
        plugin.db.get_instruction.return_value = None

        plugin.instruct(mock_irc, mock_msg, [])

        mock_irc.reply.assert_called_once_with(
            "No instruction set. Use @instruct <text> to set one.", prefixNick=False
        )

    def test_instruct_clear_removes(self, plugin_env):
        """GIVEN 'clear' WHEN instruct called THEN deletes and confirms."""
        plugin, mock_irc, mock_msg = plugin_env
        plugin.db.delete_instruction.return_value = True
        plugin.instruct(mock_irc, mock_msg, ["clear"])
        plugin.db.delete_instruction.assert_called_once_with("testnick")
        mock_irc.reply.assert_called_once()
        assert "cleared" in mock_irc.reply.call_args.args[0].lower()


class TestPersonalDataNeedsAccount:
    """@instruct, @memories, @tz and @avatar key on the account when there is
    one and the raw nick otherwise, so an unauthenticated caller on nick
    ``rdrake`` would read and write account rdrake's data. All four refuse
    without an account."""

    @pytest.mark.parametrize(
        ("command", "args", "db_calls"),
        [
            ("instruct", [], ("get_instruction",)),
            ("instruct", ["be a pirate"], ("save_instruction",)),
            ("memories", [], ("get_memories",)),
            ("memories", ["clear"], ("delete_all_memories",)),
            ("tz", [], ("get_user_timezone",)),
            ("tz", ["America/Toronto"], ("save_user_timezone",)),
            ("avatar", [], ("get_avatar_persona",)),
            ("avatar", ["a tree spirit"], ("save_avatar_persona",)),
        ],
    )
    def test_unauthenticated_caller_is_refused(self, plugin_env, command, args, db_calls):
        """GIVEN no account WHEN the command runs THEN it errors and touches no data."""
        plugin, mock_irc, mock_msg = plugin_env
        getattr(plugin, command)(mock_irc, mock_msg, args)
        mock_irc.error.assert_called_once()
        assert "identified" in mock_irc.error.call_args.args[0]
        for name in db_calls:
            getattr(plugin.db, name).assert_not_called()

    def test_authenticated_caller_uses_account_key(self, plugin_env):
        """GIVEN an account WHEN @instruct sets THEN it is stored under the account."""
        plugin, mock_irc, mock_msg = plugin_env
        mock_irc.state.nickToAccount.return_value = "acct"
        plugin.instruct(mock_irc, mock_msg, ["be a pirate"])
        plugin.db.save_instruction.assert_called_once_with("acct", "be a pirate")


# ---------------------------------------------------------------------------
# ask + instruct integration
# ---------------------------------------------------------------------------


class TestAskWithInstruction:
    """Tests for %ask using user instructions from %instruct."""

    @pytest.fixture(autouse=True)
    def _authenticated(self, plugin_env) -> None:
        plugin_env[1].state.nickToAccount.return_value = "testnick"

    @pytest.mark.parametrize("command", ["ask"])
    def test_unauthenticated_caller_gets_no_instruction_or_memories(self, plugin_env, command):
        """GIVEN no account WHEN ask runs THEN the account-or-nick key is
        not read: a caller on someone's nick must not get their @instruct or
        memories."""
        plugin, mock_irc, mock_msg = plugin_env
        mock_irc.state.nickToAccount.return_value = None
        plugin.db.get_instruction.return_value = "secret instruction"
        plugin.db.get_memories.return_value = [SimpleNamespace(id=1, fact="secret fact")]
        plugin.llm_service.detect_images.return_value = []
        plugin.llm_service.assistant_completion.side_effect = None
        plugin.llm_service.assistant_completion.return_value = AssistantResult(
            content="hi",
            grounding_used=False,
            spend=Spend(prompt_tokens=1, completion_tokens=1, cost=0.0),
            model="m",
        )  # ty: ignore[invalid-argument-type]
        getattr(plugin, command)(mock_irc, mock_msg, ["hello"])
        plugin.db.get_instruction.assert_not_called()
        kwargs = plugin.llm_service.assistant_completion.call_args.kwargs
        assert kwargs["memories"] == []
        assert kwargs["user_instruction"] is None

    def test_ask_passes_user_instruction_as_data_not_system(self, plugin_env):
        """GIVEN user has instruction WHEN ask called THEN it is forwarded as
        user_instruction (user-role data) and NOT baked into the system prompt."""
        plugin, mock_irc, mock_msg = plugin_env
        plugin.db.get_instruction.return_value = "You are Captain Picard."
        plugin.llm_service.detect_images.return_value = []
        plugin.llm_service.assistant_completion.return_value = assistant_result(
            content="Make it so.",
            grounding_used=False,
            prompt_tokens=10,
            completion_tokens=5,
            cost=0.001,
            model="gpt-4",
        )
        plugin.ask(mock_irc, mock_msg, ["hello"])
        call_kwargs = plugin.llm_service.assistant_completion.call_args.kwargs
        assert call_kwargs["user_instruction"] == "You are Captain Picard."
        assert "Picard" not in (call_kwargs.get("system_prompt") or "")

    def test_ask_no_instruction_passes_personality_overlay(self, plugin_env):
        """GIVEN no instruction WHEN ask called THEN the channel personality
        (assistantSystemPrompt) is still forwarded as the overlay so the
        operator's persona survives — the structural framework is layered in
        by ``assistant_completion`` from the route_profile."""
        plugin, mock_irc, mock_msg = plugin_env
        plugin.db.get_instruction.return_value = None
        plugin.llm_service.detect_images.return_value = []
        plugin.llm_service.assistant_completion.return_value = assistant_result(
            content="Hello!",
            grounding_used=False,
            prompt_tokens=10,
            completion_tokens=5,
            cost=0.001,
            model="gpt-4",
        )
        plugin.ask(mock_irc, mock_msg, ["hello"])
        call_kwargs = plugin.llm_service.assistant_completion.call_args.kwargs
        # assistantSystemPrompt is "You are helpful." in the test registry —
        # the overlay must reach the lower layer regardless of user instruction.
        assert call_kwargs.get("system_prompt") == "You are helpful."


# ---------------------------------------------------------------------------
# _check_pending_tasks
# ---------------------------------------------------------------------------


class TestCheckPendingTasks:
    """Tests for the _check_pending_tasks polling loop."""

    def test_delivery_exception_does_not_propagate(self, mock_irc, mocker: MockerFixture) -> None:
        """GIVEN _deliver_pending_result raises WHEN _check_pending_tasks runs THEN no exception propagates and error is logged."""
        from llm.service import PendingTaskResult

        from .conftest import plugin_init_patches

        registry = make_registry_side_effect()
        mocker.patch.object(LLM, "registryValue", side_effect=registry)
        plugin_init_patches(mocker)
        mocker.patch("llm.plugin.schedule.addEvent")
        plugin = LLM(mock_irc)
        plugin.registryValue = mocker.MagicMock(side_effect=registry)

        # Provide a deliverable result
        mock_result = PendingTaskResult(
            status="completed",
            task_type="ask",
            nick="testnick",
            reply_target="#test",
            is_channel=True,
            prompt_preview="hello",
            model="gpt-4",
            content="Hello from AI",
            task_id=42,
        )
        mocker.patch("llm.plugin.world.ircs", [])
        plugin.llm_service.check_pending_tasks.return_value = [mock_result]
        mocker.patch.object(
            plugin, "_deliver_pending_result", side_effect=RuntimeError("delivery failed")
        )

        # Should NOT raise
        plugin._check_pending_tasks()

        plugin.log.error.assert_called()
        # Verify the error message mentions the task_id
        error_args = plugin.log.error.call_args[0]
        assert "42" in str(error_args)

    def test_delivery_exception_does_not_block_other_results(
        self, mock_irc, mocker: MockerFixture
    ) -> None:
        """GIVEN two results and first delivery raises WHEN _check_pending_tasks runs THEN second result is still delivered."""
        from llm.service import PendingTaskResult

        from .conftest import plugin_init_patches

        registry = make_registry_side_effect()
        mocker.patch.object(LLM, "registryValue", side_effect=registry)
        plugin_init_patches(mocker)
        mocker.patch("llm.plugin.schedule.addEvent")
        plugin = LLM(mock_irc)
        plugin.registryValue = mocker.MagicMock(side_effect=registry)

        result_a = PendingTaskResult(
            status="completed",
            task_type="ask",
            nick="alice",
            reply_target="#test",
            is_channel=True,
            prompt_preview="hello",
            model="gpt-4",
            content="Reply A",
            task_id=1,
        )
        result_b = PendingTaskResult(
            status="completed",
            task_type="ask",
            nick="bob",
            reply_target="#test",
            is_channel=True,
            prompt_preview="world",
            model="gpt-4",
            content="Reply B",
            task_id=2,
        )

        mocker.patch("llm.plugin.world.ircs", [])
        plugin.llm_service.check_pending_tasks.return_value = [result_a, result_b]

        call_count = 0

        def deliver_side_effect(r: PendingTaskResult) -> None:
            nonlocal call_count
            call_count += 1
            if r.task_id == 1:
                raise RuntimeError("delivery failed for first")

        mocker.patch.object(plugin, "_deliver_pending_result", side_effect=deliver_side_effect)

        plugin._check_pending_tasks()

        # Both results were attempted
        assert call_count == 2


# ---------------------------------------------------------------------------
# verse_storybook
# ---------------------------------------------------------------------------


class TestPlaybackIsIgnored:
    """A line that predates startup is bouncer or server playback. Replaying
    @draw, @meme, @story or @rp would spend again and post again."""

    @pytest.mark.parametrize(
        ("command", "args"),
        [
            ("draw", ["a cat"]),
            ("meme", ["drake | left on unread | left on read"]),
            ("story", ["a tale of the lads"]),
            ("rp", ["Archie kicks the door"]),
        ],
    )
    def test_old_line_does_nothing(self, plugin_env, mocker, command, args) -> None:
        plugin, mock_irc, mock_msg = plugin_env
        mock_irc.state.nickToAccount.return_value = "acct"
        mock_msg.time = plugin.startup_time - 10
        preflight = mocker.patch.object(plugin, "_run_preflight")
        dispatch = mocker.patch.object(plugin, "_dispatch_with_verse_routing")
        before = list(plugin.llm_service.method_calls)

        getattr(plugin, command)(mock_irc, mock_msg, args)

        preflight.assert_not_called()
        dispatch.assert_not_called()
        assert plugin.llm_service.method_calls == before
        mock_irc.reply.assert_not_called()
        mock_irc.error.assert_not_called()
        mock_irc.queueMsg.assert_not_called()


class TestAskImplOverlay:
    """What _ask_impl actually sends as the system overlay."""

    def _run(self, plugin_env, mocker, **kwargs) -> str:
        plugin, mock_irc, mock_msg = plugin_env
        plugin.registryValue = mocker.MagicMock(
            side_effect=make_registry_side_effect({"assistantSystemPrompt": "TALL TALES"})
        )
        mocker.patch.object(plugin, "_reply_and_book")
        plugin.db.get_memories.return_value = []
        plugin.db.get_instruction.return_value = None
        plugin.llm_service.detect_images.return_value = []
        pf = PreflightResult(False, Caller(Identity("alice", "acct"), "#test"))

        plugin._ask_impl(mock_irc, mock_msg, "who got rid of school milk", pf, **kwargs)

        return plugin.llm_service.assistant_completion.call_args.kwargs["system_prompt"]

    def test_overlay_override_replaces_the_channel_overlay(self, plugin_env, mocker) -> None:
        """A real-world question on a verse channel gets the factual overlay
        instead of the tall-tale one, not as well as it."""
        prompt = self._run(plugin_env, mocker, overlay_override="FACTUAL")

        assert "FACTUAL" in prompt
        assert "TALL TALES" not in prompt

    def test_canon_block_is_appended_after_the_overlay(self, plugin_env, mocker) -> None:
        prompt = self._run(plugin_env, mocker, verse_context="CANON BLOCK")

        assert prompt == "TALL TALES\n\nCANON BLOCK"


class TestVerseStorybook:
    """Cover the gated verse_storybook tool: spec parity + handler gates."""

    def _enable_storybook(self, plugin, mocker, *, enabled=True):
        """Swap registryValue so verseStorybookEnabled is on and the
        storybook tuning keys have sane numeric defaults."""
        base = make_registry_side_effect()

        def side_effect(key, *args):
            if key == "verseStorybookEnabled":
                return enabled
            if key == "verseStorybookCooldownSeconds":
                return 300
            return base(key, *args)

        plugin.registryValue = mocker.MagicMock(side_effect=side_effect)

    # --- spec parity -------------------------------------------------------

    def test_route_spec_tracks_flag(self, plugin_env, mocker):
        """_verse_route_for advertises verse_storybook iff the flag is on."""
        plugin, mock_irc, mock_msg = plugin_env

        store = mocker.MagicMock()
        store.find_avatar_by_account.return_value = None
        store.find_avatar_by_nick.return_value = 7
        mocker.patch.object(plugin, "_get_or_create_verse_store", return_value=store)
        mocker.patch.object(plugin.db, "get_avatar_persona", return_value="a sly fox")
        mocker.patch("llm.plugin.build_verse_system_prompt", return_value="SCENE")
        mocker.patch("llm.plugin.ircdb.checkCapability", return_value=True)
        mocker.patch("llm.plugin.is_ooc", return_value=False)

        # Flag off → no storybook spec. force_roleplay=True enters the roleplay
        # route explicitly (a bare mention no longer routes); this test is about
        # tool specs, not the trigger.
        base = make_registry_side_effect({"verseEnabled": True, "verseTriggerRegex": "."})
        plugin.registryValue = mocker.MagicMock(side_effect=base)
        route = plugin._verse_route_for("#test", "testnick", None, "hi", force_roleplay=True)
        assert route is not None
        names_off = {t["function"]["name"] for t in route.tools}
        assert "verse_storybook" not in names_off

        # Flag on → storybook spec present.
        def side_effect(key, *args):
            if key == "verseStorybookEnabled":
                return True
            return base(key, *args)

        plugin.registryValue = mocker.MagicMock(side_effect=side_effect)
        route = plugin._verse_route_for("#test", "testnick", None, "hi", force_roleplay=True)
        names_on = {t["function"]["name"] for t in route.tools}
        assert "verse_storybook" in names_on

    def test_bare_mention_does_not_enter_roleplay(self, plugin_env, mocker):
        """Canon-layer split: a bare trigger no longer arms roleplay mode; only
        an explicit @verse (force_roleplay=True) routes into it."""
        plugin, mock_irc, mock_msg = plugin_env
        store = mocker.MagicMock()
        store.find_avatar_by_account.return_value = None
        store.find_avatar_by_nick.return_value = 7
        mocker.patch.object(plugin, "_get_or_create_verse_store", return_value=store)
        mocker.patch.object(plugin.db, "get_avatar_persona", return_value="a sly fox")
        mocker.patch("llm.plugin.build_verse_system_prompt", return_value="SCENE")
        mocker.patch("llm.plugin.ircdb.checkCapability", return_value=True)
        mocker.patch("llm.plugin.is_ooc", return_value=False)
        base = make_registry_side_effect({"verseEnabled": True, "verseTriggerRegex": "."})
        plugin.registryValue = mocker.MagicMock(side_effect=base)
        # Trigger would match, but without the explicit signal → chat path.
        assert plugin._verse_route_for("#test", "testnick", None, "hi") is None
        # Explicit @verse opt-in still enters roleplay.
        assert (
            plugin._verse_route_for("#test", "testnick", None, "hi", force_roleplay=True)
            is not None
        )

    def test_verse_context_for_injects_canon_on_trigger(self, plugin_env, mocker, tmp_path):
        """Retrieval side: a canon reference yields a facts block for the chat turn."""
        from llm.verse.store import VerseStore

        plugin, mock_irc, mock_msg = plugin_env
        store = VerseStore(tmp_path, "#test")
        archie = store.add_entity("npc", "Archie", "the windbag")
        store.apply_direct(
            op="set_pinned",
            payload={"entity_id": archie, "pinned": True},
            source="operator",
            provenance="t",
        )
        mocker.patch.object(plugin, "_get_or_create_verse_store", return_value=store)
        base = make_registry_side_effect(
            {"verseEnabled": True, "verseTriggerRegex": "", "verseRosterMaxChars": 2000}
        )
        plugin.registryValue = mocker.MagicMock(side_effect=base)
        pf = PreflightResult(False, Caller(Identity("testnick", None), "#test"))
        block = plugin._verse_context_for(pf, "what does Archie think?")
        assert block is not None
        assert "Archie: the windbag" in block
        assert "You are" not in block  # facts only, no persona takeover

    def test_verse_context_for_none_when_no_reference(self, plugin_env, mocker, tmp_path):
        from llm.verse.store import VerseStore

        plugin, mock_irc, mock_msg = plugin_env
        store = VerseStore(tmp_path, "#test")
        store.add_entity("npc", "Archie", "windbag")  # not pinned, not mentioned
        mocker.patch.object(plugin, "_get_or_create_verse_store", return_value=store)
        base = make_registry_side_effect(
            {"verseEnabled": True, "verseTriggerRegex": "", "verseRosterMaxChars": 2000}
        )
        plugin.registryValue = mocker.MagicMock(side_effect=base)
        pf = PreflightResult(False, Caller(Identity("testnick", None), "#test"))
        assert plugin._verse_context_for(pf, "hello there") is None

    def test_verse_context_for_chat_appends_flavour(self, plugin_env, mocker, tmp_path):
        """for_chat=True adds the world's-voice nudge (livelier answers); the
        default (the @draw grounding path) leaves it off."""
        from llm.plugin import _VERSE_CHAT_FLAVOUR_NUDGE
        from llm.verse.store import VerseStore

        plugin, mock_irc, mock_msg = plugin_env
        store = VerseStore(tmp_path, "#test")
        archie = store.add_entity("npc", "Archie", "the windbag")
        store.apply_direct(
            op="set_pinned",
            payload={"entity_id": archie, "pinned": True},
            source="operator",
            provenance="t",
        )
        mocker.patch.object(plugin, "_get_or_create_verse_store", return_value=store)
        base = make_registry_side_effect(
            {"verseEnabled": True, "verseTriggerRegex": "", "verseRosterMaxChars": 2000}
        )
        plugin.registryValue = mocker.MagicMock(side_effect=base)
        pf = PreflightResult(False, Caller(Identity("testnick", None), "#test"))

        chat = plugin._verse_context_for(pf, "who is Archie?", for_chat=True)
        assert _VERSE_CHAT_FLAVOUR_NUDGE in chat
        draw = plugin._verse_context_for(pf, "who is Archie?")
        assert _VERSE_CHAT_FLAVOUR_NUDGE not in draw

    def test_duplicate_dispatch_suppressed_within_window(self, plugin_env, mocker):
        """First identical line passes; an immediate echo is dropped; a fresh
        line and a different channel both pass."""
        import llm.plugin as plugmod

        plugin, mock_irc, mock_msg = plugin_env
        t = [1000.0]
        mocker.patch.object(plugmod.time, "time", side_effect=lambda: t[0])

        assert plugin._is_duplicate_dispatch("#c", "vibebot story about the lads") is False
        # Same text, same channel, a beat later → duplicate.
        t[0] += 2.0
        assert plugin._is_duplicate_dispatch("#c", "vibebot story about the lads") is True
        # Different channel is independent.
        assert plugin._is_duplicate_dispatch("#other", "vibebot story about the lads") is False
        # A different line passes.
        assert plugin._is_duplicate_dispatch("#c", "vibebot draw the lads") is False
        # After the window lapses the same line is fresh again.
        t[0] += plugmod._DISPATCH_DEDUP_WINDOW + 1.0
        assert plugin._is_duplicate_dispatch("#c", "vibebot story about the lads") is False

    # --- Slice 2: chat-path canon recording --------------------------------

    def test_chat_record_handler_none_when_flag_off(self, plugin_env, mocker, tmp_path):
        """Default (verseChatRecordEnabled off) → no live handler; chat-path
        verse_record stays denied."""
        from llm.verse.store import VerseStore

        plugin, mock_irc, mock_msg = plugin_env
        store = VerseStore(tmp_path, "#test")
        av = store.add_entity("avatar", "Alice")
        mocker.patch.object(plugin, "_get_or_create_verse_store", return_value=store)
        mocker.patch.object(plugin, "_find_caller_avatar", return_value=av)
        base = make_registry_side_effect({"verseEnabled": True, "verseChatRecordEnabled": False})
        plugin.registryValue = mocker.MagicMock(side_effect=base)
        pf = PreflightResult(False, Caller(Identity("alice", None), "#test"))
        assert plugin._verse_chat_record_handler(pf) is None

    def test_chat_record_handler_none_without_avatar(self, plugin_env, mocker, tmp_path):
        """Flag on but caller has no avatar → still None (only opted-in avatars
        write canon)."""
        from llm.verse.store import VerseStore

        plugin, mock_irc, mock_msg = plugin_env
        store = VerseStore(tmp_path, "#test")
        mocker.patch.object(plugin, "_get_or_create_verse_store", return_value=store)
        mocker.patch.object(plugin, "_find_caller_avatar", return_value=None)
        base = make_registry_side_effect({"verseEnabled": True, "verseChatRecordEnabled": True})
        plugin.registryValue = mocker.MagicMock(side_effect=base)
        pf = PreflightResult(False, Caller(Identity("bob", None), "#test"))
        assert plugin._verse_chat_record_handler(pf) is None

    def test_chat_record_handler_live_records_to_canon(self, plugin_env, mocker, tmp_path):
        """Flag on + opted-in avatar → live handler that actually writes an
        event to the store (canon accrues from ordinary chat)."""
        import json

        from llm.verse.store import VerseStore

        plugin, mock_irc, mock_msg = plugin_env
        store = VerseStore(tmp_path, "#test")
        av = store.add_entity("avatar", "Alice")
        mocker.patch.object(plugin, "_get_or_create_verse_store", return_value=store)
        mocker.patch.object(plugin, "_find_caller_avatar", return_value=av)
        base = make_registry_side_effect(
            {
                "verseEnabled": True,
                "verseChatRecordEnabled": True,
            }
        )
        plugin.registryValue = mocker.MagicMock(side_effect=base)
        pf = PreflightResult(False, Caller(Identity("alice", None), "#test"))
        handler = plugin._verse_chat_record_handler(pf)
        assert handler is not None
        res = handler({"summary": "Alice found the golden key"})
        assert json.loads(res.content)["status"] == "ok"
        assert any("golden key" in e.summary for e in store.recent_events(limit=10))

    def test_verse_context_appends_record_nudge_when_enabled(self, plugin_env, mocker, tmp_path):
        """With recording on + an avatar, the canon block carries the
        verse_record nudge; off, it does not."""
        from llm.verse.store import VerseStore

        plugin, mock_irc, mock_msg = plugin_env
        store = VerseStore(tmp_path, "#test")
        archie = store.add_entity("npc", "Archie", "the windbag")
        store.apply_direct(
            op="set_pinned",
            payload={"entity_id": archie, "pinned": True},
            source="operator",
            provenance="t",
        )
        av = store.add_entity("avatar", "Alice")
        mocker.patch.object(plugin, "_get_or_create_verse_store", return_value=store)
        mocker.patch.object(plugin, "_find_caller_avatar", return_value=av)

        def _regs(enabled):
            return make_registry_side_effect(
                {
                    "verseEnabled": True,
                    "verseTriggerRegex": "",
                    "verseRosterMaxChars": 2000,
                    "verseChatRecordEnabled": enabled,
                }
            )

        pf = PreflightResult(False, Caller(Identity("alice", None), "#test"))

        plugin.registryValue = mocker.MagicMock(side_effect=_regs(True))
        on = plugin._verse_context_for(pf, "what does Archie think?")
        assert on is not None and "verse_record" in on

        plugin.registryValue = mocker.MagicMock(side_effect=_regs(False))
        off = plugin._verse_context_for(pf, "what does Archie think?")
        assert off is not None and "verse_record" not in off

    # --- Slice 3: sticky @rp roleplay --------------------------------------

    def test_roleplay_sticky_on_off(self, plugin_env, mocker):
        plugin, _i, _m = plugin_env
        base = make_registry_side_effect()
        plugin.registryValue = mocker.MagicMock(side_effect=base)
        pf = PreflightResult(False, Caller(Identity("alice", None), "#test"))
        assert plugin._roleplay_sticky_active(pf) is False
        plugin._roleplay_sticky_set(pf, True)
        assert plugin._roleplay_sticky_active(pf) is True
        plugin._roleplay_sticky_set(pf, False)
        assert plugin._roleplay_sticky_active(pf) is False

    def test_roleplay_sticky_expires_and_evicts(self, plugin_env, mocker):
        import time as _t

        plugin, _i, _m = plugin_env
        base = make_registry_side_effect()
        plugin.registryValue = mocker.MagicMock(side_effect=base)
        pf = PreflightResult(False, Caller(Identity("alice", None), "#test"))
        plugin._roleplay_sticky_set(pf, True)
        plugin._roleplay_sticky[("#test", "!alice")] = _t.time() - 1  # force lapse
        assert plugin._roleplay_sticky_active(pf) is False
        assert ("#test", "!alice") not in plugin._roleplay_sticky

    def test_each_in_character_turn_restarts_the_sticky_clock(self, plugin_env, mocker):
        """Sliding window: an active turn pushes the lapse to now + 15 minutes."""
        import time as _t

        plugin, _i, _m = plugin_env
        pf = PreflightResult(False, Caller(Identity("alice", None), "#test"))
        plugin._roleplay_sticky_set(pf, True)
        plugin._roleplay_sticky[("#test", "!alice")] = _t.time() + 5  # about to lapse

        assert plugin._roleplay_sticky_active(pf) is True
        expiry = plugin._roleplay_sticky[("#test", "!alice")]
        assert abs(expiry - (_t.time() + 900)) < 5
        assert plugin._roleplay_sticky_active(pf) is True

    def test_roleplay_sticky_keyed_by_account_over_nick(self, plugin_env, mocker):
        """Account identity wins so a nick change doesn't drop the session."""
        plugin, _i, _m = plugin_env
        base = make_registry_side_effect()
        plugin.registryValue = mocker.MagicMock(side_effect=base)
        pf_on = PreflightResult(False, Caller(Identity("alice", "acct1"), "#test"))
        plugin._roleplay_sticky_set(pf_on, True)
        pf_renamed = PreflightResult(False, Caller(Identity("alice_away", "acct1"), "#test"))
        assert plugin._roleplay_sticky_active(pf_renamed) is True

    def test_sticky_promotes_ambient_but_not_explicit(self, plugin_env, mocker):
        """Sticky roleplay promotes ambient (nick-addressed) turns to roleplay,
        but leaves explicit @ask untouched."""
        plugin, mock_irc, mock_msg = plugin_env
        base = make_registry_side_effect({"verseEnabled": True})
        plugin.registryValue = mocker.MagicMock(side_effect=base)
        rf = mocker.patch.object(plugin, "_verse_route_for", return_value=None)
        mocker.patch.object(plugin, "_verse_context_for", return_value=None)
        mocker.patch.object(plugin, "_verse_chat_record_handler", return_value=None)
        mocker.patch.object(plugin, "_ask_impl")
        mock_msg.prefix = "alice!u@h"
        pf = PreflightResult(False, Caller(Identity("alice", None), "#test"))
        plugin._roleplay_sticky_set(pf, True)

        plugin._dispatch_with_verse_routing(
            mock_irc, mock_msg, "hello", pf, entry_route="addressed"
        )
        assert rf.call_args.kwargs["force_roleplay"] is True

        plugin._dispatch_with_verse_routing(mock_irc, mock_msg, "hello", pf, entry_route="ask")
        assert rf.call_args.kwargs["force_roleplay"] is False

    # --- intent-routed ambient stories ------------------------------------

    def test_ambient_verse_intent_classifier(self):
        from llm.plugin import LLM

        f = LLM._ambient_verse_intent
        assert f("draw the stinky lads") == "draw"
        assert f("sketch of the lads") == "draw"
        assert f("illustrate the lads' saga") == "illustrate"  # illustrated tale != single pic
        assert f("a comic about the lads") == "illustrate"
        assert f("draw the story with pictures") == "illustrate"  # illustrate wins over draw
        # Everything else → story, questions included: a canon mention is always
        # a story cue, we never guess that some phrasing wants a short answer.
        assert f("who is Diarrhoea Dan?") == "story"
        assert f("what are the stinky lads") == "story"
        assert f("") == "story"
        assert f("what have the stinky lads done at school today") == "story"
        assert f("the stinky lads stormed the chippy") == "story"
        assert f("what do the lads think of the headmaster?") == "story"

    def test_looks_like_question_classifier(self):
        from llm.plugin import LLM

        f = LLM._looks_like_question
        assert f("who got rid of school milk entirely") is True
        assert f("what have the stinky lads done today") is True
        assert f("how does photosynthesis work") is True
        assert f("is the sky blue") is True
        assert f("tell me about it?") is True  # trailing ? still counts
        # Not questions.
        assert f("the stinky lads stormed the chippy") is False
        assert f("go mental") is False
        assert f("") is False

    def test_factual_question_gets_straight_overlay(self, plugin_env, mocker):
        """A real-world question with no canon reference → chat path with the
        factual overlay swapped in for the tall-tale channel overlay."""
        from llm.plugin import _FACTUAL_CHAT_OVERLAY

        plugin, mock_irc, mock_msg = plugin_env
        mocker.patch.object(plugin, "_verse_route_for", return_value=None)
        mocker.patch.object(plugin, "_roleplay_sticky_active", return_value=False)
        mocker.patch.object(plugin, "_ambient_inline_story", return_value=False)
        mocker.patch.object(plugin, "_verse_context_for", return_value=None)  # no canon
        mocker.patch.object(plugin, "_verse_chat_record_handler", return_value=None)
        ask = mocker.patch.object(plugin, "_ask_impl")
        plugin.registryValue = mocker.MagicMock(
            side_effect=make_registry_side_effect({"verseEnabled": True})
        )
        mock_msg.prefix = "alice!u@h"
        pf = PreflightResult(False, Caller(Identity("alice", "acct"), "#test"))

        plugin._dispatch_with_verse_routing(
            mock_irc, mock_msg, "who got rid of school milk entirely", pf, entry_route="addressed"
        )
        ask.assert_called_once()
        assert ask.call_args.kwargs["overlay_override"] == _FACTUAL_CHAT_OVERLAY

    def test_canon_question_keeps_inworld_overlay(self, plugin_env, mocker):
        """A question that DOES pull canon keeps the in-world overlay (no swap)."""
        plugin, mock_irc, mock_msg = plugin_env
        mocker.patch.object(plugin, "_verse_route_for", return_value=None)
        mocker.patch.object(plugin, "_roleplay_sticky_active", return_value=False)
        mocker.patch.object(plugin, "_ambient_inline_story", return_value=False)
        mocker.patch.object(plugin, "_verse_context_for", return_value="CANON: the lads")
        mocker.patch.object(plugin, "_verse_chat_record_handler", return_value=None)
        ask = mocker.patch.object(plugin, "_ask_impl")
        plugin.registryValue = mocker.MagicMock(
            side_effect=make_registry_side_effect({"verseEnabled": True})
        )
        mock_msg.prefix = "alice!u@h"
        pf = PreflightResult(False, Caller(Identity("alice", "acct"), "#test"))

        plugin._dispatch_with_verse_routing(
            mock_irc, mock_msg, "who is the headmaster", pf, entry_route="addressed"
        )
        ask.assert_called_once()
        assert ask.call_args.kwargs["overlay_override"] is None

    def test_non_question_keeps_inworld_overlay(self, plugin_env, mocker):
        """A non-question with no canon still keeps the tall-tale overlay — the
        factual swap is only for genuine questions."""
        plugin, mock_irc, mock_msg = plugin_env
        mocker.patch.object(plugin, "_verse_route_for", return_value=None)
        mocker.patch.object(plugin, "_roleplay_sticky_active", return_value=False)
        mocker.patch.object(plugin, "_ambient_inline_story", return_value=False)
        mocker.patch.object(plugin, "_verse_context_for", return_value=None)
        mocker.patch.object(plugin, "_verse_chat_record_handler", return_value=None)
        ask = mocker.patch.object(plugin, "_ask_impl")
        plugin.registryValue = mocker.MagicMock(
            side_effect=make_registry_side_effect({"verseEnabled": True})
        )
        mock_msg.prefix = "alice!u@h"
        pf = PreflightResult(False, Caller(Identity("alice", "acct"), "#test"))

        plugin._dispatch_with_verse_routing(
            mock_irc, mock_msg, "go mental about dragons", pf, entry_route="addressed"
        )
        ask.assert_called_once()
        assert ask.call_args.kwargs["overlay_override"] is None

    def test_ambient_storybook_brief_gates(self, plugin_env, mocker, tmp_path):
        """Only an explicit 'illustrate' request → brief; a plain narrative /
        recount / question / draw / no-account / flag-off → None (a plain
        narrative is an inline prose tale, not an image storybook)."""
        from llm.verse.store import VerseStore

        plugin, mock_irc, mock_msg = plugin_env
        store = VerseStore(tmp_path, "#test")
        mocker.patch.object(plugin, "_get_or_create_verse_store", return_value=store)
        base = make_registry_side_effect(
            {
                "verseEnabled": True,
                "verseStorybookEnabled": True,
                "verseTriggerRegex": r"\bstinky lads\b",
                "verseStorybookCooldownSeconds": 0,
            }
        )
        plugin.registryValue = mocker.MagicMock(side_effect=base)
        mock_msg.prefix = "alice!u@h"
        pf = PreflightResult(False, Caller(Identity("alice", "acct"), "#test"))

        # Explicit "illustrate" → the image storybook.
        illustrate = "illustrate the stinky lads' saga"
        assert plugin._ambient_storybook_brief(mock_msg, pf, illustrate) == illustrate
        # A plain narrative or recount is a prose-first INLINE tale, not here.
        assert (
            plugin._ambient_storybook_brief(mock_msg, pf, "the stinky lads stormed the chippy")
            is None
        )
        assert (
            plugin._ambient_storybook_brief(mock_msg, pf, "what have the stinky lads done today")
            is None
        )
        # An identity lookup and a single-picture draw stay off the story path.
        assert plugin._ambient_storybook_brief(mock_msg, pf, "who are the stinky lads?") is None
        assert plugin._ambient_storybook_brief(mock_msg, pf, "draw the stinky lads") is None
        assert (
            plugin._ambient_storybook_brief(mock_msg, pf, "illustrate a fox") is None
        )  # not canon

        pf_anon = PreflightResult(False, Caller(Identity("alice", None), "#test"))
        assert plugin._ambient_storybook_brief(mock_msg, pf_anon, illustrate) is None  # no account

    def _ambient_env(self, plugin_env, mocker, tmp_path, **overrides):
        from llm.verse.store import VerseStore

        plugin, mock_irc, mock_msg = plugin_env
        store = VerseStore(tmp_path, "#test")
        mocker.patch.object(plugin, "_get_or_create_verse_store", return_value=store)
        settings = {
            "verseEnabled": True,
            "verseStorybookEnabled": True,
            "verseTriggerRegex": r"\bstinky lads\b",
            "verseStorybookCooldownSeconds": 0,
        }
        settings.update(overrides)
        plugin.registryValue = mocker.MagicMock(side_effect=make_registry_side_effect(settings))
        mock_msg.prefix = "alice!u@h"
        pf = PreflightResult(False, Caller(Identity("alice", "acct"), "#test"))
        return plugin, mock_msg, pf

    _ILLUSTRATE = "illustrate the stinky lads' saga"

    def test_ambient_storybook_off_by_flag(self, plugin_env, mocker, tmp_path):
        """verseStorybookEnabled off (the default) → a prose tale, never a
        paid image storybook, even with every spend gate passing."""
        plugin, msg, pf = self._ambient_env(
            plugin_env, mocker, tmp_path, verseStorybookEnabled=False
        )

        assert plugin._ambient_storybook_brief(msg, pf, self._ILLUSTRATE) is None

    def test_ambient_storybook_needs_draw_capability(self, plugin_env, mocker, tmp_path):
        plugin, msg, pf = self._ambient_env(plugin_env, mocker, tmp_path)
        mocker.patch(
            "llm.plugin.ircdb.checkCapability",
            side_effect=lambda prefix, cap: cap.startswith("llm.") and cap != "llm.draw",
        )

        assert plugin._ambient_storybook_brief(msg, pf, self._ILLUSTRATE) is None

    def test_ambient_storybook_honours_the_cooldown(self, plugin_env, mocker, tmp_path):
        """The first illustrate reserves the cooldown; a second inside it
        falls through instead of firing another multi-image storybook."""
        plugin, msg, pf = self._ambient_env(
            plugin_env, mocker, tmp_path, verseStorybookCooldownSeconds=300
        )

        assert plugin._ambient_storybook_brief(msg, pf, self._ILLUSTRATE) == self._ILLUSTRATE
        assert plugin._ambient_storybook_brief(msg, pf, self._ILLUSTRATE) is None

    def _pinned_archie(self, plugin_env, mocker, tmp_path, *, verse_enabled=True):
        from llm.verse.store import VerseStore

        plugin, _irc, _msg = plugin_env
        store = VerseStore(tmp_path, "#test")
        archie = store.add_entity("npc", "Archie", "the windbag")
        store.apply_direct(
            op="set_pinned",
            payload={"entity_id": archie, "pinned": True},
            source="operator",
            provenance="t",
        )
        get_store = mocker.patch.object(plugin, "_get_or_create_verse_store", return_value=store)
        plugin.registryValue = mocker.MagicMock(
            side_effect=make_registry_side_effect(
                {
                    "verseEnabled": verse_enabled,
                    "verseTriggerRegex": "",
                    "verseRosterMaxChars": 2000,
                }
            )
        )
        pf = PreflightResult(False, Caller(Identity("testnick", None), "#test"))
        return plugin, pf, get_store

    def test_verse_context_for_suspended_verse_injects_nothing(self, plugin_env, mocker, tmp_path):
        """verseEnabled off suspends the verse: no canon block, no store opened."""
        plugin, pf, get_store = self._pinned_archie(
            plugin_env, mocker, tmp_path, verse_enabled=False
        )

        assert plugin._verse_context_for(pf, "what does Archie think?") is None
        get_store.assert_not_called()

    def test_verse_context_for_unrelated_chat_gets_no_lore(self, plugin_env, mocker, tmp_path):
        """Pinned canon exists, but a line that names nothing gets no block."""
        plugin, pf, _ = self._pinned_archie(plugin_env, mocker, tmp_path)

        assert plugin._verse_context_for(pf, "hello there") is None
        assert plugin._verse_context_for(pf, "what does Archie think?") is not None

    def test_ambient_inline_story_gates(self, plugin_env, mocker, tmp_path):
        """Any canon mention from an avatar-holder → True (inline prose tale),
        questions included; draw/illustrate, non-canon, no-avatar, flag-off →
        False."""
        from llm.verse.store import VerseStore

        plugin, mock_irc, mock_msg = plugin_env
        store = VerseStore(tmp_path, "#test")
        mocker.patch.object(plugin, "_get_or_create_verse_store", return_value=store)
        mocker.patch.object(plugin, "_find_caller_avatar", return_value=7)
        mocker.patch.object(plugin, "_verse_triggered", return_value=True)
        plugin.registryValue = mocker.MagicMock(
            side_effect=make_registry_side_effect({"verseEnabled": True})
        )
        pf = PreflightResult(False, Caller(Identity("alice", "acct"), "#test"))

        assert plugin._ambient_inline_story(pf, "the stinky lads stormed the chippy") is True
        assert plugin._ambient_inline_story(pf, "what have the lads done today") is True
        # A question is a story too — no short-answer guessing.
        assert plugin._ambient_inline_story(pf, "who is Dan?") is True
        # Only the explicit picture asks keep their own paths.
        assert plugin._ambient_inline_story(pf, "draw the lads") is False
        assert plugin._ambient_inline_story(pf, "illustrate the lads") is False
        # No avatar → grounded chat instead of prose.
        plugin._find_caller_avatar.return_value = None
        assert plugin._ambient_inline_story(pf, "the lads stormed the chippy") is False
        plugin._find_caller_avatar.return_value = 7
        # Canon not referenced → not a verse story.
        plugin._verse_triggered.return_value = False
        assert plugin._ambient_inline_story(pf, "the lads stormed the chippy") is False

    def test_ambient_narrative_mention_enters_inline_prose(self, plugin_env, mocker):
        """A plain narrative mention promotes to a one-shot verse-prose route
        (force_roleplay=True) — NOT the image storybook job."""
        plugin, mock_irc, mock_msg = plugin_env
        rf = mocker.patch.object(plugin, "_verse_route_for", return_value=None)
        mocker.patch.object(plugin, "_roleplay_sticky_active", return_value=False)
        mocker.patch.object(plugin, "_ambient_inline_story", return_value=True)
        mocker.patch.object(plugin, "_verse_context_for", return_value=None)
        mocker.patch.object(plugin, "_verse_chat_record_handler", return_value=None)
        job = mocker.patch.object(plugin, "_submit_storybook_job")
        mocker.patch.object(plugin, "_ask_impl")
        plugin.registryValue = mocker.MagicMock(
            side_effect=make_registry_side_effect({"verseEnabled": True})
        )
        mock_msg.prefix = "alice!u@h"
        pf = PreflightResult(False, Caller(Identity("alice", "acct"), "#test"))

        plugin._dispatch_with_verse_routing(
            mock_irc, mock_msg, "the lads stormed the chippy", pf, entry_route="addressed"
        )
        assert rf.call_args.kwargs["force_roleplay"] is True
        job.assert_not_called()

    def test_ambient_illustrate_mention_fires_storybook(self, plugin_env, mocker):
        """An explicit 'illustrate' mention still fires the image storybook job."""
        plugin, mock_irc, mock_msg = plugin_env
        mocker.patch.object(plugin, "_verse_route_for", return_value=None)
        mocker.patch.object(plugin, "_roleplay_sticky_active", return_value=False)
        mocker.patch.object(plugin, "_ambient_inline_story", return_value=False)
        mocker.patch.object(
            plugin, "_ambient_storybook_brief", return_value="illustrate the lads' saga"
        )
        plugin.db.get_avatar_persona = mocker.MagicMock(return_value="")
        job = mocker.patch.object(plugin, "_submit_storybook_job")
        ask = mocker.patch.object(plugin, "_ask_impl")
        plugin.registryValue = mocker.MagicMock(
            side_effect=make_registry_side_effect({"verseEnabled": True})
        )
        mock_msg.prefix = "alice!u@h"
        pf = PreflightResult(False, Caller(Identity("alice", "acct"), "#test"))

        plugin._dispatch_with_verse_routing(
            mock_irc, mock_msg, "illustrate the lads' saga", pf, entry_route="addressed"
        )
        job.assert_called_once()
        assert job.call_args.kwargs["brief"] == "illustrate the lads' saga"
        ask.assert_not_called()

    def test_ambient_storybook_is_in_the_speakers_avatar_voice(self, plugin_env, mocker):
        plugin, mock_irc, mock_msg = plugin_env
        mocker.patch.object(plugin, "_verse_route_for", return_value=None)
        mocker.patch.object(plugin, "_roleplay_sticky_active", return_value=False)
        mocker.patch.object(plugin, "_ambient_inline_story", return_value=False)
        mocker.patch.object(plugin, "_ambient_storybook_brief", return_value="illustrate it")
        plugin.db.get_avatar_persona = mocker.MagicMock(return_value="a sly fox")
        job = mocker.patch.object(plugin, "_submit_storybook_job")
        mocker.patch.object(plugin, "_ask_impl")
        plugin.registryValue = mocker.MagicMock(
            side_effect=make_registry_side_effect({"verseEnabled": True})
        )
        mock_msg.prefix = "alice!u@h"
        pf = PreflightResult(False, Caller(Identity("alice", "acct"), "#test"))

        plugin._dispatch_with_verse_routing(
            mock_irc, mock_msg, "illustrate it", pf, entry_route="addressed"
        )

        assert job.call_args.kwargs["persona"] == "a sly fox"
        plugin.db.get_avatar_persona.assert_called_once_with("acct")

    def test_ambient_storybook_delivers_to_irc_nick_not_account(self, plugin_env, mocker):
        """GIVEN alice authenticated as acct WHEN an ambient storybook fires THEN
        the job delivers to alice (a PM to acct reaches someone else, or no
        one) and the account still rides as identity. Same rule as @story."""
        plugin, mock_irc, mock_msg = plugin_env
        mocker.patch.object(plugin, "_verse_route_for", return_value=None)
        mocker.patch.object(plugin, "_roleplay_sticky_active", return_value=False)
        mocker.patch.object(plugin, "_ambient_inline_story", return_value=False)
        mocker.patch.object(plugin, "_ambient_storybook_brief", return_value="illustrate it")
        plugin.db.get_avatar_persona = mocker.MagicMock(return_value="")
        job = mocker.patch.object(plugin, "_submit_storybook_job")
        mocker.patch.object(plugin, "_ask_impl")
        plugin.registryValue = mocker.MagicMock(
            side_effect=make_registry_side_effect({"verseEnabled": True})
        )
        mock_msg.prefix = "alice!u@h"
        mock_msg.nick = "alice"
        pf = PreflightResult(False, Caller(Identity("alice", "acct"), "#test"))

        plugin._dispatch_with_verse_routing(
            mock_irc, mock_msg, "illustrate it", pf, entry_route="addressed"
        )
        assert job.call_args.kwargs["caller"] == Caller(Identity("alice", "acct"), "#test")

    def test_ambient_question_falls_through_to_chat(self, plugin_env, mocker):
        plugin, mock_irc, mock_msg = plugin_env
        mocker.patch.object(plugin, "_verse_route_for", return_value=None)
        mocker.patch.object(plugin, "_roleplay_sticky_active", return_value=False)
        mocker.patch.object(plugin, "_ambient_inline_story", return_value=False)
        mocker.patch.object(plugin, "_ambient_storybook_brief", return_value=None)
        mocker.patch.object(plugin, "_verse_context_for", return_value=None)
        mocker.patch.object(plugin, "_verse_chat_record_handler", return_value=None)
        job = mocker.patch.object(plugin, "_submit_storybook_job")
        ask = mocker.patch.object(plugin, "_ask_impl")
        plugin.registryValue = mocker.MagicMock(
            side_effect=make_registry_side_effect({"verseEnabled": True})
        )
        mock_msg.prefix = "alice!u@h"
        pf = PreflightResult(False, Caller(Identity("alice", "acct"), "#test"))

        plugin._dispatch_with_verse_routing(
            mock_irc, mock_msg, "who is Dan?", pf, entry_route="addressed"
        )
        job.assert_not_called()
        ask.assert_called_once()

    def test_explicit_ask_does_not_autofire_story(self, plugin_env, mocker):
        """entry_route='ask' is not ambient → the auto-story gate is skipped
        entirely (brief never computed), honouring the explicit command."""
        plugin, mock_irc, mock_msg = plugin_env
        mocker.patch.object(plugin, "_verse_route_for", return_value=None)
        mocker.patch.object(plugin, "_roleplay_sticky_active", return_value=False)
        sb = mocker.patch.object(plugin, "_ambient_storybook_brief")
        mocker.patch.object(plugin, "_verse_context_for", return_value=None)
        mocker.patch.object(plugin, "_verse_chat_record_handler", return_value=None)
        job = mocker.patch.object(plugin, "_submit_storybook_job")
        ask = mocker.patch.object(plugin, "_ask_impl")
        plugin.registryValue = mocker.MagicMock(
            side_effect=make_registry_side_effect({"verseEnabled": True})
        )
        mock_msg.prefix = "alice!u@h"
        pf = PreflightResult(False, Caller(Identity("alice", "acct"), "#test"))

        plugin._dispatch_with_verse_routing(
            mock_irc, mock_msg, "the lads stormed the chippy", pf, entry_route="ask"
        )
        sb.assert_not_called()
        job.assert_not_called()
        ask.assert_called_once()

    # --- handler gates -----------------------------------------------------

    def _build(self, plugin, mock_irc, mock_msg, mocker, *, account="acct"):
        return plugin._storybook_handler(
            irc=mock_irc,
            msg=mock_msg,
            caller=Caller(Identity(mock_msg.nick, account), "#test"),
            persona="a sly fox",
        )

    def test_no_account_returns_error(self, plugin_env, mocker):
        import json

        plugin, mock_irc, mock_msg = plugin_env
        self._enable_storybook(plugin, mocker)
        submit = mocker.patch.object(plugin._llm_executor, "submit")
        handler = self._build(plugin, mock_irc, mock_msg, mocker, account=None)

        out = json.loads(handler({"brief": "a tale"}).content)
        assert out["status"] == "error"
        plugin.llm_service.generate_storybook.assert_not_called()
        submit.assert_not_called()

    def test_missing_draw_capability_returns_error(self, plugin_env, mocker):
        import json

        plugin, mock_irc, mock_msg = plugin_env
        self._enable_storybook(plugin, mocker)
        mocker.patch("llm.plugin.ircdb.checkCapability", return_value=False)
        submit = mocker.patch.object(plugin._llm_executor, "submit")
        handler = self._build(plugin, mock_irc, mock_msg, mocker)

        out = json.loads(handler({"brief": "a tale"}).content)
        assert out["status"] == "error"
        plugin.llm_service.generate_storybook.assert_not_called()
        submit.assert_not_called()

    def test_cooldown_active_returns_error(self, plugin_env, mocker):
        import json

        plugin, mock_irc, mock_msg = plugin_env
        self._enable_storybook(plugin, mocker)
        mocker.patch("llm.plugin.ircdb.checkCapability", return_value=True)
        submit = mocker.patch.object(plugin._llm_executor, "submit")
        # Pre-load the cooldown bucket so the account is already limited.
        plugin._rate_buckets["verse_storybook:acct"] = __import__("collections").deque(
            [time.time()], maxlen=1
        )
        handler = self._build(plugin, mock_irc, mock_msg, mocker)

        out = json.loads(handler({"brief": "a tale"}).content)
        assert out["status"] == "error"
        plugin.llm_service.generate_storybook.assert_not_called()
        submit.assert_not_called()

    def test_per_turn_cap_blocks_second_call(self, plugin_env, mocker):
        import json

        plugin, mock_irc, mock_msg = plugin_env
        self._enable_storybook(plugin, mocker)
        mocker.patch("llm.plugin.ircdb.checkCapability", return_value=True)
        submit = mocker.patch.object(plugin._llm_executor, "submit")
        handler = self._build(plugin, mock_irc, mock_msg, mocker)

        first = json.loads(handler({"brief": "first"}).content)
        assert first["status"] == "ok"
        second = json.loads(handler({"brief": "second"}).content)
        assert second["status"] == "error"
        # Only the first call scheduled a job.
        assert submit.call_count == 1

    def test_one_storybook_per_turn_even_without_cooldown(self, plugin_env, mocker):
        """The per-turn cap bounds image spend on its own: with the cooldown
        at 0 a second call in the same turn is still refused."""
        import json

        plugin, mock_irc, mock_msg = plugin_env
        plugin.registryValue = mocker.MagicMock(
            side_effect=make_registry_side_effect(
                {"verseStorybookEnabled": True, "verseStorybookCooldownSeconds": 0}
            )
        )
        mocker.patch("llm.plugin.ircdb.checkCapability", return_value=True)
        submit = mocker.patch.object(plugin._llm_executor, "submit")
        handler = self._build(plugin, mock_irc, mock_msg, mocker)

        assert json.loads(handler({"brief": "first"}).content)["status"] == "ok"
        second = json.loads(handler({"brief": "second"}).content)
        assert second == {"status": "error", "error": "already told a tale this turn"}
        assert submit.call_count == 1

    def test_brief_reaches_the_job(self, plugin_env, mocker):
        plugin, mock_irc, mock_msg = plugin_env
        self._enable_storybook(plugin, mocker)
        mocker.patch("llm.plugin.ircdb.checkCapability", return_value=True)
        job = mocker.patch.object(plugin, "_submit_storybook_job")

        self._build(plugin, mock_irc, mock_msg, mocker)({"brief": "the lads win"})

        assert job.call_args.kwargs["brief"] == "the lads win"

    def test_happy_path_returns_ok_and_schedules_job(self, plugin_env, mocker):
        import json

        plugin, mock_irc, mock_msg = plugin_env
        self._enable_storybook(plugin, mocker)
        mocker.patch("llm.plugin.ircdb.checkCapability", return_value=True)
        submit = mocker.patch.object(plugin._llm_executor, "submit")
        handler = self._build(plugin, mock_irc, mock_msg, mocker)

        out = json.loads(handler({"brief": "a grand tale"}).content)
        assert out["status"] == "ok"
        # The note must steer the model away from announcing a pending link.
        assert "not announce" in out["note"].lower()
        # Job scheduled exactly once on the executor.
        assert submit.call_count == 1
        assert submit.call_args[0][0] == "verse_storybook"
        # generate_storybook is NOT invoked synchronously in the handler.
        plugin.llm_service.generate_storybook.assert_not_called()

    def test_job_delivers_to_irc_nick_not_account(self, plugin_env, mocker):
        """GIVEN alice authenticated as acct WHEN verse_storybook runs THEN the
        job delivers to alice, not the account (same rule as @story)."""
        plugin, mock_irc, mock_msg = plugin_env
        self._enable_storybook(plugin, mocker)
        mocker.patch("llm.plugin.ircdb.checkCapability", return_value=True)
        job = mocker.patch.object(plugin, "_submit_storybook_job")
        mock_msg.nick = "alice"

        self._build(plugin, mock_irc, mock_msg, mocker)({"brief": "a tale"})

        caller = job.call_args.kwargs["caller"]
        assert caller.identity == Identity("alice", "acct")
        assert caller.reply_target == "#test"

    def test_job_delivers_url_to_channel(self, plugin_env, mocker):
        """The scheduled job posts the storybook URL via the world.ircs path."""
        from llm.service import StorybookResult

        plugin, mock_irc, mock_msg = plugin_env
        self._enable_storybook(plugin, mocker)
        mocker.patch("llm.plugin.ircdb.checkCapability", return_value=True)
        plugin.llm_service.generate_storybook.return_value = StorybookResult(
            url="http://h/x.md", title="A Tale", image_count=2, dropped=0
        )
        # Run the executor job inline so we can observe delivery.
        submit = mocker.patch.object(
            plugin._llm_executor,
            "submit",
            side_effect=lambda label, fn, *a: fn(*a),
        )
        # Make world.ircs yield our mock_irc which is in the channel.
        mock_irc.state.channels = {"#test": mocker.MagicMock()}
        mocker.patch("llm.plugin.world.ircs", [mock_irc])
        safe_queue = mocker.patch.object(plugin, "_safe_queue", return_value=True)

        handler = self._build(plugin, mock_irc, mock_msg, mocker)
        handler({"brief": "a grand tale"})

        assert submit.call_count == 1
        plugin.llm_service.generate_storybook.assert_called_once()
        # Delivered the URL to the channel, not PM'd to the requester.
        line = safe_queue.call_args.args[1]
        assert line.command == "PRIVMSG"
        assert line.args == ("#test", "the tale is told — A Tale: http://h/x.md")


class TestStoryCommand:
    """The @story command: standalone illustrated-storybook generation outside
    verse mode. Gated like @draw (authenticated + llm.draw) plus the shared
    storybook cooldown; fires the same background render+deliver job."""

    def test_story_fires_storybook_job(self, plugin_env, mocker):
        plugin, mock_irc, mock_msg = plugin_env
        mock_irc.state.nickToAccount.return_value = "acct"
        plugin.db.get_avatar_persona.return_value = ""
        job = mocker.patch.object(plugin, "_submit_storybook_job")

        plugin.story(mock_irc, mock_msg, ["illustrated", "tale", "of", "lads"])

        job.assert_called_once()
        assert job.call_args.kwargs["brief"] == "illustrated tale of lads"
        assert job.call_args.kwargs["caller"].reply_target == "#test"

    @pytest.mark.parametrize(("stored", "persona"), [("a sly fox", "a sly fox"), (None, "")])
    def test_story_is_told_in_the_callers_avatar_voice(self, plugin_env, mocker, stored, persona):
        """The stored avatar persona colours @story pages in any channel."""
        plugin, mock_irc, mock_msg = plugin_env
        mock_irc.state.nickToAccount.return_value = "acct"
        plugin.db.get_avatar_persona.return_value = stored
        job = mocker.patch.object(plugin, "_submit_storybook_job")

        plugin.story(mock_irc, mock_msg, ["a", "tale"])

        assert job.call_args.kwargs["persona"] == persona

    def test_story_from_pm_delivers_to_irc_nick_not_account(self, plugin_env, mocker):
        """GIVEN testnick authenticated as acct PMs @story THEN the job is told
        to deliver to testnick; the account still rides as identity. A PM to
        the account name reaches someone else, or no one."""
        plugin, mock_irc, mock_msg = plugin_env
        mock_irc.state.nickToAccount.return_value = "acct"
        mock_msg.args = ("testbot", "@story a tale")
        mock_msg.channel = None
        plugin.db.get_avatar_persona.return_value = ""
        job = mocker.patch.object(plugin, "_submit_storybook_job")

        plugin.story(mock_irc, mock_msg, ["a", "tale"])

        caller = job.call_args.kwargs["caller"]
        assert caller.reply_target == "testnick"
        assert caller.identity.account == "acct"
        plugin.db.get_avatar_persona.assert_called_once_with("acct")

    def test_story_requires_account(self, plugin_env, mocker):
        plugin, mock_irc, mock_msg = plugin_env
        # nickToAccount returns None (default) -> not authenticated.
        job = mocker.patch.object(plugin, "_submit_storybook_job")

        plugin.story(mock_irc, mock_msg, ["a", "tale"])

        mock_irc.error.assert_called_once()
        job.assert_not_called()

    def test_story_cooldown_blocks(self, plugin_env, mocker):
        plugin, mock_irc, mock_msg = plugin_env
        mock_irc.state.nickToAccount.return_value = "acct"
        mocker.patch.object(plugin, "_storybook_cooldown_active", return_value=True)
        err = mocker.patch.object(plugin, "_safe_error")
        job = mocker.patch.object(plugin, "_submit_storybook_job")

        plugin.story(mock_irc, mock_msg, ["a", "tale"])

        err.assert_called_once()
        job.assert_not_called()

    def test_storybook_cooldown_reserve_then_block(self, plugin_env, mocker):
        plugin, _mock_irc, _mock_msg = plugin_env
        # First call reserves the slot (not limited); the second within the
        # window is blocked. A different account is independent. cooldown<=0 or
        # a missing account disables limiting entirely.
        assert plugin._storybook_cooldown_active("acct", 300) is False
        assert plugin._storybook_cooldown_active("acct", 300) is True
        assert plugin._storybook_cooldown_active("other", 300) is False
        assert plugin._storybook_cooldown_active("acct", 0) is False
        assert plugin._storybook_cooldown_active(None, 300) is False


class TestRateLimitPeek:
    """Scheduled fires peek the bucket instead of consuming interactive slots."""

    def test_record_false_does_not_consume_bucket(self, plugin_env):
        plugin, _irc, _msg = plugin_env

        blocked = plugin._check_rate_limit(
            None, "ask", "acct", "", "", "", tier="registered", silent=True, record=False
        )

        assert blocked is False
        with plugin._rate_buckets_lock:
            assert len(plugin._rate_buckets.get("ask:acct", ())) == 0

    def test_record_true_still_consumes(self, plugin_env):
        plugin, _irc, _msg = plugin_env

        plugin._check_rate_limit(None, "ask", "acct", "", "", "", tier="registered", silent=True)

        with plugin._rate_buckets_lock:
            assert len(plugin._rate_buckets.get("ask:acct", ())) == 1
