"""Tests for provider.py, at its interface: chat, search, draw and their errors.

The request bodies are checked against tests/fixtures/provider_wire/, which
holds what litellm 1.103.0 sent for the same calls (recorded offline
2026-10-21). Where this module deliberately sends something else, the test
says so and edits the fixture to match, so every divergence is written down.
"""

from __future__ import annotations

import base64
import copy
import http.client
import io
import json
import urllib.error
import urllib.request
from email.message import Message
from pathlib import Path
from typing import Any

import pytest
from llm import provider
from llm.redirects import NoRedirect

WIRE = Path(__file__).parent / "fixtures" / "provider_wire"

HAIKU = "anthropic/claude-haiku-5-5"
OPUS = "anthropic/claude-opus-5-5"
FABLE = "anthropic/claude-fable-5-1"
FABLE_52 = "anthropic/claude-fable-5-2"
OPUS_56 = "anthropic/claude-opus-5-6"
UNRELEASED = "anthropic/claude-opus-9"
GROK = "xai/grok-4-1-fast-non-reasoning"

SYSTEM = [{"role": "system", "content": "You are vibebot."}]
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search_web",
            "description": "Search the web.",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            },
        },
    }
]
THINK = [{"type": "thinking", "thinking": "", "signature": "sig-abc"}]
TOOL_TURN = [
    {"role": "user", "content": "weather in toronto?"},
    {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {
                "id": "toolu_1",
                "type": "function",
                "function": {"name": "search_web", "arguments": '{"query":"toronto weather"}'},
            },
            {
                "id": "toolu_2",
                "type": "function",
                "function": {"name": "search_web", "arguments": '{"query":"toronto forecast"}'},
            },
        ],
        "thinking_blocks": THINK,
    },
    {"role": "tool", "tool_call_id": "toolu_1", "content": "5C cloudy"},
    {"role": "tool", "tool_call_id": "toolu_2", "content": "rain tomorrow"},
]


def wire(name: str) -> dict[str, Any]:
    return json.loads((WIRE / f"{name}-1.json").read_text())


class FakePost:
    """Stands in for provider._post: records each request, returns ``reply``."""

    def __init__(self, reply: dict[str, Any] | None = None) -> None:
        self.reply = reply if reply is not None else {}
        self.calls: list[dict[str, Any]] = []

    def __call__(self, url, headers, body, *, timeout, provider):  # noqa: ANN001
        self.calls.append({"url": url, "headers": headers, "body": copy.deepcopy(body)})
        return self.reply

    @property
    def body(self) -> dict[str, Any]:
        return self.calls[-1]["body"]


@pytest.fixture
def post(monkeypatch: pytest.MonkeyPatch) -> FakePost:
    fake = FakePost()
    monkeypatch.setattr(provider, "_post", fake)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test-key-0123456789")
    monkeypatch.setenv("XAI_API_KEY", "xai-test-key-0123456789abcdef")
    return fake


def _without_custom_type(body: dict[str, Any]) -> dict[str, Any]:
    # litellm stamps "type": "custom" on every tool; the API's default.
    for tool in body.get("tools", []):
        tool.pop("type", None)
    return body


# ---------------------------------------------------------------------------
# Anthropic requests
# ---------------------------------------------------------------------------


class TestAnthropicRequest:
    def test_tool_loop_step_matches_litellm(self, post: FakePost) -> None:
        provider.chat(
            HAIKU,
            SYSTEM + TOOL_TURN,
            timeout=30,
            tools=TOOLS,
            tool_choice="required",
            max_tokens=400,
        )
        expected = _without_custom_type(wire("haiku_assistant_step")["body"])
        # litellm filled the empty assistant text with a placeholder sentence
        # the model then read. A tool-call-only turn needs no text block.
        assistant = expected["messages"][1]["content"]
        expected["messages"][1]["content"] = [b for b in assistant if b.get("type") != "text"]
        assert post.body == expected
        assert post.calls[-1]["url"] == "https://api.anthropic.com/v1/messages"
        assert post.calls[-1]["headers"]["anthropic-version"] == "2023-06-01"

    def test_forced_tool_choice(self, post: FakePost) -> None:
        provider.chat(
            HAIKU,
            SYSTEM + [{"role": "user", "content": "search cats"}],
            timeout=30,
            tools=TOOLS,
            tool_choice={"type": "function", "function": {"name": "search_web"}},
        )
        expected = _without_custom_type(wire("haiku_forced_tool")["body"])
        expected["max_tokens"] = provider.DEFAULT_MAX_TOKENS  # litellm: the 128K ceiling
        assert post.body == expected

    @pytest.mark.parametrize("model", [OPUS, OPUS_56, FABLE, FABLE_52, UNRELEASED])
    @pytest.mark.parametrize(
        "choice", ["required", {"type": "function", "function": {"name": "search_web"}}]
    )
    def test_forced_tool_choice_is_sent_as_auto_unless_the_model_is_known_to_take_it(
        self, post: FakePost, model: str, choice: str | dict[str, Any]
    ) -> None:
        # Opus 5.5 and Fable 5.1/5.2 answer tool_choice "any" or "tool" with a
        # 400; Fable 5.2 did so in prod on every forced search (2026-11-23), and
        # Opus 5.6 on every search and reminder request (2026-12-31). A model
        # released after this code must not do it a third time.
        provider.chat(
            model,
            SYSTEM + [{"role": "user", "content": "search cats"}],
            timeout=30,
            tools=TOOLS,
            tool_choice=choice,
        )
        assert post.body["tool_choice"] == {"type": "auto"}

    @pytest.mark.parametrize("model", [OPUS, FABLE])
    def test_tool_choice_none_still_reaches_models_that_reject_forcing(
        self, post: FakePost, model: str
    ) -> None:
        provider.chat(
            model,
            SYSTEM + [{"role": "user", "content": "pick"}],
            timeout=30,
            tools=TOOLS,
            tool_choice="none",
        )
        assert post.body["tool_choice"] == {"type": "none"}

    @pytest.mark.parametrize("name", ["haiku_no_max_tokens", "haiku_vision"])
    def test_default_max_tokens(self, post: FakePost, name: str) -> None:
        messages = {
            "haiku_no_max_tokens": SYSTEM + [{"role": "user", "content": "hi"}],
            "haiku_vision": SYSTEM
            + [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "what is this"},
                        {
                            "type": "image_url",
                            "image_url": {"url": "https://bot.hextalk.org/favicon.ico"},
                        },
                    ],
                }
            ],
        }[name]
        provider.chat(HAIKU, messages, timeout=30)
        expected = wire(name)["body"]
        expected["max_tokens"] = provider.DEFAULT_MAX_TOKENS
        # Always cached here; litellm only marked what the caller marked.
        expected["system"][0]["cache_control"] = {"type": "ephemeral"}
        expected["cache_control"] = {"type": "ephemeral"}
        assert post.body == expected

    def test_tool_choice_none(self, post: FakePost) -> None:
        provider.chat(
            HAIKU,
            SYSTEM + [{"role": "user", "content": "pick"}],
            timeout=30,
            tools=TOOLS,
            tool_choice="none",
        )
        assert post.body["tool_choice"] == wire("haiku_tool_choice_none")["body"]["tool_choice"]

    def test_json_schema_uses_output_config(self, post: FakePost) -> None:
        schema = wire("haiku_json_schema")["body"]["output_format"]["schema"]
        provider.chat(
            HAIKU, SYSTEM + [{"role": "user", "content": "extract"}], timeout=15, json_reply=schema
        )
        # litellm sent the deprecated output_format under an old beta header.
        assert post.body["output_config"] == {"format": {"type": "json_schema", "schema": schema}}
        assert "output_format" not in post.body
        assert "anthropic-beta" not in post.calls[-1]["headers"]

    def test_json_object_has_no_anthropic_switch(self, post: FakePost) -> None:
        provider.chat(
            HAIKU, SYSTEM + [{"role": "user", "content": "x"}], timeout=30, json_reply=True
        )
        assert "output_config" not in post.body

    def test_system_messages_hoisted_and_first_one_cached(self, post: FakePost) -> None:
        provider.chat(
            HAIKU,
            [
                {"role": "system", "content": "A"},
                {"role": "user", "content": "u1"},
                {"role": "assistant", "content": "I see the context."},
                {"role": "system", "content": "B late"},
                {"role": "user", "content": "u2"},
            ],
            timeout=30,
        )
        expected = wire("multi_system")["body"]
        assert [b["text"] for b in post.body["system"]] == [b["text"] for b in expected["system"]]
        assert post.body["system"][0]["cache_control"] == {"type": "ephemeral"}
        assert "cache_control" not in post.body["system"][1]
        assert post.body["messages"] == expected["messages"]

    # The Messages API rejects an empty text block, and empty message content,
    # with a 400, so empty input must leave nothing on the wire.

    def test_empty_system_message_is_dropped_and_breakpoint_skips_it(self, post: FakePost) -> None:
        provider.chat(
            HAIKU,
            [
                {"role": "system", "content": ""},
                {"role": "system", "content": "A"},
                {"role": "user", "content": "u"},
            ],
            timeout=30,
        )
        assert post.body["system"] == [
            {"type": "text", "text": "A", "cache_control": {"type": "ephemeral"}}
        ]

    def test_empty_turn_adds_nothing_and_neighbours_merge(self, post: FakePost) -> None:
        provider.chat(
            HAIKU,
            [
                {"role": "user", "content": "a"},
                {"role": "assistant", "content": ""},
                {"role": "user", "content": "b"},
            ],
            timeout=30,
        )
        assert post.body["messages"] == [
            {
                "role": "user",
                "content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}],
            }
        ]

    def test_image_only_user_message_sends_no_empty_text_block(self, post: FakePost) -> None:
        url = "https://h/cat.png"
        provider.chat(
            HAIKU,
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": ""},
                        {"type": "image_url", "image_url": {"url": url}},
                    ],
                }
            ],
            timeout=30,
        )
        assert post.body["messages"] == [
            {"role": "user", "content": [{"type": "image", "source": {"type": "url", "url": url}}]}
        ]

    def test_inline_image_is_sent_as_base64(self, post: FakePost) -> None:
        provider.chat(
            HAIKU,
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "what is this"},
                        {
                            "type": "image_url",
                            "image_url": {"url": "data:image/webp;base64,UklGRg=="},
                        },
                    ],
                }
            ],
            timeout=30,
        )
        assert post.body["messages"][0]["content"][1] == {
            "type": "image",
            "source": {"type": "base64", "media_type": "image/webp", "data": "UklGRg=="},
        }

    def test_missing_key_is_auth_failure(
        self, post: FakePost, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("ANTHROPIC_API_KEY")
        with pytest.raises(provider.AuthenticationError, match="ANTHROPIC_API_KEY"):
            provider.chat(HAIKU, [{"role": "user", "content": "x"}], timeout=30)
        assert post.calls == []

    def test_unknown_provider(self, post: FakePost) -> None:
        with pytest.raises(provider.BadRequestError):
            provider.chat("gemini/gemini-3-flash", [{"role": "user", "content": "x"}], timeout=30)


# ---------------------------------------------------------------------------
# Anthropic replies
# ---------------------------------------------------------------------------


ANTHROPIC_TOOL_REPLY = {
    "id": "msg_1",
    "type": "message",
    "role": "assistant",
    "content": [
        {"type": "thinking", "thinking": "", "signature": "sig-xyz"},
        {"type": "text", "text": "Looking."},
        {"type": "tool_use", "id": "toolu_9", "name": "search_web", "input": {"query": "cats"}},
    ],
    "stop_reason": "tool_use",
    "usage": {
        "input_tokens": 100,
        "cache_creation_input_tokens": 1000,
        "cache_read_input_tokens": 4000,
        "output_tokens": 50,
    },
}


class TestAnthropicReply:
    def test_reply_fields(self, post: FakePost) -> None:
        post.reply = ANTHROPIC_TOOL_REPLY
        reply = provider.chat(HAIKU, [{"role": "user", "content": "x"}], timeout=30, tools=TOOLS)
        assert reply.text == "Looking."
        assert reply.finish_reason == "tool_calls"
        assert reply.tool_calls == (
            provider.ToolCall(id="toolu_9", name="search_web", arguments='{"query": "cats"}'),
        )
        assert reply.usage == provider.Usage(
            input_tokens=5100, output_tokens=50, cached_tokens=4000
        )
        # 100×0.10 + 1000×0.125 + 4000×0.01 + 50×0.50, per million
        assert reply.cost == pytest.approx((10 + 125 + 40 + 25) / 1e6)

    @pytest.mark.parametrize(
        ("model", "per_million"),
        [
            # 100 fresh, 1000 cache-written, 4000 cache-read, 50 output.
            ("anthropic/claude-sonnet-5-5", 100 * 2.00 + 1000 * 2.50 + 4000 * 0.10 + 50 * 10.00),
            ("anthropic/claude-sonnet-5-6", 100 * 2.00 + 1000 * 2.50 + 4000 * 0.10 + 50 * 10.00),
            (OPUS_56, 100 * 4.00 + 1000 * 5.00 + 4000 * 0.20 + 50 * 20.00),
            (OPUS, 100 * 4.00 + 1000 * 5.00 + 4000 * 0.20 + 50 * 20.00),
            (FABLE, 100 * 10.00 + 1000 * 12.50 + 4000 * 0.25 + 50 * 50.00),
            (FABLE_52, 100 * 8.00 + 1000 * 10.00 + 4000 * 0.20 + 50 * 40.00),
        ],
    )
    def test_sonnet_opus_and_fable_spend_is_booked_at_list_price(
        self, post: FakePost, model: str, per_million: float
    ) -> None:
        post.reply = ANTHROPIC_TOOL_REPLY
        reply = provider.chat(model, [{"role": "user", "content": "x"}], timeout=30, tools=TOOLS)
        assert reply.cost == pytest.approx(per_million / 1e6)

    def test_turn_round_trips_thinking_verbatim(self, post: FakePost) -> None:
        post.reply = ANTHROPIC_TOOL_REPLY
        messages: list[dict[str, Any]] = [{"role": "user", "content": "x"}]
        reply = provider.chat(HAIKU, messages, timeout=30, tools=TOOLS)
        messages += [reply.turn(), {"role": "tool", "tool_call_id": "toolu_9", "content": "meow"}]
        provider.chat(HAIKU, messages, timeout=30, tools=TOOLS)
        assistant, results = post.body["messages"][1], post.body["messages"][2]
        assert assistant == {"role": "assistant", "content": ANTHROPIC_TOOL_REPLY["content"]}
        assert results["content"] == [
            {"type": "tool_result", "tool_use_id": "toolu_9", "content": "meow"}
        ]

    def test_turn_drops_thinking_for_xai(self, post: FakePost) -> None:
        post.reply = ANTHROPIC_TOOL_REPLY
        reply = provider.chat(HAIKU, [{"role": "user", "content": "x"}], timeout=30)
        post.reply = {"choices": [{"message": {"content": "ok"}}]}
        provider.chat(GROK, [{"role": "user", "content": "x"}, reply.turn()], timeout=30)
        assert "thinking_blocks" not in post.body["messages"][1]

    @pytest.mark.parametrize(
        ("stop_reason", "finish"),
        [("end_turn", "stop"), ("max_tokens", "length"), ("refusal", "refusal"), (None, "stop")],
    )
    def test_finish_reason(self, post: FakePost, stop_reason: str | None, finish: str) -> None:
        post.reply = {"content": [], "stop_reason": stop_reason}
        assert (
            provider.chat(HAIKU, [{"role": "user", "content": "x"}], timeout=30).finish_reason
            == finish
        )

    def test_unpriced_model_books_zero_and_warns_once(
        self, post: FakePost, caplog: pytest.LogCaptureFixture
    ) -> None:
        # A missing price must never break chat: the reply still arrives.
        post.reply = {
            "content": [{"type": "text", "text": "hi"}],
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 5, "output_tokens": 2},
        }
        provider._unpriced.discard("anthropic/claude-unknown")
        for _ in range(2):
            reply = provider.chat(
                "anthropic/claude-unknown", [{"role": "user", "content": "x"}], timeout=30
            )
            assert (reply.text, reply.cost) == ("hi", 0.0)
        assert sum("claude-unknown" in r.message for r in caplog.records) == 1


# ---------------------------------------------------------------------------
# Advisor tool
# ---------------------------------------------------------------------------

# Interleaved as the API returns it: the consult sits between the executor's
# own text and its tool call, and the advice is encrypted.
ADVISED_REPLY = {
    "content": [
        {"type": "thinking", "thinking": "", "signature": "sig-1"},
        {"type": "text", "text": "Let me check."},
        {"type": "server_tool_use", "id": "srvtoolu_1", "name": "advisor", "input": {}},
        {
            "type": "advisor_tool_result",
            "tool_use_id": "srvtoolu_1",
            "content": {"type": "advisor_redacted_result", "encrypted_content": "EqQB..."},
        },
        {"type": "text", "text": " Searching."},
        {"type": "tool_use", "id": "toolu_9", "name": "search_web", "input": {"query": "cats"}},
    ],
    "stop_reason": "tool_use",
    "usage": {
        "input_tokens": 1000,
        "output_tokens": 100,
        "iterations": [
            {"type": "message", "input_tokens": 400, "output_tokens": 40},
            {
                "type": "advisor_message",
                "model": "claude-opus-5-5",
                "input_tokens": 800,
                "cache_read_input_tokens": 200,
                "output_tokens": 1500,
            },
            {"type": "message", "input_tokens": 600, "output_tokens": 60},
        ],
    },
}


class TestAdvisor:
    def test_advisor_rides_as_a_capped_server_tool_under_its_beta(self, post: FakePost) -> None:
        provider.chat(HAIKU, [{"role": "user", "content": "x"}], timeout=30, advisor=OPUS)
        assert post.body["tools"] == [
            {
                "type": "advisor_20260301",
                "name": "advisor",
                "model": "claude-opus-5-5",
                "max_uses": 1,
                "max_tokens": provider.ADVISOR_MAX_TOKENS,
            }
        ]
        assert post.calls[-1]["headers"]["anthropic-beta"] == "advisor-tool-2026-03-01"

    def test_no_advisor_no_beta_header(self, post: FakePost) -> None:
        provider.chat(HAIKU, [{"role": "user", "content": "x"}], timeout=30, tools=TOOLS)
        assert "anthropic-beta" not in post.calls[-1]["headers"]
        assert [t["name"] for t in post.body["tools"]] == ["search_web"]

    def test_consult_is_booked_at_the_advisors_rates(
        self, post: FakePost, caplog: pytest.LogCaptureFixture
    ) -> None:
        post.reply = ADVISED_REPLY
        provider._unpriced.discard("anthropic/")
        reply = provider.chat(HAIKU, [{"role": "user", "content": "x"}], timeout=30, advisor=OPUS)
        # The executor's own iterations are already in the top-level totals;
        # they are neither priced twice nor mistaken for an unpriced model.
        assert not any("price" in r.message for r in caplog.records)
        # Haiku on the top-level totals: 1000×0.10 + 100×0.50.
        # Opus on its iteration: 800×4.00 + 200×0.20 + 1500×20.00.
        executor = 1000 * 0.10 + 100 * 0.50
        advisor = 800 * 4.00 + 200 * 0.20 + 1500 * 20.00
        assert reply.cost == pytest.approx((executor + advisor) / 1e6)
        assert reply.usage == provider.Usage(input_tokens=1000, output_tokens=100)
        assert reply.advisor_called
        assert reply.text == "Let me check. Searching."

    def test_consult_usage_missing_fields_count_as_zero(self, post: FakePost) -> None:
        def consult(**tokens: int) -> dict[str, Any]:
            return {"type": "advisor_message", "model": "claude-opus-5-5", **tokens}

        post.reply = {
            "content": [],
            "stop_reason": "end_turn",
            "usage": {
                "iterations": [
                    consult(output_tokens=1000),
                    consult(input_tokens=1000, cache_creation_input_tokens=100),
                ]
            },
        }
        reply = provider.chat(HAIKU, [{"role": "user", "content": "x"}], timeout=30, advisor=OPUS)
        assert reply.cost == pytest.approx((1000 * 20.00 + 1000 * 4.00 + 100 * 5.00) / 1e6)

    def test_next_step_replays_the_consult_verbatim_and_in_order(self, post: FakePost) -> None:
        post.reply = ADVISED_REPLY
        messages: list[dict[str, Any]] = [{"role": "user", "content": "x"}]
        reply = provider.chat(HAIKU, messages, timeout=30, tools=TOOLS, advisor=OPUS)
        messages += [reply.turn(), {"role": "tool", "tool_call_id": "toolu_9", "content": "meow"}]
        provider.chat(HAIKU, messages, timeout=30, tools=TOOLS)
        assert post.body["messages"][1] == {
            "role": "assistant",
            "content": ADVISED_REPLY["content"],
        }

    def test_pause_turn_is_a_pause_not_a_finished_reply(self, post: FakePost) -> None:
        pending = {"type": "server_tool_use", "id": "srvtoolu_1", "name": "advisor", "input": {}}
        post.reply = {"content": [pending], "stop_reason": "pause_turn"}
        reply = provider.chat(HAIKU, [{"role": "user", "content": "x"}], timeout=30, advisor=OPUS)
        assert reply.finish_reason == "pause"
        assert not reply.advisor_called
        assert reply.turn()["anthropic_content"] == [pending]

    def test_a_turn_without_a_consult_carries_no_raw_content(self, post: FakePost) -> None:
        post.reply = ANTHROPIC_TOOL_REPLY
        reply = provider.chat(HAIKU, [{"role": "user", "content": "x"}], timeout=30, advisor=OPUS)
        assert "anthropic_content" not in reply.turn()
        assert not reply.advisor_called

    def test_xai_never_sees_the_raw_content(self, post: FakePost) -> None:
        post.reply = ADVISED_REPLY
        reply = provider.chat(HAIKU, [{"role": "user", "content": "x"}], timeout=30, advisor=OPUS)
        post.reply = {"choices": [{"message": {"content": "ok"}}]}
        provider.chat(GROK, [{"role": "user", "content": "x"}, reply.turn()], timeout=30)
        assert "anthropic_content" not in post.body["messages"][1]

    def test_unpriced_advisor_books_only_the_executor(self, post: FakePost) -> None:
        post.reply = {
            "content": [],
            "stop_reason": "end_turn",
            "usage": {
                "input_tokens": 1000,
                "output_tokens": 0,
                "iterations": [
                    {"type": "advisor_message", "model": "claude-x", "output_tokens": 9}
                ],
            },
        }
        reply = provider.chat(HAIKU, [{"role": "user", "content": "x"}], timeout=30)
        assert reply.cost == pytest.approx(1000 * 0.10 / 1e6)

    @pytest.mark.parametrize(
        ("executor", "advisor", "allowed"),
        [
            (HAIKU, OPUS, True),
            (HAIKU, "anthropic/claude-sonnet-5-5", True),
            (HAIKU, HAIKU, True),
            (OPUS, OPUS, True),
            (OPUS, FABLE, True),
            (OPUS, "anthropic/claude-sonnet-5-5", False),
            (FABLE, OPUS, False),
            (FABLE_52, FABLE_52, True),
            (FABLE_52, OPUS, False),
            (GROK, OPUS, False),
            (HAIKU, GROK, False),
            ("anthropic/claude-unknown", OPUS, False),
            (HAIKU, "anthropic/claude-unknown", False),
        ],
    )
    def test_advisor_pairs(self, executor: str, advisor: str, allowed: bool) -> None:
        assert provider.advisor_pairs(executor, advisor) is allowed


# ---------------------------------------------------------------------------
# xAI chat
# ---------------------------------------------------------------------------


class TestXaiChat:
    def test_tool_loop_step_matches_litellm(self, post: FakePost) -> None:
        provider.chat(
            GROK,
            SYSTEM + TOOL_TURN,
            timeout=30,
            tools=TOOLS,
            tool_choice="required",
            max_tokens=400,
            cache_key="abc",
        )
        captured = wire("grok_completion")
        expected = captured["body"]
        # litellm passed Anthropic's thinking blocks to xAI, which ignored them.
        del expected["messages"][2]["thinking_blocks"]
        # Recorded with temperature=0.9; temperature is no longer sent.
        del expected["temperature"]
        assert post.body == expected
        # Cache routing rides on the documented prompt_cache_key body field
        # alone; the x-grok-conv-id header litellm also sent is dropped.
        assert "x-grok-conv-id" not in post.calls[-1]["headers"]
        assert post.calls[-1]["url"] == captured["url"]

    @pytest.mark.parametrize("tools", [None, []])
    def test_toolless_call_sends_no_tools_key(
        self, post: FakePost, tools: list[dict[str, Any]] | None
    ) -> None:
        # Verse, the meme picker and JSON calls send no tools. litellm left
        # the key out, and an OpenAI-compatible API wants a non-empty array
        # whenever "tools" is present.
        provider.chat(GROK, [{"role": "user", "content": "x"}], timeout=30, tools=tools)
        assert post.body == {
            "model": "grok-4-1-fast-non-reasoning",
            "messages": [{"role": "user", "content": "x"}],
        }

    def test_json_reply(self, post: FakePost) -> None:
        provider.chat(GROK, [{"role": "user", "content": "x"}], timeout=30, json_reply=True)
        assert post.body["response_format"] == {"type": "json_object"}
        provider.chat(
            GROK, [{"role": "user", "content": "x"}], timeout=30, json_reply={"type": "object"}
        )
        assert post.body["response_format"]["json_schema"]["schema"] == {"type": "object"}

    def test_reply_and_ticks_cost(self, post: FakePost) -> None:
        post.reply = {
            "id": "c1",
            "choices": [
                {
                    "finish_reason": "tool_calls",
                    "message": {
                        "content": None,
                        "tool_calls": [
                            {"id": "call_1", "function": {"name": "search_web", "arguments": "{}"}}
                        ],
                    },
                }
            ],
            "usage": {
                "prompt_tokens": 1000,
                "completion_tokens": 10,
                "prompt_tokens_details": {"cached_tokens": 800},
                "cost_in_usd_ticks": 5_000_000,
            },
        }
        reply = provider.chat(GROK, [{"role": "user", "content": "x"}], timeout=30)
        assert reply.text == ""
        assert reply.tool_calls == (provider.ToolCall("call_1", "search_web", "{}"),)
        assert reply.usage == provider.Usage(1000, 10, 800)
        assert reply.cost == pytest.approx(0.0005)

    @pytest.mark.parametrize(("finish", "expected"), [("length", "length"), (None, "stop")])
    def test_finish_reason(self, post: FakePost, finish: str | None, expected: str) -> None:
        # A cut-off reply must stay "length": callers drop truncated text.
        choice: dict[str, Any] = {"message": {"content": "partial"}}
        if finish is not None:
            choice["finish_reason"] = finish
        post.reply = {"choices": [choice]}
        reply = provider.chat(GROK, [{"role": "user", "content": "x"}], timeout=30)
        assert reply.finish_reason == expected

    def test_tool_call_arguments_pass_through(self, post: FakePost) -> None:
        # Running a tool with empty args is dangerous: some destructive tools
        # take no required args.
        post.reply = {
            "choices": [
                {
                    "finish_reason": "tool_calls",
                    "message": {
                        "tool_calls": [
                            {
                                "id": "c1",
                                "function": {"name": "search_web", "arguments": '{"query":"x"}'},
                            },
                            {"id": "c2", "function": {"name": "list_reminders"}},
                        ]
                    },
                }
            ]
        }
        reply = provider.chat(GROK, [{"role": "user", "content": "x"}], timeout=30)
        assert reply.tool_calls == (
            provider.ToolCall("c1", "search_web", '{"query":"x"}'),
            provider.ToolCall("c2", "list_reminders", "{}"),
        )

    def test_table_cost_without_ticks(self, post: FakePost) -> None:
        post.reply = {
            "choices": [{"message": {"content": "hi"}}],
            "usage": {
                "prompt_tokens": 1000,
                "completion_tokens": 10,
                "prompt_tokens_details": {"cached_tokens": 800},
                "completion_tokens_details": {"reasoning_tokens": 90},
            },
        }
        reply = provider.chat(
            "xai/grok-4-1-fast-reasoning", [{"role": "user", "content": "x"}], timeout=30
        )
        # Reasoning counts as output, as litellm reported it.
        assert reply.usage.output_tokens == 100
        # 200 fresh × 1.25 + 800 cached × 0.20 + 100 output × 2.50, per million
        assert reply.cost == pytest.approx((250 + 160 + 250) / 1e6)

    def test_unpriced_model_books_zero_and_warns_once(
        self, post: FakePost, caplog: pytest.LogCaptureFixture
    ) -> None:
        post.reply = {"choices": [{"message": {"content": "hi"}}], "usage": {"prompt_tokens": 5}}
        provider._unpriced.discard("xai/grok-unknown")
        for _ in range(2):
            assert (
                provider.chat(
                    "xai/grok-unknown", [{"role": "user", "content": "x"}], timeout=30
                ).cost
                == 0
            )
        assert sum("grok-unknown" in r.message for r in caplog.records) == 1


# ---------------------------------------------------------------------------
# search
# ---------------------------------------------------------------------------


class TestSearch:
    def test_request(self, post: FakePost) -> None:
        provider.search("xai/grok-4.3", "news today", timeout=60, cache_key="abc")
        captured = wire("grok_responses")
        assert post.calls[-1]["url"] == captured["url"]
        assert post.body["tools"] == captured["body"]["tools"]
        assert post.body["prompt_cache_key"] == "abc"
        assert post.body["input"] == "news today"

    def test_reply(self, post: FakePost) -> None:
        post.reply = {
            "output": [
                {"type": "web_search_call", "status": "completed"},
                {
                    "type": "message",
                    "content": [{"type": "output_text", "text": "It rained.", "annotations": []}],
                },
            ],
            "usage": {"input_tokens": 50, "output_tokens": 5, "cost_in_usd_ticks": 1_000_000},
        }
        reply = provider.search("xai/grok-4.3", "q", timeout=60)
        assert (reply.text, reply.grounded) == ("It rained.", True)
        assert reply.usage == provider.Usage(50, 5, 0)
        assert reply.cost == pytest.approx(0.0001)

    def test_table_cost_without_ticks(self, post: FakePost) -> None:
        post.reply = {
            "output": [{"type": "message", "content": [{"type": "output_text", "text": "x"}]}],
            "usage": {
                "input_tokens": 1000,
                "input_tokens_details": {"cached_tokens": 800},
                "output_tokens": 10,
            },
        }
        reply = provider.search("xai/grok-4.3", "q", timeout=60)
        assert reply.usage == provider.Usage(1000, 10, 800)
        # 200 fresh × 1.25 + 800 cached × 0.20 + 10 output × 2.50, per million
        assert reply.cost == pytest.approx((250 + 160 + 25) / 1e6)

    def test_citations_alone_ground_the_reply(self, post: FakePost) -> None:
        # A reply that cites results consulted the web, even when the output
        # carries no *search* item; it still earns the grounding icon.
        post.reply = {
            "output": [
                {
                    "type": "message",
                    "content": [
                        {
                            "type": "output_text",
                            "text": "It rained.",
                            "annotations": [{"type": "url_citation", "url": "https://a.example"}],
                        }
                    ],
                }
            ]
        }
        reply = provider.search("xai/grok-4.3", "q", timeout=60)
        assert (reply.text, reply.grounded) == ("It rained.", True)

    def test_ungrounded(self, post: FakePost) -> None:
        post.reply = {
            "output": [{"type": "message", "content": [{"type": "output_text", "text": "x"}]}]
        }
        assert provider.search("xai/grok-4.3", "q", timeout=60).grounded is False

    def test_needs_a_provider_with_search(self, post: FakePost) -> None:
        with pytest.raises(provider.BadRequestError):
            provider.search("openai/gpt-5", "q", timeout=60)
        assert post.calls == []


def _searched_reply(*, searches: int = 1, stop: str = "end_turn") -> dict[str, Any]:
    """A Messages reply in which Claude announced, searched, then answered."""
    return {
        "content": [
            {"type": "text", "text": "I'll look that up."},
            {
                "type": "server_tool_use",
                "id": "srvtoolu_1",
                "name": "web_search",
                "input": {"query": "toronto weather"},
            },
            {
                "type": "web_search_tool_result",
                "tool_use_id": "srvtoolu_1",
                "content": [
                    {"type": "web_search_result", "url": "https://a.example", "title": "A"}
                ],
            },
            {"type": "text", "text": "It is "},
            {
                "type": "text",
                "text": "5C and cloudy",
                "citations": [{"type": "web_search_result_location", "url": "https://a.example"}],
            },
            {"type": "text", "text": "."},
        ],
        "stop_reason": stop,
        "usage": {
            "input_tokens": 1000,
            "output_tokens": 100,
            "server_tool_use": {"web_search_requests": searches},
        },
    }


class TestAnthropicSearch:
    """Search on an anthropic/ model runs Anthropic's own web tools."""

    def test_request_offers_web_search_and_fetch(self, post: FakePost) -> None:
        post.reply = _searched_reply()
        provider.search(HAIKU, "weather in toronto?", timeout=60, cache_key="ignored")
        call = post.calls[-1]
        assert call["url"] == "https://api.anthropic.com/v1/messages"
        assert call["headers"]["x-api-key"] == "sk-ant-test-key-0123456789"
        assert "anthropic-beta" not in call["headers"]
        assert call["body"]["model"] == "claude-haiku-5-5"
        assert call["body"]["messages"] == [{"role": "user", "content": "weather in toronto?"}]
        assert [(t["type"], t["name"]) for t in call["body"]["tools"]] == [
            ("web_search_20250305", "web_search"),
            ("web_fetch_20250910", "web_fetch"),
        ]
        assert "prompt_cache_key" not in call["body"]

    def test_answer_is_the_text_after_the_last_result(self, post: FakePost) -> None:
        post.reply = _searched_reply()
        reply = provider.search(HAIKU, "q", timeout=60)
        assert reply.text == "It is 5C and cloudy."
        assert reply.grounded is True

    def test_each_search_adds_a_cent_to_the_token_cost(self, post: FakePost) -> None:
        post.reply = _searched_reply(searches=2)
        reply = provider.search(HAIKU, "q", timeout=60)
        # 1000 input × $0.10 + 100 output × $0.50, per million, plus 2 × $0.01
        assert reply.usage == provider.Usage(1000, 100, 0)
        assert reply.cost == pytest.approx((100 + 50) / 1e6 + 0.02)

    def test_a_failed_search_does_not_ground_the_reply(self, post: FakePost) -> None:
        post.reply = {
            "content": [
                {"type": "server_tool_use", "id": "s1", "name": "web_search", "input": {}},
                {
                    "type": "web_search_tool_result",
                    "tool_use_id": "s1",
                    "content": {
                        "type": "web_search_tool_result_error",
                        "error_code": "unavailable",
                    },
                },
                {"type": "text", "text": "I couldn't search."},
            ],
            "stop_reason": "end_turn",
        }
        reply = provider.search(HAIKU, "q", timeout=60)
        assert (reply.text, reply.grounded) == ("I couldn't search.", False)

    def test_a_fetched_page_grounds_the_reply(self, post: FakePost) -> None:
        post.reply = {
            "content": [
                {"type": "server_tool_use", "id": "f1", "name": "web_fetch", "input": {}},
                {
                    "type": "web_fetch_tool_result",
                    "tool_use_id": "f1",
                    "content": {"type": "web_fetch_result", "url": "https://a.example"},
                },
                {"type": "text", "text": "The page says hi."},
            ],
            "stop_reason": "end_turn",
        }
        reply = provider.search(HAIKU, "summarize https://a.example", timeout=60)
        assert (reply.text, reply.grounded) == ("The page says hi.", True)

    def test_a_paused_turn_is_sent_back_to_finish(
        self, post: FakePost, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        paused = {
            "content": [{"type": "server_tool_use", "id": "s1", "name": "web_search", "input": {}}],
            "stop_reason": "pause_turn",
            "usage": {
                "input_tokens": 10,
                "output_tokens": 1,
                "server_tool_use": {"web_search_requests": 1},
            },
        }
        replies = [paused, _searched_reply(searches=1)]
        fake = FakePost()

        def answer(url, headers, body, *, timeout, provider):  # noqa: ANN001
            fake(url, headers, body, timeout=timeout, provider=provider)
            return replies[len(fake.calls) - 1]

        monkeypatch.setattr(provider, "_post", answer)
        reply = provider.search(HAIKU, "q", timeout=60)
        assert len(fake.calls) == 2
        resumed = fake.calls[1]["body"]["messages"]
        assert resumed == [
            {"role": "user", "content": "q"},
            {"role": "assistant", "content": paused["content"]},
        ]
        assert reply.text == "It is 5C and cloudy."
        assert reply.usage == provider.Usage(1010, 101, 0)
        assert reply.cost == pytest.approx((101 + 50.5) / 1e6 + 0.02)

    def test_resumes_stop_after_two(self, post: FakePost) -> None:
        post.reply = {"content": [], "stop_reason": "pause_turn"}
        provider.search(HAIKU, "q", timeout=60)
        assert len(post.calls) == 3

    def test_a_refusal_raises(self, post: FakePost) -> None:
        post.reply = {"content": [], "stop_reason": "refusal"}
        with pytest.raises(provider.RefusalError):
            provider.search(HAIKU, "q", timeout=60)


# ---------------------------------------------------------------------------
# draw
# ---------------------------------------------------------------------------


class TestDraw:
    def test_xai_request(self, post: FakePost) -> None:
        provider.draw(
            "xai/grok-imagine-image", "a cat", timeout=60, aspect_ratio="9:16", hires=True
        )
        expected = wire("grok_image")["body"]
        expected["response_format"] = "b64_json"  # bytes back, no second download
        assert post.body == expected
        assert post.calls[-1]["url"] == "https://api.x.ai/v1/images/generations"

    def test_xai_edit(self, post: FakePost) -> None:
        provider.draw("xai/grok-imagine-image", "add a hat", timeout=60, edit_url="https://h/x.png")
        assert post.calls[-1]["url"] == "https://api.x.ai/v1/images/edits"
        assert post.body["image"] == {"url": "https://h/x.png"}
        assert "n" not in post.body  # the old edit call never sent it

    def test_default_is_not_hires(self, post: FakePost) -> None:
        # Only @draw asks for hires; meme edits and other callers don't pay for it.
        provider.draw("xai/grok-imagine-image", "add a hat", timeout=60, edit_url="https://h/x.png")
        provider.draw("xai/grok-imagine-image", "a cat", timeout=60)
        for call in post.calls:
            assert "quality" not in call["body"]
            assert "resolution" not in call["body"]

    def test_b64_picture_and_ticks(self, post: FakePost) -> None:
        post.reply = {
            "data": [{"b64_json": base64.b64encode(b"PNG").decode()}],
            "usage": {"cost_in_usd_ticks": 200_000_000},
        }
        picture = provider.draw("xai/grok-imagine-image", "a cat", timeout=60)
        assert picture.data == b"PNG"
        assert picture.cost == pytest.approx(0.02)

    def test_priced_from_table_without_ticks(self, post: FakePost) -> None:
        post.reply = {"data": [{"b64_json": base64.b64encode(b"PNG").decode()}]}
        assert provider.draw("xai/grok-imagine-image", "a cat", timeout=60).cost == 0.02

    def test_zero_ticks_priced_from_table(self, post: FakePost) -> None:
        # Zero ticks must not book the draw as free: draw spend once sat at
        # $0.00 for four months.
        post.reply = {
            "data": [{"b64_json": base64.b64encode(b"PNG").decode()}],
            "usage": {"cost_in_usd_ticks": 0},
        }
        assert provider.draw("xai/grok-imagine-image", "a cat", timeout=60).cost == 0.02

    def test_needs_xai(self, post: FakePost) -> None:
        with pytest.raises(provider.BadRequestError):
            provider.draw("openai//work/models/x", "a cat", timeout=60)

    def test_empty_data_is_no_picture(self, post: FakePost) -> None:
        post.reply = {"data": []}
        picture = provider.draw("xai/grok-imagine-image", "a cat", timeout=60)
        assert picture.data is None


# ---------------------------------------------------------------------------
# errors
# ---------------------------------------------------------------------------


class TestErrors:
    @pytest.mark.parametrize(
        ("status", "body", "cls"),
        [
            (
                400,
                '{"code":"imagine:content-moderated","error":"Generated image rejected by content moderation."}',
                provider.ContentPolicyViolationError,
            ),
            (
                # A refusal that also mentions moderation is a refusal: it
                # needs the chat fallback, not the image rewrite loop.
                403,
                '{"error":"Content violates usage guidelines (content moderation)."}',
                provider.RefusalError,
            ),
            (
                403,
                '{"code":"permission-denied","error":"Content violates usage guidelines."}',
                provider.RefusalError,
            ),
            (
                # Prod 2026-12-05: xAI chat refusing in its other wording. It
                # was read as a bad key and the user was told so.
                403,
                '{"code":"permission-denied","error":"I\'m sorry, I can\'t help with that request."}',
                provider.RefusalError,
            ),
            (
                # Prod 2026-12-05: an exhausted xAI team, not a bad key.
                403,
                '{"code":"permission-denied","error":"Your team has either used all available '
                'credits or reached its monthly spending limit."}',
                provider.QuotaExhaustedError,
            ),
            (
                403,
                '{"code":"permission-denied","error":"no access to model"}',
                provider.AuthenticationError,
            ),
            (401, "{}", provider.AuthenticationError),
            (404, "{}", provider.BadRequestError),
            (
                # Prod 2026-12-10: a mistyped model setting.
                404,
                '{"code":"Some requested entity was not found","error":"The model '
                'grok-4.1-non-reasoning does not exist or your team does not have access to it."}',
                provider.ModelNotFoundError,
            ),
            (
                404,
                '{"type":"error","error":{"type":"not_found_error","message":"model: claude-nope"}}',
                provider.ModelNotFoundError,
            ),
            (408, "{}", provider.BadRequestError),
            (429, "{}", provider.RateLimitError),
            (400, '{"error":"bad aspect ratio"}', provider.BadRequestError),
            (422, "{}", provider.BadRequestError),
            (500, "{}", provider.ProviderError),
            (529, '{"type":"overloaded_error"}', provider.ProviderError),
        ],
    )
    def test_classification(self, status: int, body: str, cls: type) -> None:
        error = provider._http_error(status, body, "xai")
        assert type(error) is cls
        assert f"HTTP {status}" in str(error)
        assert body[:50] in str(error)

    def test_quota_exhausted_is_terminal(self) -> None:
        """A pending retry must not keep paying to hear the account is empty."""
        assert issubclass(provider.QuotaExhaustedError, provider.AuthenticationError)

    def test_blocked_and_refused_are_terminal_bad_requests(self) -> None:
        assert issubclass(provider.ContentPolicyViolationError, provider.BadRequestError)
        assert issubclass(provider.RefusalError, provider.BadRequestError)
        assert not issubclass(provider.RefusalError, provider.ContentPolicyViolationError)

    def test_billed(self) -> None:
        billed = provider._http_error(
            400,
            '{"code":"imagine:content-moderated","usage":{"cost_in_usd_ticks":200000000}}',
            "xai",
        )
        free = provider._http_error(400, '{"code":"imagine:content-moderated"}', "xai")
        assert (billed.billed, free.billed) == (True, False)

    @pytest.mark.parametrize("body", ["<html>Bad Gateway</html>", "", "[1, 2]"])
    def test_unparseable_or_non_object_body_is_not_billed(self, body: str) -> None:
        assert provider._http_error(502, body, "xai").billed is False


class TestTransport:
    def _urlopen(self, monkeypatch: pytest.MonkeyPatch, effect: Any) -> list[Any]:
        sent: list[Any] = []

        def fake(request, timeout):  # noqa: ANN001
            sent.append(request)
            if isinstance(effect, BaseException):
                raise effect
            return io.BytesIO(effect)

        monkeypatch.setattr(provider._opener, "open", fake)
        return sent

    def _post(self) -> dict[str, Any]:
        return provider._post("https://api.x.ai/v1/x", {}, {}, timeout=5, provider="xai")

    def test_sends_user_agent(self, monkeypatch: pytest.MonkeyPatch) -> None:
        sent = self._urlopen(monkeypatch, b"{}")
        self._post()
        assert sent[0].get_header("User-agent") == "vibebot"

    @pytest.mark.parametrize(
        "effect",
        [ConnectionResetError("reset"), http.client.IncompleteRead(b"par")],
    )
    def test_broken_connection_is_transient(
        self, monkeypatch: pytest.MonkeyPatch, effect: BaseException
    ) -> None:
        self._urlopen(monkeypatch, effect)
        with pytest.raises(provider.ProviderError) as info:
            self._post()
        assert type(info.value) is provider.ProviderError

    def test_unreadable_error_body_still_classified(self, monkeypatch: pytest.MonkeyPatch) -> None:
        class Broken(io.BytesIO):
            def read(self, *args: Any) -> bytes:
                raise ConnectionResetError("reset mid-body")

        self._urlopen(monkeypatch, urllib.error.HTTPError("u", 429, "slow", Message(), Broken()))
        with pytest.raises(provider.RateLimitError):
            self._post()

    def test_redirect_is_refused(self) -> None:
        request = urllib.request.Request("https://api.x.ai/v1/x", data=b"{}", method="POST")
        with pytest.raises(urllib.error.HTTPError, match="refused redirect"):
            NoRedirect().redirect_request(
                request, io.BytesIO(), 307, "moved", Message(), "https://elsewhere.example/"
            )

    def test_json(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self._urlopen(monkeypatch, b'{"ok": 1}')
        assert self._post() == {"ok": 1}

    def test_http_error_body_classified(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self._urlopen(
            monkeypatch,
            urllib.error.HTTPError(
                "u", 429, "slow", Message(), io.BytesIO(b'{"error":"slow down"}')
            ),
        )
        with pytest.raises(provider.RateLimitError, match="slow down"):
            self._post()

    @pytest.mark.parametrize(
        "effect",
        [
            TimeoutError("read"),
            urllib.error.URLError(TimeoutError("connect")),
        ],
    )
    def test_timeouts(self, monkeypatch: pytest.MonkeyPatch, effect: BaseException) -> None:
        self._urlopen(monkeypatch, effect)
        with pytest.raises(provider.RequestTimeoutError):
            self._post()

    def test_unreachable_is_transient(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self._urlopen(monkeypatch, urllib.error.URLError("refused"))
        with pytest.raises(provider.ProviderError) as info:
            self._post()
        assert type(info.value) is provider.ProviderError

    @pytest.mark.parametrize("raw", [b"<html>", b"[1, 2]"])
    def test_non_object_reply(self, monkeypatch: pytest.MonkeyPatch, raw: bytes) -> None:
        self._urlopen(monkeypatch, raw)
        with pytest.raises(provider.ProviderError):
            self._post()
