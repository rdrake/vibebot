"""Service completion: search/url grounding, error classification, retry, xAI cache key, assistant facade."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import pytest
from llm import provider
from llm.identity import Caller, Identity
from llm.service import (
    AssistantRequestContext,
    AssistantResult,
    LLMService,
    Spend,
)

from .conftest import make_completion_response

if TYPE_CHECKING:
    from pytest_mock import MockerFixture


def _search_reply(
    text: str = "result text",
    *,
    grounded: bool = True,
    input_tokens: int = 11,
    output_tokens: int = 22,
    cost: float = 0.0,
) -> provider.Reply:
    """A provider.search reply."""
    return provider.Reply(
        text=text,
        usage=provider.Usage(input_tokens=input_tokens, output_tokens=output_tokens),
        cost=cost,
        grounded=grounded,
    )


class TestGroundedCompletion:
    """search_completion + url_completion run provider.search and map its Reply."""

    @pytest.fixture(autouse=True)
    def setup(self, make_service, mocker: MockerFixture) -> None:
        self.mocker = mocker
        self.service, self.plugin = make_service(timeout=30)

    def test_search_sends_query_to_search_model(self) -> None:
        search = self.mocker.patch("llm.service.provider.search", return_value=_search_reply())

        self.service.search_completion("what is grok", channel="#dev")

        search.assert_called_once()
        assert search.call_args.args == ("xai/grok-4.3", "what is grok")
        assert search.call_args.kwargs["timeout"] == 30

    def test_search_runs_on_an_anthropic_assistant_model(self, make_service) -> None:
        """GIVEN an anthropic/ assistantModel WHEN searching THEN that model searches."""
        service, _ = make_service(timeout=30, assistantModel="anthropic/claude-sonnet-5-5")
        search = self.mocker.patch("llm.service.provider.search", return_value=_search_reply())

        service.search_completion("q", channel="#dev")
        service.url_completion("https://example.com", channel="#dev")

        assert [c.args[0] for c in search.call_args_list] == ["anthropic/claude-sonnet-5-5"] * 2
        assert search.call_args.kwargs["cache_key"] is None

    def test_search_stays_on_grok_for_an_xai_assistant_model(self, make_service) -> None:
        """GIVEN an xai/ assistantModel WHEN searching THEN the xAI search model runs it."""
        service, _ = make_service(timeout=30, assistantModel="xai/grok-4-1-fast-non-reasoning")
        search = self.mocker.patch("llm.service.provider.search", return_value=_search_reply())

        service.search_completion("q", channel="#dev")

        assert search.call_args.args[0] == "xai/grok-4.3"

    def test_url_prompt_names_the_url(self) -> None:
        search = self.mocker.patch("llm.service.provider.search", return_value=_search_reply())

        self.service.url_completion("https://example.com", channel="#dev")

        search.assert_called_once()
        assert "https://example.com" in search.call_args.args[1]

    @pytest.mark.parametrize("grounded", [True, False])
    def test_grounding_used_mirrors_the_reply(self, grounded: bool) -> None:
        self.mocker.patch(
            "llm.service.provider.search", return_value=_search_reply(grounded=grounded)
        )
        result = self.service.search_completion("q", channel="#dev")
        assert result.grounding_used is grounded

    def test_usage_and_cost_ride_back(self) -> None:
        self.mocker.patch(
            "llm.service.provider.search",
            return_value=_search_reply("hi", input_tokens=42, output_tokens=7, cost=0.004),
        )
        result = self.service.search_completion("q", channel="#dev")
        assert result.content == "hi"
        assert result.prompt_tokens == 42
        assert result.completion_tokens == 7
        assert result.cost == pytest.approx(0.004)

    def test_returns_error_tool_result_on_exception(self) -> None:
        self.mocker.patch("llm.service.provider.search", side_effect=RuntimeError("upstream 500"))
        result = self.service.search_completion("q", channel="#dev")
        assert "Search failed" in result.content
        result_url = self.service.url_completion("https://example.com", channel="#dev")
        assert "URL fetch failed" in result_url.content

    @pytest.mark.parametrize("kind", ["search", "url"])
    def test_cache_key_uses_the_grounded_lane(self, kind: str) -> None:
        """Search and URL fetch share the ``grounded`` cache lane so the short
        search prefix doesn't compete with assistant_step_* on the same server."""
        search = self.mocker.patch("llm.service.provider.search", return_value=_search_reply())
        if kind == "search":
            self.service.search_completion("q", channel="#dev")
        else:
            self.service.url_completion("https://example.com", channel="#dev")
        assert search.call_args.kwargs["cache_key"] == "chan:#dev:grounded"


class TestUsageExtraction:
    """Usage fields on the result dataclasses."""

    def test_image_result_has_usage_fields(self) -> None:
        """GIVEN ImageResult WHEN created with usage THEN fields accessible."""
        from llm.service import ImageResult

        result = ImageResult(
            content="http://example.com/img.png",
            prompt_tokens=10,
            completion_tokens=0,
            cost=0.02,
            model="xai/grok-imagine-image",
        )
        assert result.content == "http://example.com/img.png"
        assert result.cost == 0.02

    def test_image_result_defaults(self) -> None:
        """GIVEN ImageResult WHEN created with just content THEN defaults to zero."""
        from llm.service import ImageResult

        result = ImageResult(content="error message")
        assert result.prompt_tokens == 0
        assert result.cost == 0.0
        assert result.model == ""


class TestXaiCacheKey:
    """xAI prompt-cache routing key, passed to provider.chat as ``cache_key``."""

    @pytest.fixture(autouse=True)
    def setup(self, make_service, mocker: MockerFixture) -> None:
        self.mocker = mocker
        self.service, self.mock_plugin = make_service()
        self.chat = mocker.patch(
            "llm.service.provider.chat", return_value=make_completion_response("ok")
        )

    def test_key_set_for_xai_with_channel(self) -> None:
        self.service._timed_completion(
            "assistant_step_1",
            model="xai/grok-4.3",
            messages=[{"role": "user", "content": "hi"}],
            channel="#dev",
        )
        assert self.chat.call_args.kwargs["cache_key"] == "chan:#dev:main"

    def test_key_lane_per_op(self) -> None:
        """Different ops route to different cache lanes on the same channel.

        This is the eviction-prevention split: ``extract_memories`` and
        ``ask_helper`` no longer share a server with ``assistant_step_*``,
        so their short distinct prefixes can't kick the long main prefix
        out of the per-server cache between turns.
        """
        lanes: dict[str, str] = {}
        for op in ("assistant_step_1", "ask_helper", "extract_memories", "prompt_rewrite"):
            self.service._timed_completion(
                op,
                model="xai/grok-4.3",
                messages=[{"role": "user", "content": "hi"}],
                channel="#dev",
            )
            lanes[op] = self.chat.call_args.kwargs["cache_key"]
        assert lanes == {
            "assistant_step_1": "chan:#dev:main",
            "ask_helper": "chan:#dev:helper",
            "extract_memories": "chan:#dev:memory",
            "prompt_rewrite": "chan:#dev:rewrite",
        }

    def test_key_omitted_for_non_xai(self) -> None:
        self.service._timed_completion(
            "op",
            model="anthropic/claude-haiku-5-5",
            messages=[{"role": "user", "content": "hi"}],
            channel="#dev",
        )
        assert self.chat.call_args.kwargs["cache_key"] is None

    def test_key_omitted_for_xai_without_channel(self) -> None:
        self.service._timed_completion(
            "op",
            model="xai/grok-4.3",
            messages=[{"role": "user", "content": "hi"}],
        )
        assert self.chat.call_args.kwargs["cache_key"] is None


class TestAssistantResultGroundingUsed:
    """Tests for AssistantResult.grounding_used field."""

    def test_grounding_used_defaults_to_false(self) -> None:
        """GIVEN AssistantResult with no grounding_used WHEN accessed THEN defaults to False."""
        result = AssistantResult(content="hello", spend=Spend.ZERO)
        assert result.grounding_used is False

    def test_grounding_used_can_be_set_true(self) -> None:
        """GIVEN AssistantResult with grounding_used=True WHEN accessed THEN is True."""
        result = AssistantResult(content="hello", spend=Spend.ZERO, grounding_used=True)
        assert result.grounding_used is True

    def test_grounding_used_coexists_with_other_fields(self) -> None:
        """GIVEN AssistantResult with all fields WHEN accessed THEN all fields correct."""

        result = AssistantResult(
            content="response",
            spend=Spend(prompt_tokens=100, completion_tokens=50, cost=0.01),
            model="anthropic/claude-haiku-5-5",
            grounding_used=True,
            error=None,
        )
        assert result.content == "response"
        assert result.grounding_used is True
        assert result.prompt_tokens == 100
        assert result.model == "anthropic/claude-haiku-5-5"
        assert result.error is None


# ---------------------------------------------------------------------------
# Search / URL completion
# ---------------------------------------------------------------------------


class TestSearchCompletion:
    """Tests for LLMService.search_completion()."""

    @pytest.fixture()
    def service(self, make_service) -> LLMService:
        service, self.plugin = make_service(
            assistantModel="anthropic/claude-haiku-5-5",
        )
        return service

    def test_returns_tool_result_with_content(
        self, service: LLMService, mocker: MockerFixture
    ) -> None:
        """search_completion returns ToolResult with response content."""
        from llm.assistant import ToolResult

        mocker.patch("llm.service.provider.search", return_value=_search_reply("Search answer"))

        result = service.search_completion("what is Python?", channel="#test")

        assert isinstance(result, ToolResult)
        assert result.content == "Search answer"

    def test_returns_error_on_exception(self, service: LLMService, mocker: MockerFixture) -> None:
        """search_completion returns error ToolResult on failure."""
        from llm.assistant import ToolResult

        mocker.patch(
            "llm.service.provider.search",
            side_effect=RuntimeError("API down"),
        )

        result = service.search_completion("test", channel="#test")

        assert isinstance(result, ToolResult)
        parsed = json.loads(result.content)
        assert "error" in parsed
        # Internal exception text must NOT leak into tool payload
        assert "API down" not in parsed["error"]
        assert parsed["error"] == "Search failed."


class TestUrlCompletion:
    """Tests for LLMService.url_completion()."""

    @pytest.fixture()
    def service(self, make_service) -> LLMService:
        service, self.plugin = make_service(
            assistantModel="anthropic/claude-haiku-5-5",
        )
        return service

    def test_returns_summary(self, service: LLMService, mocker: MockerFixture) -> None:
        """url_completion returns page summary as ToolResult."""
        from llm.assistant import ToolResult

        mocker.patch("llm.service.provider.search", return_value=_search_reply("Page summary here"))

        result = service.url_completion("https://example.com/article", channel="#test")

        assert isinstance(result, ToolResult)
        assert result.content == "Page summary here"

    def test_rejects_unsafe_url(self, service: LLMService, mocker: MockerFixture) -> None:
        """url_completion returns error for private IPs."""
        from llm.assistant import ToolResult

        search = mocker.patch("llm.service.provider.search")

        result = service.url_completion("http://192.168.1.1/admin", channel="#test")

        assert isinstance(result, ToolResult)
        parsed = json.loads(result.content)
        assert "error" in parsed
        assert "not allowed" in parsed["error"].lower()
        search.assert_not_called()

    def test_returns_error_on_exception(self, service: LLMService, mocker: MockerFixture) -> None:
        """url_completion returns error ToolResult on failure."""
        from llm.assistant import ToolResult

        mocker.patch(
            "llm.service.provider.search",
            side_effect=RuntimeError("connection refused"),
        )

        result = service.url_completion("https://example.com", channel="#test")

        assert isinstance(result, ToolResult)
        parsed = json.loads(result.content)
        assert "error" in parsed
        # Internal exception text must NOT leak into tool payload
        assert "connection refused" not in parsed["error"]
        assert parsed["error"] == "URL fetch failed."


# =============================================================================
# TestAssistantRequestFacade — Task 9
# =============================================================================


class TestCompletionKwargs:
    """AssistantRequestContext.completion_kwargs: what a request decides about
    the assistant_completion call."""

    def _make_ctx(
        self,
        *,
        entry_route: str = "ask",
        profile: str = "chat",
        nick: str = "user",
        account: str | None = None,
        channel: str | None = "#test",
        is_owner: bool = False,
        capabilities: frozenset[str] = frozenset({"llm.ask"}),
    ) -> AssistantRequestContext:
        return AssistantRequestContext(
            entry_route=entry_route,
            profile=profile,
            caller=Caller(Identity(nick, account), channel),
            is_owner=is_owner,
            capabilities=capabilities,
        )

    @pytest.mark.parametrize("profile", ["chat", "code", "verse", "draw", "remind_action"])
    def test_profile_becomes_route_profile(self, profile: str) -> None:
        """The profile picks the structural framework downstream; the
        personality overlay (system_prompt) is not this value's to set."""
        kw = self._make_ctx(profile=profile, entry_route=profile).completion_kwargs()
        assert kw["route_profile"] == profile
        assert kw["entry_route"] == profile
        assert "system_prompt" not in kw

    def test_forwards_context_fields(self) -> None:
        """The caller's storage key, reply target and account, plus is_owner and
        capabilities, are forwarded."""
        kw = self._make_ctx(
            nick="alice",
            channel="#dev",
            account="alice_acct",
            is_owner=True,
            capabilities=frozenset({"llm.ask", "llm.draw"}),
        ).completion_kwargs()
        assert kw["nick"] == "alice_acct"
        assert kw["channel"] == "#dev"
        assert kw["account"] == "alice_acct"
        assert kw["is_owner"] is True
        assert kw["capabilities"] == frozenset({"llm.ask", "llm.draw"})

    def test_private_message_passes_the_senders_nick(self) -> None:
        """Private messages (channel=None) pass the sender's nick, the reply
        target, to assistant_completion: never the bot's own nick."""
        kw = self._make_ctx(nick="user", channel=None).completion_kwargs()
        assert kw["channel"] == "user"

    def test_every_key_is_an_assistant_completion_parameter(self) -> None:
        import inspect

        params = inspect.signature(LLMService.assistant_completion).parameters
        assert set(self._make_ctx().completion_kwargs()) <= set(params)


# =============================================================================
# Coverage-fill tests for service.py uncovered branches
# =============================================================================


def test_assistant_result_was_verse_defaults_false():
    assert AssistantResult(content="x", spend=Spend.ZERO).was_verse is False


def test_assistant_result_was_verse_settable():
    assert AssistantResult(content="x", spend=Spend.ZERO, was_verse=True).was_verse is True
