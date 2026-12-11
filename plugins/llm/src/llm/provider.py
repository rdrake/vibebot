"""Calls to model providers: Anthropic and xAI.

Everything a provider does differently stays inside this module. That covers
the wire format, which parameters each provider accepts, prompt-cache routing,
prices, and what an error body means. The rest of the plugin speaks one message
format (OpenAI chat, plus ``thinking_blocks`` on assistant turns) and gets one
:class:`Reply` back whoever answered.

Stdlib HTTP on purpose. litellm was compromised on PyPI twice in 2026 (1.82.7/8,
1.107.0). A provider SDK would bring pydantic and an HTTP stack for what is
four JSON POSTs. The request bodies here were checked against what litellm sent
for the same calls (tests/fixtures/provider_wire/).

Model strings are ``provider/name``:

- ``anthropic/<name>``: Messages API.
- ``xai/<name>``: OpenAI-compatible chat and image endpoints, plus the Responses
  API for web search.

Web search runs on the model's own provider: Anthropic's web_search and
web_fetch server tools, or xAI's Responses API.
"""

from __future__ import annotations

import base64
import binascii
import http.client
import json
import logging
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any

from . import apikeys

_log = logging.getLogger("supybot.plugins.LLM.provider")

ANTHROPIC_URL = "https://api.anthropic.com/v1"
ANTHROPIC_VERSION = "2023-06-01"
XAI_URL = "https://api.x.ai/v1"
USER_AGENT = "vibebot"

# Anthropic requires max_tokens. litellm filled in the model's 128K ceiling;
# nothing an IRC bot says comes close to this one.
DEFAULT_MAX_TOKENS = 16000

# The advisor tool (beta): the executor may consult a stronger model inside
# the same request. One consult per request; the cap bounds the advisor's
# thinking plus advice (the request's max_tokens does not), and the docs put
# a typical consult at 1,400-1,800 tokens.
ADVISOR_BETA = "advisor-tool-2026-03-01"
ADVISOR_MAX_TOKENS = 2048

# Capability order for the advisor pairing rule: the advisor must be at least
# as capable as the executor or the API answers 400. Models missing here are
# never paired.
_ADVISOR_RANK = {
    "anthropic/claude-haiku-5-5": 1,
    "anthropic/claude-sonnet-5-5": 2,
    "anthropic/claude-opus-5-5": 3,
    "anthropic/claude-fable-5-1": 4,
    "anthropic/claude-fable-5-2": 5,
}

# Keys on an assistant message that only Anthropic reads back.
_ANTHROPIC_ONLY_KEYS = frozenset({"thinking_blocks", "anthropic_content"})

# xAI reports cost as integer ticks. A tick of 1e-10 USD is inferred, not
# documented: 200000000 ticks on a refused draw matched the $0.02 list price
# (measured 2026-08-15).
XAI_TICK_USD = 1e-10


# ---------------------------------------------------------------------------
# Prices
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Price:
    """USD per million tokens."""

    input: float
    output: float
    cache_read: float = 0.0
    cache_write: float = 0.0


_GROK_43 = Price(input=1.25, output=2.50, cache_read=0.20)

# Every chat model prod runs. Missing a model is not a rounding error: its spend
# books at $0 (logged once), which is how grok-4-1-fast-reasoning went
# unpriced under litellm.
PRICES: dict[str, Price] = {
    # Rates for prompts up to 100K tokens; nothing here sends more.
    "anthropic/claude-haiku-5-5": Price(
        input=0.10, output=0.50, cache_read=0.01, cache_write=0.125
    ),
    # Cache writes at 1.25× input (the 5-minute TTL); reads as listed.
    "anthropic/claude-sonnet-5-5": Price(
        input=2.00, output=10.00, cache_read=0.10, cache_write=2.50
    ),
    "anthropic/claude-opus-5-5": Price(input=4.00, output=20.00, cache_read=0.20, cache_write=5.00),
    "anthropic/claude-fable-5-1": Price(
        input=10.00, output=50.00, cache_read=0.25, cache_write=12.50
    ),
    "anthropic/claude-fable-5-2": Price(
        input=8.00, output=40.00, cache_read=0.20, cache_write=10.00
    ),
    "xai/grok-4.3": _GROK_43,
    # Both fast aliases are served by grok-4.3 (owner, 2026-10-14), so they
    # are priced at its rates.
    "xai/grok-4-1-fast-reasoning": _GROK_43,
    "xai/grok-4-1-fast-non-reasoning": _GROK_43,
}

# Per image. xAI's own ticks win when present; this is the fallback, and the
# price of a billed refusal, whose ticks are not trusted as a unit.
IMAGE_PRICES: dict[str, float] = {
    "xai/grok-imagine-image": 0.02,
}

_unpriced: set[str] = set()


def _warn_unpriced(model: str) -> None:
    if model not in _unpriced:
        _unpriced.add(model)
        _log.warning("model %s has no price in provider.py; its spend is booked as $0.00", model)


def image_price(model: str) -> float:
    """List price of one image from ``model``, or 0.0 with a one-time warning."""
    price = IMAGE_PRICES.get(model)
    if price is None:
        _warn_unpriced(model)
        return 0.0
    return price


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: str  # JSON text, as the model wrote it


@dataclass(frozen=True)
class Usage:
    input_tokens: int = 0  # the whole prompt, cached part included
    output_tokens: int = 0
    cached_tokens: int = 0  # prompt tokens read from the provider's cache


@dataclass(frozen=True)
class Reply:
    """One model turn.

    ``finish_reason`` is ``stop``, ``length``, ``tool_calls`` or ``refusal``
    (Anthropic's safety classifier, which declines with HTTP 200).
    """

    text: str = ""
    tool_calls: tuple[ToolCall, ...] = ()
    finish_reason: str = "stop"
    usage: Usage = field(default_factory=Usage)
    cost: float = 0.0
    grounded: bool = False  # search only: the web was actually consulted
    thinking: tuple[dict[str, Any], ...] = ()  # opaque, returned verbatim
    # The whole Anthropic content, in order, when the advisor ran: its advice
    # is encrypted and reaches the next step only if these blocks go back
    # exactly as they came.
    blocks: tuple[dict[str, Any], ...] = ()
    advisor_called: bool = False  # an advisor_tool_result came back

    def turn(self) -> dict[str, Any]:
        """This reply as an assistant message to append to the conversation.

        Carries the thinking blocks back: Anthropic wants a turn's thinking
        returned with its tool calls, unchanged, or the next step reasons
        from scratch. Other providers never see them.
        """
        message: dict[str, Any] = {"role": "assistant", "content": self.text}
        if self.tool_calls:
            message["tool_calls"] = [
                {
                    "id": call.id,
                    "type": "function",
                    "function": {"name": call.name, "arguments": call.arguments},
                }
                for call in self.tool_calls
            ]
        if self.thinking:
            message["thinking_blocks"] = list(self.thinking)
        if self.blocks:
            message["anthropic_content"] = list(self.blocks)
        return message


@dataclass(frozen=True)
class Picture:
    """A generated image. ``data`` is None when the provider returned no
    picture, which xAI uses to mean its filter blocked it."""

    data: bytes | None = None
    cost: float = 0.0


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


class ProviderError(Exception):
    """A provider call failed. Transient unless a subclass says otherwise.

    ``billed`` is True when the provider's error body carried usage. xAI
    charges for a draw its output filter rejected, and says so this way.
    """

    def __init__(self, message: str = "", *, billed: bool = False) -> None:
        super().__init__(message)
        self.billed = billed


class RequestTimeoutError(ProviderError):
    """No answer in time. The request may still have run."""


class RateLimitError(ProviderError):
    pass


class AuthenticationError(ProviderError):
    """Missing, invalid or unauthorised key. Terminal."""


class QuotaExhaustedError(AuthenticationError):
    """The account is out of credit or over its spending limit. Terminal
    until someone tops it up; the key itself is fine, so the user must not
    be told it is invalid."""


class BadRequestError(ProviderError):
    """The provider rejected the request itself (any 4xx not classed
    otherwise). Terminal."""


class ModelNotFoundError(BadRequestError):
    """The provider does not know the model the request named: a typo in a
    model setting, or a model this key cannot use. Terminal."""


class ContentPolicyViolationError(BadRequestError):
    """The provider's moderation rejected the content. For images it rejects
    the generated picture, and a reworded prompt often gets through."""


class RefusalError(BadRequestError):
    """The model declined on policy grounds.

    Kept apart from :class:`ContentPolicyViolationError` because they drive different
    things: a refusal picks the user-facing line and the chat fallback model,
    a block arms the image rewrite loop. A prompt that tripped a hard safety
    check is exactly the one that loop must not go back and reword.
    """


# Matched on prose because xAI's permission-denied code is also what a key
# with no access to a model gets. Only markers seen from our two providers are
# listed: xAI's image filter, and xAI chat's 403 refusal in its two observed
# wordings. The second ("I'm sorry, I can't help with that request.", prod
# 2026-12-05) has an apostrophe that JSON may escape, so the marker stops
# short of it.
_BLOCKED_MARKERS = ("content-moderated", "content moderation")
_REFUSED_MARKERS = ("violates usage guidelines", "content violates", "help with that request")
# xAI answers an exhausted team with a 403 too (prod 2026-12-05: "...has either
# used all available credits or reached its monthly spending limit").
_QUOTA_MARKERS = ("used all available credits", "spending limit")


def _billed(body: str) -> bool:
    try:
        parsed = json.loads(body)
    except ValueError:
        return False
    return isinstance(parsed, dict) and bool(parsed.get("usage"))


def _http_error(status: int, body: str, provider: str) -> ProviderError:
    """The typed error for a non-2xx response.

    Refusal is checked before block: a chat refusal that also mentions
    moderation must reach the fallback model, not the image rewrite loop.
    """
    lowered = body.lower()
    cls: type[ProviderError]
    if 400 <= status < 500 and any(m in lowered for m in _REFUSED_MARKERS):
        cls = RefusalError
    elif 400 <= status < 500 and any(m in lowered for m in _BLOCKED_MARKERS):
        cls = ContentPolicyViolationError
    elif status in (402, 403) and any(m in lowered for m in _QUOTA_MARKERS):
        cls = QuotaExhaustedError
    elif status == 404 and "model" in lowered:
        # xAI: "The model X does not exist or your team ... does not have
        # access to it" (prod 2026-12-10, a mistyped grok-4.1-non-reasoning).
        # Anthropic: {"type": "not_found_error", "message": "model: X"}.
        cls = ModelNotFoundError
    elif status == 429:
        cls = RateLimitError
    elif status in (401, 403):
        cls = AuthenticationError
    elif 400 <= status < 500:
        cls = BadRequestError
    else:
        cls = ProviderError
    return cls(f"{provider} HTTP {status}: {body[:1000]}", billed=_billed(body))


# ---------------------------------------------------------------------------
# Transport
# ---------------------------------------------------------------------------


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Refuse redirects. urllib would follow a POST's redirect as a GET and
    carry the API key header to whatever host it names."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # noqa: ANN001, ANN201
        raise urllib.error.HTTPError(
            req.full_url, code, f"refused redirect to {newurl}", headers, fp
        )


_opener = urllib.request.build_opener(_NoRedirect)


def _error_body(exc: urllib.error.HTTPError) -> str:
    try:
        return exc.read().decode("utf-8", "replace")
    except OSError, http.client.HTTPException, AttributeError:
        return ""


def _post(
    url: str,
    headers: dict[str, str],
    body: dict[str, Any],
    *,
    timeout: float,
    provider: str,
) -> dict[str, Any]:
    """POST ``body`` as JSON and return the decoded JSON reply, or raise a
    :class:`ProviderError`. Tests replace this one function."""
    request = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", "User-Agent": USER_AGENT, **headers},
        method="POST",
    )
    try:
        with _opener.open(request, timeout=timeout) as response:
            raw = response.read()
    except urllib.error.HTTPError as exc:
        raise _http_error(exc.code, _error_body(exc), provider) from exc
    except TimeoutError as exc:
        raise RequestTimeoutError(f"{provider} timed out after {timeout}s") from exc
    except urllib.error.URLError as exc:
        if isinstance(exc.reason, TimeoutError):
            raise RequestTimeoutError(f"{provider} timed out after {timeout}s") from exc
        raise ProviderError(f"{provider} unreachable: {exc.reason}") from exc
    except (OSError, http.client.HTTPException) as exc:
        # A reset or truncated read after the connection opened.
        raise ProviderError(f"{provider} connection failed: {exc!r}") from exc
    try:
        parsed = json.loads(raw)
    except ValueError as exc:
        raise ProviderError(f"{provider} returned non-JSON: {raw[:200]!r}") from exc
    if not isinstance(parsed, dict):
        raise ProviderError(f"{provider} returned {type(parsed).__name__}")
    return parsed


def _split(model: str) -> tuple[str, str]:
    provider, sep, name = model.partition("/")
    if not sep or not name:
        raise BadRequestError(f"model {model!r} is not provider/name")
    return provider.lower(), name


def _key(model: str, provider: str) -> str:
    key = apikeys.api_key_for(model)
    if not key:
        raise AuthenticationError(f"no API key for {provider} (set {apikeys.env_var_for(model)})")
    return key


def _xai_headers(key: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {key}"}


# ---------------------------------------------------------------------------
# chat
# ---------------------------------------------------------------------------


def chat(
    model: str,
    messages: list[dict[str, Any]],
    *,
    timeout: float,
    tools: list[dict[str, Any]] | None = None,
    tool_choice: str | dict[str, Any] | None = None,
    max_tokens: int | None = None,
    json_reply: bool | dict[str, Any] = False,
    cache_key: str | None = None,
    advisor: str | None = None,
) -> Reply:
    """One chat completion.

    ``messages`` and ``tools`` are in OpenAI chat format; ``tool_choice`` is
    ``"auto"``, ``"required"``, ``"none"`` or ``{"type": "function",
    "function": {"name": ...}}``. ``json_reply`` is True for "answer with a
    JSON object" or a JSON Schema the answer must match. ``cache_key`` pins
    xAI's prompt-cache routing; Anthropic caching is automatic. ``advisor``
    is an ``anthropic/`` model the executor may consult once (see
    :func:`advisor_pairs`); a reply whose finish_reason is ``pause`` stopped
    mid-consult and is resumed by sending its turn back with the same
    advisor.
    """
    provider, name = _split(model)
    if provider == "anthropic":
        body = _anthropic_request(
            name,
            messages,
            tools=tools,
            tool_choice=tool_choice,
            max_tokens=max_tokens,
            json_reply=json_reply,
        )
        headers = {"x-api-key": _key(model, provider), "anthropic-version": ANTHROPIC_VERSION}
        if advisor:
            body.setdefault("tools", []).append(
                {
                    "type": "advisor_20260301",
                    "name": "advisor",
                    "model": _split(advisor)[1],
                    "max_uses": 1,
                    "max_tokens": ADVISOR_MAX_TOKENS,
                }
            )
            headers["anthropic-beta"] = ADVISOR_BETA
        data = _post(
            f"{ANTHROPIC_URL}/messages",
            headers,
            body,
            timeout=timeout,
            provider=provider,
        )
        return _anthropic_reply(model, data)
    if provider == "xai":
        body = _xai_request(
            name,
            messages,
            tools=tools,
            tool_choice=tool_choice,
            max_tokens=max_tokens,
            json_reply=json_reply,
        )
        if cache_key:
            # Sticky routing to the server holding this prefix's cache;
            # without it the load balancer scattered requests and
            # cached_tokens stayed 0.
            body["prompt_cache_key"] = cache_key
        data = _post(
            f"{XAI_URL}/chat/completions",
            _xai_headers(_key(model, provider)),
            body,
            timeout=timeout,
            provider=provider,
        )
        return _xai_reply(model, data)
    raise BadRequestError(f"no chat provider {provider!r} (use anthropic/ or xai/)")


def _text_of(content: Any) -> str:
    """Plain text of an OpenAI message ``content`` (string or parts list)."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            part.get("text") or ""
            for part in content
            if isinstance(part, dict) and part.get("type") == "text"
        )
    return ""


def _anthropic_user_blocks(content: Any) -> list[dict[str, Any]]:
    if isinstance(content, str):
        return [{"type": "text", "text": content}] if content else []
    blocks: list[dict[str, Any]] = []
    for part in content if isinstance(content, list) else []:
        if not isinstance(part, dict):
            continue
        if part.get("type") == "text" and part.get("text"):
            blocks.append({"type": "text", "text": part["text"]})
        elif part.get("type") == "image_url":
            url = (part.get("image_url") or {}).get("url")
            if url:
                blocks.append({"type": "image", "source": _anthropic_image_source(url)})
    return blocks


def _anthropic_image_source(url: str) -> dict[str, str]:
    """A ``data:<type>;base64,`` URL goes inline; anything else Anthropic fetches."""
    head, sep, data = url.partition(";base64,")
    if sep and head.startswith("data:"):
        return {"type": "base64", "media_type": head.removeprefix("data:"), "data": data}
    return {"type": "url", "url": url}


def _tool_input(arguments: Any) -> dict[str, Any]:
    try:
        parsed = json.loads(arguments or "{}")
    except TypeError, ValueError:
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _anthropic_request(
    name: str,
    messages: list[dict[str, Any]],
    *,
    tools: list[dict[str, Any]] | None,
    tool_choice: str | dict[str, Any] | None,
    max_tokens: int | None,
    json_reply: bool | dict[str, Any],
) -> dict[str, Any]:
    """OpenAI-format messages as a Messages API request body.

    System messages are hoisted, in order, to ``system``. A cache breakpoint
    goes on the end of the first one (tool schemas plus the stable prompt,
    identical for every call in a channel), and the top-level ``cache_control``
    caches the growing tail a tool loop's later steps reuse. Measured on
    claude-haiku-5-5: a 4.3K-token prefix read back 4,225 tokens on the second
    call, $0.00054 → $0.000055.
    """
    system: list[dict[str, Any]] = []
    first_system_end = 0
    turns: list[dict[str, Any]] = []

    def add(role: str, blocks: list[dict[str, Any]]) -> None:
        if not blocks:
            return
        if turns and turns[-1]["role"] == role:
            turns[-1]["content"].extend(blocks)
        else:
            turns.append({"role": role, "content": blocks})

    for message in messages:
        role = message.get("role")
        content = message.get("content")
        if role == "system":
            text = _text_of(content)
            if text:
                system.append({"type": "text", "text": text})
                if not first_system_end:
                    first_system_end = len(system)
        elif role == "tool":
            add(
                "user",
                [
                    {
                        "type": "tool_result",
                        "tool_use_id": message.get("tool_call_id", ""),
                        "content": _text_of(content),
                    }
                ],
            )
        elif role == "assistant" and message.get("anthropic_content"):
            add("assistant", [dict(block) for block in message["anthropic_content"]])
        elif role == "assistant":
            blocks = [dict(block) for block in message.get("thinking_blocks") or []]
            text = _text_of(content)
            if text:
                # An empty text block is a 400. litellm filled the gap with
                # "[System: Empty message content sanitised…]", which the model
                # then read; a tool-call-only turn needs no text at all.
                blocks.append({"type": "text", "text": text})
            for call in message.get("tool_calls") or []:
                function = call.get("function") or {}
                blocks.append(
                    {
                        "type": "tool_use",
                        "id": call.get("id", ""),
                        "name": function.get("name", ""),
                        "input": _tool_input(function.get("arguments")),
                    }
                )
            add("assistant", blocks)
        else:
            add("user", _anthropic_user_blocks(content))

    if first_system_end:
        system[first_system_end - 1]["cache_control"] = {"type": "ephemeral"}

    body: dict[str, Any] = {
        "model": name,
        "max_tokens": max_tokens or DEFAULT_MAX_TOKENS,
        "messages": turns,
        "cache_control": {"type": "ephemeral"},
    }
    if system:
        body["system"] = system
    if tools:
        body["tools"] = [_anthropic_tool(tool) for tool in tools]
    choice = _anthropic_tool_choice(tool_choice, name)
    if choice:
        body["tool_choice"] = choice
    if isinstance(json_reply, dict):
        body["output_config"] = {"format": {"type": "json_schema", "schema": json_reply}}
    # json_reply=True has no Anthropic switch; the prompt asks for JSON.
    return body


def _anthropic_tool(tool: dict[str, Any]) -> dict[str, Any]:
    function = tool.get("function") or {}
    spec: dict[str, Any] = {
        "name": function.get("name", ""),
        "input_schema": function.get("parameters") or {"type": "object", "properties": {}},
    }
    if function.get("description"):
        spec["description"] = function["description"]
    return spec


# Models that answer a forced tool_choice ("any" or "tool") with a 400. Haiku
# 5.5 still accepts it. Every forcing caller fires on a message that asks for
# the tool (an explicit search, reminder or storybook request, or the image
# retry nudge), so "auto" leaves the call to the model instead of failing.
_NO_FORCED_TOOL_CHOICE = frozenset(
    {
        "claude-opus-5-5",
        "claude-sonnet-5-5",
        "claude-fable-5-1",
        "claude-mythos-5-1",
        "claude-fable-5-2",
        "claude-mythos-5-2",
    }
)


def _anthropic_tool_choice(
    choice: str | dict[str, Any] | None, model: str
) -> dict[str, Any] | None:
    if choice is None:
        return None
    if isinstance(choice, dict):
        name = (choice.get("function") or {}).get("name")
        forced = {"type": "tool", "name": name} if name else None
    else:
        forced = {"required": {"type": "any"}, "none": {"type": "none"}}.get(choice)
    if forced and forced["type"] in ("any", "tool") and model in _NO_FORCED_TOOL_CHOICE:
        return {"type": "auto"}
    return forced


_ANTHROPIC_FINISH = {
    "end_turn": "stop",
    "tool_use": "tool_calls",
    "max_tokens": "length",
    "refusal": "refusal",
    # A consult still pending when the response ended.
    "pause_turn": "pause",
}


def advisor_pairs(model: str, advisor: str) -> bool:
    """Whether ``advisor`` may advise ``model``: both Anthropic, and the
    advisor at least as capable."""
    rank = _ADVISOR_RANK.get(model)
    return rank is not None and _ADVISOR_RANK.get(advisor, 0) >= rank


def _advisor_cost(usage: dict[str, Any]) -> float:
    """What the advisor consults cost, at the advisor's own rates.

    Top-level usage counts the executor only; each consult is an
    ``advisor_message`` entry in ``usage.iterations``.
    """
    cost = 0.0
    for iteration in usage.get("iterations") or []:
        if iteration.get("type") != "advisor_message":
            continue
        model = f"anthropic/{iteration.get('model', '')}"
        price = PRICES.get(model)
        if price is None:
            _warn_unpriced(model)
            continue
        cost += (
            int(iteration.get("input_tokens") or 0) * price.input
            + int(iteration.get("cache_creation_input_tokens") or 0) * price.cache_write
            + int(iteration.get("cache_read_input_tokens") or 0) * price.cache_read
            + int(iteration.get("output_tokens") or 0) * price.output
        ) / 1e6
    return cost


def _anthropic_reply(model: str, data: dict[str, Any]) -> Reply:
    texts: list[str] = []
    calls: list[ToolCall] = []
    thinking: list[dict[str, Any]] = []
    content = data.get("content") or []
    advised = any(
        block.get("type") in ("server_tool_use", "advisor_tool_result") for block in content
    )
    for block in content:
        kind = block.get("type")
        if kind == "text":
            texts.append(block.get("text") or "")
        elif kind == "tool_use":
            calls.append(
                ToolCall(
                    id=block.get("id", ""),
                    name=block.get("name", ""),
                    arguments=json.dumps(block.get("input") or {}),
                )
            )
        elif kind in ("thinking", "redacted_thinking"):
            thinking.append(block)
    raw = data.get("usage") or {}
    fresh = int(raw.get("input_tokens") or 0)
    written = int(raw.get("cache_creation_input_tokens") or 0)
    read = int(raw.get("cache_read_input_tokens") or 0)
    output = int(raw.get("output_tokens") or 0)
    price = PRICES.get(model)
    if price is None:
        _warn_unpriced(model)
        cost = 0.0
    else:
        cost = (
            fresh * price.input
            + written * price.cache_write
            + read * price.cache_read
            + output * price.output
        ) / 1e6
    return Reply(
        text="".join(texts),
        tool_calls=tuple(calls),
        finish_reason=_ANTHROPIC_FINISH.get(data.get("stop_reason") or "", "stop"),
        usage=Usage(input_tokens=fresh + written + read, output_tokens=output, cached_tokens=read),
        cost=cost + _advisor_cost(raw),
        thinking=tuple(thinking),
        blocks=tuple(content) if advised else (),
        advisor_called=any(block.get("type") == "advisor_tool_result" for block in content),
    )


def _xai_request(
    name: str,
    messages: list[dict[str, Any]],
    *,
    tools: list[dict[str, Any]] | None,
    tool_choice: str | dict[str, Any] | None,
    max_tokens: int | None,
    json_reply: bool | dict[str, Any],
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": name,
        "messages": [
            {key: value for key, value in message.items() if key not in _ANTHROPIC_ONLY_KEYS}
            for message in messages
        ],
    }
    if tools:
        body["tools"] = tools
    if tool_choice is not None:
        body["tool_choice"] = tool_choice
    if max_tokens:
        body["max_tokens"] = max_tokens
    if isinstance(json_reply, dict):
        body["response_format"] = {
            "type": "json_schema",
            "json_schema": {"name": "reply", "strict": True, "schema": json_reply},
        }
    elif json_reply:
        body["response_format"] = {"type": "json_object"}
    return body


def _xai_cost(model: str, usage: dict[str, Any], fresh: int, cached: int, output: int) -> float:
    ticks = usage.get("cost_in_usd_ticks")
    if isinstance(ticks, (int, float)) and ticks > 0:
        return ticks * XAI_TICK_USD
    price = PRICES.get(model)
    if price is None:
        _warn_unpriced(model)
        return 0.0
    return (fresh * price.input + cached * price.cache_read + output * price.output) / 1e6


def _xai_reply(model: str, data: dict[str, Any]) -> Reply:
    choices = data.get("choices") or [{}]
    choice = choices[0] or {}
    message = choice.get("message") or {}
    calls = tuple(
        ToolCall(
            id=call.get("id", ""),
            name=(call.get("function") or {}).get("name", ""),
            arguments=(call.get("function") or {}).get("arguments") or "{}",
        )
        for call in message.get("tool_calls") or []
    )
    usage = data.get("usage") or {}
    prompt = int(usage.get("prompt_tokens") or 0)
    cached = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
    # Reasoning is billed as output and is not in completion_tokens; litellm
    # folded it in, and usage rows and @usage expect it there.
    reasoning = int((usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0)
    output = int(usage.get("completion_tokens") or 0) + reasoning
    return Reply(
        text=message.get("content") or "",
        tool_calls=calls,
        finish_reason=choice.get("finish_reason") or "stop",
        usage=Usage(input_tokens=prompt, output_tokens=output, cached_tokens=cached),
        cost=_xai_cost(model, usage, prompt - cached, cached, output),
    )


# ---------------------------------------------------------------------------
# search
# ---------------------------------------------------------------------------


def search(model: str, prompt: str, *, timeout: float, cache_key: str | None = None) -> Reply:
    """Answer ``prompt`` with live web search on the model's own provider.

    ``xai/``: the Responses API with its ``web_search`` tool, the only place
    xAI offers search now. ``anthropic/``: the Messages API with the
    ``web_search`` and ``web_fetch`` server tools, so a URL named in the
    prompt is read too. ``Reply.grounded`` says whether the web was actually
    consulted. ``cache_key`` pins xAI's prompt-cache routing; Anthropic
    ignores it.
    """
    provider, name = _split(model)
    if provider == "anthropic":
        return _anthropic_search(model, name, prompt, timeout=timeout)
    if provider != "xai":
        raise BadRequestError(f"no web search for {model!r} (use anthropic/ or xai/)")
    body: dict[str, Any] = {"model": name, "input": prompt, "tools": [{"type": "web_search"}]}
    if cache_key:
        body["prompt_cache_key"] = cache_key
    data = _post(
        f"{XAI_URL}/responses",
        _xai_headers(_key(model, provider)),
        body,
        timeout=timeout,
        provider=provider,
    )
    return _responses_reply(model, data)


# The basic tool versions: every current Claude model takes them, Haiku 5.5
# included, which the dynamic-filtering versions (_20260209 and later) leave
# out. An IRC answer is a few lines; filtering pages through code execution
# buys nothing here but latency.
ANTHROPIC_SEARCH_TOOLS: tuple[dict[str, Any], ...] = (
    {"type": "web_search_20250305", "name": "web_search", "max_uses": 3},
    {"type": "web_fetch_20250910", "name": "web_fetch", "max_uses": 3, "max_content_tokens": 20000},
)
# $10 per 1,000 searches on top of tokens. Fetches cost tokens only.
ANTHROPIC_SEARCH_USD = 0.01
# Searches run in a server-side loop that hands the turn back with
# pause_turn after 10 iterations; resend to let it finish, this many times.
_SEARCH_MAX_RESUMES = 2
_SEARCH_RESULT_TYPES = frozenset({"web_search_tool_result", "web_fetch_tool_result"})


def _anthropic_search(model: str, name: str, prompt: str, *, timeout: float) -> Reply:
    headers = {"x-api-key": _key(model, "anthropic"), "anthropic-version": ANTHROPIC_VERSION}
    messages: list[dict[str, Any]] = [{"role": "user", "content": prompt}]
    content: list[dict[str, Any]] = []
    usage = Usage()
    cost = 0.0
    finish = "stop"
    for _ in range(_SEARCH_MAX_RESUMES + 1):
        body: dict[str, Any] = {
            "model": name,
            "max_tokens": DEFAULT_MAX_TOKENS,
            "messages": messages,
            "tools": [dict(tool) for tool in ANTHROPIC_SEARCH_TOOLS],
        }
        data = _post(
            f"{ANTHROPIC_URL}/messages", headers, body, timeout=timeout, provider="anthropic"
        )
        step = _anthropic_reply(model, data)
        searches = int(
            ((data.get("usage") or {}).get("server_tool_use") or {}).get("web_search_requests") or 0
        )
        usage = Usage(
            input_tokens=usage.input_tokens + step.usage.input_tokens,
            output_tokens=usage.output_tokens + step.usage.output_tokens,
            cached_tokens=usage.cached_tokens + step.usage.cached_tokens,
        )
        cost += step.cost + searches * ANTHROPIC_SEARCH_USD
        content.extend(data.get("content") or [])
        finish = step.finish_reason
        if finish != "pause":
            break
        messages = [messages[0], {"role": "assistant", "content": list(content)}]
    if finish == "refusal":
        raise RefusalError("anthropic declined the search")
    return Reply(
        text=_answer_text(content),
        usage=usage,
        cost=cost,
        grounded=_searched(content),
        finish_reason=finish,
    )


def _answer_text(content: list[dict[str, Any]]) -> str:
    """The text after the last search or fetch result.

    Text before it is the model announcing what it will look up ("I'll
    search for..."), which an IRC answer does not want.
    """
    start = 0
    for index, block in enumerate(content):
        if block.get("type") in _SEARCH_RESULT_TYPES:
            start = index + 1
    return "".join(
        block.get("text") or "" for block in content[start:] if block.get("type") == "text"
    ).strip()


def _searched(content: list[dict[str, Any]]) -> bool:
    """Whether a search or fetch returned something, or the answer cites one.

    An error result comes back as an object with ``error_code`` (HTTP 200);
    a search that worked returns a list, a fetch a ``web_fetch_result``.
    """
    for block in content:
        kind = block.get("type")
        if kind == "text" and block.get("citations"):
            return True
        if kind not in _SEARCH_RESULT_TYPES:
            continue
        result = block.get("content")
        if isinstance(result, list) and result:
            return True
        if isinstance(result, dict) and result.get("type") == "web_fetch_result":
            return True
    return False


def _responses_reply(model: str, data: dict[str, Any]) -> Reply:
    texts: list[str] = []
    grounded = False
    for item in data.get("output") or []:
        kind = item.get("type") or ""
        # web_search_call and friends: the tool ran.
        if "search" in kind.lower():
            grounded = True
        if kind != "message":
            continue
        for part in item.get("content") or []:
            if part.get("type") == "output_text":
                texts.append(part.get("text") or "")
                if part.get("annotations"):
                    grounded = True  # it cited a result
    usage = data.get("usage") or {}
    prompt = int(usage.get("input_tokens") or 0)
    cached = int((usage.get("input_tokens_details") or {}).get("cached_tokens") or 0)
    output = int(usage.get("output_tokens") or 0)
    return Reply(
        text="".join(texts),
        usage=Usage(input_tokens=prompt, output_tokens=output, cached_tokens=cached),
        cost=_xai_cost(model, usage, prompt - cached, cached, output),
        grounded=grounded,
    )


# ---------------------------------------------------------------------------
# draw
# ---------------------------------------------------------------------------


def draw(
    model: str,
    prompt: str,
    *,
    timeout: float,
    aspect_ratio: str | None = None,
    hires: bool = False,
    edit_url: str | None = None,
) -> Picture:
    """Generate one image with an ``xai/`` model, or edit the image at
    ``edit_url``. ``hires`` asks for high quality at 2K."""
    provider, name = _split(model)
    if provider != "xai":
        raise BadRequestError(f"images need an xai/ model, not {model!r}")
    body: dict[str, Any] = {"model": name, "prompt": prompt, "response_format": "b64_json"}
    if edit_url:
        body["image"] = {"url": edit_url}
    else:
        body["n"] = 1
    if aspect_ratio:
        body["aspect_ratio"] = aspect_ratio
    if hires:
        body["quality"] = "high"
        body["resolution"] = "2k"
    data = _post(
        f"{XAI_URL}/images/{'edits' if edit_url else 'generations'}",
        _xai_headers(_key(model, provider)),
        body,
        timeout=timeout,
        provider=provider,
    )
    ticks = (data.get("usage") or {}).get("cost_in_usd_ticks")
    cost = (
        ticks * XAI_TICK_USD
        if isinstance(ticks, (int, float)) and ticks > 0
        else image_price(model)
    )
    items = data.get("data") or []
    b64 = items[0].get("b64_json") if items and isinstance(items[0], dict) else None
    try:
        image = base64.b64decode(b64) if isinstance(b64, str) else None
    except binascii.Error, ValueError:
        image = None
    return Picture(data=image or None, cost=cost)
