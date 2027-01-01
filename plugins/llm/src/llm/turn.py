"""One assistant turn: a request in, a reply and its bill out.

The loop is short. Ask the model; if it called tools, run them and ask again;
if it wrote a reply, check it and return it. :meth:`AssistantTurn._loop` reads
that way, and each step is a method below it. What a turn has to remember
between steps lives on the instance, which is used once and thrown away.

``reply_guards`` decides what a bad reply is. ``service`` makes the provider
calls and owns everything that outlives a turn.
"""

from __future__ import annotations

import dataclasses
import functools
import json
import logging
import re
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, ClassVar, NamedTuple
from urllib.parse import urlparse

from supybot.i18n import PluginInternationalization

from . import pictures, provider
from .assistant import AssistantToolExecutor, ToolResult, get_tools_for_profile
from .context import Role
from .messages import build_messages
from .profile import PROFILE_CHAT, PROFILE_VERSE, PROFILES
from .prompts import (
    BRIDGE_TOOLS_GUIDANCE,
    FLIGHT_WATCH_GUIDANCE,
    IRC_LOOKUP_GUIDANCE,
    MEME_GUIDANCE,
    NOTIFY_GUIDANCE,
    PENDING_TASKS_GUIDANCE,
    PROMPTS,
    REACT_GUIDANCE,
    REDACT_GUIDANCE,
)
from .reply_guards import (
    ANY_IMAGE_URL_RE,
    IMAGE_FABRICATION_FALLBACK,
    IMAGE_FABRICATION_RETRY_NUDGE,
    MAX_IMAGE_FABRICATION_RETRIES,
    POST_IMAGE_REPLY_GUARDS,
    PRE_IMAGE_REPLY_GUARDS,
    REPLY_GUARDS,
    VERSE_HISTORY_MAX_MESSAGES,
    ReplyGuard,
    ReplyGuardContext,
    counted_strip,
    drop_urls,
    input_text,
    is_degraded_reply,
    is_echo_reply,
    is_safety_refusal,
    strip_failed_attempt_narration,
    strip_image_failures,
    strip_repeated_replies,
    strip_self_label,
    trim_history_window,
    unminted_image_urls,
)
from .tracing import request_id
from .turn_trace import TurnTrace, as_text, describe_choice

if TYPE_CHECKING:
    from collections.abc import Callable

    from supybot.callbacks import Irc
    from supybot.ircmsgs import IrcMsg

    from .assistant import ToolCallbackResult
    from .context import ConversationContext
    from .identity import Caller
    from .persistence import LLMDatabase
    from .service import LLMService

    type History = list[dict[str, str]] | None

_ = PluginInternationalization("LLM")

# Re-runs an assistant turn once when the turn's model refuses. Skipped when
# the turn already runs on it or its provider has no key.
REFUSAL_FALLBACK_MODEL = "xai/grok-4-1-fast-non-reasoning"
# A step that may consult the advisor runs a second model inside the same
# non-streaming request, so LLM.timeout (30 s) is too short for it.
ADVISOR_TIMEOUT = 120  # seconds
META_MAX_STEPS = 12  # tool-call round trips per assistant invocation
EXPLICIT_SEARCH_RE = re.compile(
    r"\b(search|find|look\s+up|latest|news|recent|current)\b",
    re.IGNORECASE,
)
# A weather question has its own tools (weather, aviation_weather), which read
# live model data; forcing search_web first on "current weather in X" would
# answer it from whatever page the search found instead.
WEATHER_QUESTION_RE = re.compile(
    r"\b(weather|forecasts?|metars?|tafs?|freezing\s+level|winds?\s+aloft|icing|"
    r"wind\s*chill)\b",
    re.IGNORECASE,
)
# A question about a GitHub project has its own tool, which reads GitHub's API;
# forcing search_web first on "latest release of x on github" would answer it
# from whatever page the search found instead.
GITHUB_QUESTION_RE = re.compile(r"\bgithub\b", re.IGNORECASE)

# A question about one plane has its own tool, which reads live positions;
# forcing search_web first on "find flight AC772" would answer it from a stale
# page. Without a number it is left alone: "find flights to Cancun" is a search.
FLIGHT_QUESTION_RE = re.compile(
    r"\b(?:flight|plane|aircraft|tail)\s+(?:number\s+)?#?"
    r"(?:[a-z0-9]{2,3}\s?\d{1,4}[a-z]{0,2}|n\d{1,5}[a-z]{0,2}|[a-z0-9]{1,2}-[a-z0-9]{3,5})\b",
    re.IGNORECASE,
)

# Any chat mention of a reminder. Unlike the regexes above this forces "some
# tool", not a named one, so a false positive costs one list call. On
# 2026-09-25 gemini answered "cancel my reminder" and then "list my reminders"
# with tool_calls=0 both times ("Slate wiped clean", "You don't have any") and
# the reminder fired anyway. The prompt already said ALWAYS list first.
EXPLICIT_REMINDER_RE = re.compile(r"\bremind(?:ers?|s)?\b", re.IGNORECASE)

# Operating rules for the tools a caller injects per request, in prompt order.
_INJECTED_TOOL_GUIDANCE: tuple[tuple[frozenset[str], str], ...] = (
    (frozenset({"run_limnoria_command", "search_bridge_commands"}), BRIDGE_TOOLS_GUIDANCE),
    (frozenset({"irc_lookup"}), IRC_LOOKUP_GUIDANCE),
    (frozenset({"make_meme"}), MEME_GUIDANCE),
    (frozenset({"react"}), REACT_GUIDANCE),
    (frozenset({"delete_last_reply"}), REDACT_GUIDANCE),
    (frozenset({"notify_when_online"}), NOTIFY_GUIDANCE),
    (frozenset({"watch_flight"}), FLIGHT_WATCH_GUIDANCE),
)

# Tools that answer from an official or model data feed read directly: NOAA
# and Open-Meteo for aurora, Open-Meteo plus NWS / Environment Canada for
# weather, aviationweather.gov plus Open-Meteo for aviation_weather, ADS-B
# receivers for flight_status and company_aircraft. A reply
# that used one gets the live-data icon, so a reader can tell sourced numbers
# from the model's own guesses.
LIVE_DATA_TOOLS = frozenset(
    {"weather", "aviation_weather", "aurora", "flight_status", "company_aircraft"}
)

# Tools a refusal fallback may safely run a second time: they only read. Any
# other tool that worked this turn rules the fallback out, since the re-run
# would repeat it (a second reminder, image, verse event or memory write).
# An allowlist so that a new tool is treated as a writer until listed here.
_READ_ONLY_TOOLS = frozenset(
    {
        "search_web",
        "fetch_url",
        "github",
        "list_pending_tasks",
        "list_memories",
        "get_usage",
        "get_channel_usage",
        "check_service_status",
        "irc_lookup",
        "aurora",
        "weather",
        "aviation_weather",
        "flight_status",
        "company_aircraft",
        "search_bridge_commands",
        "verse_look",
        "verse_recall",
    }
)

# Tools whose success message is an image URL on our own host. Both mint for
# the fabrication guard and both short-circuit the turn: the URL is the
# deliverable, and a step_2 sentence about it is latency the user pays for.
_IMAGE_MINTING_TOOLS = frozenset({"generate_image", "make_meme"})

# Tools whose success IS the reply (an emoji on a message, a line taken
# back): a step that called only these ends the turn with no text. See the
# short-circuit in assistant_completion and Answers._silent_note.
SILENT_TOOLS = frozenset({"react", "delete_last_reply"})


@dataclass(frozen=True)
class Spend:
    """What a turn billed: tokens and dollars, summed with ``+``."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost: float = 0.0

    ZERO: ClassVar[Spend]

    def __add__(self, other: Spend) -> Spend:
        return Spend(
            self.prompt_tokens + other.prompt_tokens,
            self.completion_tokens + other.completion_tokens,
            self.cost + other.cost,
        )


Spend.ZERO = Spend()


class AssistantResult(NamedTuple):
    """Result of an assistant tool-calling loop.

    ``spend`` has no default, because an exit that forgot it would book $0 and
    nobody would notice.
    """

    content: str
    spend: Spend
    model: str = ""
    grounding_used: bool = False
    image_reworded: bool = False
    error: str | None = None
    last_successful_tool: str | None = None
    # Human-readable result text of ``last_successful_tool``, as the tool
    # reported it. Lets the reply path record WHAT a silent tool mutation did,
    # not just that one happened — an "[reminder set]" with no subject and no
    # delay gives a follow-up ("make it 30s") nothing to attach to.
    last_tool_message: str = ""
    # Internal signal only (plugin checks its emptiness to decide whether a
    # tool-mutation turn needs a spoken reply) — deliberately UNsanitized;
    # never send it to IRC. User-facing text rides in ``content``.
    final_text_after_tools: str = ""
    was_verse: bool = False
    # The call timed out. ``error`` is set too, so nothing is stored as a
    # reply; this only lets the usage row say ``timeout`` instead of ``error``.
    timed_out: bool = False
    # A stronger model was consulted this turn (LLM.advisorModel).
    advisor_used: bool = False
    # The answer drew on a tool that reads an official or model data feed
    # directly (LIVE_DATA_TOOLS), not on the model's memory or a web page.
    live_data_used: bool = False

    # Read-only views for consumers that take any result type and read the
    # three spend fields by name (TurnLog.record).
    @property
    def prompt_tokens(self) -> int:
        return self.spend.prompt_tokens

    @property
    def completion_tokens(self) -> int:
        return self.spend.completion_tokens

    @property
    def cost(self) -> float:
        return self.spend.cost


@dataclass(frozen=True)
class AssistantRequestContext:
    """Normalized route metadata for a unified assistant request.

    ``caller`` is who asked and where; the planner keys history and usage on
    its storage key and scopes config to its reply target.
    """

    entry_route: str
    profile: str
    caller: Caller
    is_owner: bool
    capabilities: frozenset[str]

    def completion_kwargs(self) -> dict[str, Any]:
        """The ``assistant_completion`` keywords this request decides."""
        return {
            "nick": self.caller.identity.key,
            "channel": self.caller.reply_target,
            "account": self.caller.identity.account,
            "is_owner": self.is_owner,
            "capabilities": self.capabilities,
            "route_profile": self.profile,
            "entry_route": self.entry_route,
        }


@dataclass(frozen=True, kw_only=True)
class TurnRequest:
    """Everything a turn is asked with.

    ``nick`` scopes every tool to the caller, and ``channel`` is injected into
    tools rather than chosen by the model. ``entry_route`` names the command or
    fire that started the turn, for the log line only. A callback left ``None``
    is a tool the turn does not have.
    """

    prompt: str
    nick: str
    channel: str
    db: LLMDatabase
    context: ConversationContext
    bot_nick: str
    model_override: str | None = None
    is_owner: bool = False
    route_profile: str = PROFILE_CHAT
    entry_route: str = ""
    capabilities: frozenset[str] | None = None
    account: str | None = None
    images: list[str] | None = None
    # A personality overlay: appended to the framework prompt, never replacing it.
    system_prompt: str | None = None
    history: History = None
    channel_history: History = None
    memories: list[str] | None = None
    user_instruction: str | None = None
    irc: Irc | None = None
    msg: IrcMsg | None = None
    cleanup_fn: Callable[[str], ToolCallbackResult] | None = None
    set_reminder_fn: Callable[[str], ToolCallbackResult] | None = None
    list_pending_tasks_fn: Callable[[], list[dict[str, Any]]] | None = None
    cancel_pending_task_fn: Callable[[str], dict[str, Any]] | None = None
    cancel_all_pending_tasks_fn: Callable[[], dict[str, Any]] | None = None
    draw_fn: Callable[[str], ToolCallbackResult] | None = None
    search_fn: Callable[..., Any] | None = None
    fetch_fn: Callable[..., Any] | None = None
    schedule_llm_task_fn: Callable[..., dict[str, Any]] | None = None
    extra_tools: list[dict[str, Any]] | None = None
    extra_handlers: dict[str, Callable[[dict[str, Any]], ToolResult]] | None = None
    exclude_tools: frozenset[str] = frozenset()
    manage_typing: bool = True


# Personality changes voice, not structure. The footer must not reassert rules
# the active framework does not have: "length cap still applies" in verse would
# re-import the chat default and push the model back to one-liners.
_OVERLAY_FOOTER = (
    "\n\nThe rules above (output format, length cap, "
    "tool behavior) still apply — personality changes "
    "voice, not structure."
)
# The overlay is the channel ``assistantSystemPrompt``, whose shipped default is
# a terseness pump ("never exceed three [lines]"). Verse is long-form, so this
# footer has to neutralise any reply-length cap the overlay carries.
_VERSE_OVERLAY_FOOTER = (
    "\n\nThe rules above (long-form storytelling, "
    "paragraphs per beat, mandatory verse_record) still "
    "apply — personality changes voice, not structure. "
    "If the personality above caps reply length (for "
    "example 'one line' or 'never exceed three lines'), "
    "that cap does NOT apply in verse — write the scene "
    "at the length it deserves. Tell a FULL multi-paragraph "
    "story on every verse turn, even a short or aside-shaped "
    "prompt; never answer with a one-line status update."
)

_OUT_OF_STEPS = "I couldn't pull enough context to answer that — give me more detail."


def system_prompt_for(request: TurnRequest) -> str:
    """The framework prompt for the route, its tool rules, and the overlay.

    The framework (IRC output rules, tool rules) is always present: the
    overlay only appends, so a channel's ``assistantSystemPrompt`` cannot strip
    the format rules or "don't fake tool success". A tool's rules ride only
    when the tool does, since the prompt must not describe tools the model
    cannot see. All of it is stable per channel, which keeps prefix caching.
    """
    profile = PROFILES.get(request.route_profile, PROFILES[PROFILE_CHAT])
    prompt = PROMPTS[profile.prompt_id].format(bot_nick=request.bot_nick)
    injected = {t["function"]["name"] for t in request.extra_tools or []}
    for tool_names, guidance in _INJECTED_TOOL_GUIDANCE:
        if injected & tool_names:
            prompt += "\n" + guidance
    # The plugin excludes the pending-task tools where pendingTasksEnabled is
    # off. Fires use the remind_action framework and never carry this block.
    if request.route_profile == PROFILE_CHAT and "set_reminder" not in request.exclude_tools:
        prompt += "\n" + PENDING_TASKS_GUIDANCE
    if request.system_prompt:
        # ``replace`` rather than ``format``: an overlay may contain literal
        # '{...}', such as a JSON example.
        personality = request.system_prompt.replace("{bot_nick}", request.bot_nick)
        footer = (
            _VERSE_OVERLAY_FOOTER if request.route_profile == PROFILE_VERSE else _OVERLAY_FOOTER
        )
        prompt += "\n\n--- Personality / identity (overlay) ---\n" + personality + footer
    return prompt


class CleanHistory(NamedTuple):
    """What the model will see of the past, and what was taken out of it."""

    history: History
    channel_history: History
    # The bot's own sound replies, for the repeat guard to compare against.
    prior_replies: tuple[str, ...]
    # The bot's turns before stripping: the denominator for ``dropped``.
    assistant_turns: int
    dropped: dict[str, int]


def clean_history(history: History, channel_history: History, *, verse: bool) -> CleanHistory:
    """Take the bot's own bad replies out of both windows.

    The personal thread and the shared channel summary both carry the bot's
    lines. A failure report or a repeated line left in either is imitated by the
    next reply.
    """

    def own_lines() -> list[str]:
        return [
            str(m.get("content", ""))
            for m in [*(history or []), *(channel_history or [])]
            if m.get("role") == Role.ASSISTANT
        ]

    dropped: dict[str, int] = {}
    assistant_turns = len(own_lines())
    history = counted_strip("image_failure", strip_image_failures, history, dropped)
    channel_history = counted_strip("image_failure", strip_image_failures, channel_history, dropped)
    if verse:
        # A verse turn is a scene between the user and their avatar. Channel
        # chatter bleeds into it, and its terse lines are what the model
        # imitates into one-liners. Continuity comes from verse_record canon.
        channel_history = None

    # Before the repeats go: a duplicated line is dropped from the prompt but
    # still has to stop the model saying it a third time.
    prior_replies = tuple(own_lines())

    history = counted_strip("repeat", strip_repeated_replies, history, dropped)
    channel_history = counted_strip("repeat", strip_repeated_replies, channel_history, dropped)
    if verse:
        history = trim_history_window(history, VERSE_HISTORY_MAX_MESSAGES)
    return CleanHistory(history, channel_history, prior_replies, assistant_turns, dropped)


def run_reply_guards(
    log: logging.Logger,
    guards: tuple[ReplyGuard, ...],
    ctx: ReplyGuardContext,
    spent: dict[str, int],
    messages: list[dict[str, Any]],
    *,
    model: str,
    channel: str | None,
) -> bool:
    """Run ``guards`` in order; on the first that fires, nudge and report.

    True means ask the model again: the rejected reply and its nudge are
    already on ``messages``. False means the reply survived every guard.

    Budget is checked before the detector, so an exhausted guard costs
    nothing and falls through to the next one.
    """
    guard = next(
        (g for g in guards if spent[g.key] < g.max_retries and g.detect(ctx)),
        None,
    )
    if guard is None:
        return False
    spent[guard.key] += 1
    log.warning(
        "assistant_completion: %s, nudging and retrying (%i/%i) model=%s channel=%s route=%s",
        guard.summary,
        spent[guard.key],
        guard.max_retries,
        model,
        channel,
        ctx.route_profile,
    )
    # The rejected reply goes back as the assistant turn so the model sees
    # what it is being corrected about; the nudge follows as a user turn.
    messages.append({"role": "assistant", "content": ctx.content})
    messages.append({"role": "user", "content": guard.nudge})
    return True


def _forced(tool: str) -> dict[str, Any]:
    return {"type": "function", "function": {"name": tool}}


@dataclass
class _StepOutcome:
    """What one step's tool calls achieved, for the short-circuits after it."""

    silent: bool = False
    # In call order, and this step's only: the short-circuit delivers these
    # and nothing else.
    image_urls: list[str] = field(default_factory=list)


class AssistantTurn:
    """Runs one :class:`TurnRequest`. Make one per turn."""

    def __init__(self, service: LLMService, request: TurnRequest) -> None:
        self._service = service
        self._request = request
        self._log = service.log
        self._profile = PROFILES.get(request.route_profile, PROFILES[PROFILE_CHAT])
        self._verse = request.route_profile == PROFILE_VERSE

        self._model = ""
        # Empty when there is nowhere to fall back to, or no going back.
        self._fallback_model = ""
        # Cleared once a consult comes back, so a turn pays for one at most.
        self._advisor_model = ""
        self._advisor_used = False

        self._messages: list[dict[str, Any]] = []
        self._tools: list[dict[str, Any]] = []
        self._executor: AssistantToolExecutor | None = None
        # The model's own steps. Leaf-tool spend stays on the executor and is
        # added only by _spent, so no exit can count a tool twice.
        self._step_spend = Spend.ZERO

        self._prior_replies: tuple[str, ...] = ()
        self._guard_retries: dict[str, int] = dict.fromkeys(REPLY_GUARDS, 0)
        self._last_text = ""

        # Whether any tool was called at all, worked or not. If none was, a
        # reply reporting that something failed cannot be about this turn.
        self._last_tool: str | None = None
        self._last_tool_message = ""

        # For the invented-image guard (see reply_guards.unminted_image_urls).
        self._minted_urls: set[str] = set()
        self._image_tool_called = False
        self._image_error: str | None = None
        self._image_retries = 0
        self._force_image = False

        # For the record @inspect reads: how many of the messages came before
        # the model's first word, what this code did to the turn, and the
        # second attempt if there was one.
        self._given = 0
        self._notes: list[str] = []
        self._rerun: AssistantTurn | None = None

    def run(self) -> AssistantResult:
        request, service = self._request, self._service
        self._log.info(
            "assistant_completion route=%s profile=%s channel=%s nick=%s",
            request.entry_route,
            request.route_profile,
            request.channel,
            request.nick,
        )
        stop_typing = (
            service._begin_typing(request.irc, request.msg)
            if request.manage_typing
            else lambda: None
        )
        try:
            return self._loop()
        except provider.RequestTimeoutError as e:
            self._log.warning("assistant_completion timed out: %s", service._sanitize(str(e)))
            return self._failed(e, timed_out=True)
        except Exception as e:
            # The traceback stays here; _handle_llm_error picks the one line
            # the channel sees.
            self._log.exception("assistant_completion failed: %s", service._sanitize(str(e)))
            if self._fallback_model and isinstance(e, provider.RefusalError):
                return self._serve_refusal_fallback("provider_error")
            return self._failed(e)
        finally:
            stop_typing()

    def trace(self, result: AssistantResult) -> TurnTrace:
        """The finished turn as ``@inspect`` reads it back."""
        request = self._request
        tools = [tool["function"] for tool in self._tools]
        return TurnTrace(
            at=time.time(),
            asker=getattr(request.msg, "nick", None) or request.nick,
            key=request.nick,
            route=request.entry_route,
            profile=self._profile.id,
            model=self._model,
            prompt=request.prompt,
            given=as_text(self._messages[: self._given]),
            steps=as_text(self._messages[self._given :]),
            tools=tuple((tool["name"], tool.get("description", "")) for tool in tools),
            notes=tuple(self._notes),
            reply=result.content,
            error=result.error or "",
            cost=result.cost,
            rerun=self._rerun.trace(result) if self._rerun else None,
            request_id=request_id.get(),
        )

    def _loop(self) -> AssistantResult:
        key_error = self._choose_models()
        if key_error:
            content = _("Error: %s") % key_error
            return AssistantResult(content=content, spend=Spend.ZERO, error=content)
        self._messages = self._opening_messages()
        self._given = len(self._messages)
        self._executor = self._offer_tools()
        first_choice = self._first_tool_choice()
        if first_choice is not None:
            self._notes.append(
                f"The wording of the request made the first step call "
                f"{describe_choice(first_choice)}; the model had no choice."
            )

        for step in range(META_MAX_STEPS):
            reply = self._ask_model(step, first_choice if step == 0 else None)
            if reply.finish_reason == "pause":
                # Ended mid-consult. Sending the turn back unchanged, with the
                # advisor still attached, resumes it.
                self._messages.append(reply.turn())
                continue
            result = self._run_tools(reply, step) if reply.tool_calls else self._judge_reply(reply)
            if result is not None:
                return result
        return self._out_of_steps()

    # -- before the first call ----------------------------------------------

    def _choose_models(self) -> str | None:
        """Pick the model, its refusal fallback and its advisor. Returns a key error."""
        service, plugin = self._service, self._service.plugin
        target = service._channel_target(self._request.channel)
        self._model = self._request.model_override or plugin.registryValue(
            self._profile.model_setting, target
        )
        key_error = service._missing_key_error(self._model)
        if key_error:
            return key_error
        # The re-run carries the fallback as its model, which is what stops it
        # falling back again.
        if self._model != REFUSAL_FALLBACK_MODEL and not service._missing_key_error(
            REFUSAL_FALLBACK_MODEL
        ):
            self._fallback_model = REFUSAL_FALLBACK_MODEL
        # Chat only: verse wants prose, not planning, and draw has its own planner.
        if self._request.route_profile == PROFILE_CHAT:
            advisor = plugin.registryValue("advisorModel", target)
            if advisor and provider.advisor_pairs(self._model, advisor):
                self._advisor_model = advisor
            elif advisor:
                service.warn_advisor_mismatch(advisor, self._model)
        return None

    def _opening_messages(self) -> list[dict[str, Any]]:
        request, service = self._request, self._service
        past = clean_history(request.history, request.channel_history, verse=self._verse)
        self._prior_replies = past.prior_replies
        self._log_history_strip(past)
        # Memories go in a user message after the static prefix, which keeps
        # the system prompt cacheable across users.
        return build_messages(
            service,
            request.prompt,
            self._usable_images(),
            history=past.history,
            channel_history=past.channel_history,
            system_prompt=system_prompt_for(request),
            irc=request.irc,
            msg=request.msg,
            memories=request.memories,
            user_instruction=request.user_instruction,
        )

    def _usable_images(self) -> list[str]:
        images = self._request.images or []
        usable = [url for url in images if pictures.is_image_url(url)]
        if len(usable) != len(images):
            self._log.warning("Filtered out %i invalid image URLs", len(images) - len(usable))
        return usable

    def _log_history_strip(self, past: CleanHistory) -> None:
        """One line per turn that removed poisoned history; silent otherwise.

        ``assistant_turns`` is the denominator for "how much of what I was
        about to imitate was bad", and each ``<guard>=<n>`` is one strip. The
        matching ``op=assistant_step_1`` line counts the clean turns.
        """
        total = sum(past.dropped.values())
        if not total:
            return
        self._notes.append(
            f"{total} of the bot's own past lines were taken out of the history before the "
            f"model saw it, so it would not copy them ({', '.join(sorted(past.dropped))})."
        )
        detail = " ".join(f"{key}={past.dropped[key]}" for key in sorted(past.dropped))
        # An f-string on purpose: supybot's logger drops ``%d`` and shifts the
        # remaining arguments left.
        self._log.warning(
            f"history_strip model={self._model} channel={self._request.channel} "
            f"route={self._request.route_profile} "
            f"assistant_turns={past.assistant_turns} removed={total} {detail}"
        )

    def _offer_tools(self) -> AssistantToolExecutor:
        """Choose the tools the model sees, and the executor that runs them."""
        request, service = self._request, self._service
        # Read once: it gates both the callback and the schema. warn=False
        # because the status poller already logs bad entries.
        status_pages = service.plugin.status_pages.named(warn=False)

        exclude = request.exclude_tools
        # A tool that could only answer "not configured" still costs its
        # schema on every call.
        if not status_pages:
            exclude |= {"check_service_status"}
        if service.artist.unavailable_reason():
            exclude |= {"generate_image"}
        self._tools = [
            *with_status_context(
                get_tools_for_profile(self._profile.id, exclude=exclude), status_pages
            ),
            *(request.extra_tools or []),
        ]
        return AssistantToolExecutor(
            db=request.db,
            context=request.context,
            nick=request.nick,
            channel=request.channel,
            is_owner=request.is_owner,
            route_profile=request.route_profile,
            capabilities=request.capabilities or frozenset({"llm.ask"}),
            account=request.account,
            cleanup_fn=request.cleanup_fn,
            set_reminder_fn=request.set_reminder_fn,
            list_pending_tasks_fn=request.list_pending_tasks_fn,
            cancel_pending_task_fn=request.cancel_pending_task_fn,
            cancel_all_pending_tasks_fn=request.cancel_all_pending_tasks_fn,
            draw_fn=request.draw_fn,
            search_fn=request.search_fn,
            fetch_fn=request.fetch_fn,
            schedule_llm_task_fn=request.schedule_llm_task_fn,
            status_fn=(
                functools.partial(service.plugin.status_pages.payload, pages=status_pages)
                if status_pages
                else None
            ),
        )

    def _has_tool(self, name: str) -> bool:
        return any(t["function"]["name"] == name for t in self._tools)

    def _first_tool_choice(self) -> dict[str, Any] | str | None:
        """The tool the first step must call, when the prompt asks for one by name."""
        prompt = self._request.prompt
        if (
            self._profile.force_search_on_explicit
            and self._request.search_fn is not None
            and self._has_tool("search_web")
            and EXPLICIT_SEARCH_RE.search(prompt)
            and not (self._has_tool("weather") and WEATHER_QUESTION_RE.search(prompt))
            and not (self._has_tool("flight_status") and FLIGHT_QUESTION_RE.search(prompt))
            and not (self._has_tool("github") and GITHUB_QUESTION_RE.search(prompt))
        ):
            return _forced("search_web")
        # Chat only: a reminder's own fire frame names the reminder every time.
        if (
            self._request.route_profile == PROFILE_CHAT
            and self._has_tool("list_pending_tasks")
            and EXPLICIT_REMINDER_RE.search(prompt)
        ):
            return "required"
        return None

    # -- one step -----------------------------------------------------------

    def _ask_model(self, step: int, tool_choice: dict[str, Any] | str | None) -> provider.Reply:
        self._log.info(
            "assistant_completion step %i: model=%s messages=%i",
            step + 1,
            self._model,
            len(self._messages),
        )
        if self._force_image:
            # The last step wrote an image link without calling the tool, so
            # this one gets no choice about it.
            self._force_image = False
            tool_choice = _forced("generate_image")

        kwargs: dict[str, Any] = {}
        # The cap bounds worst-case generation time; a reply that long is
        # pastebinned anyway. Verse needs one too: unbounded, a non-reasoning
        # model collapses into gibberish in its tail.
        if self._profile.max_output_tokens is not None:
            kwargs["max_tokens"] = self._profile.max_output_tokens
        if tool_choice is not None:
            kwargs["tool_choice"] = tool_choice
        timeout = self._service.plugin.registryValue("timeout")
        if self._advisor_model:
            kwargs["advisor"] = self._advisor_model
            timeout = max(timeout, ADVISOR_TIMEOUT)

        reply = self._service._timed_completion(
            f"assistant_step_{step + 1}",
            model=self._model,
            messages=self._messages,
            channel=self._request.channel,
            timeout=timeout,
            tools=self._tools,
            **kwargs,
        )
        self._step_spend += Spend(reply.usage.input_tokens, reply.usage.output_tokens, reply.cost)
        if reply.text:
            self._last_text = reply.text
        if reply.advisor_called:
            self._log.info("assistant consulted advisor %s", self._advisor_model)
            self._advisor_model = ""
            self._notes.append("The model consulted a stronger advisor model.")
            self._advisor_used = True
        return reply

    # -- the model wrote a reply --------------------------------------------

    def _judge_reply(self, reply: provider.Reply) -> AssistantResult | None:
        """The finished turn, or None to ask the model again.

        A guard that fires corrects the model once; the corrected reply is
        what gets sent and stored. With the retry spent the reply goes out as
        it is, because a flawed answer beats an error.

        The order matters. The first guards judge the model's own words. The
        image check may then rewrite them, so the second guards judge what the
        user will actually receive.
        """
        content = reply.text
        # Anthropic declines with HTTP 200 and stop_reason "refusal", often
        # with no text for the guards to read.
        if self._fallback_model and reply.finish_reason == "refusal":
            return self._serve_refusal_fallback("stop_reason")
        if self._guards_fired(PRE_IMAGE_REPLY_GUARDS, content):
            return None
        checked = self._check_image_links(content)
        if checked is None:
            return None
        if checked != content:
            content = self._last_text = checked
        if self._guards_fired(POST_IMAGE_REPLY_GUARDS, content):
            return None
        # Guards check their budget first, so a refusal here has had its nudge.
        if self._fallback_model and is_safety_refusal(content):
            return self._serve_refusal_fallback("text")
        if is_echo_reply(self._request.prompt, content):
            self._log.warning(
                "assistant_completion: model still echoed the "
                "prompt after retry, returning error model=%s "
                "channel=%s",
                self._model,
                self._request.channel,
            )
            self._notes.append("The reply still only echoed the request, so it was not sent.")
            # Empty, so the caller says "try again" rather than relaying the
            # user's own words back.
            return self._result(
                "", last_tool_message="", error="Model echoed the prompt instead of replying."
            )
        unlabelled = strip_self_label(content, self._request.bot_nick)
        if unlabelled != content:
            self._log.info(
                "assistant_completion: stripped self speaker label model=%s channel=%s",
                self._model,
                self._request.channel,
            )
            self._notes.append("A leading speaker label with the bot's name was cut off the reply.")
        return self._result(unlabelled)

    def _guards_fired(self, guards: tuple[ReplyGuard, ...], content: str) -> bool:
        before = dict(self._guard_retries)
        fired = run_reply_guards(
            self._log,
            guards,
            ReplyGuardContext(
                content=content,
                prompt=self._request.prompt,
                route_profile=self._request.route_profile,
                prior_replies=self._prior_replies,
            ),
            self._guard_retries,
            self._messages,
            model=self._model,
            channel=self._request.channel,
        )
        self._notes += [
            f"A draft was rejected and the model told to write it again: {guard.summary}."
            for key, guard in REPLY_GUARDS.items()
            if self._guard_retries[key] > before[key]
        ]
        return fired

    def _check_image_links(self, content: str) -> str | None:
        """Keep out image links this turn did not make. None means ask again.

        Either the tool failed and the model covered for it with an older
        image from history, or it never called the tool and wrote a plausible
        link that 404s. The second is recoverable: force the tool.
        """
        unminted = unminted_image_urls(
            content,
            self._minted_urls,
            self._service.web.image_hosts(),
            input_text(self._messages),
        )
        # Forced only when the tool is on offer: naming one the request does
        # not carry is a provider 400.
        if (
            unminted
            and not self._image_tool_called
            and self._image_retries < MAX_IMAGE_FABRICATION_RETRIES
            and self._has_tool("generate_image")
        ):
            self._image_retries += 1
            self._log.warning(
                "assistant_completion: reply invented image URL %s without "
                "calling generate_image; forcing the tool and retrying "
                "(%i/%i) model=%s channel=%s",
                unminted[0],
                self._image_retries,
                MAX_IMAGE_FABRICATION_RETRIES,
                self._model,
                self._request.channel,
            )
            self._force_image = True
            self._notes.append(
                "A draft linked an image nobody had made, so it was rejected and the next "
                "step had to call generate_image."
            )
            self._messages.append({"role": "assistant", "content": content})
            self._messages.append({"role": "user", "content": IMAGE_FABRICATION_RETRY_NUDGE})
            return None
        if unminted and self._minted_urls:
            # Real images beside an invented one: replacing the whole reply
            # would throw the real pictures away.
            self._log.warning(
                "assistant_completion: reply cited an unminted image URL %s "
                "beside %i minted; dropping the unminted links "
                "model=%s channel=%s",
                unminted[0],
                len(self._minted_urls),
                self._model,
                self._request.channel,
            )
            self._notes.append("Links to images nobody had made were cut out of the reply.")
            content = drop_urls(content, unminted)
        elif unminted:
            self._log.warning(
                "assistant_completion: reply cited an unminted image URL %s "
                "(tool_called=%s); replacing with the real outcome "
                "model=%s channel=%s",
                unminted[0],
                self._image_tool_called,
                self._model,
                self._request.channel,
            )
            self._notes.append(
                "The model's reply linked an image nobody had made, so the bot replaced "
                "the whole reply with a stock line."
            )
            content = self._image_error or IMAGE_FABRICATION_FALLBACK

        # The turn delivered an image and also narrated a draw that failed on
        # the way there. The picture is the answer.
        delivered_only = strip_failed_attempt_narration(
            content, self._minted_urls, self._image_error is not None
        )
        if delivered_only != content:
            self._log.info(
                "assistant_completion: reply narrated a failed draw alongside "
                "a delivered image; returning the image alone model=%s channel=%s",
                self._model,
                self._request.channel,
            )
            self._notes.append("Talk of a failed picture was cut; only the finished one was sent.")
        return delivered_only

    # -- the model called tools ---------------------------------------------

    def _run_tools(self, reply: provider.Reply, step: int) -> AssistantResult | None:
        """Run the calls. A result means they were the whole answer."""
        # With the thinking blocks, which Anthropic needs back next step.
        self._messages.append(reply.turn())
        outcome = _StepOutcome()
        for call in reply.tool_calls:
            self._messages.append(
                {"role": "tool", "tool_call_id": call.id, "content": self._run_tool(call, outcome)}
            )
        return self._short_circuit(reply, outcome, next_step=step + 2)

    def _run_tool(self, call: provider.ToolCall, outcome: _StepOutcome) -> str:
        """Run one call and return the JSON the model reads back."""
        try:
            args = json.loads(call.arguments)
        except json.JSONDecodeError, TypeError:
            args = None
        # Never run with empty args instead: clear_instruction needs none and
        # would quietly go ahead.
        if not isinstance(args, dict):
            self._log.warning("meta tool call %s: malformed arguments, skipping", call.name)
            return json.dumps({"error": "Malformed tool arguments — call skipped."})

        self._log.info("meta tool call: %s", call.name)
        content = self._dispatch(call.name, args).content
        # Handlers answer in JSON: {"status": "ok", ...} or {"error": ...}.
        try:
            parsed = json.loads(content)
        except json.JSONDecodeError, TypeError:
            parsed = None
        failed = isinstance(parsed, dict) and "error" in parsed
        # The fallback re-runs the whole turn, tools included, so once anything
        # but a lookup may have worked there is no going back.
        if call.name not in _READ_ONLY_TOOLS and not failed:
            self._fallback_model = ""
        if isinstance(parsed, dict):
            self._note_result(call.name, parsed, outcome)
        # A None content would be a 422 on xAI.
        return content or ""

    def _dispatch(self, name: str, args: dict[str, Any]) -> ToolResult:
        assert self._executor is not None
        handler = (self._request.extra_handlers or {}).get(name)
        if handler is None:
            return self._executor.execute(name, args)
        # Injected handlers (verse, the Limnoria bridge) miss the executor's
        # own guard. One that raises should cost the model a tool, not the
        # user their answer.
        try:
            return handler(args)
        except Exception:
            self._log.exception("extra tool handler %s raised; returning tool error", name)
            return ToolResult.of({"error": "Tool execution failed."})

    def _note_result(self, name: str, parsed: dict[str, Any], outcome: _StepOutcome) -> None:
        """Remember what a tool's answer means for the rest of the turn."""
        assert self._executor is not None
        makes_image = name in _IMAGE_MINTING_TOOLS
        self._image_tool_called |= makes_image
        if "error" in parsed:
            if makes_image:
                self._image_error = str(parsed.get("error") or "").strip() or None
            return
        message = str(parsed.get("message", "")).strip()
        self._last_tool = name
        self._last_tool_message = message
        if name in LIVE_DATA_TOOLS:
            self._executor.live_data_used = True
        if name in SILENT_TOOLS:
            outcome.silent = True
        if makes_image:
            # Any image shape, not just img_<hex>: the upload host names its
            # own links.
            self._minted_urls.update(ANY_IMAGE_URL_RE.findall(message))
            if message:
                outcome.image_urls.append(message)

    def _short_circuit(
        self, reply: provider.Reply, outcome: _StepOutcome, *, next_step: int
    ) -> AssistantResult | None:
        """End the turn when the tools were the answer and prose would only narrate."""
        called = {call.name for call in reply.tool_calls}
        if outcome.silent and called <= SILENT_TOOLS:
            # The emoji, or the deleted line, is the reply.
            self._notes.append("The tool was the whole answer, so the turn ended with no text.")
            self._log.info(
                "assistant_completion: short-circuit after %s, skipping step_%i",
                self._last_tool,
                next_step,
            )
            return self._result("")
        if outcome.image_urls and called <= _IMAGE_MINTING_TOOLS:
            # Some succeeding is enough: the user asked for a picture and has
            # one, and a retry the bot made on its own behalf is not news.
            # When every call failed the model gets to say so.
            self._notes.append("The picture was the whole answer, so the turn ended there.")
            self._log.info(
                "assistant_completion: short-circuit after generate_image "
                "(%i/%i calls delivered), skipping step_%i",
                len(outcome.image_urls),
                len(reply.tool_calls),
                next_step,
            )
            return self._result(
                " ".join(outcome.image_urls), last_successful_tool=reply.tool_calls[-1].name
            )
        return None

    # -- ways to end --------------------------------------------------------

    def _spent(self) -> Spend:
        """What the turn billed so far: the model's steps plus leaf tools."""
        if self._executor is None:
            return self._step_spend
        return self._step_spend + Spend(
            self._executor.accumulated_prompt_tokens,
            self._executor.accumulated_completion_tokens,
            self._executor.accumulated_cost,
        )

    def _result(self, content: str, **overrides: Any) -> AssistantResult:
        assert self._executor is not None
        result = AssistantResult(
            content=self._service.sanitize_output(content),
            spend=self._spent(),
            model=self._model,
            grounding_used=self._executor.grounding_used,
            live_data_used=self._executor.live_data_used,
            image_reworded=self._executor.image_reworded,
            advisor_used=self._advisor_used,
            last_successful_tool=self._last_tool,
            last_tool_message=self._last_tool_message,
            final_text_after_tools=content,
            was_verse=self._verse,
        )
        return result._replace(**overrides)

    def _out_of_steps(self) -> AssistantResult:
        self._notes.append(f"The turn ran out of steps after {META_MAX_STEPS} rounds of tools.")
        content = self._last_text.strip()
        if (
            not content
            or is_echo_reply(self._request.prompt, content)
            or is_degraded_reply(content)
        ):
            content = _OUT_OF_STEPS
        return self._result(
            content,
            final_text_after_tools=self._last_text,
            error="Assistant exceeded maximum tool-call steps.",
        )

    def _failed(self, error: Exception, *, timed_out: bool = False) -> AssistantResult:
        return AssistantResult(
            content=self._service._handle_llm_error(error, "chat"),
            spend=self._spent(),
            model=self._model,
            error=self._service._sanitize(str(error)),
            timed_out=timed_out,
        )

    def _serve_refusal_fallback(self, trigger: str) -> AssistantResult:
        """Run the refused request again on the fallback; book both models' spend.

        From the original request, so the fallback never sees the refusal or
        its nudge: non-reasoning grok copies a refusal it finds in context.
        Tools that ran run again, which is why ``_fallback_model`` is cleared
        by any that was not in ``_READ_ONLY_TOOLS``.
        """
        rerun = dataclasses.replace(
            self._request, model_override=self._fallback_model, manage_typing=False
        )
        self._notes.append(
            f"{self._model} refused, so the request was run again on {self._fallback_model}. "
            "The reply is from that second attempt."
        )
        self._rerun = AssistantTurn(self._service, rerun)
        result = self._rerun.run()
        self._log.warning(
            "refusal_fallback_served primary=%s fallback=%s trigger=%s",
            self._model,
            self._fallback_model,
            trigger,
        )
        # One usage row per turn, under the model that answered.
        return result._replace(spend=result.spend + self._spent())


def with_status_context(tools: list[dict], pages: dict[str, str]) -> list[dict]:
    """Name the configured pages in the description and constrain `service`.

    Copies FOUR levels — tool, function, parameters, properties. ToolSpec's
    `as_tool()` returns a fresh outer dict but shares the module-level schema
    as `function`, and `parameters`/`properties` beneath it are shared too.
    Writing a property into them would add `service` to the process-wide
    schema permanently, and a later build that should omit it would inherit it.

    The enum comes only from operator config: it is part of the cached prompt
    prefix, and a page that could name itself would both churn that cache and
    be able to capture another page's selector.

    With no ``pages`` it still runs: the base schema has a bare ``service``
    property, which has to be taken out.
    """
    hosts = ", ".join(urlparse(s).hostname or s for s in pages.values())
    patched = []
    for tool in tools:
        fn = tool.get("function") or {}
        if fn.get("name") != "check_service_status":
            patched.append(tool)
            continue
        params = {**(fn.get("parameters") or {})}
        props = {**(params.get("properties") or {})}
        if pages:
            props["service"] = {**props.get("service", {}), "enum": list(pages)}
        else:
            props.pop("service", None)
        params["properties"] = props
        description = fn["description"]
        if hosts:
            description = f"{description} Monitored services: {hosts}."
        patched.append(
            {
                **tool,
                "function": {**fn, "description": description, "parameters": params},
            }
        )
    return patched
