"""Answering someone: from the text of a request to the reply on IRC.

``Answers.ask`` decides what kind of turn a request is (plain chat, chat that
knows the channel's story, or a scene in it), gathers the prompt and the tools
that kind needs, asks the model, sends the reply and keeps a record. ``draw``
is the same for a picture. The model's side of a turn is in ``turn.py``.
"""

from __future__ import annotations

import logging
import re
import time
from collections.abc import Callable
from contextlib import AbstractContextManager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol

import supybot.ircdb as ircdb
import supybot.ircmsgs as ircmsgs
import supybot.ircutils as ircutils
from supybot.i18n import PluginInternationalization

from . import delivery, limnoria_bridge, message_tools, weather_tools
from .assistant import PENDING_TASK_TOOLS, ToolCallbackResult
from .irc_lookup import network_of
from .profile import PROFILE_CHAT, PROFILE_DRAW, PROFILE_VERSE, PROFILES
from .prompts import SUBJECT_DOSSIER_BLOCK_FOOTER, SUBJECT_DOSSIER_BLOCK_HEADER
from .reply_guards import REMINDER_MUTATION_CONTEXT_NOTES
from .subject_research import research_subjects
from .tracing import request_id
from .turn import SILENT_TOOLS, AssistantRequestContext, AssistantResult
from .verse.avatar import is_ooc, make_verse_denial_handlers, strip_ooc

if TYPE_CHECKING:
    from supybot import callbacks

    from .aurora import AuroraTool
    from .bot_avatar import BotAvatar
    from .context import ConversationContext
    from .delivery import Delivery
    from .executor import LLMExecutor
    from .flight_watch import FlightWatches
    from .identity import Caller
    from .irc_lookup import IrcLookup
    from .line_ids import LineIds
    from .meme_maker import MemeMaker
    from .memories import Memories
    from .persistence import LLMDatabase
    from .reminders import Reminders
    from .service import LLMService
    from .sign_on_watch import SignOnWatches
    from .turn_log import TurnLog
    from .verse.engine import VerseEngine, VerseRoute
    from .weather import Weather

_ = PluginInternationalization("LLM")

# What went into an answer, shown in front of it.
ADVISOR_ICON = "⚡"  # the chat model consulted the stronger advisor model
GROUNDING_ICON = "🌐"  # a web search
LIVE_DATA_ICON = "📡"  # a live feed the bot read itself: weather, aviation, aurora, flights
REWORDED_ICON = "🔁"  # the safety rewriter changed the picture's prompt

# How a request arrived when someone was "just talking": the bot's nick in
# front of a line, or `vibebot foo` with no such command. Only these can turn
# into roleplay or a story; an explicit @ask stays a question.
_JUST_TALKING = frozenset({"addressed", "invalid_command"})

# What a caller may be allowed to do that changes the tools a turn offers.
_CAPABILITIES = (
    "llm.ask",
    "llm.draw",
    "llm.verse",
    "llm.verse.gm",
    "llm.verse.edit",
    "owner",
    "admin",
    "trusted",
)

# @draw sees the conversation only when it was active this recently, so a
# picture follows the discussion it came out of and not yesterday's.
_DRAW_HISTORY_MAX_AGE = 60

# The note history keeps of a silent turn ("[reacted 👍 to bob's message]"), as
# a model reproduces it in plain text; see ``_send``.
_FAKE_NOTE_RE = re.compile(r"\s*\[(?:reacted|no recent message|deleted my)\b", re.IGNORECASE)

# Broad on purpose: whether the question is about the channel's own story is
# decided separately.
_QUESTION_RE = re.compile(
    r"^\s*(?:who|whos|what|whats|when|where|which|whose|whom|why|how|"
    r"is|are|was|were|do|does|did|can|could|would|will|should|has|have|had)\b|\?\s*$",
    re.IGNORECASE,
)

# Small talk that is shaped like a question: "what's new?", "how's it going
# today mate?". The whole line has to be small talk, so "what's new in Python"
# and "how are you supposed to boil an egg" stay real questions.
_SMALL_TALK_RE = re.compile(
    r"(?:(?:hi|hey|hello|yo|hiya|oi|so|well|ok|okay|and)[\s,]+)*"
    r"(?:"
    r"what(?:'?s| is) (?:new|up|happening|going on|cooking|good|the craic|crackin[g']?)"
    r"|what(?:'?s| has| have you|'?ve you) been (?:happening|going on|up to)"
    r"|what (?:are|have) you (?:been )?(?:up to|doing)"
    r"|(?:any|what)(?:thing)? (?:new|exciting)"
    r"|how(?:'?s| is) (?:it going|it hanging|things|life|tricks|everything|"
    r"(?:your|the) (?:day|night|morning|evening|week|weekend)(?: going| been)?)"
    r"|how(?: are|'?re) (?:you|ya|things|we)(?: (?:doing|going|feeling|keeping))?"
    r"|how (?:do you|you) (?:do|doing|feeling|feel)"
    r"|how (?:was|has|have) (?:you|(?:your|the) (?:day|night|week|weekend))(?: been)?"
    r"|(?:are )?you (?:ok|okay|alright|good|well|there|awake|around|up)"
    r"|(?:did you )?(?:sleep|slept) well"
    r"|(?:did you |do you |have you )?miss(?:ed)? me"
    r")"
    r"(?:[\s,]+(?:with|for|by) (?:you|ya))?"
    r"(?:[\s,]+(?:today|tonight|now|lately|recently|these days|this (?:morning|evening|week)|"
    r"then|here|in here|mate|man|dude|bud|buddy|pal|lad|lads|folks|friend|everyone|all|"
    r"my friend|old (?:man|friend|chap)|bot))*"
    r"[\s?!.,]*",
    re.IGNORECASE,
)

# Stands in for a story channel's "tell the tallest tales" personality when
# someone asks about the real world, so "who got rid of school milk" gets
# Margaret Thatcher and not a legend.
FACTUAL_OVERLAY = (
    "The user is asking a real question. Answer it directly, accurately, and "
    "truthfully from real-world knowledge — the actual answer, concise and "
    "correct. Do NOT fictionalise it, invent facts, or spin it into a tall tale. "
    "Only if the question is genuinely about this channel's own running "
    "characters or in-jokes may you answer in that playful spirit. Stay vibebot "
    "— never claim to be a user from the channel."
)


@dataclass(frozen=True)
class Plan:
    """What kind of turn a request gets. The default is plain chat."""

    profile: str = PROFILE_CHAT
    # Replaces the channel's personality when set.
    overlay: str | None = None
    # Follows the personality: a scene to play, or facts to know. The
    # personality stays in front even of a scene: it is what makes the
    # story long and lively, and without it verse turns came out a quarter
    # of the length.
    background: str = ""
    tools: list[dict] = field(default_factory=list)
    handlers: dict[str, Callable[[dict], Any]] = field(default_factory=dict)
    # None means the profile's own model.
    model: str | None = None


class Host(Protocol):
    db: LLMDatabase
    log: logging.Logger
    context: ConversationContext
    llm_service: LLMService
    delivery: Delivery
    line_ids: LineIds
    reminders: Reminders
    turn_log: TurnLog
    _aurora: AuroraTool
    _bot_avatar: BotAvatar
    _llm_executor: LLMExecutor
    _flight_watches: FlightWatches
    _lookup: IrcLookup
    _memes: MemeMaker
    _memories: Memories
    _sign_on_watches: SignOnWatches
    _verse: VerseEngine
    _weather: Weather

    def registryValue(self, name: str, channel: str | None = None) -> Any: ...  # noqa: N802
    def _allow_concurrent(self) -> AbstractContextManager[None]: ...
    def _trace_request(
        self, command: str, nick: str, channel: str
    ) -> AbstractContextManager[str]: ...
    def _react(self, irc: callbacks.Irc, msg: ircmsgs.IrcMsg, emoji: str) -> bool: ...


def looks_like_question(text: str) -> bool:
    return bool(_QUESTION_RE.search(text or ""))


def is_small_talk(text: str) -> bool:
    """Whether the whole line is small talk. Phones type a curly apostrophe."""
    return bool(_SMALL_TALK_RE.fullmatch((text or "").strip().replace("\u2019", "'")))


def icons_for(result: AssistantResult) -> str:
    """One icon per signal the turn raised, always in the same order."""
    signals = (
        ("advisor_used", ADVISOR_ICON),
        ("grounding_used", GROUNDING_ICON),
        ("live_data_used", LIVE_DATA_ICON),
        ("image_reworded", REWORDED_ICON),
    )
    return " ".join(icon for name, icon in signals if getattr(result, name, False))


class Answers:
    """Runs requests on worker threads; every reply goes through ``Delivery``."""

    def __init__(self, host: Host) -> None:
        self._host = host
        # (network, channel) -> (model, time) of the last reply, for @model.
        self._last_model: dict[tuple[str, str], tuple[str, float]] = {}
        # Channels already warned about an empty verseModel.
        self._warned_no_verse_model: set[str] = set()

    # -- deciding what kind of turn this is ----------------------------------

    def ask(
        self,
        irc: callbacks.Irc,
        msg: ircmsgs.IrcMsg,
        text: str,
        caller: Caller,
        *,
        entry_route: str,
        roleplay: bool = False,
    ) -> None:
        """Answer ``text``. ``roleplay`` is an explicit ``@rp``.

        Every way of talking to the bot ends here, so a story channel treats
        ``@ask``, ``vibebot, ...`` and a PM by the same rules.
        """
        # First of all, before any database work: otherwise people wait
        # several seconds to see that the bot is composing.
        stop_typing = self._host.llm_service._begin_typing(irc, msg)
        try:
            # A story belongs to a channel, so a PM never has one.
            in_story_channel = not caller.is_private and self._host.registryValue(
                "verseEnabled", caller.reply_target
            )
            # ((like this)) and // mean "not part of the story", but only in a
            # story channel; elsewhere they are ordinary text.
            aside = bool(in_story_channel and is_ooc(text))
            just_talking = entry_route in _JUST_TALKING
            route = self._host._verse.route_for(
                caller.reply_target,
                caller.identity.raw_nick,
                caller.identity.account,
                text,
                msg.prefix,
                force_roleplay=roleplay
                or (just_talking and self._joins_the_story(caller, text, aside=aside)),
            )
            if route is not None:
                plan = self._scene(route, msg, caller)
            else:
                if aside:
                    text = strip_ooc(text)
                plan = self._chat_beside_a_story(caller, text) if in_story_channel else Plan()
            self._answer(irc, msg, text, caller, plan, entry_route=entry_route)
        finally:
            stop_typing()

    def _joins_the_story(self, caller: Caller, text: str, *, aside: bool) -> bool:
        """Whether someone just talking is playing: ``@rp on`` is in force, or
        they mentioned someone from the story, which gets a tale this once."""
        verse = self._host._verse
        return verse.roleplay_active(caller) or (
            not aside and verse.wants_inline_story(caller, text)
        )

    def _scene(self, route: VerseRoute, msg: ircmsgs.IrcMsg, caller: Caller) -> Plan:
        """A turn in the story, spoken by the caller's avatar."""
        verse, channel = self._host._verse, caller.reply_target
        handlers = dict(verse.handlers_for(route))
        # Bound to the person asking, not to whoever's avatar is active. The
        # tool is always offered; someone without the capability is refused.
        handlers["verse_edit"] = verse.edit_handler(
            msg=msg, store=route.store, account=caller.identity.account
        )
        model = self._host.registryValue("verseModel", channel) or None
        if model is None and channel not in self._warned_no_verse_model:
            self._warned_no_verse_model.add(channel)
            self._host.log.warning(
                "verse turn on channel=%s has empty verseModel; falling back to "
                "assistantModel — set a non-reasoning verseModel or verse prose may be "
                "cratered by a reasoning model",
                channel,
            )
        return Plan(
            profile=PROFILE_VERSE,
            background=route.system_prompt,
            tools=route.tools,
            handlers=handlers,
            model=model,
        )

    def _chat_beside_a_story(self, caller: Caller, text: str) -> Plan:
        """An ordinary answer in a story channel, which may draw on the story.

        The story's tools are offered to everyone and refused when called, so
        that the channel's prompt starts the same for every speaker and the
        provider can cache it. ``verse_record`` alone may be live: with
        ``verseChatRecordEnabled``, ordinary talk can add to the story.
        """
        verse = self._host._verse
        tools = verse.tool_specs()
        handlers = dict(make_verse_denial_handlers(tools))
        if record := verse.chat_record_handler(caller):
            handlers["verse_record"] = record
        facts = verse.context_for(caller, text, for_chat=True)
        about_the_real_world = (
            facts is None and looks_like_question(text) and not is_small_talk(text)
        )
        return Plan(
            overlay=FACTUAL_OVERLAY if about_the_real_world else None,
            background=facts or "",
            tools=tools,
            handlers=handlers,
        )

    # -- asking the model ----------------------------------------------------

    def _request(
        self, irc: callbacks.Irc, msg: ircmsgs.IrcMsg, caller: Caller, profile: str, route: str
    ) -> dict[str, Any]:
        """What every turn tells the model layer about who is asking."""
        capabilities = frozenset(
            capability
            for capability in _CAPABILITIES
            if ircdb.checkCapability(msg.prefix, capability)
        )
        context = AssistantRequestContext(
            entry_route=route,
            profile=profile,
            caller=caller,
            is_owner="owner" in capabilities,
            capabilities=capabilities,
        )
        return {
            **context.completion_kwargs(),
            "db": self._host.db,
            "context": self._host.context,
            "bot_nick": irc.nick,
            "irc": irc,
            "msg": msg,
            "draw_fn": lambda prompt, **kw: self.draw_picture(irc, msg, prompt, **kw),
            # The indicator went up earlier and must outlast the model call.
            "manage_typing": False,
        }

    def _answer(
        self,
        irc: callbacks.Irc,
        msg: ircmsgs.IrcMsg,
        text: str,
        caller: Caller,
        plan: Plan,
        *,
        entry_route: str,
    ) -> None:
        host, service = self._host, self._host.llm_service
        channel = caller.reply_target
        with host._trace_request("ask", caller.identity.key, channel):
            images = service.detect_images(text)
            prompt = text
            for image in images:
                prompt = prompt.replace(image, "").strip()
            history, channel_history = host.turn_log.history(caller)
            # Personal data is read only through the personal key.
            personal_key = caller.identity.personal_key
            memories = host._memories.facts(personal_key) if personal_key else []
            # Sent as the user's own words, never as part of the system prompt.
            instruction = host.db.get_instruction(personal_key) if personal_key else None
            overlay, setting = plan.overlay, PROFILES[plan.profile].overlay_setting
            if overlay is None and setting:
                overlay = host.registryValue(setting, channel)

            with host._allow_concurrent(), host._llm_executor.permit():
                bridge_calls: list[limnoria_bridge.BridgeCall] = []
                tools, handlers = self._irc_tools(irc, msg, caller, bridge_calls)
                result = service.assistant_completion(
                    prompt,
                    **self._request(irc, msg, caller, plan.profile, entry_route),
                    images=images,
                    history=history,
                    channel_history=channel_history,
                    memories=memories,
                    user_instruction=instruction,
                    system_prompt="\n\n".join(p for p in (overlay, plan.background) if p),
                    model_override=plan.model,
                    search_fn=lambda q: service.search_completion(q, channel=channel),
                    fetch_fn=lambda u: service.url_completion(u, channel=channel),
                    cleanup_fn=lambda n: host._memories.tidy(n, channel),
                    extra_tools=[*tools, *plan.tools],
                    extra_handlers={**handlers, **plan.handlers},
                    exclude_tools=self._left_out(channel),
                    **host.reminders.tool_callbacks(caller=caller, irc=irc, msg=msg),
                )
                response = result.content
                if bridge_calls and host.registryValue("bridgeDebugInChannel", channel):
                    footer = limnoria_bridge.debug_footer(bridge_calls)
                    response = f"{response}\n{footer}" if response else footer
                self._send_and_record(irc, msg, result, caller, "ask", text, response)

    def _irc_tools(
        self,
        irc: callbacks.Irc,
        msg: ircmsgs.IrcMsg,
        caller: Caller,
        bridge_calls: list[limnoria_bridge.BridgeCall],
    ) -> tuple[list[dict], dict[str, Callable[[dict], Any]]]:
        """The tools that need the live connection.

        Every speaker is offered the same ones in the same order, whoever may
        use them, so that the provider can cache the start of the prompt.
        """
        host, channel = self._host, caller.channel
        # History goes to the model's provider, so a channel that opted out of
        # being read is not offered it.
        history = channel is not None and not host.registryValue("privacyOptInOnly", channel)
        tools: list[dict] = []
        handlers: dict[str, Callable[[dict], Any]] = {}
        for more_tools, more_handlers in (
            limnoria_bridge.build_tools(host, irc, msg, caller.reply_target, bridge_calls),
            host._lookup.build_tool(irc, channel or "", history=history),
            message_tools.build(host, irc, msg, caller),
            host._sign_on_watches.build_tool(irc, caller),
            host._bot_avatar.build_tool(irc, msg),
            host._memes.build_tool(caller),
            host._aurora.build(),
            weather_tools.build(host._weather, host.log),
            host._flight_watches.build_tools(irc, caller),
        ):
            tools += more_tools
            handlers |= more_handlers
        return tools, handlers

    def _left_out(self, channel: str) -> frozenset[str]:
        """Reminder and scheduled-task tools cost about 1,100 prompt tokens a
        turn, so a channel has them only with ``pendingTasksEnabled``."""
        enabled = self._host.registryValue("pendingTasksEnabled", channel)
        return frozenset() if enabled else PENDING_TASK_TOOLS

    # -- pictures ------------------------------------------------------------

    def draw(self, irc: callbacks.Irc, msg: ircmsgs.IrcMsg, text: str, caller: Caller) -> None:
        """Answer an ``@draw``: a model plans the picture and has it drawn."""
        host = self._host
        # Up before the research, which has nothing else to hide behind.
        stop_typing = host.llm_service._begin_typing(irc, msg)
        try:
            with host._trace_request("draw", caller.identity.key, caller.reply_target):
                history, channel_history = host.turn_log.history(
                    caller, max_age_seconds=_DRAW_HISTORY_MAX_AGE
                )
                with host._allow_concurrent(), host._llm_executor.permit():
                    result = host.llm_service.assistant_completion(
                        text,
                        **self._request(irc, msg, caller, PROFILE_DRAW, PROFILE_DRAW),
                        history=history,
                        channel_history=channel_history,
                        memories=[],
                        system_prompt=self.facts_for_picture(caller, text),
                    )
                    self._send_and_record(irc, msg, result, caller, "draw", text, result.content)
        finally:
            stop_typing()

    def facts_for_picture(self, caller: Caller, text: str) -> str | None:
        """What the people and places in a picture request look like, or None.

        The channel's story first, then research on real people; the second
        block says the story wins where they overlap. Makes a model call, so
        the caller holds an executor permit.
        """
        facts = (self._host._verse.context_for(caller, text), self._research(caller, text))
        return "\n\n".join(block for block in facts if block) or None

    def _research(self, caller: Caller, text: str) -> str | None:
        """What the real people ``text`` names look like, or None.

        Best effort: a failure costs the picture its detail, never the picture.
        It runs on a different model from the turn it feeds, so it gets a usage
        row of its own.
        """
        channel = caller.reply_target
        try:
            dossier = research_subjects(self._host.llm_service, text, channel=channel)
        except Exception:
            self._host.log.exception("subject research failed (non-fatal) channel=%s", channel)
            return None
        if dossier.prompt_tokens or dossier.completion_tokens or dossier.cost:
            self._host.db.log_usage(
                caller.identity.key,
                channel,
                "dossier",
                dossier.model,
                dossier.prompt_tokens,
                dossier.completion_tokens,
                dossier.cost,
                prompt=text,
            )
        if not dossier.text:
            return None
        return "\n".join([SUBJECT_DOSSIER_BLOCK_HEADER, dossier.text, SUBJECT_DOSSIER_BLOCK_FOOTER])

    def draw_picture(
        self,
        irc: callbacks.Irc,
        msg: ircmsgs.IrcMsg,
        prompt: str,
        *,
        aspect: str | None = None,
    ) -> ToolCallbackResult:
        """The ``generate_image`` tool. It records its own spend; see
        ``TurnLog.record_image``."""
        result = self._host.llm_service.artist.draw(prompt, irc=irc, msg=msg, aspect=aspect)
        self._host.turn_log.record_image(self._host._resolve_caller(irc, msg), prompt, result)
        return ToolCallbackResult(
            not result.error, result.content, reworded=result.rewritten_prompt is not None
        )

    # -- the reply -----------------------------------------------------------

    def last_model(self, network: str, channel: str) -> tuple[str, float] | None:
        """``(model, time)`` of the last reply in ``channel`` since the bot started."""
        return self._last_model.get((network, channel.lower()))

    def _send_and_record(
        self,
        irc: callbacks.Irc,
        msg: ircmsgs.IrcMsg,
        result: AssistantResult,
        caller: Caller,
        command: str,
        text: str,
        response: str,
    ) -> None:
        if result.model and caller.channel:
            place = (network_of(irc), caller.channel.lower())
            self._last_model[place] = (result.model, time.time())
        delivered = False
        try:
            response, delivered = self._send(irc, msg, result, caller, response)
        finally:
            self._host.llm_service.traces.sent(
                network_of(irc),
                caller.reply_target,
                request_id.get(),
                response if delivered else "",
            )
            # A send that raises was still billed.
            self._host.turn_log.record(
                caller,
                command,
                text,
                response,
                result,
                bot_nick=irc.nick,
                delivered=delivered,
            )

    def _send(
        self,
        irc: callbacks.Irc,
        msg: ircmsgs.IrcMsg,
        result: AssistantResult,
        caller: Caller,
        response: str,
    ) -> tuple[str, bool]:
        """Send a turn's reply: ``(what history remembers, was it delivered)``."""
        host = self._host
        who, where = caller.identity.key, caller.reply_target
        note = self._silent_note(result, response)
        if note is not None:
            host.log.info(
                "silent reply after %s %s/%s: %s", result.last_successful_tool, where, who, note
            )
            return note, True

        # Text shaped like a silent turn's note is the model copying one it saw
        # in history: grok once posted "[reacted 🫡 to Larry's last message]"
        # when its reaction had failed. It gets the ❌ it should have had, and
        # is not remembered, or the next turn would copy it too.
        if _FAKE_NOTE_RE.match(response or ""):
            host.log.warning("fake react note dropped %s/%s: %r", where, who, response[:120])
            host._react(irc, msg, "❌")
            return response, False
        if not response or not response.strip():
            host.delivery.error(irc, _("The model returned an empty response. Please try again."))
            return response, False

        # A long scene becomes a story page, not an answer page.
        style = "story" if getattr(result, "was_verse", False) else "answer"
        icons = icons_for(result)
        action = delivery.extract_action(irc.nick, response)
        host.log.info("%s to %s/%s", "sending action" if action else "replying", where, who)
        if not action:
            sent = host.delivery.long_reply(
                irc, msg, response, prefixNick=False, style=style, icons=icons
            )
            return response, sent

        lead = f"{icons} " if icons else ""
        line = host.delivery.summarized_line(
            action,
            inline=f"{lead}{action}",
            # The CTCP frame of a /me counts towards the length of the line.
            allowed=host.delivery.line_budget(where, network=irc.network)
            - len(delivery.ACTION_WRAPPER),
            target=where,
            style=style,
            lead=lead,
        )
        # safeArgument because the model wrote this: a newline in it would
        # start a second IRC command.
        if not host.delivery.queue(irc, ircmsgs.action(where, ircutils.safeArgument(line))):
            return response, False
        return f"* {irc.nick} {lead}{action}", True

    @staticmethod
    def _silent_note(result: AssistantResult, response: str) -> str | None:
        """What to remember of a turn whose tool call was the whole answer, or None.

        History keeps a note of what happened, not an empty line: an empty
        reply reads as a request nobody answered, and the model then does it
        again. With only "[reminder set]", a follow-up such as "no, make it
        30s" would have nothing to attach to, so the note carries the tool's
        own words.
        """
        tool = result.last_successful_tool
        detail = result.last_tool_message.strip() if tool else ""
        if tool in REMINDER_MUTATION_CONTEXT_NOTES:
            # Any text is dropped, not only empty text: told it may stay quiet,
            # one model narrated its silence instead.
            label = REMINDER_MUTATION_CONTEXT_NOTES[tool]
            return f"[{label}: {detail}]" if detail else f"[{label}]"
        if tool in SILENT_TOOLS and not (response or "").strip():
            return f"[{detail}]" if detail else "[reacted]"
        return None
