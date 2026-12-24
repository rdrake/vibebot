"""``@inspect``: the bot steps out of character and explains itself.

A model asked why it said something will happily invent a reason. So this puts
the evidence in front of it: the bot's settings, and for each recent reply the
exact prompt, history, memories, tool calls and corrections behind it (see
``turn_trace.py``). One model call reads that record and answers from it.

An owner reads other people's turns here, so in a channel the facts and
instructions stored for anyone but the asker are left out.
"""

from __future__ import annotations

import logging
import re
import time
from contextlib import AbstractContextManager
from dataclasses import replace
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, Protocol

import supybot.ircutils as ircutils
from supybot.i18n import PluginInternationalization

from . import config, provider
from .answers import FACTUAL_OVERLAY
from .irc_lookup import network_of
from .prompts import INSPECT_SYSTEM_PROMPT, PROMPTS
from .turn_trace import TracedMessage, TurnTrace, clip

if TYPE_CHECKING:
    from supybot import callbacks
    from supybot.ircmsgs import IrcMsg

    from .delivery import Delivery
    from .executor import LLMExecutor
    from .identity import Caller
    from .persistence import LLMDatabase
    from .service import LLMService

_ = PluginInternationalization("LLM")

DEFAULT_QUESTION = "Why did you answer the way you did just now?"
# Older turns are left out once the record is this long (about 20,000 tokens).
# The newest is always there in full.
_RECORD_CHARS = 80_000
# Haiku's thinking counts against this, as in profile.py.
_MAX_OUTPUT_TOKENS = 4096
# The record is long and the question is hard, so LLM.timeout (30 s) is short.
_TIMEOUT = 90  # seconds
# A text at least this long is shown once and referred to after that: most of
# a turn's prompt is the same as the turn before it.
_REPEAT_CHARS = 200
_TOOL_DESCRIPTION_CHARS = 200

# Blocks of a prompt that hold one person's stored data (see messages.py).
_PERSONAL_BLOCKS = {
    "<user_memory>": "facts remembered about this person",
    "<user_instruction>": "this person's standing @instruct instruction",
}
# Tools that answer with the asker's own stored data.
_PERSONAL_TOOLS = frozenset(
    {
        "list_memories",
        "save_memory",
        "update_memory",
        "delete_memory",
        "cleanup_memories",
        "set_instruction",
        "list_pending_tasks",
        "cancel_pending_task",
        "get_usage",
        # The bridge reaches Limnoria's own notes and messages for a person.
        "run_limnoria_command",
    }
)
_PERSONA_RE = re.compile(r"^Persona: .*$", re.MULTILINE)
_WITHHELD = "withheld in a channel. The owner can ask by PM."


class Host(Protocol):
    """What this module uses from the plugin."""

    db: LLMDatabase
    log: logging.Logger
    llm_service: LLMService
    delivery: Delivery
    build_info: str
    _llm_executor: LLMExecutor

    def registryValue(self, name: str, channel: str | None = None) -> Any: ...  # noqa: N802
    def _allow_concurrent(self) -> AbstractContextManager[None]: ...
    def _trace_request(
        self, command: str, nick: str, channel: str
    ) -> AbstractContextManager[str]: ...


class Inspector:
    def __init__(self, host: Host) -> None:
        self._host = host

    def answer(self, irc: callbacks.Irc, msg: IrcMsg, caller: Caller, text: str) -> None:
        """Answer an ``@inspect``. The caller has been checked to be an owner."""
        host = self._host
        place, question = caller.reply_target, text.strip()
        first, _sep, rest = question.partition(" ")
        # Not isChannel alone, which also takes a lone "&" or "!why" for one.
        if first.startswith("#") and ircutils.isChannel(first):
            if caller.channel and not ircutils.strEqual(first, caller.channel):
                # Its answer would carry one channel's talk into another.
                host.delivery.error(
                    irc, _("Ask me about another channel in a private message, not here.")
                )
                return
            place, question = first, rest.strip()
        question = question or DEFAULT_QUESTION

        stop_typing = host.llm_service._begin_typing(irc, msg)
        try:
            with host._trace_request("inspect", caller.identity.key, caller.reply_target):
                self._explain(irc, msg, caller, place, question)
        finally:
            stop_typing()

    def _explain(
        self, irc: callbacks.Irc, msg: IrcMsg, caller: Caller, place: str, question: str
    ) -> None:
        host, service = self._host, self._host.llm_service
        # The chat model of the place asked about, as the operator chose it.
        # Story turns and refusal re-runs may have used another provider.
        model = host.registryValue("assistantModel", place)
        key_error = service._missing_key_error(model)
        if key_error:
            host.delivery.error(irc, _("Error: %s") % key_error)
            return

        record = self.record(irc, caller, place)
        messages = [
            {"role": "system", "content": INSPECT_SYSTEM_PROMPT.format(bot_nick=irc.nick)},
            {
                "role": "user",
                "content": f"<record>\n{record}\n</record>\n\nThe owner asks: {question}",
            },
        ]
        reply, error, failure = provider.Reply(), "", None
        with host._allow_concurrent(), host._llm_executor.permit():
            try:
                reply = service._timed_completion(
                    "inspect",
                    model=model,
                    messages=messages,
                    channel=place,
                    timeout=max(host.registryValue("timeout"), _TIMEOUT),
                    max_tokens=_MAX_OUTPUT_TOKENS,
                )
            except Exception as e:
                failure, error = e, service._handle_llm_error(e, "inspection")
            answer = service.sanitize_output(service._sanitize(reply.text)).strip()
            if reply.finish_reason == "refusal":
                # Likely when the reply asked about was itself refused.
                answer, error = "", _("The model refused to look at that record.")
            if not answer and not error:
                error = _("The model returned an empty response. Please try again.")
            delivered = False
            try:
                if error:
                    host.delivery.error(irc, error)
                else:
                    delivered = host.delivery.long_reply(irc, msg, answer)
            finally:
                self._book(caller, model, question, reply, failure, error, delivered=delivered)

    def _book(
        self,
        caller: Caller,
        model: str,
        question: str,
        reply: provider.Reply,
        failure: Exception | None,
        error: str,
        *,
        delivered: bool,
    ) -> None:
        """The usage row, and nothing else. The exchange stays out of the
        conversation history, where the next reply would copy its voice."""
        status = "success" if delivered else "error"
        if isinstance(failure, provider.RequestTimeoutError):
            status = "timeout"
        self._host.db.log_usage(
            caller.identity.key,
            caller.reply_target,
            "inspect",
            model,
            reply.usage.input_tokens,
            reply.usage.output_tokens,
            reply.cost,
            prompt=question,
            status=status,
            error_detail="" if delivered else (error or "not delivered")[:200],
        )

    # -- the record ----------------------------------------------------------

    def record(self, irc: callbacks.Irc, caller: Caller, place: str) -> str:
        """Everything known about the bot's setup and recent replies in ``place``."""
        service = self._host.llm_service
        turns = service.traces.recent(network_of(irc), place)
        if not ircutils.isChannel(place):
            # A private conversation is filed under a nick, and someone else
            # may have held that nick a moment ago.
            turns = [turn for turn in turns if turn.key == caller.identity.key]
        now = time.time()
        sections = [
            "== SETUP ==\n"
            f"Bot: {irc.nick}, build {self._host.build_info}\n"
            f"Time: {_clock(now)}\n"
            f"Record of: {place}",
            self._settings(place),
        ]
        if not turns:
            sections.append(
                "== REPLIES ==\nNone on record here. The bot forgets them when it restarts "
                "or someone runs @forget. In a private message, '@inspect #channel "
                "<question>' asks about a channel.\n\n"
                "The framework prompt of an ordinary chat reply, which assistantSystemPrompt "
                f"above is appended to:\n{PROMPTS['chat'].format(bot_nick=irc.nick)}"
            )
        personality = self._host.registryValue("assistantSystemPrompt", place)
        personality = personality.replace("{bot_nick}", irc.nick)
        shown: dict[str, int] = {}
        length = 0
        for number, turn in enumerate(turns, start=1):
            withhold = caller.channel is not None and turn.key != caller.identity.key
            text = _render_turn(number, turn, now, shown, personality, withhold=withhold)
            length += len(text)
            if number > 1 and length > _RECORD_CHARS:
                break
            sections.append(text)
        return service._sanitize("\n\n".join(sections))

    def _settings(self, place: str) -> str:
        """The plugin's registry, as it applies in ``place``. No key is in it:
        those come from the environment (``apikeys.py``)."""
        channel = place if ircutils.isChannel(place) else None
        # Not registryValue: given a channel, it raises for a global setting.
        # check=False reads those as they are. Named from _name because the
        # keys of _children are lowercased.
        lines = sorted(
            f"{setting._name.rpartition('.')[2]} = "
            f"{setting.getSpecific(channel=channel, check=False)()!r}"
            for setting in config.LLM._children.values()
        )
        return "== SETTINGS IN FORCE NOW ==\n" + "\n".join(lines)


def _clock(at: float) -> str:
    return datetime.fromtimestamp(at, UTC).strftime("%Y-%m-%d %H:%M:%S UTC")


def _personality_note(turn: TurnTrace, personality: str) -> str:
    """Which personality the turn was sent. Checked here, not left to the model:
    seeing assistantSystemPrompt under SETTINGS, it blamed that for a reply to
    which it was never sent."""
    system = "\n".join(message.text for message in turn.given if message.role == "system")
    if FACTUAL_OVERLAY in system:
        return (
            "assistantSystemPrompt was NOT sent for this reply and cannot be its cause. "
            "The request read as a question about the real world in a story channel, so "
            "the bot sent a built-in 'real question' personality in its place. No setting "
            "controls that."
        )
    if personality and personality in system:
        return "assistantSystemPrompt, as set now, was sent for this reply."
    return (
        "assistantSystemPrompt, as set now, was NOT sent for this reply: it has changed "
        "since, is empty, or this kind of turn does not use it."
    )


def _render_turn(
    number: int,
    turn: TurnTrace,
    now: float,
    shown: dict[str, int],
    personality: str,
    *,
    withhold: bool,
) -> str:
    """One turn as text. ``shown`` holds the long texts already printed, by turn."""

    def once(text: str) -> str:
        if len(text) < _REPEAT_CHARS:
            return text
        if text in shown:
            return f"[word for word as printed under reply {shown[text]}]"
        shown[text] = number
        return text

    def block(message: TracedMessage) -> str:
        label = f"result of {message.tool}" if message.tool else message.role
        message = _withheld(message) if withhold else message
        calls = "".join(f"\n[calls {name} with {arguments}]" for name, arguments in message.calls)
        return f"[{label}] {once(message.text)}{calls}"

    def step(message: TracedMessage) -> str:
        if withhold and message.role == "assistant" and message.text:
            # A draft or an aside may repeat what the person's data says, and
            # unlike the reply it was never public.
            message = replace(message, text=f"[text that was not sent: {_WITHHELD}]")
        return block(message)

    latest = " (the latest)" if number == 1 else ""
    parts = [
        f"== REPLY {number}{latest}: {_clock(turn.at)}, {int(now - turn.at)} seconds ago ==",
        f"Asked by: {turn.asker}\nAsked: {turn.prompt}",
    ]
    attempt: TurnTrace | None = turn
    while attempt is not None:
        tools = "\n".join(
            f"{name}: {clip(description, _TOOL_DESCRIPTION_CHARS)}"
            for name, description in attempt.tools
        )
        parts += [
            f"Arrived by: {attempt.route}. Kind of turn: {attempt.profile}. "
            f"Model: {attempt.model}.",
            f"[bot code] {_personality_note(attempt, personality)}",
            "-- what the model was sent, in order --",
            *(block(message) for message in attempt.given),
            f"-- tools on offer --\n{once(tools) or 'none'}",
            "-- what happened next --",
            *(step(message) for message in attempt.steps),
            *(f"[bot code] {note}" for note in attempt.notes),
        ]
        attempt = attempt.rerun
    parts.append(f"-- the outcome --\nThe model's final text: {turn.reply or '(none)'}")
    if turn.sent is not None:
        # In brackets: a note of what the turn did, such as a reaction.
        parts.append(f"What went to IRC: {turn.sent or 'nothing; the bot code dropped it'}")
    parts.append(f"Cost: ${turn.cost:.4f}")
    if turn.error:
        parts.append(f"Error: {turn.error}")
    return "\n".join(parts)


def _withheld(message: TracedMessage) -> TracedMessage:
    """The message with someone's stored data taken out of it."""
    what = next(
        (what for marker, what in _PERSONAL_BLOCKS.items() if marker in message.text),
        "this person's own data" if message.tool in _PERSONAL_TOOLS else "",
    )
    if what:
        return replace(message, text=f"[{what}: used for this reply, but {_WITHHELD}]")
    text = message.text
    if message.role == "system":
        text = _PERSONA_RE.sub(f"Persona: [{_WITHHELD}]", text)
    calls = tuple(
        (name, f"[{_WITHHELD}]" if name in _PERSONAL_TOOLS else arguments)
        for name, arguments in message.calls
    )
    return replace(message, text=text, calls=calls)
