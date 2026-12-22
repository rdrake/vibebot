"""What is kept of a turn: the conversation history and the usage row.

The provider bills a turn whether or not anything reached IRC, so every turn
gets a usage row. Only a delivered reply with no error becomes history.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, Protocol

from .context import ContextConfig, ConversationContext, Role
from .identity import Caller

if TYPE_CHECKING:
    from supybot.ircmsgs import IrcMsg

    from .artist import ImageResult
    from .memories import Memories
    from .persistence import LLMDatabase
    from .turn import AssistantResult

# Usage-row label for image spend. A turn that draws writes a text row and an
# image row, so sharing "draw" would count it twice: this label alone is the
# image bill.
IMAGE_COMMAND = "draw:image"
# Commands whose turns may teach the bot something about the user.
_LEARN_FROM = frozenset({"ask"})
# How providers word a safety refusal. Whole phrases: a bare "content" also
# matches "content-length mismatch".
_REFUSAL_PHRASES = (
    "content policy",
    "content blocked",
    "content_blocked",
    "content filter",
    "content management policy",
    "moderation",
    "safety",
    "blocked",
)

History = list[dict[str, str]]


class Host(Protocol):
    db: LLMDatabase
    log: logging.Logger
    context: ConversationContext
    _memories: Memories

    def registryValue(self, name: str, channel: str | None = None) -> Any: ...  # noqa: N802


def is_refusal(error: str | None) -> bool:
    """Whether an error reads as a content safety block."""
    lower = (error or "").lower()
    return any(phrase in lower for phrase in _REFUSAL_PHRASES)


def status_of(result: AssistantResult, *, delivered: bool) -> tuple[str, str]:
    """``(status, error_detail)`` for a turn's usage row.

    A turn with no error that still delivered nothing is an ``error`` too: it
    was billed and the user got nothing for it.
    """
    detail = (result.error or "")[:200]
    # ``is True``, so a test's MagicMock result can't read as a timeout.
    if result.timed_out is True:
        return "timeout", detail
    if result.error is not None:
        return ("content_blocked" if is_refusal(result.error) else "error"), detail
    if not delivered:
        return "error", "not delivered"
    return "success", ""


class TurnLog:
    def __init__(self, host: Host) -> None:
        self._host = host

    def context_config(self, channel: str) -> ContextConfig:
        return ContextConfig(
            timeout_minutes=self._host.registryValue("contextTimeoutMinutes", channel)
        )

    def history(
        self, caller: Caller, *, max_age_seconds: int | None = None
    ) -> tuple[History, History]:
        """``(their own thread, the channel's shared lines)`` for ``caller``.

        A private message has no shared lines: a PM caller always gets ``[]``,
        so no one's PM can surface in another request, even under a nick the
        earlier sender has since given up. ``max_age_seconds`` leaves out
        conversations that have gone quiet.
        """
        config = self.context_config(caller.reply_target)
        own = self._host.context.get_messages(
            caller.identity.key,
            caller.reply_target,
            config=config,
            max_age_seconds=max_age_seconds,
        )
        if caller.channel is None:
            return own, []
        # The shared lines are labelled with the nick people see, not the key.
        shared = self._host.context.get_channel_messages(
            caller.channel,
            exclude_nick=caller.identity.raw_nick,
            config=config,
            max_age_seconds=max_age_seconds,
        )
        return own, shared

    def add_chatter(self, caller: Caller, channel: str, line: str) -> None:
        """Remember a channel line that was not meant for the bot."""
        config = self.context_config(channel)
        self._host.context.add_message(
            caller.identity.key, channel, Role.USER, line, config=config, persist=False
        )
        self._host.context.add_channel_message(
            channel, caller.identity.raw_nick, Role.USER, line, config=config
        )

    def record(
        self,
        caller: Caller,
        command: str,
        text: str,
        response: str,
        result: AssistantResult,
        *,
        bot_nick: str,
        delivered: bool = True,
    ) -> None:
        """Keep a turn: its usage row, and its history if it was delivered.

        ``response`` is what history remembers the bot saying, which for a
        silent turn is a note of what it did.
        """
        succeeded = delivered and result.error is None
        if succeeded:
            self._add_history(caller, text, response, bot_nick)
        status, error_detail = status_of(result, delivered=delivered)
        self._host.db.log_usage(
            caller.identity.key,
            caller.reply_target,
            command,
            result.model,
            result.prompt_tokens,
            result.completion_tokens,
            result.cost,
            prompt=text,
            status=status,
            error_detail=error_detail,
        )
        # Memories are read by the personal key alone, so learning about
        # someone without one is a wasted model call.
        personal_key = caller.identity.personal_key
        if command in _LEARN_FROM and succeeded and personal_key:
            self._host._memories.learn(personal_key, caller.reply_target, text, result.content)

    def _add_history(self, caller: Caller, text: str, response: str, bot_nick: str) -> None:
        context, config = self._host.context, self.context_config(caller.reply_target)
        nick, place = caller.identity.key, caller.reply_target
        context.add_message(nick, place, Role.USER, text, config=config)
        context.add_message(nick, place, Role.ASSISTANT, response, config=config)
        if caller.channel is not None:
            context.add_channel_message(
                caller.channel, caller.identity.raw_nick, Role.USER, text, config=config
            )
            context.add_channel_message(
                caller.channel, bot_nick, Role.ASSISTANT, response, config=config
            )

    def record_image(self, msg: IrcMsg, prompt: str, result: ImageResult) -> None:
        """One usage row per provider call, under the image model.

        A usage row names exactly one model, so a picture cannot share the row
        of the chat turn that asked for it. When the safety rewriter ran there
        are several rows: each refusal it recovered from was a real, usually
        billed, call. The bill is split, not duplicated: ``result.cost``
        already includes every attempt, so the refused ones take their share
        and the last row the rest.

        A prompt that never reached the provider gets no row. Never raises:
        accounting must not sink a picture the user is waiting for.
        """
        blocked = result.blocked_attempts
        if not (blocked or result.cost or result.prompt_tokens or result.completion_tokens):
            return
        status = "success"
        if result.error is not None:
            status = "content_blocked" if is_refusal(result.error) else "error"
        where = Caller.from_msg(msg)
        nick, channel = where.identity.raw_nick, where.reply_target
        try:
            for attempt in blocked:
                self._host.db.log_usage(
                    nick,
                    channel,
                    IMAGE_COMMAND,
                    result.model,
                    0,
                    0,
                    attempt.cost,
                    prompt=attempt.prompt[:200],
                    status="content_blocked",
                    error_detail=attempt.reason[:200],
                )
            self._host.db.log_usage(
                nick,
                channel,
                IMAGE_COMMAND,
                result.model,
                result.prompt_tokens,
                result.completion_tokens,
                max(0.0, result.cost - sum(attempt.cost for attempt in blocked)),
                prompt=prompt[:200],
                status=status,
                error_detail=(result.error or "")[:200],
            )
        except Exception:
            self._host.log.exception("image usage logging failed")
