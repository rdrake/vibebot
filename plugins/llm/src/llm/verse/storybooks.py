"""Illustrated storybooks: ``@story``, the ``verse_storybook`` tool, and the
ambient "illustrate the ..." request. All three spend images, so they share one
cooldown per account.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, Protocol

from supybot import ircdb, world

from .. import delivery
from ..executor import RecursiveSubmitError
from ..identity import Caller
from .avatar import _VerseToolResult, build_story_world_context
from .engine import ambient_intent
from .stores import find_avatar
from .story_writer import StoryWriter

if TYPE_CHECKING:
    from supybot.ircmsgs import IrcMsg

    from ..executor import LLMExecutor
    from ..persistence import LLMDatabase
    from ..service import LLMService
    from .engine import VerseEngine

MAX_PER_TURN = 1  # verse_storybook calls honoured per completion


class StorybookHost(Protocol):
    """What this module uses from the plugin."""

    log: logging.Logger
    db: LLMDatabase
    delivery: delivery.Delivery
    llm_service: LLMService
    _llm_executor: LLMExecutor

    def registryValue(self, name: str, *args: Any) -> Any: ...  # noqa: N802
    def _gather_history(self, caller: Caller) -> tuple[Any, Any]: ...


class Storybooks:
    def __init__(self, host: StorybookHost, engine: VerseEngine) -> None:
        self._host = host
        self._engine = engine
        self.writer = StoryWriter(host.llm_service)
        self._last_story: dict[str, float] = {}
        self._lock = threading.Lock()

    def reserve(self, account: str | None, channel: str) -> bool:
        """Take the account's storybook slot. False while it is cooling down.

        No account, or a cooldown of zero, means no limit.
        """
        cooldown = int(self._host.registryValue("verseStorybookCooldownSeconds", channel) or 0)
        if cooldown <= 0 or not account:
            return True
        now = time.time()
        with self._lock:
            if now - self._last_story.get(account, float("-inf")) < cooldown:
                return False
            self._last_story[account] = now
            return True

    def ambient_brief(self, msg: IrcMsg, caller: Caller, text: str) -> str | None:
        """Brief to fire an illustrated storybook for an ambient mention that
        EXPLICITLY asks to be illustrated, or None to fall through.

        Returns ``text`` only when ALL hold: storybook enabled, the message is
        an explicit "illustrate"/comic/storybook request ("illustrate") — every
        other canon mention is a prose-first inline tale (see
        ``VerseEngine.wants_inline_story``), NOT an image page — it references canon
        (``mentions_canon``), and the @story-style spend gates pass (account +
        llm.draw + not on cooldown). Any miss → None → the caller uses the chat
        path (draw drawn), still verse-grounded. The cooldown check reserves the
        slot, matching the verse_storybook tool handler.
        """
        channel = caller.channel
        if channel is None or not self._host.registryValue("verseStorybookEnabled", channel):
            return None
        if ambient_intent(text) != "illustrate":
            return None
        try:
            store = self._engine.store(channel)
            avatar_id = find_avatar(store, caller.identity)
            if not self._engine.mentions_canon(
                channel, store, avatar_id if avatar_id is not None else -1, text
            ):
                return None
        except Exception:
            self._host.log.exception("ambient storybook trigger check failed channel=%s", channel)
            return None
        # Spend gates, mirroring tool_handler: authenticated + llm.draw +
        # per-account cooldown (reserve-at-start). A miss falls through to chat.
        account = caller.identity.account
        if not account:
            return None
        if not ircdb.checkCapability(msg.prefix, "llm.draw"):
            return None
        if not self.reserve(account, channel):
            return None
        return text

    def submit(
        self,
        *,
        caller: Caller,
        persona: str,
        brief: str,
        max_images: int | None = None,
    ) -> None:
        """Fire a background job that renders a storybook for ``brief`` and
        posts the resulting link to the caller's reply target (the channel, or
        their IRC nick in a PM). Fire-and-return — never raises
        to the caller. Shared by the verse_storybook tool and the @story command.

        Delivery looks up the live IRC connection via ``world.ircs`` (not a
        captured, possibly-stale ``irc``), as reminder delivery does.
        """
        # Record a canon event so an illustrated turn isn't invisible to verse
        # retention (the tool/@story paths short-circuit before any verse record
        # step). Only for verse channels — @story works anywhere, and a bare
        # @story in a non-verse channel or PM must not lazily create a verse DB.
        # Best-effort: never break delivery if the store/avatar lookup fails.
        # Also captures the canon roster so the story generator (which runs
        # outside the verse completion) uses established characters by name
        # instead of inventing them.
        channel = caller.reply_target
        nick = caller.identity.raw_nick
        world_context = ""
        try:
            if caller.channel and self._host.registryValue("verseEnabled", channel):
                store = self._engine.store(channel)
                world_context = build_story_world_context(
                    store, roster_max_chars=self._host.registryValue("verseRosterMaxChars", channel)
                )
                avatar_id = find_avatar(store, caller.identity)
                if avatar_id is not None:
                    store.record_user_event(
                        actor_id=avatar_id,
                        summary=(brief.strip()[:200] or "told an illustrated tale"),
                        actor_names=[],
                    )
        except Exception:
            self._host.log.exception(
                "storybook canon-record failed (non-fatal) channel=%s", channel
            )

        # Recent channel scene so a thin brief can draw on what actually
        # happened. Channel history only (shared, who-said-what) — the caller's
        # personal history isn't relevant to a shared tale. Best-effort + capped;
        # never block delivery on it. Empty when context is off for the channel.
        scene_context = ""
        try:
            _personal, channel_history = self._host._gather_history(caller)
            if channel_history:
                scene_context = self._host.llm_service._format_channel_history(channel_history)[
                    :2000
                ]
        except Exception:
            self._host.log.exception(
                "storybook scene-context gather failed (non-fatal) channel=%s", channel
            )

        def _deliver(text: str) -> None:
            collapsed = delivery.collapse_lines(text) or text
            if not caller.is_private:
                for irc_conn in world.ircs:
                    if channel in irc_conn.state.channels:
                        self._host.delivery.queue(irc_conn, delivery.privmsg(channel, collapsed))
                        return
                return
            # PM: the reply target is the requester's nick, never in
            # state.channels — deliver on the first available connection.
            for irc_conn in world.ircs:
                if self._host.delivery.queue(irc_conn, delivery.privmsg(nick, collapsed)):
                    return

        def _job(b: str) -> None:
            try:
                res = self.writer.write(
                    b,
                    channel=channel,
                    persona=persona,
                    world_context=world_context,
                    scene_context=scene_context,
                    max_images=max_images,
                )
                if res is not None:
                    # @story's command wrapper returns before generation, so the
                    # shared _store_context_and_log_usage path never sees the
                    # spend — log the (image-dominated) usage here instead.
                    try:
                        self._host.db.log_usage(
                            nick=caller.identity.key,
                            channel=channel,
                            command="story",
                            model=res.model,
                            prompt_tokens=0,
                            completion_tokens=0,
                            cost=res.cost,
                            prompt=b[:200],
                        )
                    except Exception:
                        self._host.log.exception("storybook usage logging failed nick=%s", nick)
                    _deliver(f"the tale is told — {res.title}: {res.url}")
                else:
                    _deliver("the tale slipped away before it could be illustrated.")
            except Exception:
                self._host.log.exception("storybook job failed channel=%s nick=%s", channel, nick)

        try:
            self._host._llm_executor.submit("verse_storybook", _job, brief)
        except RecursiveSubmitError:
            _job(brief)

    def tool_handler(
        self,
        *,
        msg: IrcMsg,
        caller: Caller,
        persona: str,
    ) -> Callable[[dict], _VerseToolResult]:
        """Build the ``verse_storybook`` tool handler for one completion.

        Returns a synchronous ``Callable[[dict], _VerseToolResult]`` matching
        the verse handler contract. The returned closure captures the caller
        context plus a mutable per-turn counter (scoped to this one handler
        instance → one completion).

        Gating: this factory is only invoked when ``verseStorybookEnabled``
        is True for the channel, so when the
        flag is off the handler is never built and the tool is never even
        advertised.

        On invocation the handler enforces, in order: per-turn cap → account
        gate → ``llm.draw`` capability → per-account cooldown. On success it
        fires a background job (which generates the storybook and posts the
        URL to the channel) and immediately returns a "generating" ack so the
        verse model can acknowledge in character without blocking the loop.
        """
        # Per-turn counter, captured by reference via a single-element list so
        # the inner closure can mutate it. Scoped to this handler instance.
        channel = caller.reply_target
        account = caller.identity.account
        turn_count = [0]

        def _err(message: str) -> _VerseToolResult:
            return _VerseToolResult(content=json.dumps({"status": "error", "error": message}))

        def _call(args: dict) -> _VerseToolResult:
            # 1. Per-turn cap.
            if turn_count[0] >= MAX_PER_TURN:
                return _err("already told a tale this turn")
            # 2. Account gate.
            if not account:
                return _err("you must be authenticated to weave a storybook")
            # 3. Capability gate (image spend).
            if not ircdb.checkCapability(msg.prefix, "llm.draw"):
                return _err("you lack the standing to summon illustrations")
            # 4. Per-account cooldown (reserve-at-start).
            if not self.reserve(account, channel):
                return _err("the muse needs a moment")

            # Reserve the per-turn slot only once we're actually firing.
            turn_count[0] += 1
            brief = ""
            if isinstance(args, dict):
                raw = args.get("brief")
                if isinstance(raw, str):
                    brief = raw
            self.submit(caller=caller, persona=persona, brief=brief)
            return _VerseToolResult(
                content=json.dumps(
                    {
                        "status": "ok",
                        "note": (
                            "The illustrated page is rendering in the background and "
                            "its link will be posted automatically the moment it is "
                            "ready. Do NOT announce that a story is coming, do NOT "
                            "mention drawing/rendering/waiting, and do NOT promise a "
                            "link. Just stay in character — reply with a brief beat or "
                            "say nothing further."
                        ),
                    }
                )
            )

        _call.__name__ = "_verse_handler_verse_storybook"
        return _call
