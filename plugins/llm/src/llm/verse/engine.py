"""The verse in a channel: who is in it, and what a message means there.

Two layers. Canon is cheap: a message that names something from the channel's
world gets the facts added to an ordinary answer (:meth:`context_for`).
Roleplay is explicit: ``@rp`` turns a message into a scene spoken by the
caller's avatar (:meth:`route_for`).

``stores`` holds the data, ``avatar`` writes the prompts and tools, and the
plugin decides which path a message takes.
"""

from __future__ import annotations

import json
import logging
import re
import threading
import time
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, NamedTuple, Protocol

from supybot import ircdb, ircutils

from ..delivery import joined_channels
from ..identity import Caller, Identity
from .avatar import (
    _VerseToolResult,
    build_verse_context_block,
    build_verse_system_prompt,
    dispatch_verse_edit,
    is_ooc,
    make_verse_extra_handlers,
    make_verse_tool_specs,
)
from .stores import VerseStores, find_avatar

if TYPE_CHECKING:
    from supybot.ircmsgs import IrcMsg

    from ..persistence import LLMDatabase
    from .store import VerseStore

# Verse. The cap on verse_record's `actors` array sets the advertised tool
# spec's maxItems, and dispatch enforces it.
MAX_ACTORS_PER_CALL = 8
# Sliding inactivity timeout for sticky `@rp on` roleplay.
ROLEPLAY_TTL_SECONDS = 900

# Explicit image-intent cues: an ambient verse-mention asking for a single
# PICTURE, so it draws an image instead of a story. ("illustrate" is deliberately
# excluded here — that reads as an illustrated STORY, see _ILLUSTRATE_INTENT_RE.)
_DRAW_INTENT_RE = re.compile(
    r"\b(draw|sketch|paint|render|picture of|image of|a pic of|drawing of)\b",
    re.IGNORECASE,
)

# Explicit request for an ILLUSTRATED tale — opens the generous multi-image
# storybook rather than the prose-first ambient default.
_ILLUSTRATE_INTENT_RE = re.compile(
    r"\b(illustrat\w*|comic|storybook|picture\s*book|with\s+(?:pictures|pics|art|illustrations))\b",
    re.IGNORECASE,
)

# Appended to the chat-path canon block when
# verseChatRecordEnabled + an opted-in avatar. Invites the model to persist a
# genuinely new durable fact to canon, sparingly, so canon grows from ordinary
# chat and not only @rp roleplay. Kept terse to avoid over-eager recording.
CHAT_RECORD_NUDGE = (
    "If this exchange establishes a genuinely NEW, durable fact about these "
    "characters or the world (not small talk, opinions, or one-off banter), you "
    "may call verse_record ONCE to save it to canon. When in doubt, don't."
)

# Appended to the canon block on the CHAT answer path (not the draw path): a
# grounded reply should have the world's flavour, not read as a dry fact recital
# — this is what the "livelier grounded answer" is asking for.
CHAT_FLAVOUR_NUDGE = (
    "Answer in this world's voice — vivid and a little larger-than-life — not a "
    "flat recital of these facts."
)


class VerseRoute(NamedTuple):
    """Result of VerseEngine.route_for.  Populated when the message should be
    handled by the verse engine (verseEnabled, llm.verse capability, avatar
    exists, not OOC)."""

    avatar_id: int
    system_prompt: str
    tools: list[dict]
    store: VerseStore


def ambient_intent(text: str) -> str:
    """Classify an ambient verse-mention by requested OUTPUT.

    A canon mention is ALWAYS a story cue — the trigger word exists to get a
    tale, so we never try to guess that some phrasing "only" wants a short
    answer. There are exactly two exceptions, both of which are the user
    explicitly asking for pictures:
    - "illustrate" — an explicit request for an illustrated tale → the full
                     multi-image storybook, told from the same canon.
    - "draw"       — an explicit single-picture request → canon-grounded
                     image, no tale.
    - "story"      — EVERYTHING else, including questions ("who is X",
                     "what have the lads done today") → a full prose tale.

    Illustrate is checked first so "draw the story with pictures" opens the
    storybook rather than being read as a single-picture request.
    """
    t = (text or "").strip()
    if _ILLUSTRATE_INTENT_RE.search(t):
        return "illustrate"
    if _DRAW_INTENT_RE.search(t):
        return "draw"
    return "story"


class EngineHost(Protocol):
    """What this module uses from the plugin."""

    log: logging.Logger
    db: LLMDatabase

    def registryValue(self, name: str, *args: Any) -> Any: ...  # noqa: N802


class VerseEngine:
    def __init__(self, host: EngineHost, stores: VerseStores) -> None:
        self._host = host
        self.stores = stores
        # Sticky ``@rp on`` sessions: (reply target, storage key) -> expiry.
        self._roleplay: dict[tuple[str, str], float] = {}
        self._roleplay_lock = threading.Lock()

    def store(self, channel: str) -> VerseStore:
        return self.stores.open(channel)

    def persona(self, who: Identity) -> str:
        """The caller's ``@avatar`` text. Personal data, so accounts only."""
        key = who.personal_key
        return (self._host.db.get_avatar_persona(key) or "") if key else ""

    def tool_specs(self, channel: str) -> list[dict]:
        return make_verse_tool_specs(
            max_actors=MAX_ACTORS_PER_CALL,
            storybook=bool(self._host.registryValue("verseStorybookEnabled", channel)),
        )

    def mentions_canon(
        self,
        channel: str,
        store: VerseStore,
        avatar_id: int,
        message_text: str,
    ) -> bool:
        """True when ``message_text`` should drop into verse mode.

        Two signals, either sufficient:
        1. The message names a known active in-universe entity (character,
           place, or item) other than the speaker's own avatar. Reuses
           ``store.match_entities_in_text`` (whole-word, alias-aware,
           capitalized-stoplist rules).
        2. The channel's ``verseTriggerRegex`` (case-insensitive ``re.search``)
           matches. Empty regex disables this signal; a malformed regex is
           ignored rather than raised into the message path.
        """
        if any(e.id != avatar_id for e in store.match_entities_in_text(message_text)):
            return True
        pattern = self._host.registryValue("verseTriggerRegex", channel)
        if pattern:
            try:
                if re.search(pattern, message_text, re.IGNORECASE):
                    return True
            except re.error:
                pass
        return False

    def route_for(
        self,
        channel: str,
        nick: str,
        account: str | None,
        message_text: str,
        prefix: str | None = None,
        *,
        force_roleplay: bool = False,
    ) -> VerseRoute | None:
        """Return a VerseRoute when the message should enter verse ROLEPLAY mode,
        or None to fall through to the normal chat path.

        Gates (applied in order):
        1. verseEnabled must be True for the channel.
        2. User must hold the llm.verse capability.
        3. OOC messages (wrapped in ((...)) or with a leading //) bypass the
           verse engine.
        4. The caller must have an avatar in the verse.
        5. Roleplay is entered EXPLICITLY (``force_roleplay=True``: the @rp
           command, a live sticky @rp session, or the one-shot ambient-prose
           promotion) — a bare keyword/entity mention no longer arms roleplay
           mode on its own. Mentions instead inject canon *facts* into the chat
           turn (see :meth:`context_for`). This separates the canon layer
           (read/write, cheap) from the roleplay persona (explicit, heavy).
        """
        if not ircutils.isChannel(channel) or not self._host.registryValue("verseEnabled", channel):
            return None
        # Prefer the real msg.prefix: hostmask-authed accounts can resolve to
        # a different user than a synthetic nick!*@* pattern would. The
        # synthetic fallback remains for direct calls (test harness).
        hostmask = prefix or f"{nick}!*@*"
        if not ircdb.checkCapability(hostmask, "llm.verse"):
            return None  # capability fallthrough — quiet
        if is_ooc(message_text):
            return None
        # Avatar lookup: account takes priority, then nick.
        store = self.store(channel)
        who = Identity(nick, account)
        avatar_id = find_avatar(store, who)
        if avatar_id is None:
            return None  # User opted into the channel but isn't in the verse → chat path.
        # Explicit-only: roleplay mode is entered by the @rp command, not by
        # a bare mention. Without the explicit signal, fall through to chat
        # (where the mention still injects canon facts).
        if not force_roleplay:
            return None
        system_prompt = build_verse_system_prompt(
            store,
            avatar_id,
            self.persona(who),
            roster_max_chars=self._host.registryValue("verseRosterMaxChars", channel),
            message_text=message_text,
            style_exemplars=self._host.registryValue("verseStyleExemplars", channel),
        )
        return VerseRoute(avatar_id, system_prompt, self.tool_specs(channel), store)

    def context_for(self, caller: Caller, text: str, *, for_chat: bool = False) -> str | None:
        """Facts-only canon block to inject into a NORMAL chat turn, or None.

        The retrieval side of the canon layer: when a verse-channel message
        references canon (an entity mention or the channel's trigger keyword),
        return the compact lore block (``build_verse_context_block``) so an
        ordinary chat answer is grounded in canon — WITHOUT entering roleplay
        mode. Returns None when the channel has no verse or nothing is
        referenced. Best-effort: a failure here never breaks the chat turn.

        ``for_chat`` appends a flavour nudge so a grounded ANSWER reads in the
        world's voice; left False for the ``@draw`` grounding path, where an
        "answer in voice" instruction has no business in an image prompt.
        """
        channel = caller.channel
        if channel is None or not self._host.registryValue("verseEnabled", channel):
            return None
        try:
            store = self.store(channel)
            avatar_id = find_avatar(store, caller.identity)
            # Retrieval trigger: only inject when the message actually references
            # canon. -1 stands in for a non-avatar speaker (no self to exclude),
            # so lore grounding works for opted-out users too.
            if not self.mentions_canon(
                channel, store, avatar_id if avatar_id is not None else -1, text
            ):
                return None
            block = build_verse_context_block(
                store,
                text,
                avatar_id=avatar_id,
                roster_max_chars=self._host.registryValue("verseRosterMaxChars", channel),
            )
            if not block:
                return None
            # When chat-path canon recording is enabled for an
            # opted-in avatar, invite the model to save a genuinely new durable
            # fact (sparingly) via verse_record. Only when the handler is
            # actually wired (see chat_record_handler) — same gate.
            if avatar_id is not None and self._host.registryValue(
                "verseChatRecordEnabled", channel
            ):
                block = f"{block}\n{CHAT_RECORD_NUDGE}"
            if for_chat:
                block = f"{block}\n{CHAT_FLAVOUR_NUDGE}"
            return block
        except Exception:
            self._host.log.exception(
                "verse context injection failed (non-fatal) channel=%s", channel
            )
            return None

    def wants_inline_story(self, caller: Caller, text: str) -> bool:
        """True when an ambient mention should become an INLINE prose tale.

        The prose-first ambient story, and the DEFAULT for any canon mention: a
        message that references canon, from an avatar-holder, is answered as a
        multi-paragraph tale posted straight in the channel (the verse
        completion) — no image, no pastebin page. Questions included: we do not
        try to guess that some phrasing wants a short answer instead. The only
        exceptions are the two explicit picture asks — "illustrate" (opens the
        image storybook) and "draw" (single canon-grounded picture) — which keep
        their own paths.

        The caller uses this to promote the turn to a one-shot verse-prose route
        (``force_roleplay`` for this call only — it does NOT arm sticky @rp).
        Requires an avatar because the prose is told in that avatar's voice; a
        non-avatar speaker falls through to grounded chat instead. Best-effort:
        any failure returns False (→ the caller's normal chat/draw paths stand).
        """
        channel = caller.channel
        if channel is None or not self._host.registryValue("verseEnabled", channel):
            return False
        if ambient_intent(text) != "story":
            return False
        try:
            store = self.store(channel)
            avatar_id = find_avatar(store, caller.identity)
            if avatar_id is None:
                return False
            return self.mentions_canon(channel, store, avatar_id, text)
        except Exception:
            self._host.log.exception("ambient inline-story check failed channel=%s", channel)
            return False

    def chat_record_handler(self, caller: Caller) -> Callable[[dict], _VerseToolResult] | None:
        """Live ``verse_record`` handler for the CHAT path, or None.

        When ``verseChatRecordEnabled`` is on and the
        caller is an opted-in avatar, canon may accrue from ordinary
        (non-roleplay) chat — the model can call verse_record to save a durable
        fact, bound to the caller's avatar. Off by default, so chat-path
        verse_record stays denied and canon only grows during @rp roleplay.
        Best-effort: returns None on any failure (→ the denial handler stands).
        """
        channel = caller.channel
        if channel is None or not self._host.registryValue("verseEnabled", channel):
            return None
        if not self._host.registryValue("verseChatRecordEnabled", channel):
            return None
        try:
            store = self.store(channel)
            avatar_id = find_avatar(store, caller.identity)
            if avatar_id is None:
                return None
            handlers = make_verse_extra_handlers(store, avatar_id, max_actors=MAX_ACTORS_PER_CALL)
            return handlers.get("verse_record")
        except Exception:
            self._host.log.exception(
                "verse chat-record handler build failed (non-fatal) channel=%s", channel
            )
            return None

    def set_roleplay(self, caller: Caller, on: bool) -> None:
        """Turn sticky @rp roleplay on/off for this caller+channel.

        On: store an expiry ``ROLEPLAY_TTL_SECONDS`` in the
        future. Off: drop the entry.
        """
        # Storage key: stable across nick changes once authenticated.
        channel = caller.reply_target
        key = (channel, caller.identity.key)
        with self._roleplay_lock:
            if not on:
                self._roleplay.pop(key, None)
                return
            self._roleplay[key] = time.time() + ROLEPLAY_TTL_SECONDS

    def roleplay_active(self, caller: Caller) -> bool:
        """True when sticky roleplay is live for this caller+channel.

        Sliding window: an active check refreshes the expiry, so ambient
        roleplay persists while you're talking and lapses only after
        ``ROLEPLAY_TTL_SECONDS`` of silence. Expired entries are
        evicted lazily here.
        """
        # Storage key: stable across nick changes once authenticated.
        channel = caller.reply_target
        key = (channel, caller.identity.key)
        now = time.time()
        with self._roleplay_lock:
            exp = self._roleplay.get(key)
            if exp is None:
                return False
            if exp <= now:  # lapsed
                self._roleplay.pop(key, None)
                return False
            self._roleplay[key] = now + ROLEPLAY_TTL_SECONDS
            return True

    def handlers_for(self, route: VerseRoute) -> dict:
        """Build verse handlers for an existing ``VerseRoute``."""
        return make_verse_extra_handlers(
            route.store, route.avatar_id, max_actors=MAX_ACTORS_PER_CALL
        )

    def edit_handler(
        self,
        *,
        msg: IrcMsg,
        store: VerseStore,
        account: str | None,
    ) -> Callable[[dict], _VerseToolResult]:
        """Build the ``verse_edit`` tool handler for one completion.

        The handler is bound to the TRIGGERING user's IRC prefix (``msg.prefix``)
        so the ``llm.verse.edit`` capability check reflects who actually drove
        this verse turn — NOT the avatar that happens to be active in the
        channel. This is the security-load-bearing gate: an unauthorized caller
        gets a refusal and nothing is written to the store.

        ``dispatch_verse_edit`` (the pure handler) enforces the
        constructive-ops whitelist and payload validation; this wrapper only
        resolves authorization and adapts the result dict to the
        ``_VerseToolResult`` JSON the assistant loop expects. A refused/error
        result is re-emitted with an ``error`` key so the loop's success
        detector (turn.py: "error" not in parsed) counts it as a failure.
        """
        authorized = ircdb.checkCapability(msg.prefix, "llm.verse.edit")

        def _call(args: dict) -> _VerseToolResult:
            op = args.get("op") if isinstance(args, dict) else None
            payload = args.get("payload") if isinstance(args, dict) else None
            if not isinstance(payload, dict):
                payload = {}
            result = dispatch_verse_edit(
                store,
                op=op,
                payload=payload,
                authorized=authorized,
                account=account or "anon",
            )
            if result.get("status") != "ok":
                return _VerseToolResult(
                    content=json.dumps(
                        {
                            "status": result.get("status", "error"),
                            "error": result.get("detail", "verse_edit failed"),
                        }
                    )
                )
            return _VerseToolResult(content=json.dumps(result))

        _call.__name__ = "_verse_handler_verse_edit"
        return _call

    def enabled_channels(self) -> list[str]:
        """All channels with verseEnabled=True. Read from registry every call
        (callers are not in hot paths)."""
        out: list[str] = []
        for ch in joined_channels():
            if self._host.registryValue("verseEnabled", ch):
                out.append(ch)
        return out
