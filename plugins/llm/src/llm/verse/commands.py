"""The verse commands: playing (``@rp``, ``@look``) and running it (``@versedit``)."""

from __future__ import annotations

import json
import logging
from typing import TYPE_CHECKING, Any

import supybot.ircutils as ircutils
from supybot.commands import optional, wrap
from supybot.i18n import PluginInternationalization

from . import operator, upkeep
from .stores import avatar_place, find_avatar, scene_line

if TYPE_CHECKING:
    from contextlib import AbstractContextManager

    from supybot import callbacks
    from supybot.ircmsgs import IrcMsg

    from ..answers import Answers
    from ..executor import LLMExecutor
    from ..identity import Caller
    from ..persistence import LLMDatabase
    from ..service import LLMService
    from .engine import VerseEngine
    from .upkeep import VerseUpkeep

_ = PluginInternationalization("LLM")


class VerseCommands:
    """Mixed into the plugin, which provides everything declared below."""

    log: logging.Logger
    db: LLMDatabase
    answers: Answers
    llm_service: LLMService
    _llm_executor: LLMExecutor
    _verse: VerseEngine
    _verse_upkeep: VerseUpkeep
    _purge_tokens: operator.PurgeTokens

    if TYPE_CHECKING:

        def registryValue(  # noqa: N802
            self,
            name: str,
            channel: str | None = None,
            network: str | None = None,
            *,
            value: bool = True,
        ) -> Any: ...
        def _allow_concurrent(self) -> AbstractContextManager[None]: ...
        def _admit(
            self,
            irc: callbacks.Irc,
            msg: IrcMsg,
            text: str,
            command: str,
            *,
            require_account: bool,
        ) -> Caller | None: ...
        def _is_old_message(self, msg: IrcMsg) -> bool: ...
        def _resolve_caller(self, irc: callbacks.Irc, msg: IrcMsg) -> Caller: ...
        def _require_caller(self, irc: callbacks.Irc, msg: IrcMsg) -> Caller | None: ...

    _NO_VERSE_REPLY = "This channel doesn't have a verse. Ask the operator to set verseEnabled."
    _NO_AVATAR_REPLY = "You don't have an avatar in this channel. Use @verseopt in to join."

    def _check_verse_channel(self, irc: callbacks.Irc, msg: IrcMsg) -> str | None:
        """Return the channel name if verse is enabled, else reply and return None."""
        channel = msg.args[0] if msg.args else None
        if not channel or not ircutils.isChannel(channel):
            irc.error(_("This command must be used in a channel."), prefixNick=False)
            return None
        if not self.registryValue("verseEnabled", channel):
            irc.reply(self._NO_VERSE_REPLY, prefixNick=False)
            return None
        return channel

    def rp(
        self,
        irc: callbacks.Irc,
        msg: IrcMsg,
        args: list,
        text: str,
    ) -> None:
        """<text> | on | off

        Roleplay: speak or act AS your avatar in the channel's shared story —
        an in-character verse turn (persona, scene, narrative tools). Merely
        mentioning a character or the channel's keyword does not start this; it
        only grounds a normal reply in canon.

        - ``@rp <text>`` — one in-character turn.
        - ``@rp on`` — sticky mode: your plain messages are treated as roleplay
          turns until ``@rp off`` (or after a spell of silence). Slip a single
          message OOC with a leading ``//``.
        - ``@rp off`` — leave sticky mode.

        Needs an avatar in the verse and the llm.verse capability; without an
        avatar it degrades to a normal, canon-grounded chat reply.

        Example:
          @rp Archie kicks the door open and bellows for the lads
        """
        if self._is_old_message(msg):
            return
        # Share @ask's rate-limit config (no separate rp* limit keys); the
        # entry_route tag still distinguishes rp in traces.
        caller = self._admit(irc, msg, text, "ask", require_account=False)
        if caller is None:
            return
        toggle = text.strip().lower()
        if toggle in ("on", "off"):
            self._verse.set_roleplay(caller, toggle == "on")
            if toggle == "on":
                irc.reply(
                    "Roleplay mode ON — just talk and I'll answer in character. "
                    "`@rp off` to stop; a leading `//` slips one message OOC.",
                    prefixNick=False,
                )
            else:
                irc.reply("Roleplay mode off — back to normal chat.", prefixNick=False)
            return
        self.answers.ask(irc, msg, text, caller, entry_route="rp_command", roleplay=True)

    rp = wrap(rp, [("checkCapability", "llm.verse"), "text"])

    def avatar(
        self,
        irc: callbacks.Irc,
        msg: IrcMsg,
        args: list,
        text: str | None,
    ) -> None:
        """[<persona> | clear]

        Set the persona that shapes your avatar in verse-enabled channels.
        Independent of @instruct — this only affects the verse, not @ask.

        Examples:
          @avatar A moss-covered tree spirit who speaks in riddles.
          @avatar clear
          @avatar          (show current persona)
        """
        if self._is_old_message(msg):
            return
        # Personal data: only an authenticated account has a personal key.
        caller = self._require_caller(irc, msg)
        key = caller.identity.personal_key if caller else None
        if caller is None or key is None:
            return

        if not text:
            current = self.db.get_avatar_persona(key)
            if current:
                irc.reply(f"Current persona: {current}", prefixNick=False)
            else:
                irc.reply("No persona set. Use @avatar <text> to set one.", prefixNick=False)
            return

        channel = caller.channel
        is_clear = text.strip().lower() == "clear"
        new_summary = "" if is_clear else text

        # If in a verse-enabled channel with an active avatar, mirror to the
        # avatar's summary so /look and other display paths reflect the change
        # immediately. The user_avatar_personas table remains the source of
        # truth for the verse system prompt.
        if channel and self.registryValue("verseEnabled", channel):
            store = self._verse.store(channel)
            avatar_id = find_avatar(store, caller.identity)
            if avatar_id is not None:
                entity = store.get_entity(avatar_id)
                if entity is not None and entity.status == "active":
                    # Through apply_direct like every other verse mutation so
                    # the change lands in the proposals audit trail.
                    store.apply_direct(
                        op="update_entity",
                        payload={"entity_id": avatar_id, "summary": new_summary},
                        source="avatar",
                        provenance="@avatar",
                    )

        if is_clear:
            if self.db.delete_avatar_persona(key):
                irc.reply("Persona cleared.", prefixNick=False)
            else:
                irc.reply("No persona to clear.", prefixNick=False)
            return

        self.db.save_avatar_persona(key, text)
        irc.reply("Persona set.", prefixNick=False)

    avatar = wrap(avatar, [optional("text")])

    def verseopt(
        self,
        irc: callbacks.Irc,
        msg: IrcMsg,
        args: list,
        mode: str,
    ) -> None:
        """<in|out>

        Opt your avatar in or out of the verse for this channel.

          @verseopt in   — create or reactivate your avatar; shows the opening scene.
          @verseopt out  — retire your avatar until you opt back in.

        Requires the llm.verse capability and a verse-enabled channel.
        """
        if self._is_old_message(msg):
            return
        channel = msg.args[0] if msg.args else None
        if not channel or not ircutils.isChannel(channel):
            irc.error(_("This command must be used in a channel."), prefixNick=False)
            return

        if not self.registryValue("verseEnabled", channel):
            irc.reply(self._NO_VERSE_REPLY, prefixNick=False)
            return

        identity = self._resolve_caller(irc, msg).identity
        nick = identity.raw_nick
        account = identity.account

        if mode == "in":
            persona_text = self._verse.persona(identity)
            store = self._verse.store(channel)
            result = store.opt_in_avatar(nick, account, persona_text)
            reply = result.scene_text
            if result.was_already_opted_in:
                reply = "You are already opted in. " + reply
            irc.reply(reply, prefixNick=False)

        else:  # mode == "out"
            store = self._verse.store(channel)
            entity_id = find_avatar(store, identity)
            if entity_id is None:
                irc.reply("You don't have an avatar in this channel.", prefixNick=False)
                return
            store.unlink_avatar(entity_id)
            irc.reply(
                "Avatar retired. Use @verseopt in to rejoin.",
                prefixNick=False,
            )

    verseopt = wrap(verseopt, [("checkCapability", "llm.verse"), ("literal", ("in", "out"))])

    def verse(
        self,
        irc: callbacks.Irc,
        msg: IrcMsg,
        args: list,
    ) -> None:
        """(takes no arguments)

        Show your current scene one-liner in the verse.

          @verse — display where your avatar currently is.

        Requires the llm.verse capability and a verse-enabled channel.
        """
        channel = self._check_verse_channel(irc, msg)
        if channel is None:
            return

        identity = self._resolve_caller(irc, msg).identity
        store = self._verse.store(channel)
        entity_id = find_avatar(store, identity)
        if entity_id is None:
            irc.reply(self._NO_AVATAR_REPLY, prefixNick=False)
            return

        irc.reply(scene_line(store, entity_id), prefixNick=False)

    verse = wrap(verse, [("checkCapability", "llm.verse")])

    def look(
        self,
        irc: callbacks.Irc,
        msg: IrcMsg,
        args: list,
        target: str | None = None,
    ) -> None:
        """[<target>]

        Show your current scene, or describe a named entity in the verse.

          @look          — show where you are (same as @verse).
          @look <name>   — describe an entity by name.

        Requires the llm.verse capability and a verse-enabled channel.
        """
        channel = self._check_verse_channel(irc, msg)
        if channel is None:
            return

        store = self._verse.store(channel)

        if target is None:
            # No target: show caller's scene (avatar required).
            identity = self._resolve_caller(irc, msg).identity
            entity_id = find_avatar(store, identity)
            if entity_id is None:
                irc.reply(self._NO_AVATAR_REPLY, prefixNick=False)
                return
            irc.reply(scene_line(store, entity_id), prefixNick=False)
        else:
            # Target given: look up entity by name or alias (same resolution
            # as @canon, so "@look Archie" works on an alias too).
            entity = store.find_entity_by_name_or_alias(target)
            if entity is None:
                irc.reply("Nothing matches.", prefixNick=False)
                return
            irc.reply(f"{entity.name}: {entity.summary}", prefixNick=False)

    look = wrap(look, [("checkCapability", "llm.verse"), optional("text")])

    def who(
        self,
        irc: callbacks.Irc,
        msg: IrcMsg,
        args: list,
    ) -> None:
        """(takes no arguments)

        List active avatars and their current locations in the verse.

          @who — roster of opted-in avatars.

        Requires the llm.verse capability and a verse-enabled channel.
        """
        channel = self._check_verse_channel(irc, msg)
        if channel is None:
            return

        store = self._verse.store(channel)
        avatars = store.list_entities_by_kind("avatar", status="active")
        if not avatars:
            irc.reply("Nobody is opted in here yet.", prefixNick=False)
            return

        parts: list[str] = []
        for avatar in avatars:
            place = avatar_place(store, avatar.id)
            parts.append(f"{avatar.name} (at {place.name})" if place else avatar.name)

        irc.reply(", ".join(parts), prefixNick=False)

    who = wrap(who, [("checkCapability", "llm.verse")])

    def canon(
        self,
        irc: callbacks.Irc,
        msg: IrcMsg,
        args: list,
        action: str,
        name: str,
    ) -> None:
        """<lock|unlock|forget> <name>

        Lock or release a character as durable canon (always remembered,
        aging-exempt). 'forget' is an alias for 'unlock'.

          @canon lock <name>   — mark a character as durable canon.
          @canon unlock <name> — release it.
          @canon forget <name> — same as unlock.

        Requires the llm.verse.edit capability and a verse-enabled channel.
        """
        channel = self._check_verse_channel(irc, msg)
        if channel is None:
            return
        store = self._verse.store(channel)
        ent = store.find_entity_by_name_or_alias(name)
        if ent is None:
            irc.error(f"No such character: {name}", prefixNick=False)
            return
        store.set_author_locked(ent.id, action == "lock")
        irc.replySuccess()

    canon = wrap(
        canon,
        [
            ("checkCapability", "llm.verse.edit"),
            ("literal", ("lock", "unlock", "forget")),
            "text",
        ],
    )

    def versedump(
        self,
        irc: callbacks.Irc,
        msg: IrcMsg,
        args: list,
        text: str | None = None,
    ) -> None:
        """[#channel] [--format=json]

        Dump the full verse state for the given channel as JSON.

          @versedump #chan           — dump in JSON (default).
          @versedump #chan --format=json  — explicit JSON.

        YAML is not supported (pyyaml is not a project dependency).
        Requires the llm.verse.gm capability.
        """
        # Parse channel and optional --format from the free-text args.
        raw = (text or "").split()
        channel: str | None = None
        fmt = "json"
        for token in raw:
            if token.startswith("--format="):
                fmt = token[len("--format=") :]
            elif ircutils.isChannel(token):
                channel = token

        if channel is None:
            # Fall back to the channel the command arrived in.
            ch = msg.args[0] if msg.args else None
            if ch and ircutils.isChannel(ch):
                channel = ch
            else:
                irc.error("Specify a channel: @versedump #chan", prefixNick=False)
                return

        if fmt not in ("json",):
            irc.reply(
                "Unsupported format. Only --format=json is supported.",
                prefixNick=False,
            )
            return

        store = self._verse.store(channel)

        dump = operator.dump(store, channel)

        # The dump is a single fat JSON line — for an active verse it can
        # easily exceed Limnoria's pagination. Publish to the bot's HTTP
        # pastebin and reply with just the URL; fall back to inline only
        # if the pastebin write fails (e.g. http server not configured).
        body = json.dumps(dump, indent=2)
        markdown_body = f"# versedump {channel}\n\n```json\n{body}\n```\n"
        url = self.llm_service.web.save_page(markdown_body)
        if url:
            irc.reply(
                f"versedump {channel}: {url}",
                prefixNick=False,
            )
        else:
            irc.reply(json.dumps(dump, separators=(",", ":")), prefixNick=False)

    versedump = wrap(versedump, [("checkCapability", "llm.verse.gm"), optional("text")])

    def versedit(
        self,
        irc: callbacks.Irc,
        msg: IrcMsg,
        args: list,
        rest: str,
    ) -> None:
        """[#channel] <verb> <args...>

        Edit the verse universe: add, pin, unpin, set, name, desc, retire,
        restore, relate, unrelate, event, editevent, delevent, show.
        Requires the llm.verse.edit capability. A leading #channel targets
        that channel (useful in a PM, to avoid flooding the channel itself);
        otherwise the channel the command was run in is used.
        """
        if self._is_old_message(msg):
            return
        # A leading "#channel" token lets an operator target a channel from a
        # private message — where msg carries no channel of its own (msg.channel
        # is None and msg.args[0] is the bot's nick) — so a batch of edits can be
        # pasted into a DM without flooding the channel. Explicit beats implicit.
        channel_arg: str | None = None
        parts = rest.split(None, 1)
        if parts and ircutils.isChannel(parts[0]):
            channel_arg = parts[0]
            rest = parts[1] if len(parts) > 1 else ""
        channel = channel_arg or (msg.args[0] if msg.args else None)
        if not channel or not ircutils.isChannel(channel):
            irc.error("Specify a channel.", prefixNick=False)
            return
        store = self._verse.store(channel)
        tokens = rest.split(None, 1)
        verb = tokens[0].lower() if tokens else ""
        body = tokens[1] if len(tokens) > 1 else ""
        try:
            reply = operator.edit(store, verb, body)
        except (LookupError, ValueError, PermissionError) as exc:
            irc.error(str(exc), prefixNick=False)
            return
        irc.reply(reply, prefixNick=False)

    versedit = wrap(
        versedit,
        [
            # NB: ("checkCapability", ...) checks the cap GLOBALLY against
            # msg.prefix — it does NOT channel-scope to the optional("channel")
            # arg. llm.verse.edit is
            # a global cap everywhere in this plugin; a per-channel grant would
            # fail closed (deny), never escalate. Do not assume per-channel
            # enforcement exists here.
            ("checkCapability", "llm.verse.edit"),
            # "text" is greedy, so a trailing optional("channel") converter
            # could never fire — the leading-#channel token is parsed out of
            # the text in the body instead.
            "text",
        ],
    )

    def versepurge(
        self,
        irc: callbacks.Irc,
        msg: IrcMsg,
        args: list,
        text: str | None = None,
    ) -> None:
        """[#channel] [<token>]

        Wipe the verse store for a channel. Two-step confirmation required.

          Step 1: @versepurge #chan
                  — issues a one-time 6-character token valid for 60 seconds.

          Step 2: @versepurge #chan <token>
                  — confirms; purges all verse data for the channel.

        Tokens are per-channel and in-memory only; they reset on plugin
        reload or bot restart. All times are approximate (IRC scheduler thread).
        Requires the llm.verse.gm capability.
        """
        # Parse channel and optional token from free-text args.
        raw = (text or "").split()
        channel: str | None = None
        token_presented: str | None = None

        # Order-independent: "@versepurge abc123 #chan" and
        # "@versepurge #chan abc123" both work.
        for token in raw:
            if ircutils.isChannel(token) and channel is None:
                channel = token
            elif token_presented is None:
                token_presented = token

        if channel is None:
            ch = msg.args[0] if msg.args else None
            if ch and ircutils.isChannel(ch):
                channel = ch
            else:
                irc.error("Specify a channel: @versepurge #chan", prefixNick=False)
                return

        if token_presented is not None:
            if self._purge_tokens.redeem(channel, token_presented):
                self._verse.stores.purge(channel)
                reply = f"Verse for {channel} purged."
            else:
                reply = f"Token expired or invalid. Run @versepurge {channel} again to start over."
            irc.reply(reply, prefixNick=False)
            return
        new_token, replaced = self._purge_tokens.issue(channel)
        prefix = "Previous token invalidated. " if replaced else ""
        irc.reply(
            f"{prefix}Confirm with @versepurge {channel} {new_token} within 60s.",
            prefixNick=False,
        )

    versepurge = wrap(versepurge, [("checkCapability", "llm.verse.gm"), optional("text")])

    def versecompact(
        self,
        irc: callbacks.Irc,
        msg: IrcMsg,
        args: list,
        channel: str,
    ) -> None:
        """<channel>

        Manually run retention compaction for <channel>. Mirrors what the
        daily timer does (``VerseUpkeep.run_pass``) but for one channel only.
        Requires capability llm.verse.gm.
        """
        if not self.registryValue("verseEnabled", channel):
            irc.reply(
                f"verseEnabled is False for {channel}; nothing to compact.",
                prefixNick=False,
            )
            return

        try:
            with self._allow_concurrent(), self._llm_executor.permit():
                outcome, _aged = self._verse_upkeep.compact(channel, run_aging=False)
        except Exception as exc:
            self.log.exception("@versecompact failed for %s", channel)
            irc.error(
                f"compaction failed for {channel}: {type(exc).__name__}",
                prefixNick=False,
            )
            return

        outcome_msg = upkeep.format_outcome(outcome, None, min_keep_events=upkeep.MIN_KEEP_EVENTS)
        irc.reply(
            f"compaction outcome for {channel}: {outcome_msg}",
            prefixNick=False,
        )

    versecompact = wrap(
        versecompact,
        [
            ("checkCapability", "llm.verse.gm"),
            "channel",
        ],
    )
