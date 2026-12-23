"""What the bot keeps about a person, and their commands to see and change it."""

from __future__ import annotations

from typing import TYPE_CHECKING

import supybot.ircdb as ircdb
import supybot.ircutils as ircutils
from supybot.commands import optional, wrap
from supybot.i18n import PluginInternationalization

from .irc_lookup import network_of
from .usertz import SOURCE_SET, UserTz, parse_zone

if TYPE_CHECKING:
    from contextlib import AbstractContextManager

    from supybot import callbacks
    from supybot.ircmsgs import IrcMsg

    from .context import ConversationContext
    from .executor import LLMExecutor
    from .identity import Caller
    from .memories import Memories
    from .persistence import LLMDatabase

_ = PluginInternationalization("LLM")


class PersonalCommands:
    """Mixed into the plugin, which provides everything declared below."""

    db: LLMDatabase
    context: ConversationContext
    _llm_executor: LLMExecutor
    _memories: Memories

    if TYPE_CHECKING:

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
        def _resolve_nick_to_identity(self, irc: callbacks.Irc, nick: str) -> str: ...

    def forget(
        self,
        irc: callbacks.Irc,
        msg: IrcMsg,
        args: list,
        channel: str | None,
    ) -> None:
        """[<channel>]

        Clear volatile memory (conversation context) for the current or specified
        channel: your own thread AND the channel's shared recent-history, so stale
        bot answers stop feeding follow-ups. Volatile memory expires automatically
        after a timeout.
        """
        if self._is_old_message(msg):
            return
        caller = self._resolve_caller(irc, msg)
        origin = caller.reply_target
        # Default to current channel if not specified
        if channel is None:
            channel = origin
        self.context.clear(caller.identity.key, channel)
        traces, network = self.llm_service.traces, network_of(irc)
        traces.forget(network, channel, key=caller.identity.key)
        # The channel-wide clear wipes the shared recent-history for EVERYONE in
        # the channel, so only allow it from within that same channel. Otherwise
        # any user could wipe an arbitrary channel's context from PM on demand
        # (griefing). A cross-channel / PM request still clears the caller's own
        # thread above; it just can't nuke a channel it isn't in.
        if ircutils.isChannel(channel) and channel == origin:
            # Stale bot text in the shared context poisons everyone's
            # follow-ups, and the shared window repopulates as people talk.
            self.context.clear_channel(channel)
            traces.forget(network, channel)
        irc.reply(_("Context cleared."), prefixNick=False)

    forget = wrap(forget, [("checkCapability", "llm.ask"), optional("channel")])

    def memories(
        self,
        irc: callbacks.Irc,
        msg: IrcMsg,
        args: list,
        text: str | None,
    ) -> None:
        """[<nick> | del(ete) <id> [<id>...] | edit <id> <text> | clear | cleanup [nick]]

        Manage your non-volatile memory (stored facts the bot remembers about you
        across conversations). Use 'delete <id> [<id>...]' to remove one or more
        memories, 'edit <id> <text>' to update one, 'clear' to remove all, or
        'cleanup' to trigger a cleanup pass. Bot owners can use 'memories <nick>'
        or 'memories cleanup <nick>' for other users.
        """
        if self._is_old_message(msg):
            return
        # Personal data: only an authenticated account has a personal key.
        caller = self._require_caller(irc, msg)
        key = caller.identity.personal_key if caller else None
        if caller is None or key is None:
            return

        if not text:
            # List own memories (newest first)
            self._memories_list(irc, key, key)
            return

        parts = text.split(None, 2)
        subcommand = parts[0].lower()

        if subcommand == "clear":
            count = self.db.delete_all_memories(key)
            label = "memory" if count == 1 else "memories"
            irc.reply(f"Cleared {count} {label}.", prefixNick=False)

        elif subcommand in ("delete", "del") and len(parts) >= 2:
            raw_ids = text.split()[1:]
            try:
                memory_ids = [int(x) for x in raw_ids]
            except ValueError:
                irc.error("Usage: memories delete <id> [<id> ...]")
                return
            deleted = sum(1 for mid in memory_ids if self.db.delete_memory(key, mid))
            if deleted == 0:
                irc.error("No matching memories found.")
            elif deleted == 1:
                irc.reply("Memory deleted.", prefixNick=False)
            else:
                irc.reply(f"Deleted {deleted} memories.", prefixNick=False)

        elif subcommand == "edit" and len(parts) == 3:
            try:
                memory_id = int(parts[1])
            except ValueError:
                irc.error("Usage: memories edit <id> <new text>")
                return
            new_text = parts[2].strip()
            if not new_text:
                irc.error("Usage: memories edit <id> <new text>")
                return
            if self.db.update_memory(key, memory_id, new_text):
                irc.reply("Memory updated.", prefixNick=False)
            else:
                irc.error("Memory not found or doesn't belong to you.")

        elif subcommand == "cleanup":
            # cleanup [nick] — nick requires owner
            if len(parts) >= 2:
                if not ircdb.checkCapability(msg.prefix, "owner"):
                    irc.error("Only bot owners can clean up other users' memories.")
                    return
                # Memories are keyed by the account, so resolve the typed nick
                # to its account or cleanup runs against the wrong key for any
                # user whose account differs from their nick.
                target = self._resolve_nick_to_identity(irc, parts[1])
            else:
                target = key
            channel = caller.reply_target
            if self._admit(irc, msg, text, "ask", require_account=False) is None:
                return
            # The permit lives here, not in Memories.tidy: that also runs
            # as an assistant tool inside a turn that already holds one.
            with self._allow_concurrent(), self._llm_executor.permit():
                summary = self._memories.tidy(target, channel)
            irc.reply(summary.message, prefixNick=False)

        elif len(parts) == 1:
            # Owner viewing another user's memories
            if not ircdb.checkCapability(msg.prefix, "owner"):
                irc.error("Usage: memories [del <id> | edit <id> <text> | clear | cleanup]")
                return
            # Query by resolved account (memories are account-keyed) but show
            # the operator the nick they typed.
            target = self._resolve_nick_to_identity(irc, parts[0])
            self._memories_list(irc, target, parts[0])

        else:
            irc.error("Usage: memories [del <id> | edit <id> <text> | clear | cleanup]")

    memories = wrap(memories, [optional("text")])

    def _memories_list(self, irc: callbacks.Irc, nick: str, display_name: str) -> None:
        """List memories for a user using Limnoria's built-in pagination."""
        rows = self.db.get_memories(nick)
        if not rows:
            irc.reply(f"No memories stored for {display_name}.", prefixNick=False)
            return
        items = [f"[{r.id}] {r.fact}" for r in rows]
        irc.replies(items, joiner=" | ", prefixNick=False)

    def instruct(
        self,
        irc: callbacks.Irc,
        msg: IrcMsg,
        args: list,
        text: str | None,
    ) -> None:
        """[<instruction> | clear]

        Set a standing instruction that shapes how the bot answers you: @ask,
        messages addressed to it, @rp and verse turns, and tasks it runs for
        you from a reminder or schedule. It steers replies but cannot override
        the bot's own rules. @draw ignores it.

        Examples:
          @instruct You are Captain Picard. Respond in character.
          @instruct Respond only in haiku
          @instruct clear
          @instruct          (show current instruction)
        """
        if self._is_old_message(msg):
            return
        # Personal data: only an authenticated account has a personal key.
        caller = self._require_caller(irc, msg)
        key = caller.identity.personal_key if caller else None
        if caller is None or key is None:
            return

        if not text:
            current = self.db.get_instruction(key)
            if current:
                irc.reply(f"Current instruction: {current}", prefixNick=False)
            else:
                irc.reply("No instruction set. Use @instruct <text> to set one.", prefixNick=False)
            return

        is_clear = text.strip().lower() == "clear"

        if is_clear:
            if self.db.delete_instruction(key):
                irc.reply("Instruction cleared.", prefixNick=False)
            else:
                irc.reply("No instruction to clear.", prefixNick=False)
            return

        self.db.save_instruction(key, text)
        irc.reply("Instruction set.", prefixNick=False)

    instruct = wrap(instruct, [optional("text")])

    def tz(
        self,
        irc: callbacks.Irc,
        msg: IrcMsg,
        args: list,
        text: str | None,
    ) -> None:
        """[<zone> | clear]

        Set your time zone so reminders like "tomorrow at 9am" fire at 9am
        your time. Use an IANA name (Area/City).

        Examples:
          @tz America/Toronto
          @tz clear
          @tz          (show current zone)
        """
        if self._is_old_message(msg):
            return
        # Personal data: only an authenticated account has a personal key.
        caller = self._require_caller(irc, msg)
        key = caller.identity.personal_key if caller else None
        if caller is None or key is None:
            return

        if not text:
            zone = parse_zone(self.db.get_user_timezone(key) or "")
            if zone is not None:
                label = UserTz(tz=zone, source=SOURCE_SET).label()
                irc.reply(f"Your time zone: {label}", prefixNick=False)
            else:
                irc.reply(
                    "No time zone set, so reminders use your client's clock or UTC. "
                    "Set one with @tz <Area/City>, e.g. @tz America/Toronto",
                    prefixNick=False,
                )
            return

        if text.strip().lower() == "clear":
            if self.db.delete_user_timezone(key):
                irc.reply("Time zone cleared.", prefixNick=False)
            else:
                irc.reply("No time zone to clear.", prefixNick=False)
            return

        zone = parse_zone(text)
        if zone is None:
            irc.reply(
                "Unknown time zone. Use an IANA name like America/Toronto or Europe/London.",
                prefixNick=False,
            )
            return

        self.db.save_user_timezone(key, zone.key)
        irc.reply(
            f"Time zone set: {UserTz(tz=zone, source=SOURCE_SET).label()}",
            prefixNick=False,
        )

    tz = wrap(tz, [optional("text")])
