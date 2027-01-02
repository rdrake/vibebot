"""LLM plugin implementation."""

from __future__ import annotations

import contextlib
import logging
import time
from pathlib import Path
from typing import TYPE_CHECKING

import supybot.callbacks as callbacks
import supybot.conf as conf
import supybot.httpserver as httpserver
import supybot.ircdb as ircdb
import supybot.ircmsgs as ircmsgs
import supybot.ircutils as ircutils
import supybot.log as log
import supybot.schedule as schedule
from supybot import world
from supybot.commands import getopts, optional, wrap
from supybot.i18n import PluginInternationalization

from . import (
    addressing,
    agenda,
    agenda_runner,
    apikeys,
    aurora,
    client_clock,
    delivery,
    irc_lookup,
    ircquery,
    limnoria_patches,
    meme,
    meme_maker,
    multiline,
    reminders,
    scheduled_tasks,
    startup,
    status_monitor,
    unattended,
    weather,
)
from .answers import Answers
from .bot_avatar import BotAvatar
from .bot_guard import BotGuard
from .context import ContextConfig, ConversationContext
from .executor import LLMExecutor
from .file_host import FileHost
from .file_server import FileServer
from .flight_watch import FlightWatches
from .identity import Caller, Identity, account_from_server_tags
from .inspection import Inspector
from .irc_lookup import network_of
from .line_ids import LineIds
from .memories import Memories
from .persistence import (
    LLMDatabase,
)
from .personal_commands import PersonalCommands
from .polling import drop_event
from .rate_limits import UNLIMITED_TIERS, RateLimits, tier_of
from .server_replies import ServerReplies
from .service import LLMService
from .sign_on_watch import SignOnWatches
from .tracing import TraceFilter, generate_request_id, request_id
from .turn_log import TurnLog
from .usage_report import UsageReport
from .verse import operator
from .verse.commands import VerseCommands
from .verse.engine import VerseEngine
from .verse.stores import VerseStores
from .verse.upkeep import VerseUpkeep
from .whereabouts import Whereabouts

if TYPE_CHECKING:
    from supybot.ircmsgs import IrcMsg

_ = PluginInternationalization("LLM")

# INFO, not WARNING: the recovery paths (image rewrites, tool calls,
# guard short-circuits) log at INFO, and at WARNING none of them
# reached production's messages.log, so a zero count for any of them proved
# nothing. The host's own handlers decide what is kept beyond that.
_LOG_LEVEL = logging.INFO
# Simultaneous outbound LLM calls, across the command path and background work.
_MAX_CONCURRENT_LLM_CALLS = 16
_HELP_URL = "https://rdrake.github.io/vibebot/"


def _format_ago(seconds: float) -> str:
    """Compact age for @model: 45s, 12m, 3h, 2d."""
    seconds = max(0, int(seconds))
    for size, unit in ((86400, "d"), (3600, "h"), (60, "m")):
        if seconds >= size:
            return f"{seconds // size}{unit}"
    return f"{seconds}s"


class LLM(VerseCommands, PersonalCommands, ServerReplies, callbacks.Plugin):
    """The plugin Limnoria loads: its commands, and which lines are meant for the bot.

    The verse and personal commands and the server's numerics are in the mixins.
    """

    threaded = True  # Commands run in threads for non-blocking I/O

    def __init__(self, irc: callbacks.Irc) -> None:
        """Initialize plugin.

        Args:
            irc: IRC connection instance
        """
        super().__init__(irc)
        self.llm_service = LLMService(self)
        self.log = log.getPluginLogger("LLM")
        self.log.addFilter(TraceFilter())

        installed = apikeys.install_secret_filter()
        self.log.info(
            # %s only, never %d: supybot routes log args through
            # utils.str.format, whose mini-language has no %d. A %d is left
            # literal and the positional args shift into the %s slots, so this
            # line rendered as "…%d handler(s)… covered: 4" in production.
            "secret redaction: %s handler(s) filtered, %s variable(s) covered: %s",
            installed,
            len(apikeys.secret_var_names()),
            ", ".join(apikeys.secret_var_names()) or "none",
        )

        self.log.setLevel(_LOG_LEVEL)
        self.llm_service.log.setLevel(_LOG_LEVEL)

        # Global concurrency cap for all LLM I/O. See
        # docs/adr/0001-threads-and-one-cap-on-model-calls.md
        self._llm_executor = LLMExecutor(
            max_concurrency=_MAX_CONCURRENT_LLM_CALLS,
            log=self.log,
        )

        self.startup_time = time.time()  # Track startup for ZNC playback filtering
        commits = startup.recent_commits()
        self.build_info = startup.build_info(commits)

        # Initialize database for persistence (before context, which loads from DB)
        self.db = LLMDatabase(str(Path(conf.supybot.directories.data()) / "LLM.db"))

        limnoria_patches.apply()

        # Initialize conversation context (loads persisted conversations from DB)
        self._init_context()

        self.rate_limits = RateLimits(self)
        self.bot_guard = BotGuard(self)
        self.line_ids = LineIds(self)
        self.line_ids.load()
        # Recent addressed dispatches for duplicate suppression:
        # (channel, normalized-text) -> last-seen epoch. Drops relay echoes and
        # double entry-points close together (see
        # addressing.RecentLines).
        self._recent_dispatches = addressing.RecentLines()

        # Every send from a worker thread goes through this.
        self.delivery = delivery.Delivery(self)
        self._memories = Memories(self)
        self.turn_log = TurnLog(self)
        self.answers = Answers(self)
        self._usage_report = UsageReport(self)
        self._inspector = Inspector(self)
        # Reminders and scheduled LLM tasks: the rows are the schedule, and
        # one wakeup timer fires whatever is due (see agenda.py).
        self.clock = client_clock.ClientClock(self)
        self.agenda = agenda.Agenda(self.db, owner_tz=self.clock.owner_zone)
        self.agenda_runner = agenda_runner.AgendaRunner(self)
        self.reminders = reminders.Reminders(self)
        self.scheduled_tasks = scheduled_tasks.ScheduledTasks(self)
        self.unattended = unattended.UnattendedTurns(self)
        # Pending LIST / NAMES queries: fed by do322/do353 et al. on the
        # driver thread, awaited by @channels/@names and the irc_lookup tool.
        self._lookup = irc_lookup.IrcLookup(self.delivery, self.log)
        self.whereabouts = Whereabouts(self)
        self._sign_on_watches = SignOnWatches(self, self._lookup)
        self._bot_avatar = BotAvatar(self._lookup, self.log)
        self.file_host = FileHost(self._lookup, self.log)

        stores = VerseStores(Path(conf.supybot.directories.data()) / "verse")
        self._verse = VerseEngine(self, stores)
        self._verse_upkeep = VerseUpkeep(self, self._verse)
        self._purge_tokens = operator.PurgeTokens()

        # Arm the agenda wakeup from the persisted rows. Overdue reminders
        # and tasks come due on its first tick, never inside __init__.
        self.agenda_runner.arm()

        self._startup_notice = startup.StartupNotice(self.log, self.db, commits)

        # Only register HTTP callback if using Limnoria's built-in web directory
        # (i.e., httpRoot is not configured). When httpRoot is set, an external
        # web server (e.g., nginx) is expected to serve files from that path.
        if not self.registryValue("httpRoot"):
            self._http_callback = FileServer(self)
            httpserver.hook("llm", self._http_callback)
        else:
            self._http_callback = None

        # Schedule periodic file cleanup (runs every hour)
        # Defensive: remove any existing event first (handles plugin reloads)
        drop_event("llm_file_cleanup")

        schedule.addPeriodicEvent(
            self._run_file_cleanup,
            3600,  # 1 hour in seconds
            name="llm_file_cleanup",
            now=False,  # Don't run immediately on startup
        )

        drop_event("llm_last_msgids_flush")
        schedule.addPeriodicEvent(self.line_ids.flush, 60, name="llm_last_msgids_flush", now=False)

        self._memes = meme_maker.MemeMaker(self)
        self.status_pages = status_monitor.StatusPages(self)
        self._status_announcer = status_monitor.StatusAnnouncer(self, self.status_pages)
        self._status_announcer.poller.arm()
        # Ground and aviation weather; its caches are its own and thread-safe.
        self._weather = weather.Weather(log=self.log)

        feeds = aurora.Feeds()
        self._aurora = aurora.AuroraTool(feeds, self.log)
        self._storms = aurora.StormAnnouncer(self, feeds)
        self._storms.poller.arm()

        self._flight_watches = FlightWatches(self)
        self._flight_watches.poller.arm()

        self._verse_upkeep.arm()

    def die(self) -> None:
        """Clean up when plugin is unloaded."""
        # Shutdown the executor before mutating shared state so workers
        # see closing=True at their commit points. Brief drain gives
        # already-running workers a chance to flush final
        # db.log_usage / queueMsg writes before we close the DB.
        if hasattr(self, "_llm_executor"):
            self._llm_executor.shutdown()
            self._llm_executor.drain(timeout=2.0)

        # Stop the shared +typing keepalive thread. It cannot send
        # +typing=done on the way out — Delivery.queue drops sends once shutdown
        # has begun — and it does not need to: clients expire the state.
        if hasattr(self, "llm_service"):
            self.llm_service.typing.stop()

        if hasattr(self, "db"):
            if hasattr(self, "line_ids"):
                self.line_ids.flush()
            # Close the main-thread DB connection. Worker-thread thread-local
            # connections are released as those threads exit; we don't track
            # them centrally, so sqlite ResourceWarnings can still appear
            # under reload-heavy/test-heavy workloads (see pyproject.toml).
            self.db.close()

        for name in (
            "llm_file_cleanup",
            "llm_last_msgids_flush",
            "llm_status_poll",
            "llm_spaceweather_poll",
            "llm_flight_poll",
            startup.CHECK_EVENT,
            agenda_runner.WAKEUP_EVENT,
        ):
            drop_event(name)
        if hasattr(self, "_verse_upkeep"):
            self._verse_upkeep.cancel()

        # Only unhook HTTP callback if we registered
        if self._http_callback is not None:
            httpserver.unhook("llm")
        super().die()

    def _run_file_cleanup(self) -> None:
        """Scheduled cleanup of old generated files."""
        try:
            self.llm_service.web.clean_up()
            self.log.debug("Scheduled file cleanup completed")
        except Exception as e:
            self.log.error("Scheduled file cleanup failed: %s", e)

    def inFilter(self, irc: callbacks.Irc, msg: IrcMsg) -> IrcMsg | None:  # noqa: N802
        """Sanitize PRIVMSG text before Limnoria's tokenizer processes it.

        Limnoria's command tokenizer interprets ``[…]`` as nested-command
        syntax and raises ``SyntaxError`` on unmatched brackets.  Messages
        containing ANSI escape sequences (e.g. ``\\x1b[6n``) or casual
        bracket use (e.g. ``array[0``) crash the tokenizer before
        ``invalidCommand`` ever runs.

        This filter:
        1. Strips C0 control characters (except TAB/LF/CR) — removes the
           ESC byte from ANSI sequences.
        2. Replaces ``[`` and ``]`` with full-width equivalents when brackets
           are unbalanced — prevents the tokenizer crash while keeping the
           text readable for the LLM.
        """
        if self._lookup.capture_history(irc, msg):
            return None
        self.line_ids.note(irc, msg)
        if msg.command == "NOTICE":
            self.clock.capture_reply(irc, msg)
            self._lookup.capture_ctcp_reply(irc, msg)
        if msg.command == "BATCH" and multiline.is_end(msg):
            question = multiline.whole(msg)
            if question is None or not self._is_command(question.args[1]):
                multiline.hide_from_dispatcher(msg)
        if msg.command != "PRIVMSG" or len(msg.args) < 2:
            return msg
        if ircmsgs.isCtcp(msg) and not ircmsgs.isAction(msg):
            return msg  # scrubbed of its control codes, a client's VERSION reads as a question

        text = msg.args[1]
        # A CTCP ACTION is scrubbed inside its frame: the \x01 delimiters sit
        # in the range scrub() removes, and stripping them would turn "/me waves"
        # into a plain message reading "ACTION waves".
        action_body = addressing.action_payload(msg)
        raw = text if action_body is None else action_body
        cleaned = addressing.scrub(raw)
        if cleaned != raw:
            rewritten = cleaned if action_body is None else f"\x01ACTION {cleaned}\x01"
            msg = ircmsgs.IrcMsg(msg=msg, args=(msg.args[0], rewritten))
            text = rewritten

        # Gate Limnoria's command dispatcher: only messages prefixed with
        # the configured command character reach Owner.doPrivmsg's
        # tokenizer. Nick-addressed channel messages and unprefixed PMs are
        # routed through the assistant in doPrivmsg instead — otherwise
        # plain English verbs like "remove", "later", or "search" collide
        # with built-in plugins and surface ambiguity errors. We tag
        # msg.addressed=''; callbacks.addressed() reads the cached tag,
        # returns '', and Owner.doPrivmsg skips dispatch.
        from_us = ircutils.strEqual(irc.nick, msg.nick)
        if msg.prefix and not from_us and not self._is_command(text):
            msg.tag("addressed", "")

        return msg

    def outFilter(self, irc: callbacks.Irc, msg: IrcMsg) -> IrcMsg:  # noqa: N802
        """Take Limnoria's label off the lines inside a batch.

        Limnoria labels every line it sends once ``labeled-response`` is on.
        Inside a multiline batch only ``batch`` and ``draft/multiline-concat``
        are allowed, and Nefarious rejects the whole batch over a label, so
        every reply of two or three lines vanished. The opening BATCH keeps
        its label, which is the one the server answers.
        """
        if "batch" in msg.server_tags and "label" in msg.server_tags:
            tags = {name: value for name, value in msg.server_tags.items() if name != "label"}
            return ircmsgs.IrcMsg(msg=msg, server_tags=tags)
        return msg

    @staticmethod
    def _is_command(text: str) -> bool:
        return text[:1] in tuple(conf.supybot.reply.whenAddressedBy.chars())

    def doPrivmsg(self, irc: callbacks.Irc, msg: IrcMsg) -> None:  # noqa: N802
        """Something was said, in one line."""
        if not multiline.is_part(irc, msg):
            self._heard(irc, msg)

    def doBatch(self, irc: callbacks.Irc, msg: IrcMsg) -> None:  # noqa: N802
        """Something was said, in several lines."""
        said = multiline.whole(msg)
        if said is not None and not ircutils.strEqual(irc.nick, said.nick):
            self.line_ids.note(irc, said)
            # This irc replies to the BATCH line, which names no channel.
            self._heard(callbacks.SimpleProxy(irc.getRealIrc(), said), said)

    def _heard(self, irc: callbacks.Irc, msg: IrcMsg) -> None:
        """Route addressed text to the assistant; observe channel chatter for context.

        Two paths:

        - Addressed text (channel message starting with our nick, or any PM
          without the configured command-prefix character) goes to
          ``Answers.ask``. The Limnoria command dispatcher is suppressed for
          these by ``inFilter``.
        - Other channel messages flow through the existing
          ``privacyOptInOnly`` capture logic.

        Explicit prefix-char commands (e.g. ``@search`` or ``@later``) are
        handled entirely by Limnoria's dispatcher and short-circuit before
        the assistant routing.
        """
        # Universal early-outs before any branching.
        if self._is_old_message(msg):
            return
        if ircmsgs.isCtcp(msg) and not ircmsgs.isAction(msg):
            return
        if not msg.prefix or ircutils.strEqual(irc.nick, msg.nick):
            return
        # Server-originated PRIVMSGs (e.g. some services responses) carry
        # a server prefix instead of nick!user@host. Downstream code
        # (admission, account resolution, rate-limit identity) calls
        # ``nickFromHostmask`` which asserts user-hostmask form, so drop
        # these here rather than letting every call site guard.
        if not ircutils.isUserHostmask(msg.prefix):
            return

        text = msg.args[1] if len(msg.args) > 1 else ""
        if not text:
            return

        # An ACTION carries its text inside a \x01ACTION … \x01 frame. Unwrap
        # it so "/me prods vibebot" is matched and stored as prose, and so a
        # leading command char inside an action stays prose too.
        action_body = addressing.action_payload(msg)
        if action_body is not None:
            text = action_body
            if not text:
                return
        else:
            if self._is_command(text):
                # Explicit command — Limnoria's dispatcher handles it.
                return

        target = msg.args[0]
        is_pm = ircutils.nickEqual(target, irc.nick)
        addressed_text = text.strip() if is_pm else addressing.strip_nick_address(irc.nick, text)
        if (
            not addressed_text
            and not is_pm
            and (
                action_body is not None
                or self.registryValue("nickInMiddle", msg.channel, irc.network)
            )
        ):
            addressed_text = addressing.strip_nick_mention(
                addressing.bot_nicks(irc, msg.channel), text
            )
        # A bot replying to one of our lines is not talking to us: Ender
        # answers every link with a reply carrying its title.
        if (
            not addressed_text
            and not is_pm
            and self.line_ids.is_reply_to_bot(irc, msg)
            and not self.bot_guard.is_bot(irc, msg)
        ):
            addressed_text = text.strip()

        if addressed_text:
            if action_body is not None:
                # Keep the action framing the model already speaks: the
                # "* Nick does something" form extract_action reads.
                addressed_text = f"* {msg.nick} {addressed_text}"
            self._route_addressed_to_assistant(irc, msg, addressed_text)
            return

        # Not addressed — channel chatter only.
        channel = msg.channel
        if not channel:
            return

        if self.registryValue("privacyOptInOnly", channel):
            return

        line = text if action_body is None else f"* {msg.nick} {action_body}"
        line = line.replace("\n", " ")  # or a line of it could pass for someone else's
        self.turn_log.add_chatter(self._resolve_caller(irc, msg), channel, line)

    def doJoin(self, irc: callbacks.Irc, msg: IrcMsg) -> None:  # noqa: N802
        """Someone joined; the startup notice waits for the bot's own joins."""
        self._startup_notice.on_join(irc, msg.nick, msg.args[0])

    def do315(self, irc: callbacks.Irc, msg: IrcMsg) -> None:  # noqa: N802
        """End of a WHO, asked for by a lookup or sent on joining a channel."""
        channel = msg.args[1]
        self._lookup.replies.close("who", network_of(irc), channel)
        self._startup_notice.on_joined(irc, channel)

    def do376(self, irc: callbacks.Irc, msg: IrcMsg) -> None:  # noqa: N802
        """End of the MOTD, or word that there is none: connected."""
        self._startup_notice.on_connected(irc)
        self._sign_on_watches.resend(irc)
        startup.ensure_rejoin_loaded(irc, self.log)

    do422 = do376

    def _init_context(self) -> None:
        """Initialize context manager with global defaults (called once at startup).

        Per-channel overrides are read at query time, by ``TurnLog``.
        """
        config = ContextConfig(timeout_minutes=self.registryValue("contextTimeoutMinutes"))
        self.context = ConversationContext(
            config,
            db=self.db,
            timeout_for=lambda channel: self.registryValue("contextTimeoutMinutes", channel),
        )

    @contextlib.contextmanager
    def _allow_concurrent(self):
        """Temporarily release the MetaSynchronized RLock for concurrent commands.

        Limnoria's Commands base class wraps callCommand() with an RLock,
        which serializes all command execution per-plugin. This releases the
        lock around blocking I/O (LLM API calls) so multiple commands can
        run concurrently.

        Uses RLock._release_save()/_acquire_restore() — the same mechanism
        threading.Condition uses internally.

        WARNING: These are private CPython implementation details (prefixed
        with ``_``) and are not guaranteed by the Python language spec. They
        are stable in CPython 3.12-3.14 and used by threading.Condition, but
        could break on alternative interpreters or future CPython versions.
        """
        lock = self._MetaSynchronized_rlock
        try:
            saved = lock._release_save()
        except RuntimeError:
            # Lock not held (e.g., direct call in tests) — just proceed
            yield
            return
        try:
            yield
        finally:
            lock._acquire_restore(saved)

    @contextlib.contextmanager
    def _trace_request(self, command: str, nick: str, channel: str):
        """Set a unique trace ID for the duration of a command invocation.

        All log messages emitted while the context manager is active
        will be prefixed with [trace_id] by TraceFilter.
        """
        rid = generate_request_id()
        token = request_id.set(rid)
        self.log.info("%s from %s/%s", command, channel, nick)
        try:
            yield rid
        finally:
            self.log.info("%s complete: %s/%s", command, channel, nick)
            request_id.reset(token)

    def getPluginHelp(self) -> str:  # noqa: N802
        """The commands and where they are explained, for ``@help LLM``."""
        names = ", ".join(self.listCommands())
        return _("AI-powered commands. Commands: %s. Full documentation: %s") % (
            names,
            _HELP_URL,
        )

    def invalidCommand(  # noqa: N802
        self,
        irc: callbacks.Irc,
        msg: IrcMsg,
        tokens: list[str],
    ) -> None:
        """Route unrecognized addressed text through the chat profile.

        When someone says "vibebot draw a cat" or "vibebot what time is it"
        without a command prefix, the chat profile handles everything — general
        questions AND tool-based operations — via ``Answers.ask`` with the
        ``assistant_completion`` tool loop.
        """
        if not tokens:
            return

        # The bot's own lines are never a request. A PM the bot sends to its
        # own nick (the startup notice, when the owner account shares the
        # bot's name) comes back as an unlabelled copy that Limnoria
        # dispatches like anyone's PM, and Owner hands it here.
        if not msg.prefix or ircutils.strEqual(irc.nick, msg.nick):
            return

        # Check if user has ask capability
        if not ircdb.checkCapability(msg.prefix, "llm.ask"):
            return

        # Skip ZNC playback messages
        if self._is_old_message(msg):
            return

        text = " ".join(tokens)
        caller = self._admit(irc, msg, text, "ask", require_account=False)
        if caller is None:
            return

        self._dispatch_addressed_async(irc, msg, text, caller, entry_route="invalid_command")

    def _route_addressed_to_assistant(self, irc: callbacks.Irc, msg: IrcMsg, text: str) -> None:
        """Answer addressed text, if its sender may ask."""
        if not ircdb.checkCapability(msg.prefix, "llm.ask"):
            return
        # Bot-loop guard. Wrapped because it runs on every addressed line and
        # a guard that can swallow a reply is worse than the loop it prevents.
        try:
            if not self.bot_guard.allows(irc, msg):
                return
        except Exception:
            self.log.exception("bot loop guard failed nick=%s", getattr(msg, "nick", ""))
        caller = self._admit(irc, msg, text, "ask", require_account=False)
        if caller is None:
            return
        self._dispatch_addressed_async(irc, msg, text, caller, entry_route="addressed")

    def _dispatch_addressed_async(
        self,
        irc: callbacks.Irc,
        msg: IrcMsg,
        text: str,
        caller: Caller,
        *,
        entry_route: str,
    ) -> None:
        """Answer on a thread of its own, so the driver can send in the meantime.

        ``doPrivmsg`` and ``invalidCommand`` run on the socket driver's thread,
        which sends its queue only once they return. Answering there would hold
        back the typing indicator until the reply it announces. ``@``-commands
        don't need this: Limnoria gives each a ``CommandThread``.

        Not ``_llm_executor.submit``: that holds a permit while it runs, and
        ``Answers.ask`` takes one itself.
        """
        # Suppress a duplicate of the same addressed line (relay echo / double
        # entry-point) before spending an LLM turn or spawning a second story.
        # Bucket by reply target: two people's PMs never share one.
        if self._recent_dispatches.seen(caller.reply_target, text):
            return

        def _work() -> None:
            # Shutdown may have begun between spawn and execution. Bail
            # before any DB/LLM work so we don't read a database that die()
            # is tearing down: die() flips the executor's closing flag first
            # thing, so it doubles as the "shutdown in progress" signal for
            # these daemon threads, which are untracked and not awaited by
            # _llm_executor.drain().
            if self._llm_executor.closing:
                return
            try:
                self.answers.ask(irc, msg, text, caller, entry_route=entry_route)
            except Exception:
                self.log.exception("addressed dispatch failed in worker thread")

        world.SupyThread(
            target=_work,
            name=f"llm-addressed-{entry_route}",
            daemon=True,
        ).start()

    def _account_from_msg(self, irc: callbacks.Irc, msg: IrcMsg) -> str | None:
        """Resolve the requesting user's account name from an incoming message.

        Two layers, in order:
        1. ``msg.server_tags['account']`` via :func:`account_from_server_tags`
           — the IRCv3 ``account-tag`` capability. Rides on every
           PRIVMSG/NOTICE/TAGMSG from an identified user, so it's valid even
           for users idling in-channel since before bot start.
        2. ``irc.state.nickToAccount(nick)`` — Limnoria's session cache.
           Populated by account-tag ingest, account-notify, extended-join,
           and WHO replies.

        Returns ``None`` when the user is not identified or unknown.

        Note: this resolver does NOT consult ``ircdb`` hostmask matching. That
        path would silently promote unidentified users to the ``registered``
        tier; owner/admin/trusted gating uses ``ircdb.checkCapability(prefix, …)``
        separately and is unaffected.
        """
        tag_account = account_from_server_tags(msg)
        if tag_account:
            return tag_account
        # Server-originated messages (e.g. some operator NOTICEs) carry a
        # bare server prefix instead of nick!user@host. ``nickFromHostmask``
        # asserts user-hostmask form, so guard before calling.
        if not msg.prefix or not ircutils.isUserHostmask(msg.prefix):
            return None
        nick = ircutils.nickFromHostmask(msg.prefix)
        try:
            return irc.state.nickToAccount(nick)
        except KeyError, AttributeError:
            return None

    def _resolve_nick_to_identity(self, irc: callbacks.Irc, nick: str) -> str:
        """Resolve a plain nick to the storage key its usage and history live under.

        AfterNet supports ``account-notify``, so Limnoria caches account names
        in ``irc.state.nicksToAccounts``. A nick authenticated to an account
        resolves to the account. A nick the cache knows to be logged out
        resolves to its unauthenticated storage key (``!nick``), so a
        squatter's rows are never read as the account's. A nick the cache
        hasn't seen (offline, or no shared channel) is taken as typed: an
        operator looking up someone who isn't online names their account.

        Args:
            irc: IRC connection (provides account lookup via ``state``)
            nick: Plain IRC nick (no hostmask)

        Returns:
            The account, ``!nick`` for a logged-out nick, or ``nick`` unchanged
            when the cache has no answer.
        """
        try:
            account = irc.state.nickToAccount(nick)
        except KeyError, AttributeError:
            return nick
        return Identity(nick, account or None).key

    def _resolve_caller(self, irc: callbacks.Irc, msg: IrcMsg) -> Caller:
        """Resolve the sender of ``msg`` to a :class:`Caller`.

        The one resolver: the account comes from the IRCv3 account-tag (or
        the session cache) via :meth:`_account_from_msg`, the nick and the
        channel from ``msg`` via :meth:`Caller.from_msg`. Nothing is moved
        between storage keys: rows written under a nick stay there, so an
        account can't claim what someone else wrote under its name.
        """
        return Caller.from_msg(msg, self._account_from_msg(irc, msg))

    def _require_caller(self, irc: callbacks.Irc, msg: IrcMsg) -> Caller | None:
        """Resolve the Caller, refusing one that isn't authenticated.

        Commands that read or write personal data need a personal key. When
        the caller has none, sends an error reply and returns None; callers
        should ``return`` immediately.
        """
        caller = self._resolve_caller(irc, msg)
        if caller.identity.personal_key is None:
            self.delivery.error(irc, _("You must be identified to use this command."))
            return None
        return caller

    def _admit(
        self, irc: callbacks.Irc, msg: IrcMsg, text: str, command: str, *, require_account: bool
    ) -> Caller | None:
        """Who is asking, or None once they have been told why they may not.

        ``require_account`` turns away anyone not logged in. Then the rate
        limit for ``command`` applies, by the caller's tier; owners and admins
        have none. A refusal leaves a usage row holding ``text``.
        """
        caller = self._resolve_caller(irc, msg)

        def refuse(name: str, status: str, error: str) -> None:
            self.delivery.error(irc, error)
            self.db.log_usage(
                name, caller.reply_target, command, "", 0, 0, 0.0, prompt=text, status=status
            )

        if require_account and caller.identity.personal_key is None:
            refuse(
                caller.identity.raw_nick,
                "auth_failure",
                _("You must be identified to use this command."),
            )
            return None

        tier = tier_of(msg.prefix, caller.identity.account)
        key = caller.identity.key
        if tier in UNLIMITED_TIERS or self.rate_limits.use(command, key, tier):
            return caller
        window = self.rate_limits.limit(command, tier)[1]
        refuse(
            key,
            "rate_limited",
            _("Rate limit exceeded for %s. Try again in %ds.") % (command, window),
        )
        return None

    def _is_old_message(self, msg: IrcMsg) -> bool:
        """Check if message predates bot startup (ZNC playback).

        Args:
            msg: IRC message

        Returns:
            True if message is older than bot startup time
        """
        if msg.time == 0:
            return False  # No timestamp = live message (not ZNC playback)
        return msg.time < self.startup_time

    def ask(
        self,
        irc: callbacks.Irc,
        msg: IrcMsg,
        args: list,
        text: str,
    ) -> None:
        """<question>

        Ask the AI a question. Supports conversation context (follow-up questions)
        and vision (include image URLs in your question).

        Examples:
          @ask What is the capital of France?
          @ask Describe this: https://example.com/image.jpg
          @ask And what about Germany?  (follow-up using context)
        """
        # Skip ZNC playback messages
        if self._is_old_message(msg):
            return

        caller = self._admit(
            irc,
            msg,
            text,
            "ask",
            require_account=False,
        )
        if caller is None:
            return

        self.answers.ask(irc, msg, text, caller, entry_route="ask")

    ask = wrap(ask, [("checkCapability", "llm.ask"), "text"])

    def draw(
        self,
        irc: callbacks.Irc,
        msg: IrcMsg,
        args: list,
        text: str,
    ) -> None:
        """<prompt>

        Generate an image from a text description.

        Examples:
          @draw A sunset over mountains in watercolor style
          @draw A cyberpunk cityscape at night
        """
        # Skip ZNC playback messages
        if self._is_old_message(msg):
            return
        off = self.llm_service.artist.unavailable_reason()
        if off:
            irc.reply(off)
            return

        caller = self._admit(
            irc,
            msg,
            text,
            "draw",
            require_account=True,
        )
        if caller is None:
            return
        self.answers.draw(irc, msg, text, caller)

    draw = wrap(draw, [("checkCapability", "llm.draw"), "text"])

    def meme(
        self,
        irc: callbacks.Irc,
        msg: IrcMsg,
        args: list,
        optlist: list,
        text: str,
    ) -> None:
        """[--font <name>] [--top] <template or image URL> | <caption> [| <caption> ...]  or  list [<word>]

        Captions one of about a thousand meme templates. Name the template
        (or paste an image URL), then the captions, separated by |. A blank
        caption leaves that box empty. --font changes the typeface (thick,
        thin, comic), --top puts the text in a white band above the picture.
        Or just say what you want: name no template (or no captions) and
        the bot picks one, writes the captions, and — when you describe who
        or what should be in the picture, or the template has a blank photo
        — edits the picture too.

        Examples:
          @meme drake | left on unread | left on read
          @meme distracted boyfriend | me | a new side project | my actual job
          @meme waiting for claude to finish
          @meme spirit halloween costume of my dad
          @meme distracted boyfriend where the boyfriend is a sysadmin and the girl in red is kubernetes
          @meme list cat
        """
        if self._is_old_message(msg):
            return
        options = meme.MemeOptions(
            font=next((v for opt, v in optlist if opt == "font"), None),
            layout_top=any(opt == "top" for opt, _v in optlist),
        )
        parsed = meme.parse_meme_request(text)
        if parsed is None:
            self.delivery.error(irc, _("Usage: @meme <template> | <caption> | <caption>"))
            return
        template_query, lines = parsed

        head, _sep, word = template_query.partition(" ")
        if head.lower() == "list" and not lines:
            catalog = self._memes.catalog()
            if catalog is None:
                self.delivery.error(irc, _("Meme templates are unavailable right now."))
                return
            picks = catalog.suggest(word, limit=10) if word.strip() else catalog.templates[:10]
            if word.strip():
                picks = [t for t in picks if meme.matches(t, word)] or picks
            if not picks:
                self.delivery.reply(
                    irc,
                    _(
                        "No template matches '%s' (%d in all). Paste an image URL as the "
                        "template, or ask an operator for a memeAliases entry."
                    )
                    % (word.strip(), len(catalog)),
                )
                return
            listing = "; ".join(meme.describe_short(t) for t in picks)
            self.delivery.reply(irc, _("Templates: %s — %d in all.") % (listing, len(catalog)))
            return

        caller = self._admit(irc, msg, text, "meme", require_account=True)
        if caller is None:
            return

        # Typing goes up only for the picker path: a named template with
        # captions is a local render and nothing else. The grounding runs
        # there too — the same canon block and subject dossier @draw feeds
        # its planner, so "@meme spirit costume of <real person>" carries what
        # they look like into the edit.
        picks = not self._memes.names_template(
            template_query, has_lines=any(x.strip() for x in lines)
        )
        stop_typing = self.llm_service._begin_typing(irc, msg) if picks else None
        # One permit for the whole picker path: dossier, meme_pick, the slot
        # pictures and the edit. Nothing inside may take another (no nesting).
        permit = self._llm_executor.permit() if picks else contextlib.nullcontext()
        try:
            with self._allow_concurrent(), permit:
                context = self.answers.facts_for_picture(caller, text) if picks else None
                hosted, error = self._memes.make(
                    caller, template_query, lines, options, context=context
                )
        finally:
            if stop_typing:
                stop_typing()
        if hosted is None:
            self.delivery.error(irc, error)
            return
        self.delivery.reply(irc, hosted)

    meme = wrap(
        meme,
        [
            ("checkCapability", "llm.draw"),
            getopts(
                {
                    "font": "something",
                    "top": "",
                }
            ),
            "text",
        ],
    )

    # ------------------------------------------------------------------
    # @channels / @names — live LIST / NAMES lookups
    # ------------------------------------------------------------------

    def channels(
        self,
        irc: callbacks.Irc,
        msg: IrcMsg,
        args: list,
        optlist: list,
        pattern: str | None,
    ) -> None:
        """[--min <n>] [<channel or glob>]

        Lists the busiest public channels on this network with user counts
        and topics. Give a channel name for that channel alone, or a glob
        like #linux* to filter. --min hides channels with fewer users.
        """
        if self._is_old_message(msg):
            return
        min_users = 0
        for opt, value in optlist:
            if opt == "min":
                min_users = int(value)
        rows = self._lookup.channels(irc)
        if rows is None:
            self.delivery.error(irc, self._lookup.channels_error(irc))
            return
        self.delivery.reply(
            irc, ircquery.format_channels(rows, pattern=pattern, min_users=min_users)
        )

    channels = wrap(channels, [getopts({"min": "positiveInt"}), optional("something")])

    def model(self, irc: callbacks.Irc, msg: IrcMsg, args: list, channel: str) -> None:
        """[<channel>]

        Says which model answered the bot's last reply in the channel and how
        long ago, next to the chat model the channel is set to use. A runtime
        @config change can be undone by a restart, so the two can differ.
        """
        if self._is_old_message(msg):
            return
        configured = self.registryValue("assistantModel", channel) or "unset"
        served = self.answers.last_model(network_of(irc), channel)
        if served is None:
            self.delivery.reply(
                irc,
                _("No reply in %s since the bot started. Set to: %s.") % (channel, configured),
            )
            return
        name, at = served
        self.delivery.reply(
            irc,
            _("Last reply in %s: %s, %s ago. Set to: %s.")
            % (channel, name, _format_ago(time.time() - at), configured),
        )

    model = wrap(model, ["channel"])

    def inspect(self, irc: callbacks.Irc, msg: IrcMsg, args: list, text: str | None) -> None:
        """[<#channel>] [<question>]

        The bot steps out of character and explains itself, from a record of
        the prompt, settings, history, memories and tool calls behind its last
        few replies here. With no question it explains the latest reply. Name
        another channel only in a private message. Owner only.

        Examples:
          @inspect
          @inspect why did you search the web for that?
          @inspect which part of your prompt makes you so terse?
        """
        if self._is_old_message(msg):
            return
        self._inspector.answer(irc, msg, self._resolve_caller(irc, msg), text or "")

    inspect = wrap(inspect, [("checkCapability", "owner"), optional("text")])

    def botavatar(
        self,
        irc: callbacks.Irc,
        msg: IrcMsg,
        args: list,
        text: str | None,
    ) -> None:
        """[<https url> | clear]

        Shows, sets or clears the bot's own avatar: the IRCv3 metadata
        ``avatar`` key that clients such as Seance show next to its nick.
        Owner only.
        """
        if self._is_old_message(msg):
            return
        text = (text or "").strip()
        if not text:
            ok, value = self._bot_avatar.get(irc)
            if not ok:
                self.delivery.error(irc, _("Could not read my avatar: %s") % value)
            elif value is None:
                self.delivery.reply(irc, _("I have no avatar set."))
            else:
                self.delivery.reply(irc, _("My avatar is %s") % value)
            return
        url = None if text.lower() == "clear" else text
        ok, message = self._bot_avatar.set(irc, url)
        if ok:
            self.delivery.reply(irc, message[0].upper() + message[1:] + ".")
        else:
            self.delivery.error(irc, message[0].upper() + message[1:] + ".")

    botavatar = wrap(botavatar, [("checkCapability", "owner"), optional("text")])

    def names(
        self,
        irc: callbacks.Irc,
        msg: IrcMsg,
        args: list,
        channel: str | None,
    ) -> None:
        """[<channel>]

        Lists who is in <channel> at this moment, including channels the bot has
        not joined (the server hides secret and private channels itself).
        <channel> defaults to the current channel.
        """
        if self._is_old_message(msg):
            return
        target = channel or msg.channel
        if not target or not ircutils.isChannel(target):
            self.delivery.error(irc, _("Give a channel name, like #chan."))
            return
        result = self._lookup.names(irc, target)
        if result is None:
            self.delivery.error(irc, irc_lookup.SILENT)
            return
        if result.error is not None:
            self.delivery.error(irc, f"{target}: {result.error}")
            return
        self.delivery.reply(irc, ircquery.format_names(target, result.nicks))

    names = wrap(names, [optional("something")])

    def usage(
        self,
        irc: callbacks.Irc,
        msg: IrcMsg,
        args: list,
        text: str | None,
    ) -> None:
        """[<nick or #channel>]

        Show API usage statistics.

        No argument in a channel: shows channel stats and your personal stats.
        No argument via PM: shows global overview (admin only).
        <nick>: shows that user's stats (scoped to current channel if in one).
        <#channel>: shows that channel's stats.
        """
        self._usage_report.reply(irc, msg, text.strip() if text else None)

    usage = wrap(usage, [optional("text")])

    def _react(self, irc: callbacks.Irc, msg: IrcMsg, emoji: str) -> bool:
        """Send a +draft/react reaction to ``msg``. Returns True if queued.

        No-ops cleanly when the server lacks message-tags or the incoming
        message has no msgid — caller should fall back to a text reply.
        """
        server_tags = getattr(msg, "server_tags", None) or {}
        msgid = server_tags.get("msgid")
        target = msg.args[0] if msg.args else ""
        if target and not ircutils.isChannel(target):
            # PM: react to the sender, not to the bot's own nick in args[0].
            target = getattr(msg, "nick", "") or target
        if not msgid or not target:
            self.log.info(
                "react_skipped emoji=%s reason=%s server_tag_keys=%s target=%r",
                emoji,
                "no_msgid" if not msgid else "no_target",
                sorted(server_tags.keys()) if server_tags else [],
                target,
            )
            return False
        return self.llm_service.send_reaction(irc, target, msgid, emoji)

    def _ack(
        self,
        irc: callbacks.Irc,
        msg: IrcMsg,
        emoji: str,
        fallback_text: str,
        *,
        prefixNick: bool = False,  # noqa: N803  (mirrors irc.reply kwarg)
    ) -> None:
        """React with `emoji`; fall back to text if the server can't carry it.

        `prefixNick` mirrors the kwarg on `irc.reply` — pass True when the call
        site previously called `irc.reply(text)` with the default prefix, False
        when it explicitly disabled prefixing.
        """
        if not self._react(irc, msg, emoji):
            irc.reply(fallback_text, prefixNick=prefixNick)

    def remind(
        self,
        irc: callbacks.Irc,
        msg: IrcMsg,
        args: list,
        text: str | None,
    ) -> None:
        """[<reminder text> | list | del(ete) <id> [<id>...] | clear]

        Set and manage reminders using natural language. If your reminder
        asks the bot to *do* something (look something up, check a status,
        fetch a URL), it will run that as an LLM query at fire time;
        otherwise it just echoes your text. Reminders marked [auto] in
        `list` are LLM actions.

        `list`, `delete` and `clear` also cover your scheduled tasks, which
        are marked [task]; delete one by the id `list` shows.

        Examples:
          @remind in 30 minutes check the build
          @remind in 2 hours check status of CVE-2026-31431 in Debian
          @remind list
          @remind delete abc1
          @remind clear
          @remind admin list <nick>      (owner only)
          @remind admin del <nick> <id>  (owner only)
          @remind admin clear <nick>     (owner only)
        """
        if self._is_old_message(msg):
            return
        self.reminders.command(irc, msg, self._resolve_caller(irc, msg), text)

    # Gated like its siblings (@ask, @forget). @remind reaches persisted,
    # account-owned rows — reminders and, since the list/cancel merge, scheduled
    # tasks — so it should not be the one command anyone can reach ungated.
    # llm.ask rather than a bucket of its own: action reminders already bill to
    # the ask rate limit at fire time.
    remind = wrap(remind, [("checkCapability", "llm.ask"), optional("text")])


Class = LLM
