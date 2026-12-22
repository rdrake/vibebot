"""LLM plugin implementation."""

from __future__ import annotations

import contextlib
import json
import logging
import mimetypes
import subprocess
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

import supybot.callbacks as callbacks
import supybot.conf as conf
import supybot.httpserver as httpserver
import supybot.ircdb as ircdb
import supybot.ircmsgs as ircmsgs
import supybot.ircutils as ircutils
import supybot.log as log
import supybot.plugin as supybot_plugin
import supybot.registry as registry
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
    meme,
    meme_maker,
    reminders,
    scheduled_tasks,
    status_monitor,
    unattended,
    weather,
)
from .answers import Answers
from .bot_avatar import BotAvatar
from .bot_guard import BotGuard
from .config import migrate_command_prefixes
from .context import ContextConfig, ConversationContext
from .delivery import irc_has_caps
from .executor import LLMExecutor
from .file_host import FileHost
from .identity import UNAUTHENTICATED_KEY_PREFIX, Caller, Identity, account_from_server_tags
from .irc_lookup import network_of
from .line_ids import LineIds
from .memories import Memories
from .persistence import (
    LLMDatabase,
    UsageRank,
    UsageSummary,
)
from .polling import drop_event
from .rate_limits import UNLIMITED_TIERS, RateLimits, tier_of
from .server_replies import ServerReplies
from .service import LLMService
from .sign_on_watch import SignOnWatches
from .tracing import TraceFilter, generate_request_id, request_id
from .turn_log import TurnLog
from .usertz import (
    SOURCE_SET,
    UserTz,
    parse_zone,
)
from .verse import operator, upkeep
from .verse.engine import VerseEngine
from .verse.stores import VerseStores, avatar_place, find_avatar, scene_line
from .verse.storybooks import Storybooks
from .verse.upkeep import VerseUpkeep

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


class PreflightResult(NamedTuple):
    """Result of the shared command preflight check.

    ``blocked`` is True when the command should not proceed (the preflight
    already sent the appropriate error reply and logged usage). ``caller``
    is the Caller resolved for this message; everything after preflight
    reads it rather than ``msg``.
    """

    blocked: bool
    caller: Caller


@dataclass(frozen=True)
class CommandInfo:
    """Metadata for a user-facing command, used to generate help."""

    name: str
    args: str
    description: str
    examples: tuple[str, ...]
    category: str  # "generation", "memory", "utility"


COMMAND_REGISTRY: tuple[CommandInfo, ...] = (
    CommandInfo(
        name="ask",
        args="<question>",
        description=(
            "Ask the AI a question. Supports conversation context "
            "(follow-up questions) and vision (include image URLs)."
        ),
        examples=(
            "@ask What is the capital of France?",
            "@ask Describe this: https://example.com/image.jpg",
            "@ask And what about Germany?  (follow-up using context)",
        ),
        category="generation",
    ),
    CommandInfo(
        name="draw",
        args="<prompt>",
        description="Generate an image from a text description.",
        examples=(
            "@draw A sunset over mountains in watercolor style",
            "@draw A cyberpunk cityscape at night",
        ),
        category="generation",
    ),
    CommandInfo(
        name="meme",
        args="[--font <name>] [--top] <template or image URL> | <caption> [| <caption> ...]",
        description=(
            "Caption one of about a thousand meme templates, or any image by URL. "
            "Name the template, then the captions, separated by |. "
            "'list <word>' finds templates."
        ),
        examples=(
            "@meme drake | left on unread | left on read",
            "@meme distracted boyfriend | me | a new side project | my actual job",
            "@meme list cat",
        ),
        category="generation",
    ),
    CommandInfo(
        name="story",
        args="<brief>",
        description=(
            "Generate an illustrated page (prose plus a few AI illustrations) and "
            "post a link when it's ready. Tells an illustrated tale OR explains a "
            "concept with diagrams as a learning aid. No verse mode needed."
        ),
        examples=(
            "@story an illustrated tale of stinky lads winning the pub quiz",
            "@story explain how photosynthesis works, with diagrams",
        ),
        category="generation",
    ),
    CommandInfo(
        name="forget",
        args="[channel]",
        description=(
            "Clear your volatile memory (conversation context) "
            "for the current or specified channel."
        ),
        examples=("@forget", "@forget #channel"),
        category="memory",
    ),
    CommandInfo(
        name="memories",
        args="[del <id> | edit <id> <text> | clear | cleanup]",
        description=(
            "Manage your non-volatile memory (stored facts the bot "
            "remembers about you across conversations)."
        ),
        examples=(
            "@memories",
            "@memories delete 3",
            "@memories edit 5 corrected fact",
            "@memories clear",
        ),
        category="memory",
    ),
    CommandInfo(
        name="instruct",
        args="[<instruction> | clear]",
        description=(
            "Set persistent instructions that shape how @ask responds to you. "
            "Your instruction is prepended to the system prompt."
        ),
        examples=(
            "@instruct You are Captain Picard. Respond in character.",
            "@instruct Respond only in haiku",
            "@instruct clear",
            "@instruct",
        ),
        category="memory",
    ),
    CommandInfo(
        name="avatar",
        args="[<persona> | clear]",
        description=(
            "Set the persona that shapes your avatar in verse-enabled channels. "
            "Independent of @instruct — this only affects the verse, not @ask."
        ),
        examples=(
            "@avatar A moss-covered tree spirit who speaks in riddles.",
            "@avatar clear",
            "@avatar",
        ),
        category="memory",
    ),
    CommandInfo(
        name="remind",
        args="[<text> | list | del <id> | clear | admin <list|del|clear> <nick> [<id>...]]",
        description="Set and manage reminders using natural language.",
        examples=(
            "@remind in 30 minutes check the build",
            "@remind list",
            "@remind delete abc1",
            "@remind clear",
            "@remind admin list someone",
            "@remind admin del someone abc1",
            "@remind admin clear someone",
        ),
        category="utility",
    ),
    CommandInfo(
        name="tz",
        args="[<zone> | clear]",
        description=(
            "Set your time zone so a reminder for 9am fires at 9am your time. "
            "Use an IANA name like America/Toronto. Unset, reminders go by your "
            "client's clock if it answers CTCP TIME, else UTC."
        ),
        examples=("@tz America/Toronto", "@tz Europe/London", "@tz clear", "@tz"),
        category="utility",
    ),
    CommandInfo(
        name="usage",
        args="[nick | #channel]",
        description="Show API usage statistics.",
        examples=("@usage", "@usage someone", "@usage #channel"),
        category="utility",
    ),
    CommandInfo(
        name="verseopt",
        args="<in|out>",
        description=(
            "Opt your avatar in or out of the verse for this channel. "
            "Requires the llm.verse capability."
        ),
        examples=("@verseopt in", "@verseopt out"),
        category="utility",
    ),
    CommandInfo(
        name="verse",
        args="",
        description=(
            "Show your current scene one-liner in the verse. "
            "Requires the llm.verse capability and a verse-enabled channel."
        ),
        examples=("@verse",),
        category="utility",
    ),
    CommandInfo(
        name="rp",
        args="<text>",
        description=(
            "Roleplay: take one in-character verse turn as your avatar (persona, "
            "scene, narrative tools). A bare canon mention only grounds a normal "
            "reply now — use @rp to opt into roleplay. Requires the llm.verse "
            "capability and a verse-enabled channel."
        ),
        examples=("@rp Archie kicks the door open and bellows for the lads",),
        category="utility",
    ),
    CommandInfo(
        name="look",
        args="[<target>]",
        description=(
            "Show your current scene, or describe a named entity in the verse. "
            "Requires the llm.verse capability and a verse-enabled channel."
        ),
        examples=("@look", "@look The Clearing", "@look alice"),
        category="utility",
    ),
    CommandInfo(
        name="who",
        args="",
        description=(
            "List active avatars and their locations in the verse. "
            "Requires the llm.verse capability and a verse-enabled channel."
        ),
        examples=("@who",),
        category="utility",
    ),
    CommandInfo(
        name="versedump",
        args="[#channel] [--format=json]",
        description=(
            "Dump the full verse state for a channel as JSON. Requires the llm.verse.gm capability."
        ),
        examples=("@versedump", "@versedump #afnet", "@versedump #afnet --format=json"),
        category="utility",
    ),
    CommandInfo(
        name="versepurge",
        args="[#channel] [token]",
        description=(
            "Wipe the verse store for a channel. "
            "First call issues a confirmation token; second call with the token performs the wipe. "
            "Requires the llm.verse.gm capability."
        ),
        examples=("@versepurge #afnet", "@versepurge #afnet a1b2c3"),
        category="utility",
    ),
    CommandInfo(
        name="versecompact",
        args="<channel>",
        description=(
            "Manually run retention compaction for a channel: summarise old "
            "events into a single digest entry. Requires the llm.verse.gm capability."
        ),
        examples=("@versecompact #afnet",),
        category="utility",
    ),
    CommandInfo(
        name="versedit",
        args="<verb> <args...> [#channel]",
        description=(
            "Edit the verse universe: add/pin/unpin/set/name/desc/retire/restore/"
            "relate/unrelate/event/editevent/delevent/show. "
            "Requires the llm.verse.edit capability."
        ),
        examples=(
            "@versedit add npc Assgas Archie :: Y11 windbag",
            "@versedit pin Assgas Archie",
            "@versedit retire #42",
        ),
        category="utility",
    ),
    CommandInfo(
        name="canon",
        args="<lock|unlock|forget> <name>",
        description=(
            "Lock or release a character as durable canon (always remembered, "
            "aging-exempt). 'forget' is an alias for 'unlock'. "
            "Requires the llm.verse.edit capability and a verse-enabled channel."
        ),
        examples=("@canon lock Harry", "@canon unlock Harry", "@canon forget Harry"),
        category="utility",
    ),
    CommandInfo(
        name="channels",
        args="[--min <n>] [<channel or glob>]",
        description=(
            "List the busiest public channels on this network with user counts "
            "and topics. A channel name shows that channel; a glob like #linux* "
            "filters; --min hides channels below n users."
        ),
        examples=("@channels", "@channels #linux", "@channels --min 5 #linux*"),
        category="utility",
    ),
    CommandInfo(
        name="botavatar",
        args="[<https url> | clear]",
        description=(
            "Show, set or clear the bot's own profile picture (the IRCv3 metadata "
            "avatar key). Owner only."
        ),
        examples=(
            "@botavatar",
            "@botavatar https://example.net/vibebot.png",
            "@botavatar clear",
        ),
        category="utility",
    ),
    CommandInfo(
        name="model",
        args="[<channel>]",
        description=(
            "Show which model answered the bot's last reply in a channel and how "
            "long ago, next to the chat model the channel is set to use."
        ),
        examples=("@model", "@model #tv"),
        category="utility",
    ),
    CommandInfo(
        name="names",
        args="[<channel>]",
        description=(
            "List who is in a channel at this moment, including channels the bot has "
            "not joined. Defaults to the current channel."
        ),
        examples=("@names", "@names #linux"),
        category="utility",
    ),
)


class LLMHTTPCallback(httpserver.SupyHTTPServerCallback):
    """HTTP callback to serve LLM-generated files (images, code)."""

    name = "LLM"
    public = True

    def __init__(self, plugin: LLM) -> None:
        """Initialize with plugin reference."""
        super().__init__()
        self._plugin = plugin

    def _get_web_dir(self) -> str:
        """Get the web directory for LLM files."""
        http_root = self._plugin.registryValue("httpRoot")
        if http_root:
            return http_root
        return conf.supybot.directories.data.web.dirize("llm")

    def doGet(self, handler: httpserver.RequestHandler, path: str) -> None:  # noqa: N802
        """Serve static files from LLM web directory."""
        # Remove leading slash
        path = path.lstrip("/")

        # No index page — help docs are on GitHub Pages
        if path == "":
            handler.send_response(404)
            handler.end_headers()
            return

        # Security: prevent directory traversal (early check before path operations)
        if ".." in path or path.startswith("/"):
            handler.send_response(403)
            handler.end_headers()
            return

        web_dir = Path(self._get_web_dir())
        filepath = web_dir / path

        # Security: resolve symlinks and verify path is under web root
        try:
            resolved_web_dir = web_dir.resolve()
            resolved_filepath = filepath.resolve()

            # Ensure resolved path is under web directory (Python 3.9+)
            if not resolved_filepath.is_relative_to(resolved_web_dir):
                handler.send_response(403)
                handler.end_headers()
                return
        except OSError, ValueError:
            handler.send_response(403)
            handler.end_headers()
            return

        # Check file exists
        if not resolved_filepath.is_file():
            handler.send_response(404)
            handler.end_headers()
            return

        # Determine content type
        content_type, _ = mimetypes.guess_type(str(resolved_filepath))
        if content_type is None:
            content_type = "application/octet-stream"

        try:
            with open(resolved_filepath, "rb") as f:
                content = f.read()

            handler.send_response(200)
            handler.send_header("Content-Type", content_type)
            handler.send_header("Content-Length", str(len(content)))
            handler.end_headers()
            handler.wfile.write(content)
        except BrokenPipeError, ConnectionResetError:
            # Client disconnected - this is normal, ignore silently
            pass
        except OSError:
            try:
                handler.send_response(500)
                handler.end_headers()
            except BrokenPipeError, ConnectionResetError:
                pass


def _patch_irc_dojoin(plugin: LLM) -> None:
    """Replace supybot.irclib.Irc.doJoin to skip slow auto-queries on JOIN.

    Why: Limnoria's stock doJoin queues MODE +b (ban-list) and a WHO sync on
    every channel join. Nothing in this codebase reads ban state, and on
    servers with account-tag + extended-join the WHO is redundant — both
    queries serialize behind connection registration and meaningfully delay
    startup notification on rejoin.

    The patch always drops MODE +b and conditionally drops the WHO (gated by
    :meth:`LLM._will_skip_auto_who`). The plain MODE <channel> query is kept
    because Limnoria reads channel-mode state in many places.

    Re-patches on every plugin __init__ so the closure tracks the current
    LLM instance after a reload. Cheap; the patch is global to all Irc
    instances, so a multi-instance LLM plugin would have the last-init
    instance win — not a real concern for this single-plugin deployment.
    """
    from supybot import irclib, ircmsgs

    def doJoin(self, msg):  # noqa: N802
        if msg.nick != self.nick:
            return
        channel = msg.args[0]
        skip_who = plugin._will_skip_auto_who(self)
        if not skip_who:
            self.queueMsg(ircmsgs.who(channel, args=("%tuhnairf,1",)))
            # Track start of WHO sync so do315 can compute elapsed time.
            self.startedSync[channel] = time.time()
        self.queueMsg(ircmsgs.mode(channel))  # plain channel modes; ends with 329
        # Always skip MODE +b — nothing in the codebase reads ban-list state.
        # If WHO is skipped, do NOT touch startedSync — do315 will never arrive
        # and the dict would leak across rejoins.

    irclib.Irc.doJoin = doJoin


# Draft caps irc_lookup kind=history, delete_last_reply, file host uploads and
# the bot's own avatar (set_bot_avatar, @botavatar) need. Limnoria's list has none of them, and AfterNET (Nefarious) gates
# CHATHISTORY and REDACT on theirs. Requested like draft/multiline: only with
# experimentalExtensions.
_EXTRA_EXPERIMENTAL_CAPS = frozenset(
    {"draft/authtoken", "draft/chathistory", "draft/message-redaction", "draft/metadata-2"}
)


def _patch_request_caps() -> None:
    """Widen the capability sets Limnoria requests from.

    Its CAP LS handler asks for the experimental set when
    experimentalExtensions is on, but its CAP NEW handler reads only
    REQUEST_CAPABILITIES, and AfterNET's bouncer advertises draft/multiline by
    CAP NEW after SASL. So with the setting on, the experimental set joins the
    standard one, and the stock handlers do the rest.
    """
    from supybot import irclib

    experimental = set(irclib.Irc.REQUEST_EXPERIMENTAL_CAPABILITIES) | _EXTRA_EXPERIMENTAL_CAPS
    irclib.Irc.REQUEST_EXPERIMENTAL_CAPABILITIES = experimental
    if conf.supybot.protocols.irc.experimentalExtensions():
        irclib.Irc.REQUEST_CAPABILITIES = set(irclib.Irc.REQUEST_CAPABILITIES) | experimental


def _format_ago(seconds: float) -> str:
    """Compact age for @model: 45s, 12m, 3h, 2d."""
    seconds = max(0, int(seconds))
    for size, unit in ((86400, "d"), (3600, "h"), (60, "m")):
        if seconds >= size:
            return f"{seconds // size}{unit}"
    return f"{seconds}s"


class LLM(ServerReplies, callbacks.Plugin):
    """AI-powered commands backed by Anthropic and xAI models.

    Provides ask, code, draw commands with multi-provider support.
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

        if migrate_command_prefixes():
            self.log.warning(
                "commandPrefixes was the old default '. @'; now '@', so the bot "
                "may start a line with '.'. Set it back to '. @' to undo."
            )

        # Global concurrency cap for all LLM I/O. See
        # docs/adr/0001-threads-and-one-cap-on-model-calls.md
        self._llm_executor = LLMExecutor(
            max_concurrency=_MAX_CONCURRENT_LLM_CALLS,
            log=self.log,
        )

        self.startup_time = time.time()  # Track startup for ZNC playback filtering
        self.build_info = self._get_build_info()

        # Initialize database for persistence (before context, which loads from DB)
        self.db = LLMDatabase(str(Path(conf.supybot.directories.data()) / "LLM.db"))

        _patch_irc_dojoin(self)
        _patch_request_caps()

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
        self._sign_on_watches = SignOnWatches(self, self._lookup)
        self._bot_avatar = BotAvatar(self._lookup, self.log)
        self.file_host = FileHost(self._lookup, self.log)

        stores = VerseStores(Path(conf.supybot.directories.data()) / "verse")
        self._verse = VerseEngine(self, stores)
        self._storybooks = Storybooks(self, self._verse)
        self._verse_upkeep = VerseUpkeep(self, self._verse)
        self._purge_tokens = operator.PurgeTokens()

        # Arm the agenda wakeup from the persisted rows. Overdue reminders
        # and tasks come due on its first tick, never inside __init__.
        self.agenda_runner.arm()

        # Startup notification tracking
        self._pending_channels: set[str] = set()
        self._startup_notified: bool = False

        # Only register HTTP callback if using Limnoria's built-in web directory
        # (i.e., httpRoot is not configured). When httpRoot is set, an external
        # web server (e.g., nginx) is expected to serve files from that path.
        if not self.registryValue("httpRoot"):
            self._http_callback = LLMHTTPCallback(self)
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

        # Clean up expired reminders from database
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
            "llm_startup_check",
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
        if msg.command != "PRIVMSG" or len(msg.args) < 2:
            return msg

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
        if msg.prefix and not ircutils.strEqual(irc.nick, msg.nick):
            prefix_chars = conf.supybot.reply.whenAddressedBy.chars()
            if not text or text[0] not in prefix_chars:
                msg.tag("addressed", "")

        return msg

    def doPrivmsg(self, irc: callbacks.Irc, msg: IrcMsg) -> None:  # noqa: N802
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
        # (preflight, account resolution, rate-limit identity) calls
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
            prefix_chars = conf.supybot.reply.whenAddressedBy.chars()
            if text[0] in prefix_chars:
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
        self.turn_log.add_chatter(self._resolve_caller(irc, msg), channel, line)

    def _will_skip_auto_who(self, irc: callbacks.Irc) -> bool:
        """Return True iff the auto-WHO on channel join should be suppressed.

        Gate: both 'account-tag' AND 'extended-join' IRCv3 caps must be ACK'd
        (account-tag rides on PRIVMSG-class messages; extended-join rides on
        JOIN itself — together they obviate the auto-WHO scan).
        """
        return irc_has_caps(irc, "account-tag", "extended-join")

    def doJoin(self, irc: callbacks.Irc, msg: IrcMsg) -> None:  # noqa: N802
        """Track channels the bot is joining for startup notification.

        When the bot joins a channel, we add it to _pending_channels.
        The channel is removed when we receive do315 (end of WHO).

        If the auto-WHO on join is being suppressed (account-tag + extended-join),
        do315 will never fire — so we must NOT add to
        _pending_channels here. The do376 2-second fallback (line 828) is then
        responsible for firing the startup notification.
        """
        if not ircutils.strEqual(irc.nick, msg.nick):
            return
        if self._will_skip_auto_who(irc):
            return
        channel = msg.args[0]
        self._pending_channels.add(channel)

    def do315(self, irc: callbacks.Irc, msg: IrcMsg) -> None:  # noqa: N802
        """Handle end of WHO reply (channel sync complete).

        When a channel finishes syncing (WHO complete), remove it from
        pending channels. When all channels are synced and we haven't
        notified yet, send the startup notification.
        """
        channel = msg.args[1]
        self._lookup.replies.close("who", network_of(irc), channel)
        self._pending_channels.discard(channel)

        if not self._pending_channels and not self._startup_notified:
            self._send_startup_notification(irc)
            self._startup_notified = True

    def do376(self, irc: callbacks.Irc, msg: IrcMsg) -> None:  # noqa: N802
        """Handle end of MOTD (connection established).

        Reset startup tracking state on reconnection so we send a fresh
        notification. Also handles case where bot has no channels configured.
        """
        self._pending_channels.clear()
        self._startup_notified = False
        if hasattr(self, "db"):
            self._sign_on_watches.resend(irc)
        self._ensure_rejoin_loaded(irc)

        # If no channels are configured, send notification immediately
        # (we need to check after a short delay to allow channel joins to start)
        def check_no_channels() -> None:
            if not self._pending_channels and not self._startup_notified:
                self._send_startup_notification(irc)
                self._startup_notified = True

        # Schedule check after 2 seconds to allow join commands to be processed
        drop_event("llm_startup_check")
        schedule.addEvent(check_no_channels, time.time() + 2, name="llm_startup_check")

    def _ensure_rejoin_loaded(self, irc: callbacks.Irc) -> None:
        """Load the companion Rejoin plugin unless it is loaded or switched off.

        The bot may say lines starting with ".", which is ChanServ's trigger,
        so it can be kicked or banned by ChanServ's games; Rejoin gets it back.
        A bot.conf that has never heard of Rejoin gets it loaded and recorded
        as loaded. One that says ``supybot.plugins.Rejoin: False``, which is
        what ``@unload Rejoin`` writes, is left alone.
        """
        if irc.getCallback("Rejoin") is not None:
            return
        try:
            if not conf.supybot.plugins.get("Rejoin")():
                return
        except registry.NonExistentRegistryEntry:
            if str(registry._cache.get("supybot.plugins.Rejoin", "")).strip().lower() == "false":
                return
        try:
            module = supybot_plugin.loadPluginModule("Rejoin")
            supybot_plugin.loadPluginClass(irc, module)
        except Exception:
            self.log.exception("Could not load the Rejoin plugin")
            return
        conf.registerPlugin("Rejoin", True)
        self.log.warning("Loaded the Rejoin plugin, which bot.conf did not load.")

    def _send_startup_notification(self, irc: callbacks.Irc) -> None:
        """Send startup notification PM to bot owner.

        Message format: VibeBot started | N channel(s) | YYYY-MM-DD HH:MM:SS UTC
        """
        # Remove the scheduled check event if it exists
        drop_event("llm_startup_check")

        # Find users with owner capability.
        users_mod = getattr(ircdb, "users", None)
        users_map = getattr(users_mod, "users", {})
        owners = [user.name for user in users_map.values() if "owner" in user.capabilities]
        if not owners:
            self.log.warning("No bot owner configured, skipping startup notification")
            return
        # An owner account named like the bot would make this a PM to itself.
        owners = [name for name in owners if not ircutils.strEqual(name, irc.nick)]
        if not owners:
            self.log.warning(
                "The only bot owner shares the bot's nick, skipping startup notification"
            )
            return

        owner = owners[0]
        channel_count = len(irc.state.channels)
        timestamp = datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S UTC")
        plural = "s" if channel_count != 1 else ""
        message = f"VibeBot started | {channel_count} channel{plural} | {timestamp}"

        irc.queueMsg(ircmsgs.privmsg(owner, message))
        self.log.info("Startup notification sent to %s", owner)

    @staticmethod
    def _get_build_info() -> str:
        """Get version and git commit SHA for context prompt.

        Returns:
            Build string like "v0.1.0 (abc1234)" or just "v0.1.0" if git unavailable.
        """
        from . import __version__

        try:
            sha = subprocess.check_output(  # noqa: S603
                ["git", "rev-parse", "--short", "HEAD"],  # noqa: S607
                stderr=subprocess.DEVNULL,
                text=True,
            ).strip()
            return f"v{__version__} ({sha})"
        except subprocess.SubprocessError, FileNotFoundError, OSError:
            return f"v{__version__}"

    def _init_context(self) -> None:
        """Initialize context manager with global defaults (called once at startup).

        Per-channel overrides are read at query time via ``_get_context_config``.
        """
        config = ContextConfig(timeout_minutes=self.registryValue("contextTimeoutMinutes"))
        self.context = ConversationContext(config, db=self.db)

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
        """Return plugin help with documentation URL."""
        names = ", ".join(cmd.name for cmd in COMMAND_REGISTRY)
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
        preflight = self._run_preflight(irc, msg, text, "ask", require_account=False)
        if preflight.blocked:
            return

        self._dispatch_addressed_async(irc, msg, text, preflight, entry_route="invalid_command")

    def _route_addressed_to_assistant(self, irc: callbacks.Irc, msg: IrcMsg, text: str) -> None:
        """Run preflight and dispatch addressed text through ``Answers.ask``."""
        if not ircdb.checkCapability(msg.prefix, "llm.ask"):
            return
        # Bot-loop guard. Wrapped because it runs on every addressed line and
        # a guard that can swallow a reply is worse than the loop it prevents.
        try:
            if not self.bot_guard.allows(irc, msg):
                return
        except Exception:
            self.log.exception("bot loop guard failed nick=%s", getattr(msg, "nick", ""))
        preflight = self._run_preflight(irc, msg, text, "ask", require_account=False)
        if preflight.blocked:
            return
        self._dispatch_addressed_async(irc, msg, text, preflight, entry_route="addressed")

    def _dispatch_addressed_async(
        self,
        irc: callbacks.Irc,
        msg: IrcMsg,
        text: str,
        preflight: PreflightResult,
        *,
        entry_route: str,
    ) -> None:
        """Run addressed-text dispatch in a daemon thread so the IRC driver
        thread is freed to flush the typing indicator immediately.

        ``doPrivmsg`` (nick-addressed text and PMs) and ``invalidCommand``
        (bare ``vibebot foo`` that isn't a known command) are ``do*`` /
        invalid-command callbacks that Limnoria runs **synchronously** inside
        ``Irc.feedMsg`` on the socket driver's thread. That driver only
        flushes its outbound queue *after* the callback returns:
        ``supybot.drivers.Socket._read`` loops ``feedMsg`` over every received
        line, then calls ``_sendIfMsgs`` once at the end. Running the
        multi-second LLM generation inline therefore pins the driver — the
        ``+typing=active`` TAGMSG that ``_begin_typing`` enqueues cannot leave
        the socket until generation finishes, so "is composing" only shows up
        at the same instant as the reply. (Moving ``_begin_typing`` earlier in
        the call chain — already done — can't fix this; the bottleneck is the
        blocked flush, not call ordering.)

        Explicit ``@``-prefixed commands don't lag because Limnoria already
        runs them in a ``CommandThread`` (see ``callbacks.py``), which frees
        the driver to flush right away — that's why ``@ask`` shows typing
        promptly but nick-addressing doesn't. Offloading here mirrors that: a
        daemon ``SupyThread`` runs the dispatch, the callback returns at once,
        and the driver flushes the typing TAGMSG on its next loop iteration.
        LLM concurrency stays bounded by the ``_llm_executor.permit()`` inside
        ``Answers.ask`` (identical to the command path), so this unblocks the
        driver without adding new concurrency.

        Deliberately NOT routed through ``_llm_executor.submit``: that worker
        acquires the concurrency semaphore itself, and ``Answers.ask`` acquires
        it again via ``permit()``, so a submitted dispatch would double-acquire
        and deadlock once the pool fills — ``submit`` guards against exactly
        this nesting with ``RecursiveSubmitError``.
        """
        # Suppress a duplicate of the same addressed line (relay echo / double
        # entry-point) before spending an LLM turn or spawning a second story.
        # Bucket by reply target: two people's PMs never share one.
        if self._recent_dispatches.seen(preflight.caller.reply_target, text):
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
                self.answers.ask(irc, msg, text, preflight.caller, entry_route=entry_route)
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

    def _run_preflight(
        self,
        irc: callbacks.Irc,
        msg: IrcMsg,
        text: str,
        command: str,
        *,
        require_account: bool,
    ) -> PreflightResult:
        """Shared preflight check for all commands.

        Runs the following sequence:
        1. Caller resolution; an authenticated account is required or
           optional depending on the command.
        2. Tier resolution (owner/admin exempt, then trusted/registered/unregistered).
        3. Per-command, per-tier rate-limit check.

        When any check fails the method sends the appropriate IRC error,
        logs usage with the blocked status, and returns ``blocked=True``.

        Args:
            irc: IRC connection.
            msg: IRC message.
            text: User's prompt text (for usage logging).
            command: Command name (ask, code, draw).
            require_account: If True, an authenticated account is mandatory.

        Returns:
            PreflightResult carrying the resolved Caller, with blocked=False
            if the command should proceed.
        """
        caller = self._resolve_caller(irc, msg)
        if require_account and caller.identity.personal_key is None:
            self.delivery.error(irc, _("You must be identified to use this command."))
            self.db.log_usage(
                caller.identity.raw_nick,
                caller.reply_target,
                command,
                "",
                0,
                0,
                0.0,
                prompt=text,
                status="auth_failure",
            )
            return PreflightResult(blocked=True, caller=caller)

        tier = tier_of(msg.prefix, caller.identity.account)
        key = caller.identity.key
        if tier in UNLIMITED_TIERS or self.rate_limits.use(command, key, tier):
            return PreflightResult(blocked=False, caller=caller)
        window = self.rate_limits.limit(command, tier)[1]
        self.delivery.error(
            irc, _("Rate limit exceeded for %s. Try again in %ds.") % (command, window)
        )
        self.db.log_usage(
            key,
            caller.reply_target,
            command,
            "",
            0,
            0,
            0.0,
            prompt=text,
            status="rate_limited",
        )
        return PreflightResult(blocked=True, caller=caller)

    @staticmethod
    def _month_start_ts() -> float:
        """Return the UNIX timestamp for midnight UTC on the 1st of the current month."""
        return (
            datetime.now(UTC).replace(day=1, hour=0, minute=0, second=0, microsecond=0).timestamp()
        )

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

        pf = self._run_preflight(
            irc,
            msg,
            text,
            "ask",
            require_account=False,
        )
        if pf.blocked:
            return

        self.answers.ask(irc, msg, text, pf.caller, entry_route="ask")

    ask = wrap(ask, [("checkCapability", "llm.ask"), "text"])

    def rp(
        self,
        irc: callbacks.Irc,
        msg: IrcMsg,
        args: list,
        text: str,
    ) -> None:
        """<text> | on | off

        Roleplay: speak or act AS your avatar in the channel's shared story —
        an in-character verse turn (persona, scene, narrative tools). A bare
        mention of canon (a character name, the channel's keyword) no longer
        enters this mode on its own; it only grounds a normal reply in canon.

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
        pf = self._run_preflight(irc, msg, text, "ask", require_account=False)
        if pf.blocked:
            return
        toggle = text.strip().lower()
        if toggle in ("on", "off"):
            self._verse.set_roleplay(pf.caller, toggle == "on")
            if toggle == "on":
                irc.reply(
                    "Roleplay mode ON — just talk and I'll answer in character. "
                    "`@rp off` to stop; a leading `//` slips one message OOC.",
                    prefixNick=False,
                )
            else:
                irc.reply("Roleplay mode off — back to normal chat.", prefixNick=False)
            return
        self.answers.ask(irc, msg, text, pf.caller, entry_route="rp_command", roleplay=True)

    rp = wrap(rp, [("checkCapability", "llm.verse"), "text"])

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

        pf = self._run_preflight(
            irc,
            msg,
            text,
            "draw",
            require_account=True,
        )
        if pf.blocked:
            return
        self.answers.draw(irc, msg, text, pf.caller)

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

        pf = self._run_preflight(irc, msg, text, "meme", require_account=True)
        if pf.blocked:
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
                context = self.answers.facts_for_picture(pf.caller, text) if picks else None
                hosted, error = self._memes.make(
                    pf.caller, template_query, lines, options, context=context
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

    def story(
        self,
        irc: callbacks.Irc,
        msg: IrcMsg,
        args: list,
        text: str,
    ) -> None:
        """<brief>

        Generate an illustrated page from your description and post a link when
        it's ready. Either tells an illustrated tale OR explains a concept with
        diagrams as a learning aid — picks the mode from your brief. Draws a few
        AI illustrations, no verse mode required. Same image-spend gate as @draw
        (authenticated + llm.draw).

        Examples:
          @story an illustrated tale of stinky lads winning the pub quiz
          @story explain how photosynthesis works, with diagrams
        """
        # Skip ZNC playback messages
        if self._is_old_message(msg):
            return

        pf = self._run_preflight(irc, msg, text, "story", require_account=True)
        if pf.blocked:
            return
        caller = pf.caller
        channel = caller.reply_target

        brief = (text or "").strip()
        if not brief:
            self.delivery.error(irc, _("Tell me what the story should be about."))
            return

        # Per-account cooldown (shared with verse_storybook), reserve-at-start.
        if not self._storybooks.reserve(caller.identity.account, channel):
            self.delivery.error(irc, _("Storybook cooldown is active — try again in a bit."))
            return

        # Fire-and-return: the page is rendered + posted asynchronously, so the
        # user gets the link when it's ready with no interim chatter (mirrors
        # the verse_storybook UX). Persona is the caller's avatar voice if set.
        persona = self._verse.persona(caller.identity)
        self._storybooks.submit(caller=caller, persona=persona, brief=brief)

    story = wrap(story, [("checkCapability", "llm.draw"), "text"])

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
        # The channel-wide clear wipes the shared recent-history for EVERYONE in
        # the channel, so only allow it from within that same channel. Otherwise
        # any user could wipe an arbitrary channel's context from PM on demand
        # (griefing). A cross-channel / PM request still clears the caller's own
        # thread above; it just can't nuke a channel it isn't in.
        if ircutils.isChannel(channel) and channel == origin:
            # Stale bot text in the shared context poisons everyone's
            # follow-ups, and the shared window repopulates as people talk.
            self.context.clear_channel(channel)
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
            if self._run_preflight(irc, msg, text, "ask", require_account=False).blocked:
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

    def _memories_list(self, irc: callbacks.Irc, nick: str, display_name: str) -> None:
        """List memories for a user using Limnoria's built-in pagination."""
        rows = self.db.get_memories(nick)
        if not rows:
            irc.reply(f"No memories stored for {display_name}.", prefixNick=False)
            return
        items = [f"[{r.id}] {r.fact}" for r in rows]
        irc.replies(items, joiner=" | ", prefixNick=False)

    memories = wrap(memories, [optional("text")])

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
        target = text.strip() if text else None

        # Strip IRC status prefixes (@op, +voice, %halfop) from nick targets
        if target and not ircutils.isChannel(target):
            target = target.lstrip("@+%")
        if target and ircutils.isChannel(target):
            self._usage_for_channel(irc, msg, target)
        elif target:
            self._usage_for_nick(irc, msg, target)
        elif msg.channel:
            self._usage_channel(irc, msg)
        else:
            if not ircdb.checkCapability(msg.prefix, "admin"):
                irc.error(_("You need the 'admin' capability to view global usage stats."))
                return
            self._usage_global(irc, msg)

    usage = wrap(usage, [optional("text")])

    def _usage_global(self, irc: callbacks.Irc, msg: IrcMsg) -> None:
        """Show global usage overview via PM (admin only)."""
        # Today: midnight UTC
        today_midnight = (
            datetime.now(UTC).replace(hour=0, minute=0, second=0, microsecond=0).timestamp()
        )

        # This month: first of month midnight UTC
        month_start = self._month_start_ts()

        today = self.db.get_usage_summary(since=today_midnight)
        month = self.db.get_usage_summary(since=month_start)
        top_users = self.db.get_usage_by_nick(since=month_start, limit=5)
        top_channels = self.db.get_usage_by_channel(since=month_start, limit=5)

        # Format response
        parts = []
        parts.append(f"Today: ${today.total_cost:.4f} ({today.total_requests} requests)")
        parts.append(f"This month: ${month.total_cost:.4f} ({month.total_requests} requests)")

        if top_users:
            # Show the nick, not the unauthenticated storage key's "!" prefix.
            user_parts = [
                f"{u.name.removeprefix(UNAUTHENTICATED_KEY_PREFIX)} ${u.total_cost:.4f}"
                for u in top_users
            ]
            parts.append(f"Top users: {', '.join(user_parts)}")

        if top_channels:
            chan_parts = [f"{c.name} ${c.total_cost:.4f}" for c in top_channels]
            parts.append(f"Top channels: {', '.join(chan_parts)}")

        # Global context stats
        ctx_global = self.context.get_stats()
        parts.append(
            f"Context: {ctx_global['active_conversations']} conversations,"
            f" {ctx_global['total_messages']} messages"
        )

        # LLM executor utilization (running/queued/max).
        ex = self._llm_executor
        parts.append(f"executor: {ex.running()}/{ex.queued()}/{ex.max_concurrency}")

        irc.reply(" | ".join(parts), private=True)

    @staticmethod
    def _usage_text(label: str, summary: UsageSummary, rank: UsageRank, group: str) -> str:
        """``label: $cost (N requests, rank r/t group)``; no rank without usage."""
        ranked = f", rank {rank.rank}/{rank.total} {group}" if rank.rank > 0 else ""
        return f"{label}: ${summary.total_cost:.4f} ({summary.total_requests} requests{ranked})"

    def _channel_usage_text(self, channel: str, since: float) -> str:
        return self._usage_text(
            f"{channel} this month",
            self.db.get_usage_summary_for_channel(channel, since=since),
            self.db.get_channel_rank(channel, since=since),
            "channels",
        )

    def _nick_usage_text(self, label: str, key: str, channel: str | None, since: float) -> str:
        return self._usage_text(
            label,
            self.db.get_usage_summary_for_nick(key, since=since, channel=channel),
            self.db.get_nick_rank(key, since=since, channel=channel),
            "users",
        )

    def _usage_channel(self, irc: callbacks.Irc, msg: IrcMsg) -> None:
        """Show channel and personal usage stats in-channel."""
        channel = msg.channel
        identity = self._resolve_caller(irc, msg).identity
        since = self._month_start_ts()

        ctx_cfg = self.turn_log.context_config(channel)
        ctx_stats = self.context.get_user_stats(identity.key, channel, config=ctx_cfg)
        if ctx_stats["message_count"] == 0:
            ctx_part = "Context: empty"
        else:
            minutes = ctx_stats["seconds_until_expiry"] // 60
            ctx_part = f"Context: {ctx_stats['message_count']}/{ctx_stats['max_messages']} msgs"
            ctx_part += f", expires in {minutes}m" if minutes > 0 else ", expiring soon"

        chan_part = self._channel_usage_text(channel, since)
        nick_part = self._nick_usage_text("You", identity.key, channel, since)
        irc.reply(f"{chan_part} | {nick_part} | {ctx_part}", prefixNick=False)

    def _usage_for_nick(self, irc: callbacks.Irc, msg: IrcMsg, nick: str) -> None:
        """Show usage stats for a specific nick.

        Resolves the target nick to a NickServ account before querying the
        database, so ``@usage OldNick`` finds stats logged under the account.
        The display still uses the nick the caller typed.
        """
        channel = msg.channel
        scope = f" in {channel}" if channel else ""
        key = self._resolve_nick_to_identity(irc, nick)
        text = self._nick_usage_text(
            f"{nick}{scope} this month", key, channel, self._month_start_ts()
        )
        irc.reply(text, prefixNick=False)

    def _usage_for_channel(self, irc: callbacks.Irc, msg: IrcMsg, channel: str) -> None:
        """Show usage stats for a specific channel."""
        irc.reply(self._channel_usage_text(channel, self._month_start_ts()), prefixNick=False)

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

    # =========================================================================
    # Verse subsystem
    # =========================================================================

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

    # ------------------------------------------------------------------
    # Helpers shared by @verse / @look / @who
    # ------------------------------------------------------------------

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

    # ------------------------------------------------------------------
    # @verse — show caller's current scene one-liner
    # ------------------------------------------------------------------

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

    # ------------------------------------------------------------------
    # @look [target] — scene or entity description
    # ------------------------------------------------------------------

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

    # ------------------------------------------------------------------
    # @who — list active avatars and their locations
    # ------------------------------------------------------------------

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

    # ------------------------------------------------------------------
    # @canon lock|unlock|forget <name> — author-gated durable canon
    # ------------------------------------------------------------------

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

    # ------------------------------------------------------------------
    # @versedump #chan [--format=json]  — owner dump of full verse state
    # ------------------------------------------------------------------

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

    # ------------------------------------------------------------------
    # @versedit <verb> <args...> [#channel]  — operator universe editing
    # ------------------------------------------------------------------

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

    # ------------------------------------------------------------------
    # @versepurge #chan [token]  — wipe a channel's verse with 2-step confirm
    # ------------------------------------------------------------------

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

    # ------------------------------------------------------------------
    # @versecompact — manual retention compaction (E4)
    # ------------------------------------------------------------------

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
            # Inside the executor cap like every other blocking LLM call —
            # this used to be the only one that bypassed it.
            with self._allow_concurrent(), self._llm_executor.permit():
                outcome, _ = self._verse_upkeep.compact(channel, run_aging=False)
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


Class = LLM
