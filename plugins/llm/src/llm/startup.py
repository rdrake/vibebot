"""What happens once, when the bot connects: the owner is told and Rejoin loads."""

from __future__ import annotations

import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

import supybot.callbacks as callbacks
import supybot.conf as conf
import supybot.ircdb as ircdb
import supybot.ircmsgs as ircmsgs
import supybot.ircutils as ircutils
import supybot.plugin as supybot_plugin
import supybot.registry as registry
import supybot.schedule as schedule

from .delivery import multiline_negotiated
from .limnoria_patches import joins_without_who
from .polling import drop_event

if TYPE_CHECKING:
    import logging

    from .persistence import LLMDatabase

CHECK_EVENT = "llm_startup_check"
# Long enough for the joins that follow the MOTD to have been sent.
_JOIN_GRACE_SECONDS = 2
COMMITS_FILE = Path(__file__).parent / "commits.txt"
_COMPARE_URL = "https://github.com/rdrake/vibebot/compare"
_MAX_CHANGES = 8  # listed by name; the link has the rest


class Commit(NamedTuple):
    sha: str
    subject: str

    @property
    def short(self) -> str:
        return self.sha[:7]


class StartupNotice:
    """A PM to the owner per connection, when the channels have been joined.

    It names the commit the bot runs. The first one after a deploy also lists
    what changed since the commit the owner last heard of.
    """

    def __init__(self, log: logging.Logger, db: LLMDatabase, commits: list[Commit]) -> None:
        self._log = log
        self._db = db
        self._commits = commits
        self._joining: set[str] = set()
        self._sent = False

    def on_connected(self, irc: callbacks.Irc) -> None:
        """End of the MOTD: start afresh.

        A join that gets no WHO is never seen to finish, and a bot with no
        channels joins none, so the timer sends the notice for both.
        """
        self._joining.clear()
        self._sent = False
        drop_event(CHECK_EVENT)
        schedule.addEvent(
            lambda: self._send_if_joined(irc), time.time() + _JOIN_GRACE_SECONDS, name=CHECK_EVENT
        )

    def on_join(self, irc: callbacks.Irc, nick: str, channel: str) -> None:
        """Wait for the WHO of a channel the bot joins, where there is one."""
        if ircutils.strEqual(irc.nick, nick) and not joins_without_who(irc):
            self._joining.add(channel)

    def on_joined(self, irc: callbacks.Irc, channel: str) -> None:
        """End of a channel's WHO."""
        self._joining.discard(channel)
        self._send_if_joined(irc)

    def _send_if_joined(self, irc: callbacks.Irc) -> None:
        if not self._joining and not self._sent:
            self._send(irc)
            self._sent = True

    def _send(self, irc: callbacks.Irc) -> None:
        """Send startup notification PM to bot owner.

        Message format: VibeBot started | N channel(s) | YYYY-MM-DD HH:MM:SS UTC | commit
        """
        # Remove the scheduled check event if it exists
        drop_event("llm_startup_check")

        # Find users with owner capability.
        users_mod = getattr(ircdb, "users", None)
        users_map = getattr(users_mod, "users", {})
        owners = [user.name for user in users_map.values() if "owner" in user.capabilities]
        if not owners:
            self._log.warning("No bot owner configured, skipping startup notification")
            return
        # An owner account named like the bot would make this a PM to itself.
        owners = [name for name in owners if not ircutils.strEqual(name, irc.nick)]
        if not owners:
            self._log.warning(
                "The only bot owner shares the bot's nick, skipping startup notification"
            )
            return

        owner = owners[0]
        channel_count = len(irc.state.channels)
        timestamp = datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S UTC")
        plural = "s" if channel_count != 1 else ""
        message = f"VibeBot started | {channel_count} channel{plural} | {timestamp}"
        if self._commits:
            message += f" | {self._commits[0].short}"

        lines = [ircmsgs.privmsg(owner, line) for line in (message, *self._what_changed())]
        if len(lines) > 1 and multiline_negotiated(irc):
            proxy = callbacks.ReplyIrcProxy(irc, lines[0])
            proxy.queueMultilineBatches(lines, owner, owner, concat=False)
        else:
            for line in lines:
                irc.queueMsg(line)
        if self._commits:
            self._db.set_announced_commit(self._commits[0].sha)
        self._log.info("Startup notification sent to %s", owner)

    def _what_changed(self) -> list[str]:
        """The commits since the last one announced, newest first."""
        before = self._db.announced_commit()
        if not self._commits or not before or before == self._commits[0].sha:
            return []
        now = self._commits[0].short
        lines = [f"Updated from {before[:7]} to {now}: {_COMPARE_URL}/{before[:7]}...{now}"]
        shas = [commit.sha for commit in self._commits]
        if before not in shas:  # a rollback, or too long ago: only the link can tell
            return lines
        new = self._commits[: shas.index(before)]
        lines += [f"- {commit.subject}" for commit in new[:_MAX_CHANGES]]
        if len(new) > _MAX_CHANGES:
            lines.append(f"- and {len(new) - _MAX_CHANGES} more")
        return lines


def ensure_rejoin_loaded(irc: callbacks.Irc, log: logging.Logger) -> None:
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
        log.exception("Could not load the Rejoin plugin")
        return
    conf.registerPlugin("Rejoin", True)
    log.warning("Loaded the Rejoin plugin, which bot.conf did not load.")


def recent_commits() -> list[Commit]:
    """The commit the bot runs and those before it, newest first.

    A checkout asks git. The Docker image has no git and no history, so its
    build leaves ``commits.txt`` there (``make commits``). Empty when neither
    is to be had.
    """
    try:
        text = subprocess.check_output(  # noqa: S603
            ["git", "log", "--first-parent", "-100", "--format=%H %s"],  # noqa: S607
            cwd=COMMITS_FILE.parent,
            stderr=subprocess.DEVNULL,
            text=True,
        )
    except subprocess.SubprocessError, OSError:
        try:
            text = COMMITS_FILE.read_text(encoding="utf-8")
        except OSError:
            return []
    return [Commit(*line.split(" ", 1)) for line in text.splitlines() if " " in line]


def build_info(commits: list[Commit]) -> str:
    """The version and commit for the context prompt, like "v0.1.0 (abc1234)"."""
    from . import __version__

    return f"v{__version__} ({commits[0].short})" if commits else f"v{__version__}"
