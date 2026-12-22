"""What happens once, when the bot connects: the owner is told and Rejoin loads."""

from __future__ import annotations

import subprocess
import time
from datetime import UTC, datetime
from typing import TYPE_CHECKING

import supybot.conf as conf
import supybot.ircdb as ircdb
import supybot.ircmsgs as ircmsgs
import supybot.ircutils as ircutils
import supybot.plugin as supybot_plugin
import supybot.registry as registry
import supybot.schedule as schedule

from .limnoria_patches import joins_without_who
from .polling import drop_event

if TYPE_CHECKING:
    import logging

    from supybot import callbacks

CHECK_EVENT = "llm_startup_check"
# Long enough for the joins that follow the MOTD to have been sent.
_JOIN_GRACE_SECONDS = 2


class StartupNotice:
    """One PM to the owner per connection, when the channels have been joined."""

    def __init__(self, log: logging.Logger) -> None:
        self._log = log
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

        Message format: VibeBot started | N channel(s) | YYYY-MM-DD HH:MM:SS UTC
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

        irc.queueMsg(ircmsgs.privmsg(owner, message))
        self._log.info("Startup notification sent to %s", owner)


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


def build_info() -> str:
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
