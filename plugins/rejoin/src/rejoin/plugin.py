"""Rejoin plugin implementation.

Gets the bot back into its configured channels after the things X3
ChanServ's toys do to whoever plays them (``roulette``/``shoot`` and the
``spin`` wheel of misfortune):

- **kickall**: a kick from every channel. Rejoined at once, unless the stock
  Channel plugin's ``alwaysRejoin`` already does it for that channel.
- **kickbanall**: a ban, then a kick, in every channel. The rejoin is
  refused (474), so the bot asks ChanServ to ``UNBANME`` and ``INVITEME``
  (an invite gets past a ban on ircu-family servers) and tries again on a
  backoff. ChanServ's invite is accepted at once.
- **partall** / **randjoin**: forced parts (SVSPART, ``JOIN 0``). A part
  the bot did not ask for from a configured channel is rejoined.
- **kill** / **peer** / **gline**: a disconnect. Limnoria reconnects and
  joins its configured channels on its own; a refusal then is handled like
  any other.

Only channels in ``supybot.networks.<net>.channels`` are ever rejoined.
``@part`` drops a channel from that list before it sends the PART, so a part
an operator asked for is never undone, and the random channels ``randjoin``
drags the bot into are never added to it.

The ``rejoin`` command joins every configured channel the bot is missing
and restarts recovery for any that gave up.
"""

from __future__ import annotations

import contextlib
import time
from collections.abc import Callable
from typing import Any

import supybot.callbacks as callbacks
import supybot.conf as conf
import supybot.ircmsgs as ircmsgs
import supybot.ircutils as ircutils
import supybot.schedule as schedule
from supybot.commands import wrap

# Seconds to wait before each retry after a refused join. Recovery gives up
# after the last one (about nine minutes in all); ``rejoin`` restarts it.
RETRY_DELAYS: tuple[int, ...] = (5, 15, 30, 60, 120, 300)

# The refusal for a ban, the one UNBANME is asked for. The others the plugin
# handles (471 full, 473 invite-only, 475 bad key) get INVITEME alone: an
# invite gets past all four on ircu-family servers.
_BANNED = "474"


class Rejoin(callbacks.Plugin):
    """Get the bot back into its configured channels after kicks, bans and forced parts."""

    def __init__(self, irc: Any) -> None:
        super().__init__(irc)
        # (network, lowered channel) -> refused joins so far in this recovery.
        self._attempts: dict[tuple[str, str], int] = {}

    # -- seams (overridden in tests) ---------------------------------------

    def _now(self) -> float:
        return time.time()

    def _add_event(self, f: Callable[[], None], when: float, name: str) -> None:
        schedule.addEvent(f, when, name)

    def _remove_event(self, name: str) -> None:
        with contextlib.suppress(KeyError):
            schedule.removeEvent(name)

    # -- helpers ------------------------------------------------------------

    @staticmethod
    def _key(irc: Any, channel: str) -> tuple[str, str]:
        return (irc.network, ircutils.toLower(channel))

    @staticmethod
    def _event_name(key: tuple[str, str]) -> str:
        return f"Rejoin.retry.{key[0]}.{key[1]}"

    @staticmethod
    def _configured(irc: Any) -> Any:
        return conf.supybot.networks.get(irc.network).channels

    def _wanted(self, irc: Any, channel: str) -> bool:
        """Whether ``channel`` is one the bot should be in and may rejoin."""
        if channel not in self._configured(irc)():
            return False
        return bool(self.registryValue("enabled", channel, irc.network))

    def _missing(self, irc: Any) -> list[str]:
        """Configured, enabled channels the bot is not in, sorted by name."""
        return sorted(
            (
                channel
                for channel in self._configured(irc)()
                if channel not in irc.state.channels and self._wanted(irc, channel)
            ),
            key=ircutils.toLower,
        )

    def _join(self, irc: Any, channel: str) -> None:
        # channels.join() carries the channel's configured key, if any.
        irc.queueMsg(self._configured(irc).join(channel))

    def _forget(self, key: tuple[str, str]) -> None:
        self._attempts.pop(key, None)
        self._remove_event(self._event_name(key))

    def _channel_plugin_rejoins(self, irc: Any, channel: str) -> bool:
        """Whether the stock Channel plugin will already rejoin on this kick."""
        cb = irc.getCallback("Channel")
        if cb is None:
            return False
        return bool(cb.registryValue("alwaysRejoin", channel, irc.network))

    def _refused(self, irc: Any, channel: str, numeric: str) -> None:
        key = self._key(irc, channel)
        attempt = self._attempts.get(key, 0)
        if attempt >= len(RETRY_DELAYS):
            self.log.warning(
                "Rejoin: still refused from %s @ %s (%s) after %i tries; giving up "
                "until someone uses the rejoin command.",
                channel,
                irc.network,
                numeric,
                attempt,
            )
            return
        self._attempts[key] = attempt + 1

        if self.registryValue("askChanServ", channel, irc.network):
            chanserv = self.registryValue("chanServ", network=irc.network)
            if chanserv:
                if numeric == _BANNED:
                    irc.queueMsg(ircmsgs.privmsg(chanserv, f"UNBANME {channel}"))
                irc.queueMsg(ircmsgs.privmsg(chanserv, f"INVITEME {channel}"))

        delay = RETRY_DELAYS[attempt]
        self.log.info(
            "Rejoin: refused from %s @ %s (%s); retry %i in %i seconds.",
            channel,
            irc.network,
            numeric,
            attempt + 1,
            delay,
        )

        def retry() -> None:
            if channel not in irc.state.channels and self._wanted(irc, channel):
                self._join(irc, channel)

        name = self._event_name(key)
        self._remove_event(name)
        self._add_event(retry, self._now() + delay, name)

    # -- IRC events ---------------------------------------------------------

    def doKick(self, irc: Any, msg: ircmsgs.IrcMsg) -> None:  # noqa: N802
        channel = msg.args[0]
        if not any(ircutils.strEqual(nick, irc.nick) for nick in msg.args[1].split(",")):
            return
        if not self._wanted(irc, channel):
            return
        self._forget(self._key(irc, channel))
        if self._channel_plugin_rejoins(irc, channel):
            return
        self.log.info("Rejoin: kicked from %s @ %s by %s.", channel, irc.network, msg.prefix)
        self._join(irc, channel)

    def doPart(self, irc: Any, msg: ircmsgs.IrcMsg) -> None:  # noqa: N802
        if not ircutils.strEqual(msg.nick, irc.nick):
            return
        for channel in msg.args[0].split(","):
            if not self._wanted(irc, channel):
                continue
            self._forget(self._key(irc, channel))
            self.log.info("Rejoin: parted from %s @ %s without asking.", channel, irc.network)
            self._join(irc, channel)

    def doJoin(self, irc: Any, msg: ircmsgs.IrcMsg) -> None:  # noqa: N802
        if not ircutils.strEqual(msg.nick, irc.nick):
            return
        for channel in msg.args[0].split(","):
            self._forget(self._key(irc, channel))

    def doInvite(self, irc: Any, msg: ircmsgs.IrcMsg) -> None:  # noqa: N802
        channel = msg.args[1]
        if channel in irc.state.channels or not self._wanted(irc, channel):
            return
        self._join(irc, channel)

    def _do_refusal(self, irc: Any, msg: ircmsgs.IrcMsg) -> None:
        channel = msg.args[1]
        if channel in irc.state.channels or not self._wanted(irc, channel):
            return
        self._refused(irc, channel, msg.command)

    do471 = _do_refusal
    do473 = _do_refusal
    do474 = _do_refusal
    do475 = _do_refusal

    def reset(self) -> None:
        for key in list(self._attempts):
            self._forget(key)

    def die(self) -> None:
        self.reset()
        super().die()

    # -- commands -----------------------------------------------------------

    def _rejoin_all(self, irc: Any) -> str:
        """Join every missing configured channel; return the reply."""
        missing = self._missing(irc)
        if not missing:
            return "I'm already in all my channels."
        for channel in missing:
            self._forget(self._key(irc, channel))
            self._join(irc, channel)
        return f"Rejoining {', '.join(missing)}."

    def rejoin(self, irc: Any, msg: ircmsgs.IrcMsg, args: list[str]) -> None:
        """takes no arguments

        Joins every configured channel the bot is not in, asking ChanServ for
        an unban or an invite if a join is refused.
        """
        irc.reply(self._rejoin_all(irc))

    rejoin = wrap(rejoin)


Class = Rejoin
