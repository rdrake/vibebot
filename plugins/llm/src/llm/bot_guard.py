"""Not talking to other robots forever.

Two bots that answer each other never tire. A sender the network marks as a
bot gets a few replies in a row, then silence until a person addresses the bot
or the exchange goes quiet. A sender nobody has vouched for either way counts
as a person: the worst case is a short loop, not a silenced user.
"""

from __future__ import annotations

import logging
import threading
import time
from typing import TYPE_CHECKING, Any, Protocol

import supybot.ircmsgs as ircmsgs

if TYPE_CHECKING:
    from supybot import callbacks

# Replies one bot gets in a row, and the seconds of quiet that reset the count.
# A bot that addresses the channel twice an hour is not a loop.
REPLY_LIMIT = 3
WINDOW = 300
# Ask the network about an unknown nick at most this often. The answer is
# stable: nobody stops being a bot mid-afternoon.
_PROBE_INTERVAL = 3600.0


class Host(Protocol):
    log: logging.Logger

    def registryValue(self, name: str) -> Any: ...  # noqa: N802


class BotGuard:
    """Who is a bot, and how many replies each has had. A reload forgets both."""

    def __init__(self, host: Host) -> None:
        self._host = host
        self._lock = threading.Lock()
        # (network, nick) -> does the nick have user mode +B.
        self._flags: dict[tuple[str, str], bool] = {}
        self._asked_at: dict[tuple[str, str], float] = {}
        # (target, bot nick) -> (replies in a row, time of the last).
        self._replies: dict[tuple[str, str], tuple[int, float]] = {}

    @staticmethod
    def _key(irc: callbacks.Irc, nick: str) -> tuple[str, str]:
        """Nicks are case-insensitive; the same nick on two networks is two people."""
        return getattr(irc, "network", ""), nick.lower()

    # -- who is a bot --------------------------------------------------------

    def on_who_status(self, irc: callbacks.Irc, nick: str, status: str) -> None:
        """The status field of a WHOX reply, where a ``B`` means +B.

        Limnoria asks for this field and drops it, so reading it is free.
        """
        with self._lock:
            self._flags[self._key(irc, nick)] = "B" in status

    def known_bot(self, irc: callbacks.Irc, nick: str) -> bool | None:
        """What the network said about ``nick``, or None until it has."""
        with self._lock:
            return self._flags.get(self._key(irc, nick))

    def is_bot(self, irc: callbacks.Irc, msg: ircmsgs.IrcMsg) -> bool | None:
        """Whether the sender is a bot, cheapest signal first; None is unknown.

        The host and the IRCv3 ``bot`` tag answer on the first line. The +B
        flag needs a WHO, so it only answers for nicks already asked about.
        """
        if self._on_a_bot_host(getattr(msg, "prefix", None)):
            return True
        tags = getattr(msg, "server_tags", None)
        if isinstance(tags, dict) and "bot" in tags:
            return True
        return self.known_bot(irc, getattr(msg, "nick", "") or "")

    def _on_a_bot_host(self, prefix: object) -> bool:
        """Whether the sender's host is one the network reserves for bots.

        +B is opt-in and the bot that really loops with us does not set it:
        grok answers from ``grok.Bot.AfterNET.Org``, and AfterNET gives those
        hosts only to registered bots.
        """
        if not isinstance(prefix, str) or "@" not in prefix:
            return False
        host = prefix.rsplit("@", 1)[1].lower()
        suffixes = self._host.registryValue("botLoopHostSuffixes")
        if isinstance(suffixes, str):
            suffixes = suffixes.split()
        elif not isinstance(suffixes, (list, tuple, set)):
            # A setting of the wrong shape must not make everyone a bot, nor
            # raise on a path every addressed line takes.
            return False
        return any(host.endswith(str(suffix).lower()) for suffix in suffixes if suffix)

    def _ask(self, irc: callbacks.Irc, nick: str) -> None:
        """Ask the network about ``nick``. The answer lands before their second
        line in any real loop."""
        key, now = self._key(irc, nick), time.time()
        with self._lock:
            if key in self._flags or now - self._asked_at.get(key, 0.0) < _PROBE_INTERVAL:
                return
            self._asked_at[key] = now
        irc.queueMsg(ircmsgs.who(nick, args=("%tuhnairf,1",)))

    # -- the loop ------------------------------------------------------------

    def allows(self, irc: callbacks.Irc, msg: ircmsgs.IrcMsg) -> bool:
        """Whether to answer this addressed line.

        A person's line clears the counts in its channel. Only addressed lines
        come here, on purpose: what people say during a bot loop is "wtf" and
        "jesus", and clearing the count on those would feed the loop.
        """
        nick = getattr(msg, "nick", "")
        target = msg.args[0] if msg.args else ""
        if not nick or not target:
            return True
        is_bot = self.is_bot(irc, msg)
        if is_bot is None:
            self._ask(irc, nick)
        if not is_bot:
            with self._lock:
                self._replies = {k: v for k, v in self._replies.items() if k[0] != target}
            return True

        key, now = (target, nick.lower()), time.time()
        with self._lock:
            count, last = self._replies.get(key, (0, 0.0))
            if now - last > WINDOW:
                count = 0
            if count < REPLY_LIMIT:
                self._replies[key] = (count + 1, now)
                return True
        self._host.log.info(
            "bot_loop_capped nick=%s target=%s limit=%i window=%is",
            nick,
            target,
            REPLY_LIMIT,
            WINDOW,
        )
        return False
