"""Whether the person a private reminder is for is online, and under which nick.

A line to someone who is offline is lost, and one to a nick they have given up
may reach whoever took it. So a reminder or scheduled task due in private waits
until its owner is found: in a channel the bot shares with them, which costs
nothing to check, or else by asking the server.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Iterator
from typing import TYPE_CHECKING, Protocol

import supybot.ircmsgs as ircmsgs
import supybot.ircutils as ircutils
from supybot import world

from . import delivery
from .irc_lookup import WHO_TOKEN, IrcLookup, network_of

if TYPE_CHECKING:
    from supybot import callbacks

    from .agenda_runner import AgendaRunner
    from .executor import LLMExecutor

# Each question costs the bot about two seconds of the server's flood limit,
# and someone may be away for days. Shared channels are looked at far more often.
ASK_EVERY_SECONDS = 300.0
# Long enough for the wakeup that follows an answer, too short to have moved on.
_ANSWER_KEEPS_SECONDS = 30.0
# Nicks asked about for one person: the one they used, and any others that the
# bot has seen logged in to their account.
_MAX_NICKS = 3

_Key = tuple[str, str]


class Host(Protocol):
    log: logging.Logger
    agenda_runner: AgendaRunner
    _lookup: IrcLookup
    _llm_executor: LLMExecutor


class Whereabouts:
    def __init__(self, host: Host) -> None:
        self._host = host
        self._lock = threading.Lock()
        # (network, account or nick) -> when the server was last asked.
        self._asked: dict[_Key, float] = {}
        # The same -> (the nick they were found under, when).
        self._found: dict[_Key, tuple[str, float]] = {}

    def reach(
        self, target: str, account: str | None, network: str
    ) -> tuple[callbacks.Irc, str] | None:
        """The connection and target that can deliver to ``target`` now, if any.

        A channel is its own target. For a person it is the nick they use now,
        which is another one than ``target`` if they have changed it since.
        With an ``account``, only someone logged in to it counts. Never blocks:
        None may mean that the server has just been asked, and the agenda is
        armed again once it says they are there. Call on the IRC thread.
        """
        irc = delivery.irc_for(target, network)
        if irc is None:
            return None
        if ircutils.isChannel(target) or "WHOX" not in irc.state.supported:
            # Without WHOX there is no telling who is logged in to what.
            return irc, target
        nick = self._in_a_shared_channel(irc, target, account) or self._ask(irc, target, account)
        return (irc, nick) if nick else None

    def _in_a_shared_channel(
        self, irc: callbacks.Irc, nick: str, account: str | None
    ) -> str | None:
        for candidate in _nicks_of(irc, nick, account):
            # A nick that left every shared channel stays in Limnoria's tables,
            # so those alone do not show that anyone is there.
            if not any(candidate in channel.users for channel in irc.state.channels.values()):
                continue
            if account is None or _same(irc.state.nicksToAccounts.get(candidate), account):
                return candidate
        return None

    def _ask(self, irc: callbacks.Irc, nick: str, account: str | None) -> str | None:
        """The nick in a fresh answer, or None after asking if it is time to."""
        key, now = (network_of(irc), ircutils.toLower(account or nick)), time.time()
        with self._lock:
            found = self._found.pop(key, None)
            if found and now - found[1] < _ANSWER_KEEPS_SECONDS:
                self._found[key] = found
                return found[0]
            self._asked = {k: at for k, at in self._asked.items() if now - at < ASK_EVERY_SECONDS}
            if key in self._asked:
                return None
            self._asked[key] = now
        nicks = list(_nicks_of(irc, nick, account))[:_MAX_NICKS]
        world.SupyThread(
            target=self._ask_server,
            args=(irc, key, nicks, account),
            name=f"llm-whereabouts-{nick}",
            daemon=True,
        ).start()
        return None

    def _ask_server(
        self, irc: callbacks.Irc, key: _Key, nicks: list[str], account: str | None
    ) -> None:
        try:
            for nick in nicks:
                if self._host._llm_executor.closing:
                    return
                if not self._is_online(irc, nick, account):
                    continue
                with self._lock:
                    self._found[key] = (nick, time.time())
                self._host.agenda_runner.arm(retry_in=0)
                return
            self._host.log.info("agenda_waiting_for_person network=%s who=%s", *key)
        except Exception:
            self._host.log.exception("whereabouts: could not ask about %s", key[1])

    def _is_online(self, irc: callbacks.Irc, nick: str, account: str | None) -> bool:
        question = ircmsgs.IrcMsg(command="WHO", args=(nick, f"%tcuhnfar,{WHO_TOKEN}"))
        rows, _error = self._host._lookup.collect(irc, "who", nick, question) or ([], None)
        return any(
            ircutils.strEqual(who, nick) and (account is None or _same(logged_in, account))
            for _user, _host, who, _flags, logged_in, _name in rows
        )


def _nicks_of(irc: callbacks.Irc, nick: str, account: str | None) -> Iterator[str]:
    """``nick``, then the others last seen logged in to ``account``."""
    yield nick
    if account:
        for other, logged_in in list(irc.state.nicksToAccounts.items()):
            if _same(logged_in, account) and not ircutils.strEqual(other, nick):
                yield other


def _same(one: str | None, other: str) -> bool:
    return one is not None and ircutils.toLower(one) == ircutils.toLower(other)
