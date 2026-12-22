"""What time it is for a user: their ``@tz``, else their IRC client's clock, else UTC.

``usertz`` parses zones and clock replies. This module asks the client (CTCP
TIME), waits for the answer, and remembers it in the database.
"""

from __future__ import annotations

import logging
import threading
import time
from datetime import UTC, datetime, timedelta, timezone, tzinfo
from typing import TYPE_CHECKING, Protocol

import supybot.ircmsgs as ircmsgs
import supybot.ircutils as ircutils

from .identity import Identity
from .usertz import (
    SOURCE_CTCP,
    SOURCE_SET,
    UTC_DEFAULT,
    UserTz,
    offset_from_ctcp_time,
    parse_zone,
)

if TYPE_CHECKING:
    import supybot.callbacks as callbacks
    from supybot.ircmsgs import IrcMsg

    from .delivery import Delivery
    from .persistence import LLMDatabase

REPLY_TIMEOUT = 3.0
# A client clock goes stale when DST flips or its owner travels, so a request
# that may probe asks again after a week. Paths that can't probe keep using the
# old answer: last week's offset is closer than UTC.
REFRESH_SECONDS = 7 * 86400


class ClockHost(Protocol):
    """What this module uses from the plugin."""

    log: logging.Logger
    db: LLMDatabase
    delivery: Delivery


class ClientClock:
    def __init__(self, host: ClockHost) -> None:
        self._host = host
        # The probe in flight for each lowercased nick, filled in by its reply.
        self._waiters: dict[str, tuple[threading.Event, list[str]]] = {}
        self._lock = threading.Lock()

    def resolve(self, caller: Identity, *, irc: callbacks.Irc | None = None) -> UserTz:
        """The caller's zone: @tz, else their client clock, else UTC.

        ``irc`` enables the CTCP TIME probe. Leave it out on paths that must
        not block or talk to the user (a recurring reminder rescheduling
        itself); they still get the stored answer, however old.

        An accountless caller gets UTC: both stores key on account-or-nick,
        so their nick could be someone else's account.
        """
        if not caller.account:
            return UTC_DEFAULT
        zone = parse_zone(self._host.db.get_user_timezone(caller.key) or "")
        if zone is not None:
            return UserTz(tz=zone, source=SOURCE_SET)

        stored = self._host.db.get_clock_offset(caller.key)
        fresh = stored is not None and stored[1] + REFRESH_SECONDS > time.time()
        if irc is not None and not fresh:
            offset = self._probe(irc, caller.raw_nick)
            seconds = None if offset is None else int(offset.utcoffset(None).total_seconds())
            self._host.db.save_clock_offset(caller.key, seconds)
        elif stored is not None and stored[0] is not None:
            offset = timezone(timedelta(seconds=stored[0]))
        else:
            offset = None
        if offset is not None:
            return UserTz(tz=offset, source=SOURCE_CTCP)
        return UTC_DEFAULT

    def owner_zone(self, nick: str, account: str | None) -> tzinfo:
        """Zone for a stored reminder or task's owner, without probing."""
        return self.resolve(Identity(raw_nick=nick, account=account)).tz

    def _probe(self, irc: callbacks.Irc, nick: str) -> timezone | None:
        """Ask ``nick``'s client for its clock and wait briefly for the answer.

        Many clients never answer (most mobile ones), and a bouncer answers
        with its own clock. The caller stores a silence like an answer, so
        the wait is paid at most once a week per user.
        """
        key = ircutils.toLower(nick)
        with self._lock:
            waiter = self._waiters.get(key)
            owner = waiter is None
            if owner:
                waiter = (threading.Event(), [])
                self._waiters[key] = waiter
        event, replies = waiter
        if owner:
            self._host.delivery.queue(irc, ircmsgs.privmsg(nick, "\x01TIME\x01"))
        event.wait(REPLY_TIMEOUT)

        offset = offset_from_ctcp_time(replies[0], datetime.now(UTC)) if replies else None
        if owner:
            with self._lock:
                self._waiters.pop(key, None)
        self._host.log.info(
            "ctcp_time nick=%s answered=%s offset=%s",
            nick,
            bool(replies),
            offset,
        )
        return offset

    def capture_reply(self, irc: callbacks.Irc, msg: IrcMsg) -> None:
        """Hand a CTCP TIME reply to the probe waiting on its sender.

        Unsolicited replies are ignored, so nobody can set another user's
        offset by sending the bot a crafted NOTICE.
        """
        if len(msg.args) < 2 or not ircutils.strEqual(msg.args[0], irc.nick):
            return
        text = msg.args[1]
        if not text.startswith("\x01TIME "):
            return
        with self._lock:
            waiter = self._waiters.get(ircutils.toLower(msg.nick or ""))
            if waiter is None or waiter[1]:
                return
            waiter[1].append(text[len("\x01TIME ") :].rstrip("\x01"))
        waiter[0].set()
