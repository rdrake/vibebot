"""Which message is which: the msgids of lines seen go by.

IRCv3 gives every line an id. The bot keeps three small, bounded memories of
them: its own lines, so a reply to one counts as talking to the bot; its latest
lines in each place, so "delete that" knows what to take back; and each
person's latest line in each channel, so it can react to "bob's last message".
Only the last survives a restart.
"""

from __future__ import annotations

import collections
import logging
import threading
import time
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, Protocol

import supybot.ircutils as ircutils

if TYPE_CHECKING:
    from supybot import callbacks
    from supybot.ircmsgs import IrcMsg

    from .persistence import LLMDatabase

# How many of the bot's own lines a reply can still point at.
OWN_LINES_CAP = 2000
# How many (channel, nick) pairs have a latest line. Anyone quieter than that
# is too stale to react to anyway.
LATEST_CAP = 2000
# How many of the bot's lines in one place "delete that" can reach back over,
# and how far apart two of them can be and still be one reply (a long answer
# goes out as several lines over a second or two).
OWN_LINES_PER_PLACE = 20
REPLY_BURST_SECONDS = 5.0


class Host(Protocol):
    db: LLMDatabase
    log: logging.Logger


def msgid_of(msg: IrcMsg) -> str:
    return (getattr(msg, "server_tags", None) or {}).get("msgid") or ""


def reply_parent(tags: Mapping[str, Any] | None) -> str:
    """The msgid a message replies to, or ``""``.

    ``+draft/reply`` is what poxchat and Seance send; ``+reply`` is the
    ratified spelling (Textual-NG). Read both, draft first.
    """
    if not tags:
        return ""
    return tags.get("+draft/reply") or tags.get("+reply") or ""


class LineIds:
    """The three memories. Written on the driver thread, read from workers."""

    def __init__(self, host: Host) -> None:
        self._host = host
        self._lock = threading.Lock()
        # (network, msgid), oldest first.
        self._own: collections.OrderedDict[tuple[str, str], None] = collections.OrderedDict()
        # (network, channel or nick) -> (msgid, time) of the bot's lines there.
        self._own_by_place: dict[tuple[str, str], collections.deque[tuple[str, float]]] = {}
        # (network, channel, nick) -> msgid, least recently spoken first.
        self._latest: collections.OrderedDict[tuple[str, str, str], str] = collections.OrderedDict()
        # What changed in _latest since the last flush, with the time seen.
        self._unsaved: dict[tuple[str, str, str], tuple[str, float]] = {}

    def note(self, irc: callbacks.Irc, msg: IrcMsg) -> None:
        """Remember an incoming line, whoever sent it."""
        if not msg.prefix or not ircutils.isUserHostmask(msg.prefix):
            return
        msgid = msgid_of(msg)
        if not msgid:
            return
        if ircutils.strEqual(irc.nick, msg.nick):
            self._note_own(irc.network, msg, msgid)
        # The bot's own lines count here too: reacting to them is a fair ask.
        if msg.command == "PRIVMSG" and len(msg.args) >= 2 and ircutils.isChannel(msg.args[0]):
            self._note_latest(irc.network, msg, msgid)

    def _note_own(self, network: str, msg: IrcMsg, msgid: str) -> None:
        """The server echoing the bot's own line back (needs echo-message).

        A multiline reply is one BATCH. Its opener carries the id clients
        reply to, and deleting that id deletes the lot.
        """
        if msg.command == "BATCH":
            place = msg.args[2] if len(msg.args) >= 3 else ""
        elif msg.command in ("PRIVMSG", "NOTICE"):
            place = msg.args[0] if msg.args else ""
        else:
            return
        with self._lock:
            self._own[(network, msgid)] = None
            while len(self._own) > OWN_LINES_CAP:
                self._own.popitem(last=False)
            if place:
                key = (network, ircutils.toLower(place))
                lines = self._own_by_place.setdefault(
                    key, collections.deque(maxlen=OWN_LINES_PER_PLACE)
                )
                lines.append((msgid, time.time()))

    def _note_latest(self, network: str, msg: IrcMsg, msgid: str) -> None:
        key = (network, ircutils.toLower(msg.args[0]), ircutils.toLower(msg.nick))
        with self._lock:
            self._latest[key] = msgid
            self._latest.move_to_end(key)
            while len(self._latest) > LATEST_CAP:
                self._latest.popitem(last=False)
            self._unsaved[key] = (msgid, time.time())

    def is_reply_to_bot(self, irc: callbacks.Irc, msg: IrcMsg) -> bool:
        """Whether ``msg`` carries a reply tag pointing at one of the bot's lines."""
        parent = reply_parent(getattr(msg, "server_tags", None))
        if not parent:
            return False
        with self._lock:
            return (irc.network, parent) in self._own

    def latest(self, network: str, channel: str, nick: str) -> str:
        """The msgid of ``nick``'s latest line in ``channel``, or ``""``."""
        with self._lock:
            return self._latest.get(
                (network, ircutils.toLower(channel), ircutils.toLower(nick)), ""
            )

    def take_last_reply(self, network: str, place: str) -> list[str]:
        """The msgids of the bot's latest reply in ``place``, oldest first.

        They are forgotten, so asking again reaches one reply further back.
        """
        with self._lock:
            lines = self._own_by_place.get((network, ircutils.toLower(place)))
            if not lines:
                return []
            newest = lines[-1][1]
            burst: list[str] = []
            while lines and newest - lines[-1][1] <= REPLY_BURST_SECONDS:
                burst.append(lines.pop()[0])
            return burst[::-1]

    def load(self) -> None:
        """Pick up everyone's latest line from before the restart."""
        try:
            rows = self._host.db.load_last_msgids(LATEST_CAP)
        except Exception:
            self._host.log.exception("last_msgids load failed; starting empty")
            return
        with self._lock:
            for network, channel, nick, msgid in rows:
                self._latest[(network, channel, nick)] = msgid

    def flush(self) -> None:
        """Save what changed. Runs every minute, so a crash loses at most that."""
        with self._lock:
            unsaved, self._unsaved = self._unsaved, {}
        if not unsaved:
            return
        rows = [(n, c, k, m, ts) for (n, c, k), (m, ts) in unsaved.items()]
        try:
            self._host.db.save_last_msgids(rows, keep=LATEST_CAP)
        except Exception:
            self._host.log.exception("last_msgids flush failed (%s rows)", len(rows))
