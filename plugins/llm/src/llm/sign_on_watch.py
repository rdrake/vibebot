"""Telling someone when a nick comes online: the ``notify_when_online`` tool.

It uses IRC's MONITOR, so the server pushes the sign-on and nothing polls. The
watches live in the database; the server's own list dies with the connection
and is sent again after each reconnect.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, Protocol

import supybot.ircmsgs as ircmsgs
import supybot.ircutils as ircutils

from .assistant import ExtraTools, ToolResult
from .irc_lookup import IrcLookup, network_of

if TYPE_CHECKING:
    from supybot import callbacks

    from .delivery import Delivery
    from .identity import Caller
    from .persistence import LLMDatabase

# MONITOR holds 128 nicks per connection on AfterNET; one person should not
# fill it, and a watch nobody saw fire in a week is stale.
WATCHES_PER_REQUESTER = 5
WATCH_MAX_AGE = 7 * 86400
# Room for nicks in one MONITOR line, under IRC's 512 bytes.
_NICKS_PER_LINE_CHARS = 400

_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "notify_when_online",
        "description": (
            "Tell the asker when a nick comes online (the server "
            "pushes the sign-on; nothing polls). action='watch' "
            "(default) starts a watch and says whether they are "
            "already on; action='cancel' stops one; action='list' "
            "shows the asker's watches. A watch fires once, then ends; "
            "it lapses after 7 days."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "nick": {"type": "string", "description": "Who to watch for."},
                "action": {"type": "string", "enum": ["watch", "cancel", "list"]},
            },
        },
    },
}


class Host(Protocol):
    db: LLMDatabase
    log: logging.Logger
    delivery: Delivery


class SignOnWatches:
    """Watches for a nick to come online, and the MONITOR replies about them."""

    def __init__(self, host: Host, lookup: IrcLookup) -> None:
        self._host = host
        self._lookup = lookup

    def build_tool(self, irc: callbacks.Irc, caller: Caller) -> ExtraTools:
        def notify_when_online(arguments: dict[str, Any]) -> ToolResult:
            action = str(arguments.get("action", "") or "watch").strip().lower()
            nick = str(arguments.get("nick", "") or "").strip()
            self._host.log.info(
                "notify_when_online: action=%s nick=%r network=%s", action, nick, network_of(irc)
            )
            return ToolResult.of(self._answer(irc, caller, action, nick))

        return [_SCHEMA], {"notify_when_online": notify_when_online}

    def _answer(self, irc: callbacks.Irc, caller: Caller, action: str, nick: str) -> dict[str, Any]:
        net = network_of(irc)
        requester = caller.identity.raw_nick
        db = self._host.db
        if action == "list":
            mine = db.list_nick_watches(net, requester, max_age=WATCH_MAX_AGE)
            return {"status": "ok", "watching": mine}
        # MONITOR targets are comma-separated: "a,b" would watch two.
        if not nick or len(nick) > 64 or "," in nick or not ircutils.isNick(nick, strictRfc=False):
            return {"error": "nick must be an IRC nick"}
        if ircutils.strEqual(nick, irc.nick):
            return {"error": "that is me"}
        if action == "cancel":
            if not db.delete_nick_watch(net, nick, requester):
                return {"error": f"you were not watching {nick}"}
            self._stop_if_unwatched(irc, nick)
            return {"status": "ok", "message": f"stopped watching {nick}"}
        if action != "watch":
            return {"error": "action must be watch, cancel or list"}
        mine = db.list_nick_watches(net, requester, max_age=WATCH_MAX_AGE)
        if nick.lower() not in mine and len(mine) >= WATCHES_PER_REQUESTER:
            return {"error": f"you already watch {len(mine)} nicks; cancel one first"}

        rows, error = self._lookup.collect(
            irc, "monitor", nick, ircmsgs.IrcMsg(command="MONITOR", args=("+", nick))
        ) or ([], None)
        if error:
            return {"error": error}
        if rows and rows[0] == "730":
            self._stop_if_unwatched(irc, nick)
            return {"status": "ok", "online": True, "message": f"{nick} is online now"}
        # Offline (731), or the server stayed silent: watch either way.
        db.add_nick_watch(net, nick, requester, caller.reply_target)
        return {
            "status": "ok",
            "online": False,
            "message": f"{nick} is offline; {requester} will be told here when they sign on",
        }

    def on_status(self, irc: callbacks.Irc, msg: ircmsgs.IrcMsg) -> None:
        """730 (online) or 731 (offline): ``<me> :nick!user@host,nick2,...``.

        Either answers the tool call that asked; an unasked 730 is a sign-on.
        """
        if len(msg.args) < 2:
            return
        net = network_of(irc)
        for nick in (target.split("!", 1)[0] for target in msg.args[-1].split(",") if target):
            if self._lookup.replies.feed("monitor", net, nick, msg.command):
                self._lookup.replies.close("monitor", net, nick)
            elif msg.command == "730":
                self._announce(irc, nick)

    def _announce(self, irc: callbacks.Irc, nick: str) -> None:
        try:
            watchers = self._host.db.pop_nick_watches(network_of(irc), nick, max_age=WATCH_MAX_AGE)
        except Exception:
            self._host.log.exception("notify_when_online: watch lookup failed for %s", nick)
            return
        for requester, target in watchers:
            self._host.log.info(
                "notify_when_online: %s is on, telling %s in %s", nick, requester, target
            )
            self._host.delivery.queue(
                irc, ircmsgs.privmsg(target, f"{requester}: {nick} is online now.")
            )
        # Every row is gone, lapsed ones too, so free the nick's server slot.
        self._monitor(irc, "-", nick)

    def on_list_full(self, irc: callbacks.Irc, msg: ircmsgs.IrcMsg) -> None:
        """734 ERR_MONLISTFULL: ``<me> <limit> <targets> :<text>``."""
        if len(msg.args) < 3:
            return
        for nick in msg.args[2].split(","):
            self._lookup.replies.close(
                "monitor", network_of(irc), nick, error="the bot's watch list is full"
            )

    def resend(self, irc: callbacks.Irc) -> None:
        """Give the server every stored watch again, after a reconnect."""
        try:
            nicks = self._host.db.list_nick_watches(network_of(irc), max_age=WATCH_MAX_AGE)
        except Exception:
            self._host.log.exception("notify_when_online: could not reload watches")
            return
        line = ""
        for nick in nicks:
            if line and len(line) + 1 + len(nick) >= _NICKS_PER_LINE_CHARS:
                self._monitor(irc, "+", line)
                line = ""
            line = f"{line},{nick}" if line else nick
        if line:
            self._monitor(irc, "+", line)

    def _stop_if_unwatched(self, irc: callbacks.Irc, nick: str) -> None:
        if nick.lower() not in self._host.db.list_nick_watches(network_of(irc)):
            self._monitor(irc, "-", nick)

    def _monitor(self, irc: callbacks.Irc, sign: str, nicks: str) -> None:
        self._host.delivery.queue(irc, ircmsgs.IrcMsg(command="MONITOR", args=(sign, nicks)))
