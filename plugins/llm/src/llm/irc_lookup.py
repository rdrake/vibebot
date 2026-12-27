"""Asking the IRC server questions: the ``irc_lookup`` tool and the queries under it.

``ircquery`` matches replies to the query that is waiting for them. This module
sends the queries, blocks for the answer, and shapes it for the model. The
replies themselves arrive at the plugin's ``doNNN`` handlers, which feed them
to the shared ``IrcQueryRegistry``.
"""

from __future__ import annotations

import contextlib
import logging
import time
from collections.abc import Callable
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

import supybot.ircmsgs as ircmsgs
import supybot.ircutils as ircutils

from . import ircquery
from .assistant import ExtraTools, ToolResult

if TYPE_CHECKING:
    import supybot.callbacks as callbacks

    from .delivery import Delivery

# How long a query waits for the closing numeric. A LIST on a mid-sized network
# completes in well under a second; the margin covers a server throttling us.
QUERY_TIMEOUT = 15.0
# CTCP replies come from a user's client, which may ignore them entirely.
CTCP_TIMEOUT = 6.0
# WHOX token that marks our own ``kind=who`` replies. Limnoria uses 1.
WHO_TOKEN = "7"
SILENT = "The server did not answer in time."

KINDS = (
    "channels",
    "names",
    "whois",
    "whowas",
    "who",
    "topic",
    "network",
    "ctcp_version",
    "ctcp_ping",
)

_DESCRIPTION = (
    "Look up live IRC network state. kind='channels' lists "
    "public channels with user counts and topics (target is an "
    "optional channel name or glob like '#linux*'; omit it to "
    "see the busiest channels). kind='names' lists who is "
    "currently in one channel (target required, must start "
    "with #), including channels the bot has not joined. "
    "kind='whois' looks up one user by nick (target required): "
    "their host, real name, server, channels, account, idle "
    "time and whether they are an IRC operator. Use it whenever "
    "someone asks who a nick is, whether they are online, or "
    "what channels they are in. kind='whowas' is for a nick "
    "that is gone: when they left, their host and quit-time "
    "server. kind='who' lists a channel's members with who is "
    "away, an oper, an op/voice, a bot, and their account. "
    "kind='topic' gives a channel's topic and who set it when. "
    "kind='network' gives user/oper/channel counts, the server "
    "software and the admin contact. kind='ctcp_version' asks a "
    "nick's IRC client what it is; kind='ctcp_ping' measures "
    "their lag (many clients ignore both)."
)
_HISTORY_DESCRIPTION = (
    " kind='history' returns the recent lines of THIS "
    "channel from the server's history, newest last (count "
    "up to 100, default 50): use it for 'what did I miss', "
    "'summarize the last hour', or what someone said earlier."
)


def network_of(irc: callbacks.Irc | None) -> str:
    return str(getattr(irc, "network", "") or "")


def tool_schema(*, history: bool) -> dict[str, Any]:
    """The ``irc_lookup`` schema, with or without ``kind='history'``."""
    properties: dict[str, Any] = {
        "kind": {"type": "string", "enum": [*KINDS, "history"] if history else [*KINDS]},
        "target": {
            "type": "string",
            "description": (
                "Channel name or glob (channels), channel (names, "
                "who, topic), or nick (whois, whowas, ctcp_*). "
                + ("Omit for network and history." if history else "Omit for network.")
            ),
        },
    }
    if history:
        properties["count"] = {
            "type": "integer",
            "description": "Lines of history to fetch (1-100).",
        }
    return {
        "type": "function",
        "function": {
            "name": "irc_lookup",
            "description": _DESCRIPTION + (_HISTORY_DESCRIPTION if history else ""),
            "parameters": {"type": "object", "properties": properties, "required": ["kind"]},
        },
    }


class IrcLookup:
    """Queries that block until the server answers; call them from a worker thread.

    ``replies`` is where the plugin's numeric handlers put what comes back.
    """

    def __init__(self, delivery: Delivery, log: logging.Logger) -> None:
        self._delivery = delivery
        self._log = log
        self.replies = ircquery.IrcQueryRegistry()

    # -- queries: None means the server never answered ---------------------

    def _sender(self, irc: callbacks.Irc, *lines: ircmsgs.IrcMsg) -> Callable[[], None]:
        def send() -> None:
            with self._delivery.send_lock:
                for line in lines:
                    irc.queueMsg(line)

        return send

    def collect(
        self,
        irc: callbacks.Irc,
        kind: str,
        target: str,
        *lines: ircmsgs.IrcMsg,
        timeout: float | None = None,
        partial: bool = False,
    ) -> tuple[list, str | None] | None:
        """Send ``lines`` and wait for the rows a ``(kind, target)`` collects."""
        return self.replies.collect(
            kind,
            network_of(irc),
            target,
            self._sender(irc, *lines),
            timeout=QUERY_TIMEOUT if timeout is None else timeout,
            partial=partial,
        )

    def channels(self, irc: callbacks.Irc) -> list[ircquery.ChannelRow] | None:
        """Every public channel on this network, from LIST or its cache."""
        send = self._sender(irc, ircmsgs.IrcMsg(command="LIST"))
        return self.replies.list_channels(network_of(irc), send, timeout=QUERY_TIMEOUT)

    def channels_error(self, irc: callbacks.Irc) -> str:
        """Why ``channels`` just returned None."""
        return self.replies.last_error(network_of(irc), "LIST") or SILENT

    def names(self, irc: callbacks.Irc, channel: str) -> ircquery.NamesResult | None:
        """Who the server shows in ``channel``."""
        send = self._sender(irc, ircmsgs.names(channel))
        return self.replies.names(network_of(irc), channel, send, timeout=QUERY_TIMEOUT)

    def whois(self, irc: callbacks.Irc, nick: str) -> ircquery.WhoisResult | None:
        """A remote WHOIS (``WHOIS nick nick``), so idle and signon come back."""
        send = self._sender(irc, ircmsgs.whois(nick, nick))
        return self.replies.whois(network_of(irc), nick, send, timeout=QUERY_TIMEOUT)

    # -- answers that are not numerics --------------------------------------

    def capture_ctcp_reply(self, irc: callbacks.Irc, msg: ircmsgs.IrcMsg) -> None:
        """Hand a CTCP VERSION / PING reply NOTICE to the lookup waiting on it."""
        if len(msg.args) < 2 or not ircutils.strEqual(msg.args[0], irc.nick):
            return
        text = msg.args[1]
        for kind in ("VERSION", "PING"):
            if text.startswith(f"\x01{kind} "):
                body = text[len(kind) + 2 :].rstrip("\x01")
                net = network_of(irc)
                if self.replies.feed(f"ctcp-{kind}", net, msg.nick or "", body):
                    self.replies.close(f"ctcp-{kind}", net, msg.nick or "")
                return

    # CHATHISTORY: the server answers with a ``chathistory`` BATCH of
    # PRIVMSG / NOTICE lines. inFilter hands them to the waiting lookup and
    # drops them, so a replayed "vibebot ..." is never answered twice and
    # ChannelLogger does not log an hour of chat a second time.

    @staticmethod
    def _history_batch(irc: callbacks.Irc, msg: ircmsgs.IrcMsg):
        """The chathistory batch ``msg`` belongs to, or None."""
        if not (getattr(msg, "server_tags", None) or {}).get("batch"):
            return None
        try:
            batches = irc.state.getParentBatches(msg)
        except ValueError, AttributeError:
            return None
        for batch in batches:
            if batch.type == "chathistory":
                return batch
        return None

    def capture_history(self, irc: callbacks.Irc, msg: ircmsgs.IrcMsg) -> bool:
        """Feed a chathistory line, or close on its batch end.

        True means ``msg`` is a replayed history line and must be dropped,
        whether or not a lookup was still waiting for it: nothing in this
        plugin should act on a line from an hour ago.
        """
        net = network_of(irc)
        if msg.command == "BATCH":
            if msg.args and msg.args[0].startswith("-"):
                batch = msg.tagged("batch")
                if batch is not None and batch.type == "chathistory" and batch.arguments:
                    self.replies.close("history", net, batch.arguments[0])
            return False
        if msg.command not in ("PRIVMSG", "NOTICE") or len(msg.args) < 2:
            return False
        batch = self._history_batch(irc, msg)
        if batch is None:
            return False
        if batch.arguments:
            # In a message of several lines, the batch around them has its tags.
            opener = irc.state.getParentBatches(msg)[0].messages[:1]
            tags = {k: v for m in (*opener, msg) for k, v in m.server_tags.items()}
            row = (tags.get("time", ""), msg.nick or "", msg.args[1], tags.get("msgid", ""))
            self.replies.feed("history", net, batch.arguments[0], row)
        return True

    # -- the tool ----------------------------------------------------------

    def build_tool(self, irc: callbacks.Irc, channel: str, *, history: bool) -> ExtraTools:
        """The schema and handler for one request made from ``channel``.

        ``history`` offers ``kind='history'``, which reads only that channel
        and sends its lines to the model's provider.
        """

        def handler(arguments: dict[str, Any]) -> ToolResult:
            kind = str(arguments.get("kind", "")).strip().lower()
            target = str(arguments.get("target", "") or "").strip()
            # The timing line only says tool_calls=N, not which.
            self._log.info(
                "irc_lookup: kind=%s target=%r network=%s", kind, target, network_of(irc)
            )
            if kind != "history":
                answer = self._answer(irc, kind, target)
            elif history:
                answer = self._history(irc, channel, target, arguments.get("count"))
            else:
                answer = {"error": "history lookup is off: this channel is privacyOptInOnly"}
            return ToolResult.of(answer)

        return [tool_schema(history=history)], {"irc_lookup": handler}

    def _answer(self, irc: callbacks.Irc, kind: str, target: str) -> dict[str, Any]:
        match kind:
            case "whois" | "whowas" | "ctcp_version" | "ctcp_ping":
                # Several of these take a comma-separated list: "a,b" would hit two.
                if (
                    not target
                    or len(target) > 64
                    or "," in target
                    or not ircutils.isNick(target, strictRfc=False)
                ):
                    return {"error": "target must be a nick"}
            case "names" | "who" | "topic":
                if not ircutils.isChannel(target):
                    return {"error": "target must be a channel name like #chan"}
        match kind:
            case "channels":
                return self._channels(irc, target)
            case "names":
                return self._names(irc, target)
            case "whois":
                return self._whois(irc, target)
            case "whowas":
                return self._whowas(irc, target)
            case "who":
                return self._who(irc, target)
            case "topic":
                return self._topic(irc, target)
            case "network":
                return self._network(irc)
            case "ctcp_version":
                return self._ctcp_version(irc, target)
            case "ctcp_ping":
                return self._ctcp_ping(irc, target)
        return {"error": "unknown kind"}

    def _channels(self, irc: callbacks.Irc, pattern: str) -> dict[str, Any]:
        rows = self.channels(irc)
        if rows is None:
            return {"error": self.channels_error(irc)}
        if pattern:
            rows = [r for r in rows if ircquery.match_channel(r.name, pattern)]
        rows.sort(key=lambda r: (-r.users, r.name.lower()))
        return {
            "status": "ok",
            "total": len(rows),
            "channels": [
                {"name": r.name, "users": r.users, "topic": ircquery.clean_text(r.topic, 120)}
                for r in rows[:25]
            ],
        }

    def _names(self, irc: callbacks.Irc, channel: str) -> dict[str, Any]:
        result = self.names(irc, channel)
        if result is None:
            return {"error": SILENT}
        if result.error is not None:
            return {"error": result.error}
        return {
            "status": "ok",
            "channel": channel,
            "count": len(result.nicks),
            "nicks": result.nicks[:100],
        }

    def _whois(self, irc: callbacks.Irc, nick: str) -> dict[str, Any]:
        who = self.whois(irc, nick)
        if who is None:
            return {"error": SILENT}
        if who.error is not None:
            return {"error": who.error}
        return {
            "status": "ok",
            "nick": who.nick,
            "user": who.user,
            "host": who.host,
            "realname": ircquery.clean_text(who.realname, 120),
            "server": who.server,
            "server_info": ircquery.clean_text(who.server_info, 120),
            "channels": who.channels[:50],
            "account": who.account,
            "oper": who.oper,
            "away": ircquery.clean_text(who.away, 120) if who.away else None,
            "idle_seconds": who.idle_seconds,
            "signon": who.signon,
        }

    def _whowas(self, irc: callbacks.Irc, nick: str) -> dict[str, Any]:
        got = self.collect(irc, "whowas", nick, ircmsgs.IrcMsg(command="WHOWAS", args=(nick, "3")))
        if got is None:
            return {"error": SILENT}
        rows, error = got
        if error:
            return {"error": error}
        entries: list[dict[str, Any]] = []
        for numeric, args in rows:
            if numeric == "314" and len(args) >= 5:
                entries.append(
                    {
                        "nick": args[0],
                        "user": args[1],
                        "host": args[2],
                        "realname": ircquery.clean_text(args[4], 120),
                    }
                )
            elif numeric == "312" and entries and len(args) >= 3:
                entries[-1]["server"] = args[1]
                entries[-1]["last_seen"] = args[2]
            elif numeric == "301" and entries and len(args) >= 2:
                entries[-1]["away"] = ircquery.clean_text(args[1], 120)
        return {"status": "ok", "nick": nick, "entries": entries}

    def _who(self, irc: callbacks.Irc, channel: str) -> dict[str, Any]:
        got = self.collect(
            irc,
            "who",
            channel,
            ircmsgs.IrcMsg(command="WHO", args=(channel, f"%tcuhnfar,{WHO_TOKEN}")),
        )
        if got is None:
            return {"error": SILENT}
        rows, error = got
        if error:
            return {"error": error}
        members = [
            {
                "nick": nick,
                "away": flags.startswith("G"),
                "oper": "*" in flags,
                "status": "".join(c for c in flags if c in "@%+"),
                "bot": "B" in flags,
                "account": None if account == "0" else account,
                "host": f"{user}@{host}",
                "realname": ircquery.clean_text(realname, 60),
            }
            for user, host, nick, flags, account, realname in (r for r in rows if len(r) == 6)
        ]
        return {
            "status": "ok",
            "channel": channel,
            "count": len(members),
            "members": members[:100],
        }

    def _topic(self, irc: callbacks.Irc, channel: str) -> dict[str, Any]:
        if channel not in irc.state.channels:
            return self._listed_topic(irc, channel)
        got = self.collect(irc, "topic", channel, ircmsgs.IrcMsg(command="TOPIC", args=(channel,)))
        if got is None:
            return {"error": SILENT}
        rows, error = got
        if error:
            return {"status": "ok", "channel": channel, "topic": None, "note": error}
        out: dict[str, Any] = {"status": "ok", "channel": channel}
        for numeric, args in rows:
            if numeric == "332" and len(args) >= 2:
                out["topic"] = ircquery.clean_text(args[1], 300)
            elif numeric == "333" and len(args) >= 3:
                out["set_by"] = args[1].split("!", 1)[0]
                with contextlib.suppress(ValueError):
                    out["set_at"] = datetime.fromtimestamp(int(args[2]), UTC).isoformat()
        return out

    def _listed_topic(self, irc: callbacks.Irc, channel: str) -> dict[str, Any]:
        """The topic of a channel the bot isn't in, from LIST.

        Limnoria's state would throw on a 332 for a channel it doesn't hold.
        """
        rows = self.channels(irc)
        if rows is None:
            return {"error": SILENT}
        for row in rows:
            if ircutils.strEqual(row.name, channel):
                return {
                    "status": "ok",
                    "channel": row.name,
                    "topic": ircquery.clean_text(row.topic, 300),
                    "note": "setter unknown: the bot is not in this channel",
                }
        return {"error": "no such public channel"}

    def _network(self, irc: callbacks.Irc) -> dict[str, Any]:
        got = self.collect(
            irc,
            "network",
            "*",
            ircmsgs.IrcMsg(command="LUSERS"),
            ircmsgs.IrcMsg(command="VERSION"),
            ircmsgs.IrcMsg(command="ADMIN"),
            partial=True,
        )
        if got is None:
            return {"error": SILENT}
        rows, _ = got
        lines: dict[str, list[str]] = {"users": [], "server": [], "admin": []}
        for numeric, args in rows:
            if numeric in ("251", "255", "265", "266") and args:
                lines["users"].append(args[-1])
            elif numeric in ("252", "253", "254") and len(args) >= 2:
                lines["users"].append(f"{args[0]} {args[1]}")
            elif numeric == "351" and len(args) >= 2:
                lines["server"].append(f"{args[0]} on {args[1]}")
            elif numeric in ("257", "258", "259") and args:
                lines["admin"].append(ircquery.clean_text(args[-1], 120))
        return {"status": "ok", "network": network_of(irc), **lines}

    def _ctcp(self, irc: callbacks.Irc, nick: str, command: str, payload: str) -> str | None:
        """The body of a client's CTCP reply, or None if it sent none."""
        got = self.collect(
            irc,
            f"ctcp-{command}",
            nick,
            ircmsgs.privmsg(nick, f"\x01{payload}\x01"),
            timeout=CTCP_TIMEOUT,
        )
        return str(got[0][0]) if got and got[0] else None

    @staticmethod
    def _no_ctcp_reply(nick: str) -> dict[str, Any]:
        note = "no reply: the client ignores CTCP or the nick is offline"
        return {"status": "ok", "nick": nick, "reply": None, "note": note}

    def _ctcp_version(self, irc: callbacks.Irc, nick: str) -> dict[str, Any]:
        body = self._ctcp(irc, nick, "VERSION", "VERSION")
        if body is None:
            return self._no_ctcp_reply(nick)
        return {"status": "ok", "nick": nick, "client": ircquery.clean_text(body, 200)}

    def _ctcp_ping(self, irc: callbacks.Irc, nick: str) -> dict[str, Any]:
        # The client echoes the timestamp back.
        body = self._ctcp(irc, nick, "PING", f"PING {int(time.time() * 1000)}")
        if body is None:
            return self._no_ctcp_reply(nick)
        try:
            lag_ms = int(time.time() * 1000) - int(body.split()[0])
        except ValueError, IndexError:
            return {"status": "ok", "nick": nick, "reply": ircquery.clean_text(body, 60)}
        return {"status": "ok", "nick": nick, "lag_ms": lag_ms}

    def _history(self, irc: callbacks.Irc, channel: str, target: str, count: Any) -> dict[str, Any]:
        if not ircutils.isChannel(channel):
            return {"error": "history works in a channel, not a private message"}
        if target and not ircutils.strEqual(target, channel):
            return {"error": f"history only covers this channel ({channel})"}
        try:
            wanted = max(1, min(100, int(count))) if count is not None else 50
        except TypeError, ValueError:
            wanted = 50
        if "draft/chathistory" not in getattr(irc.state, "capabilities_ack", set()):
            return {"error": "the server has not granted chat history to the bot"}
        got = self.collect(
            irc,
            "history",
            channel,
            ircmsgs.IrcMsg(command="CHATHISTORY", args=("LATEST", channel, "*", str(wanted))),
        )
        if got is None:
            return {"error": SILENT}
        rows, _ = got
        lines = []
        for ts, nick, text, _msgid in rows:
            hhmm = ts[11:16] if len(ts) >= 16 else "?"
            if text.startswith("\x01ACTION ") and text.endswith("\x01"):
                text = f"* {text[8:-1]}"
            lines.append(f"{hhmm} <{nick}> {ircquery.clean_text(text, 300)}")
        return {"status": "ok", "channel": channel, "times": "UTC", "lines": lines}
