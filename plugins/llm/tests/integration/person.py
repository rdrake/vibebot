"""The other people on the server."""

from __future__ import annotations

import base64
import socket
from typing import NamedTuple

import supybot.ircmsgs as ircmsgs

PASSWORD = "correct-horse"
WAIT_SECONDS = 10.0


class Line(NamedTuple):
    """Something said, as a client shows it."""

    nick: str
    to: str
    text: str  # a reaction is its emoji; a multiline message has newlines
    msgid: str


class Person:
    """Someone else on the network, with a modern client."""

    CAPS = "message-tags batch echo-message draft/multiline draft/message-redaction"

    def __init__(self, port: int, nick: str, account: str | None = None) -> None:
        self.nick = nick
        self.account = account
        self.heard: list[Line] = []
        self.deleted: list[str] = []  # msgids
        self._batches: dict[str, tuple[Line, list[str]]] = {}
        self._pings = 0
        self._socket = socket.create_connection(("127.0.0.1", port), timeout=WAIT_SECONDS)
        self._socket.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self._lines = self._socket.makefile("rb")
        self.send("CAP LS 302", f"NICK {nick}", f"USER {nick} 0 * :{nick}")
        logging_in = " sasl" if account else ""
        self.send(f"CAP REQ :{self.CAPS}{logging_in}")
        self.wait_for("CAP", "ACK")
        if account:
            self._log_in(account)
        self.send("CAP END")
        self.wait_for("001")
        self.sync()
        self.heard.clear()

    def _log_in(self, account: str) -> None:
        """Register the account, or log in to it if someone already has."""
        self.send(f"REGISTER {account} * {PASSWORD}")
        while True:
            answer = self.wait_for()
            if answer.command == "REGISTER":
                return
            if answer.command == "FAIL":
                break
        secret = base64.b64encode(f"\0{account}\0{PASSWORD}".encode()).decode()
        self.send("AUTHENTICATE PLAIN")
        self.wait_for("AUTHENTICATE")
        self.send(f"AUTHENTICATE {secret}")
        self.wait_for("903")

    def send(self, *lines: str) -> None:
        self._socket.sendall("".join(f"{line}\r\n" for line in lines).encode())

    def say(self, to: str, text: str, tags: dict[str, str] | None = None) -> None:
        """Say ``text``, as one multiline message if it has newlines."""
        prefix = f"@{';'.join(f'{k}={v}' for k, v in tags.items())} " if tags else ""
        first, *more = text.split("\n")
        if not more:
            self.send(f"{prefix}PRIVMSG {to} :{first}")
            return
        lines = [f"@batch=1 PRIVMSG {to} :{line}" for line in (first, *more)]
        self.send(f"{prefix}BATCH +1 draft/multiline {to}", *lines, "BATCH -1")

    def wait_for(self, command: str = "", *args: str) -> ircmsgs.IrcMsg:
        """Read until a ``command`` (or anything) that has ``args`` among its own."""
        while True:
            raw = self._lines.readline()
            assert raw, f"{self.nick} was disconnected"
            msg = ircmsgs.IrcMsg(raw.decode())
            assert msg.command not in ("ERROR", "433", "904"), str(msg)
            self._hear(msg)
            if command in ("", msg.command) and set(args) <= set(msg.args):
                return msg

    def _hear(self, msg: ircmsgs.IrcMsg) -> None:
        tags = msg.server_tags
        if msg.command == "BATCH" and msg.args[1:2] == ("draft/multiline",):
            self._batches[msg.args[0][1:]] = (Line(msg.nick, msg.args[2], "", tags["msgid"]), [])
        elif msg.command == "BATCH" and msg.args[0][1:] in self._batches:
            line, pieces = self._batches.pop(msg.args[0][1:])
            self.heard.append(line._replace(text="".join(pieces).removeprefix("\n")))
        elif msg.command in ("PRIVMSG", "NOTICE") and tags.get("batch") in self._batches:
            joint = "" if "draft/multiline-concat" in tags else "\n"
            self._batches[tags["batch"]][1].append(joint + msg.args[1])
        elif msg.command in ("PRIVMSG", "NOTICE") and "msgid" in tags:
            self.heard.append(Line(msg.nick, *msg.args, tags["msgid"]))
        elif msg.command == "REDACT":
            self.deleted.append(msg.args[1])
        elif msg.command == "TAGMSG" and "+draft/react" in tags:
            self.heard.append(Line(msg.nick, msg.args[0], tags["+draft/react"], tags["msgid"]))

    def sync(self) -> None:
        """Wait until the server has dealt with all that was sent, and hear the result."""
        self._pings += 1
        self.send(f"PING sync-{self._pings}")
        self.wait_for("PONG", f"sync-{self._pings}")

    def quit(self) -> None:
        self.send("QUIT")
        while self._lines.readline():
            pass
        self._socket.close()
