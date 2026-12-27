"""A real IRC server for the tests, and people to put on it.

`Ergo <https://ergo.chat>`_ is a small server that implements nearly all of
IRCv3, and it starts in 20 milliseconds, so every test gets its own. What the bot must get right about IRC is then checked by a
server that somebody else wrote, not by our idea of one.
"""

from __future__ import annotations

import base64
import json
import os
import shutil
import socket
import subprocess
import time
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from typing import NamedTuple

import supybot.ircmsgs as ircmsgs

# Release 2.19.2. Go's checksum database vouches for the source.
MODULE = "github.com/ergochat/ergo"
VERSION = "v1.2.1-0.20261227073356-5ae611e5eee2"
PASSWORD = "correct-horse"
WAIT_SECONDS = 10.0

CONFIG = {
    "network": {"name": "ErgoTest"},
    "server": {
        "name": "ergo.test",
        "casemapping": "ascii",
        "enforce-utf8": True,
        "max-sendq": "1M",
        "ip-limits": {"count": False, "throttle": False},
        "ip-cloaking": {"enabled": False},
        "compatibility": {"force-trailing": True, "send-unprefixed-sasl": True},
    },
    "accounts": {
        "authentication-enabled": True,
        "registration": {
            "enabled": True,
            "allow-before-connect": True,
            "bcrypt-cost": 4,
            "throttling": {"enabled": False},
        },
        "login-throttling": {"enabled": False},
        # Anyone may use any nick, as on AfterNET: the account says who it is.
        "nick-reservation": {"enabled": False},
        "multiclient": {"enabled": False},
    },
    "channels": {"default-modes": "+nt"},
    "fakelag": {"enabled": False},
    "history": {
        "enabled": True,
        "channel-length": 256,
        "client-length": 64,
        "chathistory-maxmessages": 100,
    },
    "metadata": {"enabled": True, "max-subs": 100, "max-keys": 100},
    "limits": {
        "nicklen": 32,
        "identlen": 20,
        "realnamelen": 150,
        "channellen": 64,
        "awaylen": 390,
        "kicklen": 390,
        "topiclen": 390,
        "monitor-entries": 100,
        "whowas-entries": 100,
        "chan-list-modes": 100,
        "registration-messages": 1024,
        "multiline": {"max-bytes": 4096, "max-lines": 100},
    },
    "logging": [{"method": "stderr", "type": "*", "level": "warn"}],
    "languages": {"enabled": False},
}


def binary() -> str:
    """The server: ``ergo`` from the PATH, or built from source once and kept."""
    if found := shutil.which("ergo"):
        return found
    kept = Path(os.environ.get("XDG_CACHE_HOME", "~/.cache")).expanduser()
    built = kept / "vibebot-ergo" / VERSION / "ergo"
    if built.exists():
        return str(built)
    go = shutil.which("go")
    assert go, "the tests need the Ergo IRC server: put `ergo` on the PATH, or install Go"
    module = subprocess.run(
        [go, "mod", "download", "-json", f"{MODULE}@{VERSION}"],
        check=True,
        capture_output=True,
        text=True,
    )
    source = json.loads(module.stdout)["Dir"]
    subprocess.run([go, "build", "-C", source, "-o", str(built), "."], check=True)
    return str(built)


@contextmanager
def running(directory: Path) -> Generator[int]:
    """A server keeping its files in ``directory``; yields its port."""
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    server = CONFIG["server"] | {"listeners": {f"127.0.0.1:{port}": {}}}
    config = CONFIG | {
        "server": server,
        "datastore": {"path": str(directory / "ircd.db")},
        "lock-file": str(directory / "ircd.lock"),
    }
    path = directory / "ircd.yaml"
    path.write_text(json.dumps(config))  # JSON is YAML
    ergo = binary()
    subprocess.run([ergo, "initdb", "--conf", str(path), "--quiet"], check=True)
    log = directory / "ergo.log"
    with log.open("w") as out:
        process = subprocess.Popen(
            [ergo, "run", "--conf", str(path)], stdout=out, stderr=subprocess.STDOUT
        )
    try:
        deadline = time.monotonic() + WAIT_SECONDS
        while True:
            try:
                socket.create_connection(("127.0.0.1", port)).close()
                break
            except OSError:
                assert process.poll() is None and time.monotonic() < deadline, log.read_text()
                time.sleep(0.01)
        yield port
    finally:
        process.terminate()
        process.wait(timeout=WAIT_SECONDS)


class Line(NamedTuple):
    """Something said, as a client shows it."""

    nick: str
    to: str
    text: str  # a reaction is its emoji; a multiline message has newlines
    msgid: str


class Person:
    """Someone else on the network, with a modern client."""

    CAPS = "message-tags batch echo-message sasl draft/account-registration draft/multiline"

    def __init__(self, port: int, nick: str, account: str | None = None) -> None:
        self.nick = nick
        self.account = account
        self.heard: list[Line] = []
        self._batches: dict[str, tuple[Line, list[str]]] = {}
        self._pings = 0
        self._socket = socket.create_connection(("127.0.0.1", port), timeout=WAIT_SECONDS)
        self._socket.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self._lines = self._socket.makefile("rb")
        self.send("CAP LS 302", f"NICK {nick}", f"USER {nick} 0 * :{nick}")
        self.send(f"CAP REQ :{self.CAPS}")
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
