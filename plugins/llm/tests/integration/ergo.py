"""The IRC server the tests run on.

`Ergo <https://ergo.chat>`_ is a small server that implements nearly all of
IRCv3, and it starts in 20 milliseconds, so every test gets its own. What the bot must get right about IRC is then checked by a
server that somebody else wrote, not by our idea of one.
"""

from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import time
from collections.abc import Callable, Generator
from contextlib import contextmanager
from pathlib import Path

# Release 2.19.2. Go's checksum database vouches for the source.
MODULE = "github.com/ergochat/ergo"
VERSION = "v1.2.1-0.20261227073356-5ae611e5eee2"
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
        "retention": {"allow-individual-delete": True},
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


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def wait_until_open(port: int, alive: Callable[[], bool], log: Path) -> None:
    deadline = time.monotonic() + WAIT_SECONDS
    while True:
        try:
            socket.create_connection(("127.0.0.1", port)).close()
            return
        except OSError:
            assert alive() and time.monotonic() < deadline, log.read_text()
            time.sleep(0.01)


@contextmanager
def running(directory: Path) -> Generator[int]:
    """A server keeping its files in ``directory``; yields its port."""
    port = free_port()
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
        wait_until_open(port, lambda: process.poll() is None, log)
        yield port
    finally:
        process.terminate()
        process.wait(timeout=WAIT_SECONDS)
