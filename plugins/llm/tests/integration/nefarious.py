"""Nefarious, the server AfterNET runs, in place of Ergo.

``make test-nefarious`` runs the integration tests on it, in Docker. Each test
gets a container of its own. The iauthd-ts program from the same image checks
logins against a file, where AfterNET would ask its services.
"""

from __future__ import annotations

import os
import socket
import subprocess
import time
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path

from .ergo import free_port, wait_until_open
from .person import PASSWORD

# The head of the ircv3.2-upgrade branch, 2026-12-23.
IMAGE = "ghcr.io/evilnet/nefarious2:ircv3.2-upgrade-815d619"
ACCOUNTS = ("alice", "bob")

_CONFIG = """
General { name = "nefarious.test"; description = "test"; numeric = 1; };
Admin { Location = "here"; Contact = "nobody"; };
Class {
    name = "Users"; pingfreq = 90; maxlinks = 100; sendq = 1000000;
    usermode = "x"; fakelagminimum = 0; fakelagfactor = 0;
};
Client { ip = "*"; host = "*"; class = "Users"; };
Port { port = %i; };
IAuth { program = "node" "/home/nefarious/ircd/iauthd-ts/dist/index.js" "-c" "/test/ircd.conf"; };
#IAUTH POLICY RTAWUwFrS
#IAUTH SASLDB /test/accounts
Features {
    "NETWORK" = "NefariousTest";
    "HIDDEN_HOST" = "users.test";
    "IPCHECK" = "FALSE";
    "SSL_CERTFILE" = "/test/ircd.pem";
    "SSL_KEYFILE" = "/test/ircd.pem";
    "CAP_draft_chathistory" = "TRUE";
    "CAP_draft_metadata_2" = "TRUE";
    "CAP_draft_message_redaction" = "TRUE";
    "CHATHISTORY_REQUIRE_AUTH" = "FALSE";
    "SASL_SERVER" = "*";
};
"""


@contextmanager
def running(directory: Path) -> Generator[int]:
    """A server keeping its files in ``directory``; yields its port."""
    port = free_port()
    (directory / "ircd.conf").write_text(_CONFIG % port)
    (directory / "accounts").write_text("".join(f"{name}:{PASSWORD}\n" for name in ACCOUNTS))
    pem = str(directory / "ircd.pem")  # it won't start without one
    key = ["-newkey", "ec", "-pkeyopt", "ec_paramgen_curve:prime256v1", "-nodes", "-keyout", pem]
    subprocess.run(
        ["openssl", "req", "-x509", "-subj", "/CN=nefarious.test", *key, "-out", pem + ".crt"],
        check=True,
        capture_output=True,
    )
    with (directory / "ircd.pem").open("a") as both:
        both.write((directory / "ircd.pem.crt").read_text())
    (directory / "ircd.pem").chmod(0o644)
    directory.chmod(0o777)  # the server runs as a user of its own
    log = directory / "nefarious.log"
    name = f"vibebot-test-{port}"
    ircd = ["/home/nefarious/bin/ircd", "-n", "-d", "/test", "-f", "ircd.conf"]
    # Root has to give way to the image's own user: the server won't run as root.
    user = [f"--user={os.getuid()}:{os.getgid()}"] if os.getuid() else []
    options = ["--rm", "--init", "--name", name, "--network=host", f"--volume={directory}:/test"]
    with log.open("w") as out:
        process = subprocess.Popen(
            ["docker", "run", *options, *user, "--entrypoint", ircd[0], IMAGE, *ircd[1:]],
            stdout=out,
            stderr=subprocess.STDOUT,
        )
    try:
        wait_until_open(port, lambda: process.poll() is None, log)
        wait_for_logins(port)
        yield port
    finally:
        subprocess.run(["docker", "kill", name], check=False, capture_output=True)
        process.wait(timeout=10)


def _until(client: socket.socket) -> bytes:
    """The answer to CAP LS, whose last line has no ``*`` before the list."""
    lines = client.makefile("rb")
    offered = b""
    for line in lines:
        offered += line
        if b" LS :" in line:
            break
    return offered


def wait_for_logins(port: int) -> None:
    """The program that checks them starts after the server."""
    deadline = time.monotonic() + 10
    offered = b""
    while b"sasl=" not in offered:
        assert time.monotonic() < deadline, offered
        with socket.create_connection(("127.0.0.1", port), timeout=5) as client:
            client.sendall(b"CAP LS 302\r\n")
            offered = _until(client)


def chosen() -> bool:
    return os.environ.get("VIBEBOT_TEST_IRCD") == "nefarious"
