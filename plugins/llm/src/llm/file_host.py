"""The network's own file host: where it is, and permission to upload to it.

IRCv3 ``draft/FILEHOST`` advertises the upload URL and ``draft/authtoken``
grants a single-use token for it. ``webroot.py`` does the uploading.
"""

from __future__ import annotations

import logging
import threading
from typing import TYPE_CHECKING

import supybot.ircmsgs as ircmsgs
import supybot.world as world

from .irc_lookup import IrcLookup, network_of

if TYPE_CHECKING:
    from supybot import callbacks

_QUERY = ("filehost_token", "FILEHOST")


class FileHost:
    def __init__(self, lookup: IrcLookup, log: logging.Logger) -> None:
        self._lookup = lookup
        self._log = log
        # Replies carry no id, and every caller waiting on the same query
        # would be handed the same single-use token.
        self._one_at_a_time = threading.Lock()

    @staticmethod
    def _network() -> tuple[callbacks.Irc, str] | None:
        """The network that grants tokens for an https file host, and its URL."""
        for irc in list(world.ircs):
            url = irc.state.supported.get("draft/FILEHOST")
            if (
                "draft/authtoken" in irc.state.capabilities_ack
                and isinstance(url, str)
                and url.startswith("https://")
            ):
                return irc, url
        return None

    def endpoint(self) -> str | None:
        """The upload URL, or None when no network has a file host."""
        found = self._network()
        return found[1] if found else None

    def token(self, endpoint: str) -> str | None:
        """A fresh single-use token for ``endpoint``, or None with the reason logged.

        Refuses when the advertising network changed since ``endpoint`` was
        read, so one network's token never goes to another network's host.
        """
        found = self._network()
        if found is None or found[1] != endpoint:
            return None
        with self._one_at_a_time:
            got = self._lookup.collect(
                found[0],
                *_QUERY,
                ircmsgs.IrcMsg(command="TOKEN", args=("GENERATE", "FILEHOST")),
            )
        if got is None:
            self._log.warning("filehost: no reply to TOKEN GENERATE; storing image locally")
            return None
        rows, error = got
        if error is not None:
            self._log.warning("filehost: server refused a token: %s", error)
            return None
        return rows[0] if rows else None

    def on_token(self, irc: callbacks.Irc, msg: ircmsgs.IrcMsg) -> None:
        """``TOKEN GENERATE FILEHOST :<token>``."""
        if msg.args[:2] == ("GENERATE", "FILEHOST") and len(msg.args) > 2:
            kind, target = _QUERY
            self._lookup.replies.feed(kind, network_of(irc), target, msg.args[2])
            self._lookup.replies.close(kind, network_of(irc), target)

    def on_fail(self, irc: callbacks.Irc, error: str) -> None:
        """``FAIL TOKEN``: the server refused."""
        kind, target = _QUERY
        self._lookup.replies.close(kind, network_of(irc), target, error=error)
