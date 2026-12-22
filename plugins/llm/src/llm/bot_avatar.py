"""The bot's own profile picture: the ``avatar`` key of IRCv3 metadata.

Clients such as Seance show it next to the bot's nick. A bot owner changes it
with ``@botavatar``, or by asking (the ``set_bot_avatar`` tool).
"""

from __future__ import annotations

import logging
import threading
from typing import TYPE_CHECKING, Any
from urllib.parse import urlparse

import supybot.ircdb as ircdb
import supybot.ircmsgs as ircmsgs
import supybot.ircutils as ircutils

from .assistant import ExtraTools, ToolResult
from .irc_lookup import IrcLookup, network_of

if TYPE_CHECKING:
    from supybot import callbacks

KEY = "avatar"
# Room for the URL in "METADATA * SET avatar :<url>" under the 512-byte line,
# with margin for the prefix the server adds when it relays the key.
URL_MAX_CHARS = 400

_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "set_bot_avatar",
        "description": (
            "Change your own IRC profile picture (the image clients show "
            "next to your nick; not a verse character). Bot owners only: "
            "anyone else is refused. action='set' with an https image "
            "url, or action='clear' to remove it."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["set", "clear"]},
                "url": {
                    "type": "string",
                    "description": "https URL of the image, for action='set'.",
                },
            },
            "required": ["action"],
        },
    },
}


def url_problem(url: str) -> str | None:
    """Why ``url`` cannot be the bot's avatar, or None when it can.

    Clients load the avatar as an image for everyone who sees the bot, so
    only an https URL with a host qualifies: http would be mixed content in a
    web client, and data:/javascript:/file: are never images to fetch.
    """
    if len(url) > URL_MAX_CHARS:
        return f"the url is longer than {URL_MAX_CHARS} characters"
    if any(c.isspace() or ord(c) < 32 or ord(c) == 127 for c in url):
        return "the url has spaces or control characters in it"
    parsed = urlparse(url)
    if parsed.scheme.lower() != "https" or not parsed.hostname:
        return "the avatar must be an https:// url"
    return None


class BotAvatar:
    """Reads and changes the avatar; each call waits for the server's answer."""

    def __init__(self, lookup: IrcLookup, log: logging.Logger) -> None:
        self._lookup = lookup
        self._log = log
        # Replies carry no request id, so a GET and a SET in flight together
        # could not tell their answers apart.
        self._one_at_a_time = threading.Lock()

    def get(self, irc: callbacks.Irc) -> tuple[bool, str | None]:
        """``(True, url or None)``, or ``(False, reason)``."""
        return self._request(irc, "GET", KEY)

    def set(self, irc: callbacks.Irc, url: str | None) -> tuple[bool, str]:
        """Set the avatar to ``url``, or clear it with None.

        Returns ``(ok, message)``; the message is safe to show anyone.
        """
        if url is not None and (problem := url_problem(url)):
            return False, problem
        ok, value = self._request(irc, "SET", KEY, *([] if url is None else [url]))
        self._log.info(
            "bot avatar: %s network=%s ok=%s",
            "set" if url is not None else "clear",
            network_of(irc),
            ok,
        )
        if not ok:
            return False, f"the avatar was not changed: {value}"
        if url is None:
            if value is None:
                return True, "avatar cleared"
            return False, "the server still reports an avatar"
        if value != url:
            return False, "the server did not store the avatar"
        return True, f"avatar set to {url}"

    def _request(self, irc: callbacks.Irc, *args: str) -> tuple[bool, str | None]:
        """Send ``METADATA * <args>`` and wait for 761 (a value), 766 (none) or FAIL."""
        if "draft/metadata-2" not in getattr(irc.state, "capabilities_ack", set()):
            return False, "the server has not granted draft/metadata-2"
        with self._one_at_a_time:
            got = self._lookup.collect(
                irc, "metadata", KEY, ircmsgs.IrcMsg(command="METADATA", args=("*", *args))
            )
        rows, error = got or ([], None)
        if error:
            return False, error
        if not rows:
            return False, "the server did not answer"
        return True, rows[-1]

    def on_reply(self, irc: callbacks.Irc, msg: ircmsgs.IrcMsg) -> None:
        """761 RPL_KEYVALUE or 766 RPL_KEYNOTSET: ``<me> <target> <key> ...``.

        Only a reply about the bot itself answers the wait; WHOIS uses 760,
        and nothing else here asks for metadata.
        """
        args = msg.args
        if len(args) < 3 or not ircutils.strEqual(args[1], irc.nick):
            return
        value = args[4] if msg.command == "761" and len(args) > 4 else None
        if self._lookup.replies.feed("metadata", network_of(irc), args[2], value):
            self._lookup.replies.close("metadata", network_of(irc), args[2])

    def on_fail(self, irc: callbacks.Irc, error: str) -> None:
        """``FAIL METADATA``: the server refused what was asked."""
        self._lookup.replies.close("metadata", network_of(irc), KEY, error=error)

    def build_tool(self, irc: callbacks.Irc, msg: ircmsgs.IrcMsg) -> ExtraTools:
        """Offered to every speaker, so the cached prompt stays the same; only a
        bot owner can use it."""

        def set_bot_avatar(arguments: dict[str, Any]) -> ToolResult:
            if not ircdb.checkCapability(msg.prefix, "owner"):
                self._log.info("set_bot_avatar: refused for %s", msg.nick)
                return ToolResult.of({"error": "only a bot owner can change my avatar"})
            action = str(arguments.get("action", "") or "").strip().lower()
            url = str(arguments.get("url", "") or "").strip()
            if action not in ("set", "clear"):
                return ToolResult.of({"error": "action must be set or clear"})
            if action == "set" and not url:
                return ToolResult.of({"error": "action='set' needs a url"})
            ok, message = self.set(irc, url if action == "set" else None)
            return ToolResult.of({"status": "ok", "message": message} if ok else {"error": message})

        return [_SCHEMA], {"set_bot_avatar": set_bot_avatar}
