"""The assistant's ``react`` and ``delete_last_reply`` tools.

Both act on a message instead of sending one, and a successful call is the
whole answer: the turn ends without any text.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, Protocol

import supybot.ircmsgs as ircmsgs
import supybot.ircutils as ircutils

from .assistant import ExtraTools, ToolResult
from .irc_lookup import network_of
from .line_ids import LineIds, msgid_of, reply_parent

if TYPE_CHECKING:
    from supybot import callbacks

    from .delivery import Delivery
    from .identity import Caller
    from .service import LLMService

# Longest emoji accepted, in code points. Joined sequences (👨‍👩‍👧, 🏳️‍🌈) take
# several; anything longer is text, not a reaction.
_EMOJI_MAX_CHARS = 8

_REACT_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "react",
        "description": (
            "Add an emoji reaction to a message in this channel. With no "
            "nick it reacts to the message the user replied to, or to "
            "their own message when it is not a reply; with a nick, to "
            "that person's most recent message here. A "
            "successful reaction IS your whole reply: no text is sent "
            "after it. Use one real emoji character, not a :name:."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "emoji": {"type": "string", "description": "One emoji, e.g. 👍"},
                "nick": {
                    "type": "string",
                    "description": (
                        "Whose latest message to react to. Omit for the "
                        "message the user replied to, or their own."
                    ),
                },
            },
            "required": ["emoji"],
        },
    },
}

_DELETE_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "delete_last_reply",
        "description": (
            "Delete your own most recent reply in this channel (it "
            "disappears for people whose clients support message "
            "deletion). Use when someone asks you to delete, remove or "
            "take back what you just said. A successful delete IS your "
            "whole reply: no text is sent after it."
        ),
        "parameters": {"type": "object", "properties": {}},
    },
}


class Host(Protocol):
    log: logging.Logger
    llm_service: LLMService
    delivery: Delivery
    line_ids: LineIds


def is_emoji(text: str) -> bool:
    """Whether ``text`` reads as one emoji.

    ASCII is refused outright: a model handing over ":thumbsup:" or
    "thumbs up" would otherwise react with those words.
    """
    if not text or len(text) > _EMOJI_MAX_CHARS:
        return False
    return not any(ord(c) < 128 or c.isspace() for c in text)


def build(host: Host, irc: callbacks.Irc, msg: ircmsgs.IrcMsg, caller: Caller) -> ExtraTools:
    """Both tools, bound to the request they were offered for."""

    def react(arguments: dict[str, Any]) -> ToolResult:
        emoji = str(arguments.get("emoji", "") or "").strip()
        nick = str(arguments.get("nick", "") or "").strip()
        host.log.info("react: emoji=%r nick=%r network=%s", emoji, nick, network_of(irc))
        return ToolResult.of(_react(host, irc, msg, caller, emoji, nick))

    def delete_last_reply(arguments: dict[str, Any]) -> ToolResult:
        target = caller.reply_target
        host.log.info("delete_last_reply: target=%r network=%s", target, network_of(irc))
        return ToolResult.of(_delete_last_reply(host, irc, target, asked_by=msg.nick))

    return [_REACT_SCHEMA, _DELETE_SCHEMA], {
        "react": react,
        "delete_last_reply": delete_last_reply,
    }


def _react(
    host: Host, irc: callbacks.Irc, msg: ircmsgs.IrcMsg, caller: Caller, emoji: str, nick: str
) -> dict[str, Any]:
    if not is_emoji(emoji):
        return {"error": "emoji must be one emoji character, like 👍"}
    where = caller.reply_target
    request = msgid_of(msg)
    parent = reply_parent(getattr(msg, "server_tags", None))
    if not nick and parent:
        # A client reply points at the message they mean.
        msgid, whose = parent, f"the message {msg.nick} replied to"
    elif not nick or ircutils.strEqual(nick, msg.nick):
        # The requester's latest line is the one being answered.
        msgid, whose = request, f"{msg.nick}'s message"
    else:
        msgid = "" if caller.is_private else host.line_ids.latest(irc.network, where, nick)
        whose = f"{nick}'s message"
        if not msgid:
            # Nothing of theirs to point at. A ❌ on the request says so and
            # ends the turn like any reaction; given an error here, a model
            # wrote a fake "[reacted 🫡 to Larry's last message]" line instead.
            if request and host.llm_service.send_reaction(irc, where, request, "❌"):
                return {
                    "status": "ok",
                    "message": (
                        f"no recent message from {nick} to react to; "
                        f"reacted ❌ to {msg.nick}'s request"
                    ),
                }
            return {"error": f"no recent message from {nick} here"}
    if not msgid or not host.llm_service.send_reaction(irc, where, msgid, emoji):
        return {"error": "reactions are unavailable here; answer in text instead"}
    return {"status": "ok", "message": f"reacted {emoji} to {whose}"}


def _delete_last_reply(
    host: Host, irc: callbacks.Irc, target: str, *, asked_by: str
) -> dict[str, Any]:
    if "draft/message-redaction" not in getattr(irc.state, "capabilities_ack", set()):
        return {"error": "the server has not granted message deletion"}
    lines = host.line_ids.take_last_reply(irc.network, target)
    if not lines:
        return {"error": "no reply of mine here to delete (I forget them on restart)"}
    for msgid in lines:
        host.delivery.queue(
            irc, ircmsgs.IrcMsg(command="REDACT", args=(target, msgid, f"asked by {asked_by}"))
        )
    n = len(lines)
    return {"status": "ok", "message": f"deleted my last reply ({n} line{'s' if n != 1 else ''})"}
