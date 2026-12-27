"""Messages of several lines, which arrive as an IRCv3 ``draft/multiline`` batch.

Limnoria hands the plugin each line on its own, and at the end of the batch
the whole of it, tagged onto the closing ``BATCH``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import supybot.ircmsgs as ircmsgs

from . import addressing

if TYPE_CHECKING:
    import supybot.callbacks as callbacks

_BATCH_TYPE = "draft/multiline"
_CONCAT_TAG = "draft/multiline-concat"


def is_part(irc: callbacks.Irc, msg: ircmsgs.IrcMsg) -> bool:
    """Whether ``msg`` is one line of a message that has not all arrived yet."""
    batch = irc.state.batches.get(msg.server_tags.get("batch"))
    return batch is not None and batch.type == _BATCH_TYPE


def is_end(msg: ircmsgs.IrcMsg) -> bool:
    """Whether the ``BATCH`` line ``msg`` completes a message of several lines."""
    batch = msg.tagged("batch")
    return msg.args[0].startswith("-") and batch is not None and batch.type == _BATCH_TYPE


def whole(msg: ircmsgs.IrcMsg) -> ircmsgs.IrcMsg | None:
    """The message that the ``BATCH`` line ``msg`` completes, as one PRIVMSG.

    None for any other batch, and for one inside another: that is history.
    """
    if not is_end(msg):
        return None
    batch = msg.tagged("batch")
    opener, *lines = batch.messages
    lines = [line for line in lines if line.command == "PRIVMSG"]
    if not lines or batch.parent_batch is not None:
        return None
    text = lines[0].args[1]
    for line in lines[1:]:
        text += ("" if _CONCAT_TAG in line.server_tags else "\n") + line.args[1]
    # The opener has the tags of the whole, such as msgid; the lines know
    # which channel they are in.
    message = ircmsgs.IrcMsg(
        msg=lines[0],
        server_tags=opener.server_tags,
        args=(lines[0].args[0], addressing.scrub(text)),
    )
    message.channel = lines[0].channel  # which a copy does not get
    return message


def hide_from_dispatcher(msg: ircmsgs.IrcMsg) -> None:
    """Stop Limnoria from running the first line of a completed batch as a command.

    It builds a message from the opener, so a tag there marks that one too.
    """
    msg.tagged("batch").messages[0].tag("addressed", "")
