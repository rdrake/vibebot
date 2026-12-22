"""Two changes to Limnoria's own IRC class, made when the plugin loads.

Neither has a setting or a hook in Limnoria, so they replace attributes of
``irclib.Irc`` and affect every connection.
"""

from __future__ import annotations

import time

import supybot.conf as conf
from supybot import irclib, ircmsgs

from .delivery import irc_has_caps

# What irc_lookup's history, delete_last_reply, uploads to the file host and the
# bot's own avatar need. Limnoria's list has none of them, and AfterNET
# (Nefarious) gates CHATHISTORY and REDACT on theirs.
_EXTRA_CAPABILITIES = frozenset(
    {"draft/authtoken", "draft/chathistory", "draft/message-redaction", "draft/metadata-2"}
)


def joins_without_who(irc: irclib.Irc) -> bool:
    """Whether the server says who is logged in without being asked.

    ``extended-join`` puts the account on a JOIN and ``account-tag`` on every
    message, so the WHO that Limnoria sends on joining adds nothing.
    """
    return irc_has_caps(irc, "account-tag", "extended-join")


def _do_join(self: irclib.Irc, msg: ircmsgs.IrcMsg) -> None:
    """``Irc.doJoin`` without the queries nothing here reads.

    Stock Limnoria asks for the ban list and a WHO on every join. Both wait
    behind the server's flood limit and hold up everything sent after them.
    The ban list is never asked for; the WHO only where it is needed.
    """
    if msg.nick != self.nick:
        return
    channel = msg.args[0]
    if not joins_without_who(self):
        self.queueMsg(ircmsgs.who(channel, args=("%tuhnairf,1",)))
        # Limnoria's do315 takes this out again. No WHO, no do315, so without
        # one the entry would never go.
        self.startedSync[channel] = time.time()
    self.queueMsg(ircmsgs.mode(channel))


def _request_more_capabilities() -> None:
    """Widen the capabilities Limnoria asks for, with experimentalExtensions on.

    Limnoria asks for its experimental set in answer to CAP LS but not to CAP
    NEW, and AfterNET's bouncer announces ``draft/multiline`` by CAP NEW after
    SASL. So the experimental set joins the standard one.
    """
    experimental = set(irclib.Irc.REQUEST_EXPERIMENTAL_CAPABILITIES) | _EXTRA_CAPABILITIES
    irclib.Irc.REQUEST_EXPERIMENTAL_CAPABILITIES = experimental
    if conf.supybot.protocols.irc.experimentalExtensions():
        irclib.Irc.REQUEST_CAPABILITIES = set(irclib.Irc.REQUEST_CAPABILITIES) | experimental


def apply() -> None:
    """Make both changes. Harmless to repeat on a reload."""
    irclib.Irc.doJoin = _do_join
    _request_more_capabilities()
