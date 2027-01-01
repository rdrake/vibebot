"""The server's answers, handed to whichever feature is waiting for them.

Limnoria calls ``doNNN`` for each numeric and ``doFail`` and friends for each
command. These are the plugin's handlers that only pass a reply on; the
queries themselves are in ``irc_lookup.py`` and ``ircquery.py``.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from . import irc_lookup
from .irc_lookup import network_of

if TYPE_CHECKING:
    from supybot import callbacks
    from supybot.ircmsgs import IrcMsg

    from .bot_avatar import BotAvatar
    from .bot_guard import BotGuard
    from .file_host import FileHost
    from .sign_on_watch import SignOnWatches


class ServerReplies:
    """Mixed into the plugin, which sets the attributes below."""

    log: logging.Logger
    file_host: FileHost
    bot_guard: BotGuard
    _lookup: irc_lookup.IrcLookup
    _bot_avatar: BotAvatar
    _sign_on_watches: SignOnWatches

    def doToken(self, irc: callbacks.Irc, msg: IrcMsg) -> None:  # noqa: N802
        """``TOKEN GENERATE <service> :<token>``."""
        self.file_host.on_token(irc, msg)

    def doFail(self, irc: callbacks.Irc, msg: IrcMsg) -> None:  # noqa: N802
        """``FAIL <command> <code> [context] :<description>`` ends a wait on it.

        Nefarious names the key in the context for some METADATA codes and not
        others (VALUE_INVALID, RATE_LIMITED), and only the avatar is ever asked
        for, so any METADATA failure answers it.

        A refused BATCH is a reply of ours that nobody saw: it counted as sent
        when it was queued, so say so where replies are traced.
        """
        if len(msg.args) <= 2:
            return
        error = f"{msg.args[1]}: {msg.args[-1]}"
        if msg.args[0] == "TOKEN":
            self.file_host.on_fail(irc, error)
        elif msg.args[0] == "METADATA":
            self._bot_avatar.on_fail(irc, error)
        elif msg.args[0] == "BATCH":
            self.log.warning("server refused a multiline reply, not delivered: %s", error)

    def do761(self, irc: callbacks.Irc, msg: IrcMsg) -> None:  # noqa: N802
        """RPL_KEYVALUE."""
        self._bot_avatar.on_reply(irc, msg)

    do766 = do761  # RPL_KEYNOTSET

    def do730(self, irc: callbacks.Irc, msg: IrcMsg) -> None:  # noqa: N802
        """RPL_MONONLINE."""
        self._sign_on_watches.on_status(irc, msg)

    do731 = do730  # RPL_MONOFFLINE

    def do734(self, irc: callbacks.Irc, msg: IrcMsg) -> None:  # noqa: N802
        """ERR_MONLISTFULL."""
        self._sign_on_watches.on_list_full(irc, msg)

    def do354(self, irc: callbacks.Irc, msg: IrcMsg) -> None:  # noqa: N802
        """Record the +B flag out of a WHOX reply.

        Limnoria asks for ``%tuhnairf,1`` and unpacks the same nine fields
        (irclib.py:975) but keeps only the hostmask and account — the status
        field, where the bot flag lives, is dropped on the floor. Reading it
        here costs nothing: the reply is already arriving.
        """
        args = getattr(msg, "args", ())
        if len(args) == 9 and args[1] == irc_lookup.WHO_TOKEN:
            # irc_lookup kind=who: <me> 7 <chan> <user> <host> <nick> <flags>
            # <account> :<realname>
            # Filed under the channel and the nick: either may have been asked about.
            for asked in (args[2], args[5]):
                self._lookup.replies.feed("who", network_of(irc), asked, tuple(args[3:]))
            return
        if len(args) != 9 or args[1] != "1":
            return
        nick, status = args[5], args[6]
        self.bot_guard.on_who_status(irc, nick, status)

    def do322(self, irc: callbacks.Irc, msg: IrcMsg) -> None:  # noqa: N802
        """RPL_LIST: ``<me> <channel> <count> :<topic>``."""
        args = msg.args
        if len(args) < 3:
            return
        try:
            users = int(args[2])
        except ValueError:
            users = 0
        topic = args[3] if len(args) > 3 else ""
        self._lookup.replies.on_list_row(network_of(irc), args[1], users, topic)

    def do323(self, irc: callbacks.Irc, msg: IrcMsg) -> None:  # noqa: N802
        """RPL_LISTEND."""
        self._lookup.replies.on_list_end(network_of(irc))

    def do353(self, irc: callbacks.Irc, msg: IrcMsg) -> None:  # noqa: N802
        """RPL_NAMREPLY: ``<me> <symbol> <channel> :<nicks>``.

        Limnoria asks for ``userhost-in-names``, so an entry can be a whole
        ``@nick!user@host``.
        """
        args = msg.args
        if len(args) < 4:
            return
        self._lookup.replies.on_names_row(
            network_of(irc),
            args[2],
            [entry.partition("!")[0] or entry for entry in args[3].split()],
        )

    def do366(self, irc: callbacks.Irc, msg: IrcMsg) -> None:  # noqa: N802
        """RPL_ENDOFNAMES: ``<me> <channel> :End of /NAMES list``."""
        if len(msg.args) >= 2:
            self._lookup.replies.on_names_end(network_of(irc), msg.args[1])

    def do403(self, irc: callbacks.Irc, msg: IrcMsg) -> None:  # noqa: N802
        """ERR_NOSUCHCHANNEL / ERR_NOSUCHNICK / RPL_TRYAGAIN: ``<me> <target> :<text>``.

        Only a query already waiting on ``<target>`` is affected; a stray
        error for something nobody asked about is dropped by the registry.
        """
        if len(msg.args) >= 3:
            self._lookup.replies.on_error(network_of(irc), msg.args[1], msg.args[2])

    def do404(self, irc: callbacks.Irc, msg: IrcMsg) -> None:  # noqa: N802
        """ERR_CANNOTSENDTOCHAN: ``<me> <channel> :Cannot send to channel``.

        A queued reply counts as sent, so a ban, +m or +n that swallows it is
        otherwise invisible: prod logged two of these on #afternet only as
        Limnoria's "Unhandled error message". Say so where replies are traced.
        """
        if len(msg.args) >= 2:
            self.log.warning(
                "server refused a line to %s, not delivered: %s",
                msg.args[1],
                msg.args[2] if len(msg.args) >= 3 else "",
            )

    do401 = do403
    do263 = do403
    do406 = do403  # ERR_WASNOSUCHNICK
    do442 = do403  # ERR_NOTONCHANNEL (TOPIC)

    def do311(self, irc: callbacks.Irc, msg: IrcMsg) -> None:  # noqa: N802
        """WHOIS body lines: ``<me> <nick> ...`` — parsed in ircquery."""
        if len(msg.args) >= 2:
            self._lookup.replies.on_whois_numeric(network_of(irc), msg.command, msg.args[1:])
            if msg.command in ("312", "301"):
                # WHOWAS reuses 312 (server + signoff time) and 301 (away).
                self._lookup.replies.feed(
                    "whowas",
                    network_of(irc),
                    msg.args[1],
                    (msg.command, tuple(msg.args[1:])),
                )

    do301 = do311
    do312 = do311
    do313 = do311
    do317 = do311
    do319 = do311
    do330 = do311

    def do318(self, irc: callbacks.Irc, msg: IrcMsg) -> None:  # noqa: N802
        """RPL_ENDOFWHOIS."""
        if len(msg.args) >= 2:
            self._lookup.replies.on_whois_end(network_of(irc), msg.args[1])

    # -- generic collectors (see IrcQueryRegistry.collect) ------------------

    def _feed_query(self, irc: callbacks.Irc, kind: str, target: str, msg: IrcMsg) -> bool:
        return self._lookup.replies.feed(
            kind, network_of(irc), target, (msg.command, tuple(msg.args[1:]))
        )

    def do314(self, irc: callbacks.Irc, msg: IrcMsg) -> None:  # noqa: N802
        """RPL_WHOWASUSER: ``<me> <nick> <user> <host> * :<realname>``."""
        if len(msg.args) >= 2:
            self._feed_query(irc, "whowas", msg.args[1], msg)

    def do369(self, irc: callbacks.Irc, msg: IrcMsg) -> None:  # noqa: N802
        """RPL_ENDOFWHOWAS."""
        if len(msg.args) >= 2:
            self._lookup.replies.close("whowas", network_of(irc), msg.args[1])

    def do332(self, irc: callbacks.Irc, msg: IrcMsg) -> None:  # noqa: N802
        """RPL_TOPIC: ``<me> <channel> :<topic>``."""
        if len(msg.args) >= 3:
            self._feed_query(irc, "topic", msg.args[1], msg)

    def do333(self, irc: callbacks.Irc, msg: IrcMsg) -> None:  # noqa: N802
        """RPL_TOPICWHOTIME: ``<me> <channel> <setter> <ts>`` — ends a TOPIC."""
        if len(msg.args) >= 2 and self._feed_query(irc, "topic", msg.args[1], msg):
            self._lookup.replies.close("topic", network_of(irc), msg.args[1])

    def do331(self, irc: callbacks.Irc, msg: IrcMsg) -> None:  # noqa: N802
        """RPL_NOTOPIC."""
        if len(msg.args) >= 2:
            self._lookup.replies.close(
                "topic", network_of(irc), msg.args[1], error="no topic is set"
            )

    def do251(self, irc: callbacks.Irc, msg: IrcMsg) -> None:  # noqa: N802
        """LUSERS / VERSION / ADMIN lines for the ``network`` lookup."""
        self._feed_query(irc, "network", "*", msg)
        if msg.command in ("259", "423"):
            # ADMIN is sent last, so its end (or "no admin info") ends it all.
            self._lookup.replies.close("network", network_of(irc), "*")

    do252 = do251
    do253 = do251
    do254 = do251
    do255 = do251
    do256 = do251
    do257 = do251
    do258 = do251
    do259 = do251
    do265 = do251
    do266 = do251
    do351 = do251
    do423 = do251
