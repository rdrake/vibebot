"""Sending to IRC: how a reply is shaped, and how a worker thread sends it.

The functions here turn text into IRC lines and touch no shared state. The one
class, ``Delivery``, does the sending. Limnoria's outbound queue isn't safe to
use from several threads, so every worker-thread send holds ``send_lock``.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, Protocol

import supybot.callbacks as callbacks
import supybot.conf as conf
import supybot.ircmsgs as ircmsgs
import supybot.ircutils as ircutils
from supybot import world

if TYPE_CHECKING:
    import logging

    from supybot.ircmsgs import IrcMsg

    from .executor import LLMExecutor
    from .service import LLMService

# CTCP framing around a /me payload: it shares the line budget with the text.
ACTION_WRAPPER = "\x01ACTION \x01"
FULL_ANSWER_LABEL = "Full answer"

# Replies that wrap to at most this many IRC lines go inline as one IRCv3
# draft/multiline batch; longer ones get a teaser of at most
# TEASER_MAX_CHARS plus a link to the full answer.
MULTILINE_MAX_LINES = 3
TEASER_MAX_CHARS = 220


def joined_channels() -> set[str]:
    """Channels the bot is in, on any network. A copy: channel state changes
    under JOIN and PART on the IRC thread."""
    seen: set[str] = set()
    for irc in list(world.ircs):
        seen.update(irc.state.channels.keys())
    return seen


def irc_for(target: str, network: str = "") -> callbacks.Irc | None:
    """The connection that can deliver to ``target`` now, if any.

    With ``network``, only that network's: a channel or nick of the same name
    elsewhere is a different place.
    """
    for irc in list(world.ircs):
        if network and irc.network.lower() != network.lower():
            continue
        if can_reach(irc, target):
            return irc
    return None


def can_reach(irc: callbacks.Irc, target: str) -> bool:
    """Whether ``irc`` can deliver a line to ``target`` now.

    A channel must be joined; a person only needs the connection to have
    finished registering. Limnoria still lists the channels of a connection
    that has dropped, and only when it reconnects does it forget them and
    empty its queue, so a line sent in between is lost.
    """
    if irc.driver is None or not irc.driver.connected:
        return False
    if ircutils.isChannel(target):
        return target in irc.state.channels
    return bool(irc.afterConnect)


def truncate_to_word_boundary(text: str, max_chars: int) -> str:
    """Truncate ``text`` to ``max_chars``, breaking at the last word boundary."""
    if max_chars <= 0 or len(text) <= max_chars:
        return text
    trimmed = text[:max_chars].rstrip()
    last_space = trimmed.rfind(" ")
    if last_space > 0:
        trimmed = trimmed[:last_space].rstrip()
    return trimmed


def truncate_to_byte_budget(text: str, max_bytes: int) -> str:
    """Truncate ``text`` to ``max_bytes`` of UTF-8, breaking at the last word boundary.

    The byte twin of :func:`truncate_to_word_boundary`, for anything that has
    to fit an IRC line: the wire limit counts bytes, and a character budget
    lets CJK or emoji text through at three or four times the size. Unlike the
    character version, a budget of zero or less yields ``""``.
    """
    encoded = text.encode("utf-8")
    if len(encoded) <= max_bytes:
        return text
    if max_bytes <= 0:
        return ""
    # A byte cut can split a character; "ignore" drops only that partial tail.
    trimmed = encoded[:max_bytes].decode("utf-8", "ignore").rstrip()
    last_space = trimmed.rfind(" ")
    if last_space > 0:
        trimmed = trimmed[:last_space].rstrip()
    return trimmed


def irc_has_caps(irc: callbacks.Irc, *names: str) -> bool:
    """Return True iff every named IRCv3 capability is in ``capabilities_ack``.

    Tolerates a partially-initialized ``irc`` (missing state or capability
    set) by treating absence as "not acked".
    """
    caps = getattr(getattr(irc, "state", None), "capabilities_ack", None) or ()
    return all(name in caps for name in names)


def collapse_lines(text: str) -> str:
    """Collapse multi-line text into a single IRC-safe line."""
    return " | ".join(line for line in text.splitlines() if line.strip())


def extract_action(bot_nick: str, response: str) -> str | None:
    """Return action text if *response* looks like an IRC action, else ``None``.

    Recognises both ``/me does something`` and ``* BotNick does something``.
    Embedded newlines are collapsed because IRC ACTION payloads are
    single-line; sending a multi-line action would put raw ``\\n`` bytes on
    the wire, which the server parses as separate commands and treats as
    Excess Flood.
    """
    if response.startswith("/me ") and len(response) > 4:
        return collapse_lines(response[4:]) or None
    star_prefix = f"* {bot_nick} "
    if response.startswith(star_prefix) and len(response) > len(star_prefix):
        return collapse_lines(response[len(star_prefix) :]) or None
    return None


def privmsg(target: str, text: str, reply_to: str | None = None) -> IrcMsg:
    """Build a PRIVMSG whose body is neutralized against IRC injection.

    ``reply_to`` is the msgid of the message being answered. Supplying it
    attaches the IRCv3 ``+draft/reply`` tag, which is what makes a client
    thread the line under the original request instead of dropping it into
    the channel unattached. The chat path gets this free from
    ``irc.reply``; a reminder has no ``msg`` to reply to, so the
    msgid has to be carried from submission and re-attached here. Callers
    must check ``message-tags`` is ACKed before passing it — a tag the
    server never negotiated has no business on the wire.

    Routes the body through Limnoria's ``ircutils.safeArgument`` (which
    repr()s any string containing CR, LF, or NUL) so model- or
    user-derived text cannot smuggle a second IRC command onto the wire.
    This is the raw-queue counterpart to the ``safeArgument`` that
    ``irc.reply`` applies on the chat-loop path: ``Delivery.queue`` callers
    construct ``ircmsgs.privmsg`` directly and would otherwise rely solely
    on an ``IrcMsg.__init__`` assertion that disappears under ``python -O``.
    Callers should still ``collapse_lines`` multi-line bodies first so a
    legitimate answer is split into a readable line rather than repr()'d.
    """
    out = ircmsgs.privmsg(target, ircutils.safeArgument(text))
    if reply_to:
        out = ircmsgs.IrcMsg(msg=out, server_tags={"+draft/reply": reply_to})
    return out


def trim_teaser(teaser: str, max_chars: int) -> str:
    """Collapse and trim a teaser so the link reply stays on one line."""
    teaser = " ".join(teaser.split()) or FULL_ANSWER_LABEL
    truncated = truncate_to_word_boundary(teaser, max_chars)
    if truncated != teaser:
        truncated = truncated.rstrip(" ,;:-")
    if truncated:
        return truncated
    # The label is a fallback, not an exemption from the budget.
    return FULL_ANSWER_LABEL if max_chars <= 0 or len(FULL_ANSWER_LABEL) <= max_chars else ""


def first_line_teaser(text: str, max_chars: int) -> str:
    """Return a deterministic one-line teaser when LLM summarization fails."""
    teaser = next((line.strip() for line in text.splitlines() if line.strip()), FULL_ANSWER_LABEL)
    teaser = teaser.lstrip("#").strip()
    teaser = teaser.lstrip("-* ").strip()
    return trim_teaser(teaser, max_chars)


def finish_line(
    content: str,
    *,
    inline: str | None,
    allowed: int,
    teaser_fn: Callable[[str, int], str],
    save_fn: Callable[[str], str | None],
    nick_prefix: str = "",
    teaser_cap: int | None = None,
    save_failed_fallback: str | None = None,
) -> str:
    """Finish ``content`` as exactly one IRC wire-line string.

    The single inline-vs-pastebin policy shared by the live reply path
    (``Delivery.long_reply``) and unattended delivery
    (``Delivery.unattended_line``): if ``inline`` fits one wire-line it is
    returned as-is; otherwise ``content`` is saved via ``save_fn`` and replaced
    with ``nick_prefix`` + teaser + URL suffix. Callers keep their own send
    mechanism and teaser strategy.

    Args:
        content: Full body to pastebin on overflow.
        inline: One-line inline candidate, or None when the content may
            never go inline (multi-line live replies pastebin
            unconditionally rather than collapsing).
        allowed: Wire-line budget (``supybot.reply.mores.length``).
        teaser_fn: ``(content, max_chars) -> str`` producing the final,
            already-trimmed teaser for the link line.
        save_fn: ``(content) -> url | None`` pastebin hook.
        nick_prefix: Optional lead such as ``"nick: "`` or the reply
            icons, reserved out of the teaser budget and prepended to the
            link line.
        teaser_cap: Optional hard cap on teaser length
            (``TEASER_MAX_CHARS``).
        save_failed_fallback: Line to return when the save fails; None
            sends the teaser alone rather than risking an oversized body.
    """
    if inline is not None and len(ircutils.wrap(inline, allowed) or [inline]) <= 1:
        return inline
    url = save_fn(content)
    if not url and save_failed_fallback is not None:
        return save_failed_fallback
    suffix = f" - {FULL_ANSWER_LABEL}: {url}" if url else ""
    label_line = f"{nick_prefix}{FULL_ANSWER_LABEL}: {url}"
    # Bytes, because ``allowed`` is what ircutils.wrap measures above: a
    # character budget let a CJK or emoji teaser run the line to three
    # times the budget and the server cut the URL off the end. Whatever
    # teaser_fn returns — an LLM summary included — is clipped to it.
    # Proved for any teaser_fn in docs/formal/IrcLine.lean.
    max_bytes = max(0, allowed - len(suffix.encode()) - len(nick_prefix.encode()))
    max_chars = max_bytes if teaser_cap is None else min(teaser_cap, max_bytes)
    if max_chars <= 0 and url:
        return label_line
    raw = teaser_fn(content, max_chars)
    teaser = truncate_to_byte_budget(raw, max_bytes)
    if teaser != raw:
        teaser = teaser.rstrip(" ,;:-")
    if not teaser and url:
        return label_line
    return f"{nick_prefix}{teaser}{suffix}"


def keep_wraps_inert(
    chunks: list[tuple[str, bool]], prefixes: tuple[str, ...]
) -> list[tuple[str, bool]]:
    """Keep a wrap from starting a wire-line with a command prefix.

    ``sanitize_output`` neutralises prefixes at the start of each logical
    line, but ``ircutils.wrap`` can break a line just before a word such
    as ``.kick``, and a client or bot without draft/multiline sees each
    batch line as its own PRIVMSG. The space that wrap left at the end of
    the previous piece moves to the front of this one, so a multiline
    client still joins the pieces to the original text.
    """
    if not prefixes:
        return chunks
    out = list(chunks)
    for i in range(1, len(out)):
        piece, concat = out[i]
        if not concat or not piece.startswith(prefixes):
            continue
        prev, prev_concat = out[i - 1]
        if prev.endswith(" "):
            out[i - 1] = (prev[:-1], prev_concat)
        out[i] = (" " + piece, concat)
    return out


def multiline_negotiated(irc: callbacks.Irc) -> bool:
    """True when a draft/multiline batch may be sent on this connection."""
    return bool(
        conf.supybot.protocols.irc.experimentalExtensions()
        and "draft/multiline" in irc.state.capabilities_ack
    )


class DeliveryHost(Protocol):
    """What ``Delivery`` reads from the plugin, looked up at each send."""

    log: logging.Logger
    llm_service: LLMService
    _llm_executor: LLMExecutor

    def registryValue(self, name: str, *args: Any) -> Any: ...  # noqa: N802


class Delivery:
    """The plugin's outbound side. Nothing is sent once shutdown has begun."""

    def __init__(self, host: DeliveryHost) -> None:
        self._host = host
        self.send_lock = threading.Lock()

    def queue(self, irc: callbacks.Irc, msg: IrcMsg) -> bool:
        """Thread-safe wrapper around irc.queueMsg for worker-thread sends.

        Limnoria's IrcMsgQueue.enqueue (irclib.py:245) mutates internal
        state without an explicit lock and the dedup check is TOCTOU.
        Several workers may call queueMsg at once: serialize them here and short-circuit
        cleanly when the plugin is shutting down.

        Returns True if the message was queued, False if dropped due
        to the plugin closing. Callers that mutate durable state on
        successful send must check the return.
        """
        if self._host._llm_executor.closing:
            self._host.log.debug(
                "queue dropped (closing) command=%s",
                getattr(msg, "command", "?"),
            )
            return False
        with self.send_lock:
            irc.queueMsg(msg)
        return True

    def reply(
        self,
        irc: callbacks.Irc,
        text: str,
        *,
        prefixNick: bool = False,  # noqa: N803  (mirrors irc.reply kwarg)
    ) -> bool:
        """Thread-safe wrapper around ``irc.reply`` for worker-thread sends.

        ``irc.reply`` ultimately reaches the same ``IrcMsgQueue.enqueue`` as
        ``irc.queueMsg``, so it must serialize on the same ``send_lock``:
        ``ask``/``draw`` release Limnoria's command RLock via
        ``_allow_concurrent`` and reply from concurrent worker threads.

        Returns True if the reply was sent, False if dropped due to the
        plugin closing.
        """
        if self._host._llm_executor.closing:
            self._host.log.debug("reply dropped (closing)")
            return False
        with self.send_lock:
            irc.reply(text, prefixNick=prefixNick)
        return True

    def error(
        self,
        irc: callbacks.Irc,
        text: str,
        *,
        prefixNick: bool = False,  # noqa: N803  (mirrors irc.error kwarg)
        Raise: bool = False,  # noqa: N803  (mirrors irc.error kwarg)
    ) -> None:
        """Thread-safe wrapper around ``irc.error`` for worker-thread sends.

        ``irc.error`` ultimately reaches the same ``IrcMsgQueue.enqueue`` as
        ``irc.queueMsg``, so it must serialize on the same ``send_lock``:
        ``ask``/``draw`` release Limnoria's command RLock via
        ``_allow_concurrent`` and error from concurrent worker threads.

        The ``Raise`` kwarg preserves Limnoria flow-control semantics: if the
        caller passes ``Raise=True`` the exception is re-raised after the lock
        is released so Limnoria's command dispatcher still sees it.
        """
        if self._host._llm_executor.closing:
            self._host.log.debug("error dropped (closing)")
            return
        # Only NestedCommandsIrcProxy.error knows Raise; the ReplyIrcProxy an
        # addressed (non-command) turn carries forwards every kwarg to
        # _makeReply, which raises TypeError on it. Prod 2026-10-10: an empty
        # Haiku reply crashed here and the user saw nothing at all.
        extra = {"Raise": True} if Raise else {}
        with self.send_lock:
            irc.error(text, prefixNick=prefixNick, **extra)

    def long_reply(
        self,
        irc: callbacks.Irc,
        msg: IrcMsg,
        text: str,
        *,
        prefixNick: bool = False,  # noqa: N803  (mirrors irc.reply kwarg)
        style: str = "answer",
        icons: str = "",
    ) -> bool:
        """Reply with ``text`` inline when it is short, pastebinning the rest.

        Returns False when the line or batch could not be queued.

        One wire-line goes out as-is. A reply that wraps to at most
        ``MULTILINE_MAX_LINES`` wire-lines goes out as a single draft/multiline
        batch when the cap is negotiated — a click-through for two lines of
        answer was the complaint. Anything longer is saved to the bot's HTTP
        server and the channel receives a one-line teaser plus the URL. When
        the save fails, we collapse to a single line ("teaser only") so we
        never send a raw multi-line body.

        ``icons`` lead every form the reply takes. The link line's teaser is a
        fresh summary, so they ride there as a budgeted prefix rather than in
        the text: glued onto ``text`` they reached only the paste.
        """
        target = msg.channel if msg.channel else msg.nick
        lead = f"{icons} " if icons else ""
        body = f"{lead}{text}"
        allowed = self.line_budget(target, network=irc.network)

        logical_lines = [line for line in body.split("\n") if line.strip()]
        # (wire text, is a wrap-continuation of the previous logical line)
        chunks = [
            (piece, i > 0)
            for line in logical_lines
            for i, piece in enumerate(ircutils.wrap(line, allowed) or [line])
        ]
        chunks = keep_wraps_inert(chunks, tuple(self._host.registryValue("commandPrefixes") or ()))
        if 1 < len(chunks) <= MULTILINE_MAX_LINES and multiline_negotiated(irc):
            return self._send_batch(irc, msg, chunks, prefixNick=prefixNick)

        # Without a batch, multi-line answers pastebin (never collapsed into
        # one line); only a sole non-blank logical line may go inline, and
        # finish_line still byte-wraps it against the wire budget.
        inline = logical_lines[0] if len(logical_lines) == 1 else None
        line = self.summarized_line(
            text, inline=inline, allowed=allowed, target=target, style=style, lead=lead
        )
        return self.reply(irc, line, prefixNick=prefixNick)

    def unattended_line(self, nick: str, content: str, target: str | None = None) -> str:
        """One-line delivery text for a fired reminder or scheduled task.

        Shares ``finish_line`` with ``Delivery.long_reply``. Nobody is
        waiting on the reply, so a deterministic (non-LLM) teaser is used.
        Falls back to the inline/collapsed line when the save fails, so we
        never emit a raw multi-line body (the outer ``collapse_lines`` still
        guards flood); the only residual risk is server-side truncation when the
        HTTP save itself is unavailable.
        """
        inline = f"{nick}: {content}"
        collapsed = collapse_lines(inline) or inline
        # Channel-scoped like long_reply (no irc handle here, so no
        # network scope) — the global read gave channels with a custom mores
        # length inconsistent inline-vs-pastebin decisions.
        allowed = self.line_budget(target)
        return finish_line(
            content,
            inline=collapsed,
            allowed=allowed,
            teaser_fn=first_line_teaser,
            save_fn=self._host.llm_service.web.save_page,
            nick_prefix=f"{nick}: ",
            save_failed_fallback=collapsed,
        )

    def line_budget(self, target: str | None, network: str | None = None) -> int:
        """The wire-line budget (``supybot.reply.mores.length``), scoped.

        ``getSpecific`` (underneath ``conf.get``) already treats a non-channel ``target``
        (e.g. a PM nick) as no channel scope, so callers do not need to
        pre-check with ``ircutils.isChannel`` themselves. ``network`` is
        optional because a fired reminder has no ``irc`` handle to scope by.

        Falls back to the unscoped default on any registry error, and to
        ``400`` when the registry value itself is unset — its default is
        ``0``, which several tests rely on this method to paper over.
        """
        try:
            return conf.get(conf.supybot.reply.mores.length, channel=target, network=network) or 400
        except Exception:
            # Swallowed on purpose (a scoped read must never break a reply),
            # but logged: otherwise a genuinely broken registry value looks
            # exactly like a bot that has never been configured.
            self._host.log.warning(
                "reply mores length: scoped read failed, falling back to the global value",
                exc_info=True,
            )
            return conf.supybot.reply.mores.length() or 400

    def summarized_line(
        self,
        text: str,
        *,
        inline: str | None,
        allowed: int,
        target: str,
        style: str,
        lead: str = "",
    ) -> str:
        """``finish_line`` with an LLM-summary teaser, for live replies.

        ``lead`` (the reply icons) leads both ``inline`` — callers put it there
        — and the link line, where ``finish_line`` reserves its bytes. The
        paste gets ``lead`` + ``text``; the summary sees ``text`` alone.
        """
        # One summary serves double duty: the page <title> (echoed by URL-title
        # bots in-channel) and the inline IRC teaser. Computed lazily so the
        # inline path never pays for the LLM call, and memoized so the title
        # costs nothing extra over the teaser we already make.
        summary_cache: list[str | None] = [None]

        def _summary() -> str:
            if summary_cache[0] is None:
                summary_cache[0] = self._host.llm_service.summarize_for_irc(
                    text, channel=target, max_chars=TEASER_MAX_CHARS
                )
            return summary_cache[0] or ""

        return finish_line(
            f"{lead}{text}",
            inline=inline,
            allowed=allowed,
            # From ``text``, not the paste body: the lead is already the prefix.
            teaser_fn=lambda _t, mc: trim_teaser(_summary() or first_line_teaser(text, mc), mc),
            save_fn=lambda t: self._host.llm_service.web.save_page(
                t, title=_summary(), style=style
            ),
            nick_prefix=lead,
            teaser_cap=TEASER_MAX_CHARS,
        )

    def _send_batch(
        self,
        irc: callbacks.Irc,
        msg: IrcMsg,
        chunks: list[tuple[str, bool]],
        *,
        prefixNick: bool = False,  # noqa: N803  (mirrors irc.reply kwarg)
    ) -> bool:
        """Send ``chunks`` as one draft/multiline batch addressed like irc.reply.

        Each line is built by Limnoria's own ``_makeReply`` so the target,
        PRIVMSG-vs-NOTICE choice (``withNoticeWhenPrivate``) and nick prefix
        match a plain ``irc.reply``. Limnoria's ``queueMultilineBatches`` can't
        be used: it takes one batch-wide ``concat`` flag, and the tag is only
        valid on wrap-continuations — distinct lines must stay distinct.

        The spec forbids client tags inside the batch, so the first line's
        tags (``+draft/reply``) move to the opening BATCH. Callers keep the
        batch far under the server's ``max-bytes``, so it is never split.
        """
        lines = [
            callbacks._makeReply(irc, msg, text, prefixNick=prefixNick and i == 0)
            for i, (text, _concat) in enumerate(chunks)
        ]
        name = ircutils.makeLabel()
        batch = [
            ircmsgs.IrcMsg(
                command="BATCH",
                args=("+" + name, "draft/multiline", lines[0].args[0]),
                server_tags=dict(lines[0].server_tags),
            )
        ]
        for i, (line, (_text, concat)) in enumerate(zip(lines, chunks, strict=True)):
            line.server_tags = {"batch": name}
            if concat and i > 0:
                line.server_tags["draft/multiline-concat"] = None
            batch.append(line)
        batch.append(ircmsgs.IrcMsg(command="BATCH", args=("-" + name,)))

        if self._host._llm_executor.closing:
            self._host.log.debug("multiline batch dropped (closing)")
            return False
        with self.send_lock:
            irc.queueBatch(batch)
        return True
