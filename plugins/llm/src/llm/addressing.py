"""Is a line meant for the bot, and what does it ask once the nick is removed?

Everything here works on text. Which checks apply to a channel, and what
happens to an addressed line, is decided in ``LLM.doPrivmsg``.
"""

from __future__ import annotations

import re
import threading
import time
from typing import TYPE_CHECKING

import supybot.conf as conf
import supybot.ircutils as ircutils

if TYPE_CHECKING:
    import supybot.callbacks as callbacks
    from supybot.ircmsgs import IrcMsg

# C0 control characters except TAB (\x09), LF (\x0a), CR (\x0d).
# Includes ESC (\x1b) which starts ANSI sequences like \x1b[6n whose
# brackets crash Limnoria's nested-command tokenizer.
_CTRL_CHAR_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")

# CTCP ACTION frame (a "/me" line). The \x01 delimiters live inside the
# range _CTRL_CHAR_RE scrubs, so both inFilter and doPrivmsg unwrap the
# payload explicitly rather than letting the scrub flatten "/me waves"
# into the literal text "ACTION waves".
_ACTION_RE = re.compile(r"^\x01ACTION\s+(.*)\x01$", re.DOTALL)

# Characters that may sit between a bot-nick address and the rest of the
# line.
_ADDRESS_SEPARATORS = " \t,:;"
_NICK_TOKEN_RE = re.compile(r"[^\s,;:]+")
# Sentence punctuation that may follow the nick: "vibebot? you there".
_NICK_PUNCTUATION = "?.!"

# Drop a second identical addressed message to the same channel within this many
# seconds. Kills relay echoes (LarryBot re-injecting a "vibebot …" line) and any
# double entry-point that would otherwise spawn a duplicate answer. Short enough
# that a user genuinely re-asking after a beat is not blocked.
DEDUP_WINDOW = 12.0


def scrub(text: str) -> str:
    """``text`` without control characters or brackets Limnoria can't parse.

    Limnoria reads ``[...]`` as a nested command and raises on an unmatched
    one. Unbalanced brackets become their full-width twins, which the model
    still reads as brackets.
    """
    cleaned = _CTRL_CHAR_RE.sub("", text)
    if cleaned.count("[") != cleaned.count("]"):
        cleaned = cleaned.replace("[", "\uff3b").replace("]", "\uff3d")
    return cleaned


def action_payload(msg: IrcMsg) -> str | None:
    """Return the text of a CTCP ACTION (``/me``) PRIVMSG, else ``None``.

    Read straight off the wire text rather than via ``ircmsgs.unAction``,
    which asserts ``isAction`` and then raises ``AttributeError`` on the
    degenerate empty action ``\\x01ACTION\\x01``.
    """
    text = msg.args[1] if len(msg.args) > 1 else ""
    match = _ACTION_RE.match(text)
    return match.group(1) if match else None


def bot_nicks(irc: callbacks.Irc, channel: str | None) -> tuple[str, ...]:
    """The bot's nick plus the aliases in supybot.reply.whenAddressedBy.nicks."""
    aliases = conf.supybot.reply.whenAddressedBy.nicks.getSpecific(
        network=irc.network, channel=channel
    )()
    return (irc.nick, *aliases)


def strip_nick_address(bot_nick: str, text: str) -> str | None:
    """Return ``text`` with a bot-nick address removed, or None if unaddressed.

    Matches Limnoria's nick-addressing rules at BOTH ends of the line:

    - leading (``supybot.reply.whenAddressedBy.nick``) — ``vibebot: hi``,
      ``vibebot, hi``, ``vibebot hi``, ``vibebot? hi`` all yield ``hi``.
    - trailing (``supybot.reply.whenAddressedBy.nick.atEnd``) — ``hi,
      vibebot``, ``prods vibebot``, ``what time is it vibebot?``. Sentence
      punctuation after the nick is allowed; Limnoria's own matcher stops
      at it.

    An ``@`` in front of the nick is ignored, as in ``thoughts @vibebot``.
    The nick must sit on a non-alnum boundary at both ends, so neither
    ``vibebotter`` (leading) nor ``reboot`` for nick ``bot`` (trailing) is
    an address. A mention with running text on both sides is
    ``strip_nick_mention``'s job, and a channel can switch that off.
    """
    stripped = text.strip()
    if not stripped:
        return None
    nick_len = len(bot_nick)

    lead = stripped.removeprefix("@")
    if ircutils.strEqual(lead[:nick_len], bot_nick):
        rest = lead[nick_len:].lstrip(_NICK_PUNCTUATION)
        if not rest:
            return None
        if rest[0] in _ADDRESS_SEPARATORS:
            return rest.lstrip(_ADDRESS_SEPARATORS).strip() or None

    head = stripped.rstrip(_ADDRESS_SEPARATORS + _NICK_PUNCTUATION)
    if not ircutils.strEqual(head[-nick_len:], bot_nick):
        return None
    rest = head[:-nick_len].removesuffix("@")
    if not rest or rest[-1] not in _ADDRESS_SEPARATORS:
        return None
    return rest.rstrip(_ADDRESS_SEPARATORS).strip() or None


def strip_nick_mention(nicks: tuple[str, ...], text: str) -> str | None:
    """Return ``text`` with a mid-line bot-nick token cut out, or ``None``.

    ``can you, vibebot, help`` yields ``can you, help``: the separator
    before the nick stays, the one after it goes. The nick must be a word
    of its own between separators, with text on both sides; a leading
    ``@`` and a trailing ``?``, ``.`` or ``!`` are ignored. Cut in place
    rather than moved to the front, so ``/me asks vibebot for a beer``
    keeps its subject.
    """
    for match in _NICK_TOKEN_RE.finditer(text):
        start, end = match.span()
        if not any(
            ircutils.nickEqual(match.group(0).removeprefix("@").rstrip(_NICK_PUNCTUATION), n)
            for n in nicks
        ):
            continue
        before = text[:start].strip()
        after = text[end:].lstrip(_ADDRESS_SEPARATORS).rstrip()
        if before.strip(_ADDRESS_SEPARATORS) and after:
            starts_a_line = text[:start].rstrip(" \t").endswith("\n")
            return f"{before}{'\n' if starts_a_line else ' '}{after}"
    return None


class RecentLines:
    """Addressed lines seen in the last ``DEDUP_WINDOW`` seconds.

    In memory only, so a reload forgets them.
    """

    def __init__(self) -> None:
        self._seen: dict[tuple[str, str], float] = {}
        self._lock = threading.Lock()

    def seen(self, channel: str, text: str) -> bool:
        """True if identical addressed text hit ``channel`` within the dedup
        window — a relay echo (LarryBot re-injecting a "vibebot …" line) or a
        double entry-point that would otherwise spawn a second answer.
        Records the sighting and prunes stale keys.
        """
        key = (channel or "", " ".join((text or "").split()).lower())
        now = time.time()
        with self._lock:
            for k in [k for k, ts in self._seen.items() if now - ts > DEDUP_WINDOW]:
                del self._seen[k]
            prev = self._seen.get(key)
            self._seen[key] = now
            return prev is not None and (now - prev) < DEDUP_WINDOW
