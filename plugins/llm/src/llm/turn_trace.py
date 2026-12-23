"""What the bot was looking at when it wrote its latest replies.

``@inspect`` answers "why did you say that?" from these records, so the model
explains what it was really sent instead of making up a reason. They are kept
in memory only: a restart or ``@forget`` drops them, and nothing is written to
the database or the log.
"""

from __future__ import annotations

import collections
import json
import threading
from dataclasses import dataclass, replace
from typing import Any

import supybot.ircutils as ircutils

# Replies remembered per channel or private conversation.
TURNS_PER_PLACE = 5
# Channels and private conversations remembered; the quietest goes first.
PLACES_CAP = 100
# Characters kept of one message. The system prompt gets more room: it is the
# likeliest answer to "why", and a story channel's runs long.
_MESSAGE_CHARS = 4_000
_SYSTEM_CHARS = 40_000


@dataclass(frozen=True)
class TracedMessage:
    """One message of a turn, as text. ``tool`` names the tool a result is from,
    and ``calls`` holds the (name, arguments) of the tools the model called."""

    role: str
    text: str
    tool: str = ""
    calls: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True)
class TurnTrace:
    """One turn: what the model was given, what happened, what came out."""

    at: float
    # Who asked: the nick, and the storage key that says whose turn it is.
    asker: str
    key: str
    route: str
    profile: str
    model: str
    prompt: str
    # What the model was sent before it said anything, in order.
    given: tuple[TracedMessage, ...]
    # Its own steps after that: tool calls, results, rejected drafts, nudges.
    steps: tuple[TracedMessage, ...]
    # (name, description) of every tool on offer.
    tools: tuple[tuple[str, str], ...]
    # What the bot's own code did to the turn, in plain words.
    notes: tuple[str, ...]
    reply: str
    error: str
    cost: float
    # The second attempt, when the first model refused and another took over.
    rerun: TurnTrace | None = None
    # The request's trace id, which `sent` finds the turn by.
    request_id: str = ""
    # What went to IRC, when that is known: the reply path may drop or replace
    # the model's text. "" is nothing at all.
    sent: str | None = None


def clip(text: str, limit: int) -> str:
    return text if len(text) <= limit else f"{text[:limit]}… [{len(text) - limit} more characters]"


def _text_of(content: Any) -> str:
    """A message's content as text. Pictures become a marker: a ``data:`` URL
    is megabytes, and nobody can read one."""
    if isinstance(content, list):
        return "\n".join(
            str(part.get("text", "")) if part.get("type") == "text" else "[an image]"
            for part in content
        )
    return str(content or "")


def as_text(messages: list[dict[str, Any]]) -> tuple[TracedMessage, ...]:
    """Provider messages as :class:`TracedMessage`, long ones clipped."""
    tool_names: dict[str, str] = {}
    traced = []
    for message in messages:
        role = str(message.get("role", ""))
        text = _text_of(message.get("content"))
        calls = []
        for call in message.get("tool_calls") or []:
            function = call["function"]
            tool_names[call["id"]] = function["name"]
            calls.append((function["name"], clip(function["arguments"], _MESSAGE_CHARS)))
        limit = _SYSTEM_CHARS if role == "system" else _MESSAGE_CHARS
        tool = tool_names.get(message.get("tool_call_id", ""), "")
        traced.append(TracedMessage(role, clip(text.strip(), limit), tool, tuple(calls)))
    return tuple(traced)


def describe_choice(choice: dict[str, Any] | str) -> str:
    """A ``tool_choice`` in words."""
    if isinstance(choice, dict):
        return f"the {choice['function']['name']} tool"
    return "some tool" if choice == "required" else json.dumps(choice)


class TurnTraces:
    """The last few turns of each place. Written and read from worker threads."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._places: collections.OrderedDict[tuple[str, str], collections.deque[TurnTrace]] = (
            collections.OrderedDict()
        )

    @staticmethod
    def _place(network: str, place: str) -> tuple[str, str]:
        return network, ircutils.toLower(place)

    def keep(self, network: str, place: str, trace: TurnTrace) -> None:
        where = self._place(network, place)
        with self._lock:
            turns = self._places.setdefault(where, collections.deque(maxlen=TURNS_PER_PLACE))
            turns.append(trace)
            self._places.move_to_end(where)
            while len(self._places) > PLACES_CAP:
                self._places.popitem(last=False)

    def sent(self, network: str, place: str, request_id: str, text: str) -> None:
        """Add what a finished turn put on IRC; ``""`` for nothing."""
        with self._lock:
            turns = self._places.get(self._place(network, place), collections.deque())
            for index, turn in enumerate(turns):
                if request_id and turn.request_id == request_id:
                    turns[index] = replace(turn, sent=text)

    def recent(self, network: str, place: str) -> list[TurnTrace]:
        """The turns kept for ``place``, newest first."""
        with self._lock:
            return list(self._places.get(self._place(network, place), ()))[::-1]

    def forget(self, network: str, place: str, *, key: str | None = None) -> None:
        """Drop ``place``'s turns; with ``key``, only that person's."""
        where = self._place(network, place)
        with self._lock:
            turns = self._places.pop(where, None)
            if turns is None or key is None:
                return
            kept = [turn for turn in turns if turn.key != key]
            if kept:
                self._places[where] = collections.deque(kept, maxlen=TURNS_PER_PLACE)
