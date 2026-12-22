"""Named timers on Limnoria's scheduler, and the background poller built on one."""

from __future__ import annotations

import contextlib
import threading
import time
from collections.abc import Callable
from typing import TYPE_CHECKING

import supybot.schedule as schedule

if TYPE_CHECKING:
    from .executor import LLMExecutor


def drop_event(name: str) -> None:
    """Remove a scheduled event if it is there. Limnoria's addEvent asserts on
    a name it already holds, so drop before every named add."""
    with contextlib.suppress(KeyError):
        schedule.removeEvent(name)


class Poller:
    """Runs ``poll`` on the executor every ``interval`` seconds, never twice at once.

    Each pass arms the next as a one-shot, however it ended. Limnoria's
    ``addPeriodicEvent`` re-adds itself under the same name after every firing,
    so a missing ``die()`` teardown makes the next plugin load trip its
    ``assert name not in self.events``.

    Arm it even when the feature is switched off: ``poll`` returns early then,
    and switching the feature on at runtime works without a reload.
    """

    def __init__(
        self, executor: LLMExecutor, name: str, interval: float, poll: Callable[[], None]
    ) -> None:
        self._executor = executor
        self._name = name
        self._interval = interval
        self._poll = poll
        self._inflight = threading.Event()
        self.event_name = f"llm_{name}"

    def arm(self) -> None:
        """Schedule the next pass one interval from now."""
        if self._executor.closing:
            return
        drop_event(self.event_name)
        schedule.addEvent(self.submit, time.time() + self._interval, name=self.event_name)

    def submit(self) -> None:
        """Start a pass now unless one is in flight.

        A call that finds one in flight does not re-arm: that pass's own
        callback will, and a second one would race it.
        """
        if self._executor.closing or self._inflight.is_set():
            return
        self._inflight.set()
        try:
            fut = self._executor.submit(self._name, self._poll)
        except Exception:
            # A failed submit must not leave the flag stuck set.
            self._inflight.clear()
            self.arm()
            raise
        fut.add_done_callback(lambda _f: self._inflight.clear())
        fut.add_done_callback(lambda _f: self.arm())
