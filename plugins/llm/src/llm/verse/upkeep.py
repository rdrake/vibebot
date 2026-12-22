"""Daily upkeep: retire forgotten characters, fold old events into a digest.

``aging`` and ``compaction`` do the work on one store. This module runs them
over every verse channel at :data:`DAILY_AT`, and for ``@versecompact``.
"""

from __future__ import annotations

import logging
import time
from typing import TYPE_CHECKING, Any, Protocol

import supybot.schedule as schedule

from . import aging, compaction
from .aging import AgingOutcome
from .compaction import CompactionOutcome

if TYPE_CHECKING:
    from ..executor import LLMExecutor
    from ..persistence import LLMDatabase
    from .engine import VerseEngine

# Daily compaction: local time it fires, the event age it prunes past, the
# event count below which a verse is left alone, the model that writes the lore
# digest, and the days of no reference before an auto-created NPC retires.
DAILY_AT = "03:00"
EVENT_RETENTION_DAYS = 30
MIN_KEEP_EVENTS = 20
COMPACTION_MODEL = "anthropic/claude-haiku-5-5"
AUTO_ENTITY_RETIRE_DAYS = 14
TIMER_NAME = "llm_verse_compact"


def format_outcome(
    co: CompactionOutcome,
    ao: AgingOutcome | None,
    *,
    min_keep_events: int,
) -> str:
    """Render a single human-readable line covering both compaction and
    (optional) aging counts.

    The two halves used to be separate INFO log records — operators had
    to correlate them by channel name. Folding them into one message
    keeps a daily-pass channel summary on a single line.

    ``ao=None`` is for callers (``@versecompact``) that compact one
    channel without running aging; the aged clause is omitted.
    """
    if co.state == "compacted":
        head = f"compacted {co.total_events} events"
    elif co.state == "skipped_below_floor":
        head = f"skipped (only {co.total_events} events; floor is {min_keep_events})"
    elif co.state == "skipped_no_events":
        head = f"skipped (no events past retention; total {co.total_events})"
    elif co.state == "skipped_disabled":
        head = "skipped (retention disabled)"
    else:  # forward-compat: unknown future state strings
        head = co.state
    if ao is None:
        return head
    aged_kept = ao.scanned - ao.retired
    return f"{head}; aged {ao.retired} entities (kept {aged_kept})"


class UpkeepHost(Protocol):
    """What this module uses from the plugin."""

    log: logging.Logger
    db: LLMDatabase
    _llm_executor: LLMExecutor

    def registryValue(self, name: str, *args: Any) -> Any: ...  # noqa: N802


class VerseUpkeep:
    def __init__(self, host: UpkeepHost, engine: VerseEngine) -> None:
        self._host = host
        self._engine = engine

    def arm(self) -> None:
        """Arm the next single-shot compaction firing.

        Idempotent: ``register_daily_timer`` cancels any existing event
        with the same name first, so callers can re-arm without bothering
        to cancel.
        """
        try:
            compaction.register_daily_timer(
                schedule_module=schedule,
                fire_at_local=DAILY_AT,
                callback=self._tick,
                name=TIMER_NAME,
            )
        except Exception:
            # On addEvent failure the timer is gone until next plugin
            # reload — daily cadence makes this acceptable.
            self._host.log.exception("verse: failed to register compaction timer")

    def cancel(self) -> None:
        compaction.cancel_daily_timer(schedule_module=schedule, name=TIMER_NAME)

    def _tick(self) -> None:
        """One firing of the daily timer: offload the pass, then re-arm.

        ``run_pass`` makes one blocking LLM call per
        verse-enabled channel. This callback fires on Limnoria's scheduler
        thread — the IRC driver's main loop — which cannot flush the
        outbound queue or answer PINGs while a callback runs. So the work is
        handed to ``_llm_executor`` instead of running inline, and
        ``LLM._dispatch_addressed_async`` carries the full rationale for why blocking the driver thread is the
        bug to avoid. The re-arm runs in ``finally`` so a failed submit never
        kills the timer — the next day still gets a shot.
        """
        try:
            if not self._host._llm_executor.closing:
                self._host._llm_executor.submit("verse_compaction", self.run_pass)
        except Exception:
            self._host.log.exception("verse compaction submit failed")
        finally:
            self.arm()

    def _log_usage(
        self, *, op: str, model: str, usage: compaction.VerseCallUsage, channel: str
    ) -> None:
        self._host.db.log_usage(
            nick="verse_compaction",
            channel=channel,
            command=f"compaction:{op}",
            model=model,
            prompt_tokens=usage.prompt_tokens,
            completion_tokens=usage.completion_tokens,
            cost=usage.cost,
        )

    def compact(
        self, channel: str, *, run_aging: bool
    ) -> tuple[CompactionOutcome, AgingOutcome | None]:
        """Aging (optional) + retention compaction for ONE channel.

        Aging failures are logged and swallowed (independent of compaction);
        compact_verse exceptions propagate for the caller to handle.
        """
        store = self._engine.store(channel)
        aging_outcome: AgingOutcome | None = None
        if run_aging:
            # Aging runs BEFORE compaction. compact_verse's digest heartbeat
            # bumps last_seen_ts=now() on every entity in the new digest, so
            # running it first would refresh long-silent NPCs and defeat
            # AUTO_ENTITY_RETIRE_DAYS.
            try:
                aging_outcome = aging.age_auto_created_entities(
                    store,
                    retire_after_days=AUTO_ENTITY_RETIRE_DAYS,
                    now=time.time,
                )
            except Exception:
                self._host.log.exception("verse aging failed for %s; continuing", channel)
        outcome = compaction.compact_verse(
            store,
            retention_days=EVENT_RETENTION_DAYS,
            min_keep_events=MIN_KEEP_EVENTS,
            model=COMPACTION_MODEL,
            client=compaction.ProviderVerseClient(),
            log_usage=lambda *, op, model, usage: self._log_usage(
                op=op, model=model, usage=usage, channel=channel
            ),
            now=time.time,
        )
        return outcome, aging_outcome

    def run_pass(self) -> None:
        """Walk every verse-enabled channel and compact it.

        Per-channel failures are logged and swallowed so one bad verse
        doesn't abort the rest of the pass.
        """
        for channel in self._engine.enabled_channels():
            try:
                outcome, aging_outcome = self.compact(channel, run_aging=True)
            except Exception:
                self._host.log.exception("verse compaction failed for %s; continuing", channel)
                continue
            msg = format_outcome(outcome, aging_outcome, min_keep_events=MIN_KEEP_EVENTS)
            self._host.log.info("compaction outcome for %s: %s", channel, msg)
