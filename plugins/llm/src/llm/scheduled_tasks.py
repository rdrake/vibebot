"""Scheduled tasks: an ``@ask`` that runs later, once or on a repeat.

The model sets these with the ``schedule_llm_task`` tool; ``@remind`` lists
and cancels them next to reminders. The stored row is the schedule. ``agenda``
decides when it is due and ``agenda_runner`` calls :meth:`ScheduledTasks.fire`.
"""

from __future__ import annotations

import logging
import sqlite3
import time
import uuid
from typing import TYPE_CHECKING, Any, NamedTuple, Protocol

from supybot import ircdb, ircmsgs, ircutils

from . import agenda, delivery, reminder_parser
from .identity import Caller
from .usertz import UTC_DEFAULT, UserTz

if TYPE_CHECKING:
    from supybot.callbacks import Irc
    from supybot.ircmsgs import IrcMsg

    from .agenda_runner import AgendaRunner
    from .executor import LLMExecutor
    from .persistence import LLMDatabase, ScheduledLlmTaskRow
    from .service import LLMService
    from .unattended import UnattendedTurns
    from .whereabouts import Whereabouts

# Active tasks per creator per channel.
SCHEDULED_TASK_LIMIT = 5


class ScheduleLlmTaskResult(NamedTuple):
    """Outcome of setting or cancelling a scheduled task."""

    status: str  # "ok", "clarify", "error"
    event_name: str = ""
    fire_at: float = 0.0
    message: str = ""  # confirmation (status=ok) or reason (clarify/error)
    note: str | None = None


def target_of(row: ScheduledLlmTaskRow) -> str:
    """Where a task's reply goes: its own target, or the place it was set."""
    return (
        row.reply_target or Caller.from_row(row.creator_nick, row.account, row.channel).reply_target
    )


class TasksHost(Protocol):
    """What this module uses from the plugin."""

    log: logging.Logger
    db: LLMDatabase
    delivery: delivery.Delivery
    llm_service: LLMService
    agenda_runner: AgendaRunner
    unattended: UnattendedTurns
    whereabouts: Whereabouts
    _llm_executor: LLMExecutor

    def registryValue(  # noqa: N802
        self, name: str, channel: str | None = None
    ) -> Any: ...


class ScheduledTasks:
    def __init__(self, host: TasksHost) -> None:
        self._host = host

    def schedule(
        self,
        *,
        irc: Irc,
        msg: IrcMsg,
        creator_nick: str,
        account: str | None,
        channel: str,
        when_natural: str,
        prompt: str,
        reply_target: str | None = None,
        user_tz: UserTz = UTC_DEFAULT,
    ) -> ScheduleLlmTaskResult:
        """Schedule a future ``@ask``.

        Uses ``parse_reminder`` for the natural-language → seconds / rrule shape
        by parsing ``f"{when_natural} {prompt}"``. The parsed message/action text
        is ignored; ``prompt`` is the LLM's already-bare instruction and is stored
        verbatim.

        ``reply_target`` optionally redirects the fired
        task's response to a different channel or PM nick. ``None`` or empty
        replies in the originating channel or PM.
        Validation: a channel target requires that both the bot and the creator
        currently sit in it AND that ``bridgeEnabled`` is true there; a nick
        target must be the creator's own nick (case-insensitive).

        Refuses (without scheduling) when:
        - The caller is already inside a fired schedule
          (``msg.tagged('llm_schedule_depth')`` is truthy) — depth cap of 1.
        - The caller is unidentified (defense in depth; the tool spec also
          requires an authenticated account).
        - The caller already has ``SCHEDULED_TASK_LIMIT`` active tasks here.
        - ``reply_target`` fails the validation rules above.
        - ``parse_reminder`` returns ``action='clarify'`` — surface the parser's
          question via the ``clarify`` status.
        """
        db = self._host.db
        # Depth cap. Tags are set fresh on the rehydrated msg in the fire
        # callback.
        if msg.tagged("llm_schedule_depth"):
            return ScheduleLlmTaskResult(
                status="error",
                message="Cannot schedule another task from inside a fired "
                "schedule (depth cap reached).",
            )

        if not account:
            return ScheduleLlmTaskResult(
                status="error",
                message="schedule_llm_task requires an authenticated account.",
            )

        existing = db.count_scheduled_llm_tasks_for(
            account=account, nick=creator_nick, channel=channel
        )
        if existing >= SCHEDULED_TASK_LIMIT:
            return ScheduleLlmTaskResult(
                status="error",
                message=(
                    f"Scheduled-task limit reached ({existing}/{SCHEDULED_TASK_LIMIT}). Cancel "
                    "one with cancel_scheduled_llm_task to free a slot."
                ),
            )

        normalized_reply_target = (reply_target or "").strip()
        if normalized_reply_target:
            err = self._validate_reply_target(
                irc=irc,
                creator_nick=creator_nick,
                origin_channel=channel,
                reply_target=normalized_reply_target,
            )
            if err is not None:
                return ScheduleLlmTaskResult(status="error", message=err)
        else:
            normalized_reply_target = ""

        # parse_reminder expects both time AND message in one string, so compose.
        # The structured prompt is stored verbatim; parsed.message/action_prompt
        # are discarded.
        parsed = reminder_parser.parse_reminder(
            self._host.llm_service, f"{when_natural} {prompt}", channel=channel, user_tz=user_tz
        )
        if parsed.action != "schedule" or not parsed.seconds:
            return ScheduleLlmTaskResult(
                status="clarify",
                message=parsed.confirmation or "Could not parse that schedule.",
                note=parsed.note,
            )

        fire_at = time.time() + parsed.seconds
        event_name = f"llm_task_{uuid.uuid4().hex[:12]}"
        try:
            db.save_scheduled_llm_task(
                event_name=event_name,
                creator_nick=creator_nick,
                account=account,
                channel=channel,
                network=irc.network,
                wire_msg=str(msg),
                prompt=prompt,
                fire_at=fire_at,
                recurrence_seconds=parsed.recurrence_seconds,
                recurrence_rrule=parsed.recurrence_rrule,
                chain_position=1,
                watch_mode=parsed.watch_mode,
                reply_target=normalized_reply_target or None,
            )
        except sqlite3.IntegrityError:
            return ScheduleLlmTaskResult(
                status="error",
                message="event-name collision; please retry",
            )

        # The row is the schedule; this only brings the wakeup forward if the
        # new task is the next thing due.
        self._host.agenda_runner.arm()

        return ScheduleLlmTaskResult(
            status="ok",
            event_name=event_name,
            fire_at=fire_at,
            message=parsed.confirmation
            or f"Scheduled for {time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime(fire_at))}.",
            note=parsed.note,
        )

    def _validate_reply_target(
        self,
        *,
        irc: Irc,
        creator_nick: str,
        origin_channel: str,
        reply_target: str,
    ) -> str | None:
        """Return ``None`` if the override is allowed, else an error message."""
        if reply_target.lower() == origin_channel.lower():
            return None
        if ircutils.isChannel(reply_target):
            channels = getattr(getattr(irc, "state", None), "channels", None)
            if channels is None or reply_target not in channels:
                return f"reply_target {reply_target}: bot is not in that channel."
            users = getattr(channels[reply_target], "users", set()) or set()
            if not any(ircutils.nickEqual(u, creator_nick) for u in users):
                return f"reply_target {reply_target}: you are not in that channel."
            if not bool(self._host.registryValue("bridgeEnabled", reply_target)):
                return f"reply_target {reply_target}: bridge is not enabled there."
            return None
        if ircutils.nickEqual(reply_target, creator_nick):
            return None
        return f"reply_target {reply_target}: PM delivery is only allowed to your own nick."

    def connection(self, row: ScheduledLlmTaskRow) -> Irc | None:
        """The connection that can deliver the task's reply now, if any."""
        reached = self._reach(row)
        return reached[0] if reached else None

    def _reach(self, row: ScheduledLlmTaskRow) -> tuple[Irc, str] | None:
        return self._host.whereabouts.reach(target_of(row), row.account, row.network)

    def fire(self, row: ScheduledLlmTaskRow, fired_at: float) -> None:
        """Fire a due task: runs on the scheduler thread, from the agenda wakeup.

        Rebuilds a fresh ``IrcMsg`` from the persisted wire string, tags it with
        ``llm_schedule_depth=1``, and dispatches via ``assistant_completion``
        on a worker (not via the wrapped ``ask`` command, which would bypass
        normal Limnoria dispatch from the scheduler thread). The agenda
        settles the row (reschedule in place, or delete) when the worker
        finishes, or here when the fire never reaches one.
        """
        host = self._host
        if host._llm_executor.closing:
            return
        event_name = row.event_name

        # Resolve irc on the main (scheduler) thread. The captured
        # connection may go stale if IRC reconnects between fire()
        # and worker dispatch — `Delivery.queue` will silently drop
        # writes through the dead connection rather than crash.
        reached = self._reach(row)
        if reached is None:
            self._host.log.warning(
                "scheduled_llm_task fire: %s no irc; skipping this fire", event_name
            )
            host.agenda_runner.finish(agenda.Kind.TASK, event_name, fired_at)
            return
        irc, target = reached
        msg = row.rehydrate_msg()
        if not ircutils.isChannel(target):
            # Whoever set it may have changed nick since.
            row = row._replace(creator_nick=target, reply_target=target)
            _nick, user, host_name = ircutils.splitHostmask(msg.prefix)
            prefix = ircutils.joinHostmask(target, user, host_name)
            msg = ircmsgs.IrcMsg(msg=msg, prefix=prefix)
        msg.tag("llm_schedule_depth", 1)

        def _worker() -> None:
            try:
                self._dispatch(irc, msg, row)
            except Exception:
                self._host.log.exception("scheduled_llm_task fire failed: %s", event_name)
            finally:
                host.agenda_runner.finish(agenda.Kind.TASK, event_name, fired_at)

        host._llm_executor.submit(f"scheduled_task:{event_name}", _worker)

    def _dispatch(
        self,
        irc: Irc,
        msg: IrcMsg,
        row: ScheduledLlmTaskRow,
    ) -> None:
        """Run the fired prompt through ``assistant_completion`` directly.

        Shares ``host.unattended.run`` with the reminder
        action-fire path: the scheduler thread bypasses the normal
        command-wrapper preflight, so the manual rate-limit check, the
        capability recheck, output sanitization, and delivery happen here.
        """
        host = self._host
        now = time.time()
        target = target_of(row)

        # Auto-cancel on capability revoke. The fired
        # @ask path bypasses Limnoria's wrap-time checkCapability, so we mirror
        # it here. A schedule whose creator no longer has llm.ask shouldn't
        # keep firing — delete the row, log, and best-effort notify.
        if not ircdb.checkCapability(msg.prefix, "llm.ask"):
            self._host.log.info(
                "scheduled_llm_task fire: %s creator %s lost llm.ask; auto-cancelling",
                row.event_name,
                row.creator_nick,
            )
            try:
                self._host.delivery.queue(
                    irc,
                    delivery.privmsg(
                        target,
                        f"{row.creator_nick}: Scheduled task auto-cancelled — "
                        "you no longer have permission to use @ask.",
                    ),
                )
            except Exception:
                self._host.log.exception(
                    "scheduled_llm_task notice queueMsg failed: %s",
                    row.event_name,
                )
            self._host.db.delete_scheduled_llm_task(row.event_name)
            return

        if host.unattended.rate_limited(account=row.account, nick=row.creator_nick, now=now):
            self._host.delivery.queue(
                irc,
                delivery.privmsg(
                    target,
                    f"{row.creator_nick}: Scheduled task skipped — ask rate limit reached.",
                ),
            )
            return

        # The depth tag on ``msg`` keeps schedule_llm_task itself off the tool
        # surface for this turn (the tool refuses on depth>=1).
        result = host.unattended.run(
            irc=irc,
            msg=msg,
            prompt=row.prompt,
            caller=Caller.from_row(row.creator_nick, row.account, row.channel),
            bot_nick=irc.nick,
            entry_route="scheduled_llm_task",
        )

        response = (result.content or "").strip()
        # Booked even while the executor is closing: the turn already ran and
        # was billed, and log_usage never raises.
        host.unattended.log_usage(
            nick=row.creator_nick,
            account=row.account,
            channel=row.channel,
            command="scheduled_llm_task",
            prompt=row.prompt,
            result=result,
            silent=bool(row.watch_mode and response == "[silent]"),
            log_context=row.event_name,
        )

        if not response or (row.watch_mode and response == "[silent]"):
            return
        safe_response = self._host.llm_service.sanitize_output(response)
        # One IRC-safe line, pastebinned when long (matches the reminder/async
        # paths), sent through delivery.privmsg so CR/LF/NUL in model output
        # cannot smuggle a second IRC command past the raw-queue path.
        line = self._host.delivery.unattended_line(row.creator_nick, safe_response, target)
        self._host.delivery.queue(irc, delivery.privmsg(target, line))

    def owned_by(self, *, creator_nick: str, account: str | None) -> list[ScheduledLlmTaskRow]:
        """Return active rows owned by the caller.

        Match policy is the standard account-when-known / nick-fallback applied
        by the indexed query in ``load_scheduled_llm_tasks_for``.
        """
        return self._host.db.load_scheduled_llm_tasks_for(account=account, nick=creator_nick)

    def cancel(
        self,
        *,
        event_name: str,
        creator_nick: str,
        account: str | None,
    ) -> ScheduleLlmTaskResult:
        """Cancel a single task (owner-scoped).

        On success deletes the DB row, which is what the agenda fires from.

        Ownership is **account-to-account only**, deliberately stricter than
        the reminder system's ``Identity.matches``. Creation refuses without
        an account (see :meth:`schedule`), so every row carries one
        and the nick fallback could never serve a real owner — it could only
        let an unidentified caller holding the owner's nick cancel a task
        they cannot even list, because ``load_scheduled_llm_tasks_for``
        matches accountless callers against ``account IS NULL`` rows only.
        ``creator_nick`` is retained for logging and for the admin path.
        """
        db = self._host.db
        row = db.get_scheduled_llm_task(event_name)
        if row is None:
            return ScheduleLlmTaskResult(
                status="error",
                message=f"No scheduled task with id {event_name}.",
            )
        if (
            not account
            or not row.account
            or ircutils.toLower(account) != ircutils.toLower(row.account)
        ):
            self._host.log.info(
                "cancel_scheduled_llm_task: %s refused for nick=%s (not the owner)",
                event_name,
                creator_nick,
            )
            return ScheduleLlmTaskResult(
                status="error",
                message=f"Scheduled task {event_name} belongs to someone else.",
            )

        # The row is the only cancel truth: a fire in flight finds it gone
        # and does not reschedule.
        db.delete_scheduled_llm_task(event_name)
        return ScheduleLlmTaskResult(
            status="ok",
            event_name=event_name,
            message=f"Cancelled scheduled task {event_name}.",
        )
