"""Firing the agenda: one timer, and what happens when a reminder comes due.

``agenda`` decides what is due and when a chain moves on. This module holds the
Limnoria timer that wakes it, and delivers a due reminder: its text, or the
model's answer to the question it carries. A due scheduled task is handed to
``scheduled_tasks``.
"""

from __future__ import annotations

import logging
import threading
import time
from typing import TYPE_CHECKING, Protocol

import supybot.ircmsgs as ircmsgs
import supybot.ircutils as ircutils
import supybot.schedule as schedule

from . import agenda, delivery
from .delivery import irc_has_caps
from .identity import Caller
from .persistence import ReminderRow
from .polling import drop_event
from .profile import PROFILE_REMIND_ACTION

if TYPE_CHECKING:
    import supybot.callbacks as callbacks

    from .executor import LLMExecutor
    from .scheduled_tasks import ScheduledTasks
    from .service import LLMService
    from .unattended import UnattendedTurns
    from .whereabouts import Whereabouts

WAKEUP_EVENT = "llm_agenda_wakeup"

# How soon to look again for entries that are due while the bot is off the
# network or has not joined their channel yet, or their person is away.
WAITING_RETRY_SECONDS = 15.0


def _target_of(row: ReminderRow) -> str:
    """Where a reminder is delivered.

    A PM reminder stores a nick as its channel (the bot's own, in rows set
    before the reply target was stored); deliver to the user.
    """
    return Caller.from_row(row.nick, row.account, row.channel).reply_target


class RunnerHost(Protocol):
    """What this module uses from the plugin."""

    log: logging.Logger
    agenda: agenda.Agenda
    delivery: delivery.Delivery
    llm_service: LLMService
    scheduled_tasks: ScheduledTasks
    unattended: UnattendedTurns
    whereabouts: Whereabouts
    _llm_executor: LLMExecutor


class AgendaRunner:
    def __init__(self, host: RunnerHost) -> None:
        self._host = host
        self._wakeup_at: float | None = None
        self._wakeup_lock = threading.Lock()

    def arm(self, *, retry_in: float = WAITING_RETRY_SECONDS) -> None:
        """Point the one agenda wakeup at the next reminder or task due.

        Called after anything that adds, fires, or settles an entry. Only
        ever moves the wakeup earlier: a wakeup that turns out early (its
        entry was cancelled) finds nothing due and re-arms. Serialised,
        because request threads and fire workers both arm it, and an
        interleaved remove/add can lose the earlier wakeup or trip
        Limnoria's duplicate-name assert. ``retry_in`` is when to look again
        at entries that could not be delivered last time.
        """
        try:
            with self._wakeup_lock:
                self._arm_locked(retry_in)
        except Exception:
            # The rows are untouched, so the next arm (any new entry, any
            # settled fire, a restart) still finds them.
            self._host.log.exception("agenda_arm_failed")

    def _arm_locked(self, retry_in: float) -> None:
        now = time.time()
        at = self._host.agenda.next_due_at(retry_at=now + retry_in)
        if at is None:
            return
        # Limnoria drops events in the past; an overdue entry fires next tick.
        effective = max(at, now + 1)
        current = self._wakeup_at
        if current is not None and now < current <= effective:
            return
        drop_event(WAKEUP_EVENT)
        schedule.addEvent(self.tick, effective, name=WAKEUP_EVENT)
        self._wakeup_at = effective

    def tick(self) -> None:
        """The agenda wakeup: fire everything due, then re-arm.

        Runs on the scheduler thread. Each fire hands slow work to a worker;
        whoever finishes a fire calls :meth:`finish`.
        """
        with self._wakeup_lock:
            self._wakeup_at = None
        if self._host._llm_executor.closing:
            return
        try:
            claim = self._host.agenda.claim_due(self._deliverable)
        except Exception:
            self._host.log.exception("agenda_claim_failed")
            claim = agenda.Claim(due=[], expired=[])
        for gone in claim.expired:
            self._host.log.info(
                "agenda_expired kind=%s event=%s fire_at=%.3f",
                gone.kind,
                gone.row.event_name,
                gone.row.fire_at,
            )
        for due in claim.due:
            fired_at = time.time()
            try:
                if isinstance(due.row, ReminderRow):
                    self.fire_reminder(due.row, fired_at)
                else:
                    self._host.scheduled_tasks.fire(due.row, fired_at)
            except Exception:
                self._host.log.exception(
                    "agenda_fire_failed kind=%s event=%s", due.kind, due.row.event_name
                )
                self.finish(due.kind, due.row.event_name, fired_at)
        self.arm()

    def _deliverable(self, row: agenda.AgendaRow) -> bool:
        """Whether ``row`` can be delivered now: connected, joined, person there.

        Limnoria drops its send queue on every reconnect, and at startup the
        first wakeup comes before the bot has joined anything, so an entry
        fired then would be settled and never seen.
        """
        if isinstance(row, ReminderRow):
            return self._reach(row) is not None
        return self._host.scheduled_tasks.connection(row) is not None

    def _reach(self, row: ReminderRow) -> tuple[callbacks.Irc, str] | None:
        """The connection and target that can deliver a reminder now."""
        return self._host.whereabouts.reach(_target_of(row), row.account, row.network)

    def finish(self, kind: agenda.Kind, event_name: str, fired_at: float) -> None:
        """Settle a fired entry (reschedule it in place, or remove it) and re-arm.

        Every fire path ends here. A second call for the same fire is a no-op
        in the agenda, so it cannot advance a chain twice. Skipped while
        shutting down, so a dying plugin does not write to the database; the
        row is still there and fires again on the next start.
        """
        if self._host._llm_executor.closing:
            return
        try:
            done = self._host.agenda.finish(kind, event_name, fired_at=fired_at)
        except Exception:
            self._host.log.exception("agenda_finish_failed kind=%s event=%s", kind, event_name)
            self.arm()
            return
        if done.outcome is agenda.Outcome.RESCHEDULED:
            self._host.log.info(
                "agenda_reschedule kind=%s event=%s position=%s/%s next_fire_at=%.3f",
                kind,
                event_name,
                done.chain_position,
                done.cap,
                done.next_fire_at,
            )
        elif done.outcome is not agenda.Outcome.DONE:
            self._host.log.info(
                "agenda_reschedule_skipped kind=%s event=%s reason=%s",
                kind,
                event_name,
                done.outcome,
            )
        self.arm()

    def fire_reminder(self, row: ReminderRow, fired_at: float) -> None:
        """Fire a due reminder: runs on the scheduler thread, from the agenda wakeup.

        Resolves the active IRC connection, runs the rate-limit precheck,
        then either submits the heavy LLM-call body to the executor (for
        action-prompt reminders) or sends the plain-echo reminder directly.
        The fire is settled with the agenda here for every branch that does
        not reach a worker; the worker settles its own.
        """
        account = row.account
        message = row.message
        event_name = row.event_name
        reply_msgid = row.reply_msgid
        submitted = False
        try:
            reached = self._reach(row)
            if reached is None:
                return
            active_irc, target = reached
            if not ircutils.isChannel(target):
                row = row._replace(nick=target)  # who may have changed nick since
            nick = row.nick

            # Plain echo delivery.
            if not row.action_prompt:
                self._send_text(active_irc, target, nick, message, reply_msgid=reply_msgid)
                return

            bot_nick = getattr(active_irc, "nick", None)
            if not bot_nick:
                self._host.log.warning(
                    "reminder_action_missing_bot_nick nick=%s channel=%s event=%s",
                    nick,
                    row.channel,
                    event_name,
                )
                self._send_text(active_irc, target, nick, message, reply_msgid=reply_msgid)
                return

            if self._host.unattended.rate_limited(account=account, nick=nick, now=fired_at):
                self._send_text(
                    active_irc,
                    target,
                    nick,
                    f"{message} (action skipped — ask rate limit reached)",
                    reply_msgid=reply_msgid,
                )
                return

            if self._host._llm_executor.closing:
                return

            self._host._llm_executor.submit(
                f"reminder:{event_name}",
                self._run_action,
                row,
                active_irc=active_irc,
                target=target,
                bot_nick=bot_nick,
                fired_at=fired_at,
            )
            submitted = True
        finally:
            if not submitted:
                self.finish(agenda.Kind.REMINDER, event_name, fired_at)

    def _run_action(
        self,
        row: ReminderRow,
        *,
        active_irc: callbacks.Irc,
        target: str,
        bot_nick: str,
        fired_at: float,
    ) -> None:
        """Worker-thread reminder action body.

        Resolves history, performs the LLM call, dispatches the response,
        logs usage, and settles the fire with the agenda (which reschedules a
        recurring row in place). Settling always runs in the worker's finally
        regardless of inner-try outcome — a single failed fire does not kill
        a recurring watch chain.
        """
        nick = row.nick
        account = row.account
        channel = row.channel
        message = row.message
        event_name = row.event_name
        action_prompt = row.action_prompt
        reply_msgid = row.reply_msgid
        try:
            msg_target = Caller.from_row(nick, account, channel).reply_target
            msg_kwargs: dict[str, object] = {
                "prefix": f"{nick}!~remind@scheduled",
                "command": "PRIVMSG",
                "args": (msg_target, ""),
            }
            if account:
                msg_kwargs["server_tags"] = {"account": account}
            synthetic_msg = ircmsgs.IrcMsg(**msg_kwargs)
            # A fired reminder is a fired schedule: same depth cap as a task
            # fire, so its turn cannot call schedule_llm_task.
            synthetic_msg.tag("llm_schedule_depth", 1)

            # The user's @instruct rides as user-role data (see assistant_completion
            # user_instruction), not prepended to the system overlay.
            result = self._host.unattended.run(
                irc=active_irc,
                msg=synthetic_msg,
                # Without the frame, "check if you reminded me" reads as a
                # request to audit the pending list (ibutsu, 2026-09-25).
                prompt=(
                    f"({nick}'s reminder, set earlier, is firing now: this "
                    "reply IS the reminder being delivered, so it is no "
                    f"longer pending.)\n\n{action_prompt}"
                ),
                caller=Caller.from_row(nick, account, channel),
                bot_nick=bot_nick,
                entry_route=PROFILE_REMIND_ACTION,
                exclude_tools=frozenset({"set_reminder"}),
            )
            response = result.content.strip() if result.content else ""
            is_silent = response == "[silent]"
            # Booked before delivery, so a send that raises cannot lose the
            # spend. Attributes the action fire's LLM cost to the chain owner.
            self._host.unattended.log_usage(
                nick=nick,
                account=account,
                channel=channel,
                command="remind_action",
                prompt=action_prompt,
                result=result,
                silent=is_silent,
                log_context=f"event={event_name}",
            )
            if is_silent:
                pass  # No user-visible output this fire.
            elif not response:
                self._send_text(
                    active_irc,
                    target,
                    nick,
                    f"{message} (action returned empty response)",
                    reply_msgid=reply_msgid,
                )
            else:
                self._send_text(
                    active_irc,
                    target,
                    nick,
                    response,
                    label=message,
                    reply_msgid=reply_msgid,
                )
        except Exception:
            self._host.log.exception(
                "reminder_action_delivery_failed nick=%s channel=%s event=%s",
                nick,
                channel,
                event_name,
            )
            try:
                self._send_text(
                    active_irc,
                    target,
                    nick,
                    f"Action '{message}' failed. (Set this reminder again to retry.)",
                    reply_msgid=reply_msgid,
                )
            except Exception:
                self._host.log.exception(
                    "reminder_action_fallback_failed nick=%s channel=%s event=%s",
                    nick,
                    channel,
                    event_name,
                )
        finally:
            # Runs even if the inner try raised — recurring chains survive a
            # single failed fire.
            self.finish(agenda.Kind.REMINDER, event_name, fired_at)

    def _send_text(
        self,
        irc: callbacks.Irc,
        target: str,
        nick: str,
        text: str,
        *,
        label: str = "",
        reply_msgid: str = "",
    ) -> None:
        """Send a fired reminder as one line, linking the rest if it is longer.

        ``reply_msgid`` threads the fire under the message that set the
        reminder via ``+draft/reply``, matching draw delivery. When that tag
        actually goes on the wire the ``Reminder (label):`` wrapper is
        dropped — the client already shows the request, so restating it is
        noise. When the server never negotiated ``message-tags`` the wrapper
        stays, because an unattached line has to say what it is answering.
        """
        reply_to = reply_msgid if reply_msgid and irc_has_caps(irc, "message-tags") else None
        if not reply_to:
            text = f"Reminder ({label}): {text}" if label else f"Reminder: {text}"
        safe_text = self._host.llm_service.sanitize_output(text)
        line = self._host.delivery.unattended_line(nick, safe_text, target)
        self._host.delivery.queue(irc, delivery.privmsg(target, line, reply_to))
