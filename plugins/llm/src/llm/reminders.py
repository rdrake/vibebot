"""Reminders: setting, listing and cancelling them, for ``@remind`` and the tools.

A reminder is a row in the database (``persistence``), and ``agenda`` decides
when it fires. ``@remind list``, ``del`` and ``clear`` cover the caller's
scheduled tasks too, because people call both "reminders".
"""

from __future__ import annotations

import contextlib
import logging
import time
import uuid
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, NamedTuple, Protocol

import supybot.ircdb as ircdb
import supybot.ircutils as ircutils
from supybot.i18n import PluginInternationalization

from . import agenda, delivery, reminder_parser
from .assistant import ToolCallbackResult
from .identity import Caller, Identity
from .irc_lookup import network_of
from .usertz import needs_zone

if TYPE_CHECKING:
    import supybot.callbacks as callbacks
    from supybot.ircmsgs import IrcMsg

    from .agenda_runner import AgendaRunner
    from .client_clock import ClientClock
    from .delivery import Delivery
    from .executor import LLMExecutor
    from .persistence import LLMDatabase, ReminderRow, ScheduledLlmTaskRow
    from .scheduled_tasks import ScheduledTasks
    from .service import LLMService

_ = PluginInternationalization("LLM")

TASK_PREFIX = "llm_task_"
MAX_PENDING_PER_USER = 25
# A restatement of a reminder set this recently reads as a correction to it
# ("no, wait, make it 2 minutes") rather than a second reminder. Keyed on when
# the row was created, not on when it fires, so a correction that moves the
# time a long way still counts. Wide enough to span a request and its
# follow-up, narrow enough that "take a break in 1h" and, an hour later,
# "take a break in 3h" both stand.
AMEND_WINDOW_SECONDS = 120


class ReminderScheduleResult(NamedTuple):
    """Result of scheduling a reminder."""

    ok: bool
    message: str
    # What is now pending, in fixed wording: "<message> in <n>s". The
    # confirmation above is model-authored and often names neither, which
    # leaves a later "make it 30s" with no antecedent.
    summary: str = ""
    # The parser asked the user something instead of scheduling; ``message``
    # is the question. Nothing was set, so no ⏰ — and no ❌ either.
    question: bool = False


class RemindersHost(Protocol):
    """What this module uses from the plugin."""

    log: logging.Logger
    db: LLMDatabase
    agenda: agenda.Agenda
    agenda_runner: AgendaRunner
    scheduled_tasks: ScheduledTasks
    clock: ClientClock
    delivery: Delivery
    llm_service: LLMService
    _llm_executor: LLMExecutor

    def _react(self, irc: callbacks.Irc, msg: IrcMsg, emoji: str) -> bool: ...
    def _ack(
        self,
        irc: callbacks.Irc,
        msg: IrcMsg,
        emoji: str,
        fallback_text: str,
        *,
        prefixNick: bool = False,  # noqa: N803
    ) -> None: ...
    def _trace_request(
        self, command: str, nick: str, channel: str
    ) -> contextlib.AbstractContextManager[Any]: ...
    def _allow_concurrent(self) -> contextlib.AbstractContextManager[None]: ...


def reminder_id(row: ReminderRow) -> str:
    """The id shown to users: the end of the event name."""
    return row.event_name.rsplit("_", 1)[-1]


def find_reminder(rows: list[ReminderRow], wanted_id: str) -> str | None:
    """The event name of the reminder in ``rows`` with this id."""
    return next((r.event_name for r in rows if r.event_name.endswith(f"_{wanted_id}")), None)


def _preview(text: str) -> str:
    return text[:40] + "..." if len(text) > 40 else text


def format_reminders(rows: list[ReminderRow]) -> str:
    """One IRC line. ``[auto]`` marks a reminder that runs a model turn."""
    return " | ".join(
        f"#{reminder_id(row)}: {_preview(row.message)}{' [auto]' if row.action_prompt else ''}"
        for row in rows
    )


def format_tasks(rows: list[ScheduledLlmTaskRow]) -> str:
    """Scheduled tasks in the same layout, marked ``[task]``."""
    return " | ".join(
        f"#{row.event_name.removeprefix(TASK_PREFIX)}: {_preview(row.prompt)} [task]"
        for row in rows
    )


def count_pending(reminders: int, tasks: int) -> str:
    """ "1 reminder and 2 scheduled tasks" — omitting whichever count is 0."""
    bits = []
    if reminders:
        bits.append(f"{reminders} reminder{'' if reminders == 1 else 's'}")
    if tasks:
        bits.append(f"{tasks} scheduled task{'' if tasks == 1 else 's'}")
    return " and ".join(bits)


class Reminders:
    def __init__(self, host: RemindersHost) -> None:
        self._host = host

    def owned_by(self, caller: Identity) -> list[ReminderRow]:
        """The caller's pending reminders.

        Match policy (:meth:`Identity.owns`): a reminder stored with an
        account belongs only to a caller authenticated as that account, so
        its owner keeps it across a nick change and a nick squatter never
        sees it; a reminder stored without one matches by nick.
        """
        return [
            row
            for row in self._host.agenda.pending_reminders()
            if caller.owns(Identity(raw_nick=row.nick, account=row.account))
        ]

    def _set_by(self, target: str) -> list[ReminderRow]:
        """Return reminders whose stored nick or account matches ``target``.

        Owner-only callers identify another user by either the nick that
        scheduled the reminder or the NickServ account it was stored
        under, case-insensitively.
        """
        target_lower = ircutils.toLower(target)
        return [
            row
            for row in self._host.agenda.pending_reminders()
            if ircutils.toLower(row.nick) == target_lower
            or (row.account and ircutils.toLower(row.account) == target_lower)
        ]

    def find(self, caller: Identity, wanted_id: str) -> str | None:
        """The event name of the caller's own reminder with this id."""
        return find_reminder(self.owned_by(caller), wanted_id)

    def _tasks(self, caller: Identity) -> list[ScheduledLlmTaskRow]:
        """Scheduled LLM tasks owned by ``caller``.

        Ownership here is account-only, stricter than :meth:`owned_by`:
        scheduling refuses without an authenticated account, so an accountless
        caller owns no tasks. :meth:`_cancel_task` applies the same rule.
        """
        return self._host.scheduled_tasks.owned_by(
            creator_nick=caller.raw_nick, account=caller.account
        )

    def _find_amendable(self, caller: Identity, *, message: str, now: float) -> ReminderRow | None:
        """Return a just-created pending reminder of ``caller``'s restating ``message``.

        Only pending rows are compared. A fired one-shot has already been
        deleted, so asking for the same thing again afterwards still
        schedules a new one. A recurring reminder keeps the ``created_at`` of
        the request that set it across fires, so restating it later is a new
        reminder, not an amendment that ends the chain.
        """
        wanted = message.strip().casefold()
        for row in self.owned_by(caller):
            if (
                row.message.strip().casefold() == wanted
                and now - row.created_at <= AMEND_WINDOW_SECONDS
            ):
                return row
        return None

    def schedule(
        self,
        irc: callbacks.Irc,
        msg: IrcMsg,
        caller: Caller,
        text: str,
    ) -> ReminderScheduleResult:
        """Parse, validate, and schedule a reminder.

        The caller's raw nick is stored as the reminder's owning nick (used
        for the synthetic message prefix at fire time and as the fallback
        match when the caller has no account). The account is captured
        separately and is the preferred match key on lookup. The reply
        target is stored as the reminder's channel.

        A recurring reminder's later fires are the agenda's business (it
        moves this row in place and enforces the chain cap); this only ever
        starts a chain, at position 1.
        """
        identity = caller.identity
        channel = caller.reply_target
        # Resolved before taking an executor permit: the CTCP probe can wait
        # seconds on the user's client. A request with no wall clock in it
        # does not probe: "in 20 minutes" needs no zone.
        probe = needs_zone(text)
        user_tz = self._host.clock.resolve(identity, irc=irc if probe else None)

        with (
            self._host._trace_request("remind", identity.key, channel),
            self._host._allow_concurrent(),
            self._host._llm_executor.permit(),
        ):
            result = reminder_parser.parse_reminder(
                self._host.llm_service, text, channel, user_tz=user_tz
            )

        if result.action == "clarify":
            # Not ok: a question read as success got a ⏰ and, in chat, had its
            # text dropped as a redundant ack, so the user never saw it.
            return ReminderScheduleResult(ok=False, message=result.confirmation, question=True)

        if result.seconds is None:
            return ReminderScheduleResult(
                ok=False, message="Could not determine when to set the reminder."
            )

        if result.seconds < 10:
            return ReminderScheduleResult(
                ok=False, message="Reminder must be at least 10 seconds from now."
            )

        now = time.time()
        if now + result.seconds >= agenda.reminder_horizon(now, user_tz.tz):
            return ReminderScheduleResult(
                ok=False, message="Reminder can't be more than a year out."
            )

        pending = len(self.owned_by(identity))
        if pending >= MAX_PENDING_PER_USER:
            return ReminderScheduleResult(
                ok=False,
                message=(
                    f"You already have {pending} pending reminders "
                    f"(cap {MAX_PENDING_PER_USER}). "
                    "Cancel some first."
                ),
            )

        reminder_message = result.message or text
        # msgid of the message that asked for the reminder, so the fire can be
        # threaded under it. Absent on servers without message-tags.
        reply_msgid = (getattr(msg, "server_tags", None) or {}).get("msgid") or ""
        # A second set_reminder for a request just handled is a restatement,
        # never a second reminder. It arrives two ways: the user revising
        # themselves ("no, wait, make it 2 minutes"), and the model re-issuing
        # the call because its own ack has not reached stored context yet — a
        # follow-up sent seconds later races the previous turn's write, so both
        # turns see identical history (observed 2026-09-03: one "in 60s"
        # request plus a follow-up produced two rows and two fires). Neither is
        # fixable at the history layer, so both collapse here: drop the earlier
        # row and let the new one take its place. A follow-up that carried no
        # new time re-parses to the same delay, so this degrades to "keep one
        # reminder" on its own.
        existing = self._find_amendable(identity, message=reminder_message, now=now)
        if existing is not None:
            self._host.log.info(
                "reminder_amended event=%s nick=%s old_fire_in=%is new_fire_in=%is",
                existing.event_name,
                identity.key,
                max(0, int(existing.fire_at - now)),
                int(result.seconds),
            )
            self.cancel(existing.event_name)

        event_name = f"llm_remind_{uuid.uuid4().hex[:12]}"
        try:
            self._host.db.save_reminder(
                event_name,
                identity.raw_nick,
                channel,
                reminder_message,
                now + result.seconds,
                action_prompt=result.action_prompt,
                account=identity.account,
                recurrence_seconds=result.recurrence_seconds,
                recurrence_rrule=result.recurrence_rrule,
                watch_mode=result.watch_mode,
                reply_msgid=reply_msgid,
                network=network_of(irc),
            )
        except Exception as e:
            self._host.log.error("Failed to schedule reminder: %s", e)
            return ReminderScheduleResult(ok=False, message="Failed to set reminder.")
        self._host.agenda_runner.arm()

        reply = self._host.llm_service.sanitize_output(result.confirmation)
        if result.note:
            reply = f"{reply} ({self._host.llm_service.sanitize_output(result.note)})"
        return ReminderScheduleResult(
            ok=True,
            message=reply,
            summary=f"{reminder_message} in {int(result.seconds)}s",
        )

    def cancel(self, event_name: str) -> None:
        """Cancel a reminder by deleting its row.

        The row is the only cancel truth: a fire already running finds it
        gone when it finishes and does not reschedule. Also takes back the ⏰
        put on the message that set it, so a cancelled reminder does not
        still look pending in the channel.
        """
        row = self._host.db.get_reminder(event_name)
        self._host.db.delete_reminder(event_name)
        if row is None or not row.reply_msgid:
            return
        # A PM reminder stores a nick as its channel; the reaction went to
        # the sender, as in _react.
        target = Caller.from_row(row.nick, row.account, row.channel).reply_target
        if irc := delivery.irc_for(target, row.network):
            self._host.llm_service.send_reaction(irc, target, row.reply_msgid, "⏰", remove=True)

    def _cancel_task(self, caller: Identity, task_id: str) -> bool:
        """Cancel one of ``caller``'s scheduled tasks. True when it went.

        Accepts either the short id shown by ``@remind list`` or the full
        ``llm_task_<id>`` event name. Ownership is re-checked by the service,
        so an id guessed off another user's task is refused there rather than
        here.
        """
        event_name = TASK_PREFIX + task_id.removeprefix(TASK_PREFIX)
        result = self._host.scheduled_tasks.cancel(
            event_name=event_name,
            creator_nick=caller.raw_nick,
            account=caller.account,
        )
        return result.status == "ok"

    # -- @remind ----------------------------------------------------------

    def command(self, irc: callbacks.Irc, msg: IrcMsg, caller: Caller, text: str | None) -> None:
        """Run ``@remind``. Its help text documents the subcommands."""
        identity = caller.identity

        if not text:
            self._list(irc, identity)
            return

        parts = text.split(None, 1)
        subcommand = parts[0].lower()

        if subcommand == "admin":
            if not ircdb.checkCapability(msg.prefix, "owner"):
                irc.error(_("Only bot owners can manage other users' reminders."))
                return
            self._admin(irc, msg, parts[1] if len(parts) >= 2 else "")
            return

        if subcommand == "list":
            self._list(irc, identity)

        elif subcommand in ("delete", "del") and len(parts) >= 2:
            raw_ids = text.split()[1:]
            reminders_deleted = 0
            tasks_deleted = 0
            for rid in raw_ids:
                target = self.find(identity, rid)
                if target:
                    self.cancel(target)
                    reminders_deleted += 1
                elif self._cancel_task(identity, rid):
                    tasks_deleted += 1
            if reminders_deleted == 0 and tasks_deleted == 0:
                self._host._react(irc, msg, "❌")
                irc.error(_("No matching reminders or scheduled tasks found."))
            else:
                what = count_pending(reminders_deleted, tasks_deleted)
                self._host._ack(irc, msg, "👍", f"Cancelled {what}.")

        elif subcommand == "clear":
            user_reminders = self.owned_by(identity)
            tasks = self._tasks(identity)
            if not user_reminders and not tasks:
                self._host._ack(irc, msg, "👌", _("No reminders or scheduled tasks to clear."))
                return
            for row in user_reminders:
                self.cancel(row.event_name)
            tasks_cleared = sum(1 for row in tasks if self._cancel_task(identity, row.event_name))
            what = count_pending(len(user_reminders), tasks_cleared)
            if not what:
                # Everything listed fired or was cancelled underneath us.
                self._host._ack(irc, msg, "👌", _("Nothing left to clear."))
                return
            self._host._ack(irc, msg, "👍", f"Cleared {what}.")

        else:
            self._set(irc, msg, caller, text)

    def _list(self, irc: callbacks.Irc, caller: Identity) -> None:
        """List the calling user's pending reminders and scheduled tasks."""
        user_reminders = self.owned_by(caller)
        tasks = self._tasks(caller)
        if not user_reminders and not tasks:
            irc.reply(_("You have no pending reminders or scheduled tasks."))
            return
        parts = []
        if user_reminders:
            parts.append(format_reminders(user_reminders))
        if tasks:
            parts.append(format_tasks(tasks))
        irc.reply(" | ".join(parts))

    def _set(self, irc: callbacks.Irc, msg: IrcMsg, caller: Caller, text: str) -> None:
        """Parse and schedule a natural language reminder via IRC."""
        result = self.schedule(irc, msg, caller, text)
        if result.ok:
            self._host._ack(irc, msg, "⏰", result.message, prefixNick=True)
            return
        if result.question:
            self._host.delivery.reply(irc, result.message, prefixNick=True)
            return
        self._host.log.info(
            "remind_set blocked nick=%s reason=%s",
            caller.identity.key,
            result.message,
        )
        self._host._react(irc, msg, "❌")
        self._host.delivery.error(irc, _(result.message))

    def _admin(self, irc: callbacks.Irc, msg: IrcMsg, rest: str) -> None:
        """Owner-only dispatcher for cross-user reminder management.

        Subcommands: ``list <target>``, ``del <target> <id> [<id>...]``,
        ``clear <target>``.  ``target`` matches stored nick or account
        case-insensitively.  ``clear`` cancels both ``reminders`` and
        ``scheduled_llm_tasks`` rows because users speak of both as
        "reminders" and the difference is invisible to them.
        """
        tokens = rest.split()
        if len(tokens) < 2:
            irc.error(_("Usage: remind admin <list|del|clear> <nick> [<id>...]"))
            return

        action = tokens[0].lower()
        target = tokens[1]

        if action == "list":
            reminder_rows = self._set_by(target)
            task_rows = self._host.db.load_scheduled_llm_tasks_for_target(target)
            if not reminder_rows and not task_rows:
                irc.reply(f"No pending reminders or scheduled tasks for {target}.")
                return
            parts = []
            if reminder_rows:
                parts.append(format_reminders(reminder_rows))
            for row in task_rows:
                preview = _preview(row.prompt)
                parts.append(f"task:{row.event_name}: {preview}")
            irc.reply(f"{target}: " + " | ".join(parts))

        elif action in ("delete", "del"):
            if len(tokens) < 3:
                irc.error(_("Usage: remind admin del <nick> <id> [<id>...]"))
                return
            deleted = 0
            for rid in tokens[2:]:
                reminder_event = find_reminder(self._set_by(target), rid)
                if reminder_event:
                    self.cancel(reminder_event)
                    deleted += 1
                    continue
                # Accept the short id `@remind list` shows as well as the full
                # event name printed by `admin list`.
                event_name = TASK_PREFIX + rid.removeprefix(TASK_PREFIX)
                task_row = self._host.db.get_scheduled_llm_task(event_name)
                if task_row is not None and (
                    ircutils.toLower(task_row.creator_nick) == ircutils.toLower(target)
                    or (
                        task_row.account
                        and ircutils.toLower(task_row.account) == ircutils.toLower(target)
                    )
                ):
                    self._host.db.delete_scheduled_llm_task(event_name)
                    deleted += 1
            if deleted == 0:
                self._host._react(irc, msg, "❌")
                irc.error(_("No matching reminders or tasks found."))
            else:
                label = "entry" if deleted == 1 else "entries"
                self._host._ack(irc, msg, "👍", f"Cancelled {deleted} {label} for {target}.")

        elif action == "clear":
            reminder_rows = self._set_by(target)
            task_rows = self._host.db.load_scheduled_llm_tasks_for_target(target)
            total = len(reminder_rows) + len(task_rows)
            if total == 0:
                self._host._ack(irc, msg, "👌", f"Nothing to clear for {target}.")
                return
            for row in reminder_rows:
                self.cancel(row.event_name)
            for row in task_rows:
                self._host.db.delete_scheduled_llm_task(row.event_name)
            label = "entry" if total == 1 else "entries"
            self._host._ack(irc, msg, "👍", f"Cleared {total} {label} for {target}.")

        else:
            irc.error(_("Usage: remind admin <list|del|clear> <nick> [<id>...]"))

    # -- the assistant's tools --------------------------------------------

    def tool_callbacks(
        self,
        *,
        caller: Caller,
        irc: callbacks.Irc,
        msg: IrcMsg,
        pass_irc_msg_to_callbacks: bool = True,
    ) -> dict[str, Callable[..., object]]:
        """Build the unified pending-task tool dict for assistant calls.

        Returns callables for the consolidated ``list_pending_tasks`` /
        ``cancel_pending_task`` / ``cancel_all_pending_tasks`` /
        ``set_reminder`` / ``schedule_llm_task`` tool surface. The list and
        cancel paths span both reminders (``set_reminder``) and scheduled
        LLM tasks (``schedule_llm_task``) so the model can never look at
        only one kind when the user asks "what do I have scheduled?" or
        "cancel my X".

        ``pass_irc_msg_to_callbacks`` is False on the action-fire path: its
        ``synthetic_msg`` has no msgid, so passing ``irc``/``msg`` through
        would just invoke ``_react`` only to have its msgid check fail.
        """
        identity = caller.identity
        react_irc = irc if pass_irc_msg_to_callbacks else None
        react_msg = msg if pass_irc_msg_to_callbacks else None

        def set_reminder_fn(text: str) -> ToolCallbackResult:
            return self.set_for_assistant(irc, msg, caller, text)

        def schedule_fn(
            *,
            when_natural: str,
            prompt: str,
            reply_target: str | None = None,
        ) -> dict[str, object]:
            # The action-fire path is not the user asking, so it does not probe;
            # neither does a relative time, which lands the same in any zone.
            probe = needs_zone(f"{when_natural} {prompt}")
            user_tz = self._host.clock.resolve(identity, irc=react_irc if probe else None)
            result = self._host.scheduled_tasks.schedule(
                irc=irc,
                msg=msg,
                creator_nick=identity.raw_nick,
                account=identity.account,
                channel=caller.reply_target,
                when_natural=when_natural,
                prompt=prompt,
                reply_target=reply_target,
                user_tz=user_tz,
            )
            return {
                "status": result.status,
                "event_name": result.event_name,
                "fire_at": result.fire_at,
                "message": result.message,
                "note": result.note,
            }

        def list_pending_tasks_fn() -> list[dict[str, object]]:
            tasks: list[dict[str, object]] = []
            for data in self.owned_by(identity):
                tasks.append(
                    {
                        "kind": "reminder",
                        "id": reminder_id(data),
                        "when": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(data.fire_at)),
                        "channel": data.channel,
                        "description": data.message,
                    }
                )
            for row in self._host.scheduled_tasks.owned_by(
                creator_nick=identity.raw_nick, account=identity.account
            ):
                tasks.append(
                    {
                        "kind": "scheduled_task",
                        "id": row.event_name,
                        "when": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(row.fire_at)),
                        "channel": row.channel,
                        "description": row.prompt[:80],
                        "recurrence": (
                            f"every {row.recurrence_seconds}s"
                            if row.recurrence_seconds is not None
                            else row.recurrence_rrule
                        ),
                    }
                )
            return tasks

        def cancel_pending_task_fn(task_id: str) -> dict[str, object]:
            if task_id.startswith(TASK_PREFIX):
                result = self._host.scheduled_tasks.cancel(
                    event_name=task_id,
                    creator_nick=identity.raw_nick,
                    account=identity.account,
                )
                return {
                    "status": result.status,
                    "kind": "scheduled_task",
                    "id": result.event_name,
                    "message": result.message,
                }
            result = self.delete_for_assistant(identity, task_id, irc=react_irc, msg=react_msg)
            return {
                "status": "ok" if result.ok else "error",
                "kind": "reminder",
                "id": task_id,
                "message": result.message,
            }

        def cancel_all_pending_tasks_fn() -> dict[str, object]:
            reminder_msg = self.clear_for_assistant(identity, irc=react_irc, msg=react_msg)
            scheduled_rows = self._host.scheduled_tasks.owned_by(
                creator_nick=identity.raw_nick, account=identity.account
            )
            scheduled_cancelled = 0
            for row in scheduled_rows:
                result = self._host.scheduled_tasks.cancel(
                    event_name=row.event_name,
                    creator_nick=identity.raw_nick,
                    account=identity.account,
                )
                if result.status == "ok":
                    scheduled_cancelled += 1
            return {
                "reminders_message": reminder_msg,
                "scheduled_tasks_cancelled": scheduled_cancelled,
            }

        return {
            "set_reminder_fn": set_reminder_fn,
            "schedule_llm_task_fn": schedule_fn,
            "list_pending_tasks_fn": list_pending_tasks_fn,
            "cancel_pending_task_fn": cancel_pending_task_fn,
            "cancel_all_pending_tasks_fn": cancel_all_pending_tasks_fn,
        }

    def set_for_assistant(
        self,
        irc: callbacks.Irc,
        msg: IrcMsg,
        caller: Caller,
        text: str,
    ) -> ToolCallbackResult:
        """Parse and schedule a reminder, returning a ToolCallbackResult for meta.

        Reacts ⏰ to ``msg`` on success and ❌ on cap/parse failure so the
        user gets a visual acknowledgment regardless of whether the model
        speaks. The chat reply path suppresses an empty post-tool reply
        via the structured ``last_successful_tool`` signal.
        """
        result = self.schedule(irc, msg, caller, text)
        if result.question:
            return ToolCallbackResult(False, f"Not scheduled. Ask the user: {result.message}")
        self._host._react(irc, msg, "⏰" if result.ok else "❌")
        message = result.message
        if result.ok and result.summary:
            message = f"{message} (now pending: {result.summary})"
        return ToolCallbackResult(result.ok, message)

    def delete_for_assistant(
        self,
        caller: Identity,
        wanted_id: str,
        *,
        irc: callbacks.Irc | None = None,
        msg: IrcMsg | None = None,
    ) -> ToolCallbackResult:
        """Delete a reminder by ID, scoped to the caller's identity.

        When ``irc``/``msg`` are provided, reacts 👍 on success and ❌
        when no matching reminder exists (so the chat path can suppress
        the empty post-tool reply without leaving the user wondering).
        """
        target = self.find(caller, wanted_id)
        if target is None:
            if irc is not None and msg is not None:
                self._host._react(irc, msg, "❌")
            return ToolCallbackResult(False, f"Reminder {wanted_id} not found.")

        self.cancel(target)
        if irc is not None and msg is not None:
            self._host._react(irc, msg, "👍")
        return ToolCallbackResult(True, f"Deleted reminder {wanted_id}.")

    def clear_for_assistant(
        self,
        caller: Identity,
        *,
        irc: callbacks.Irc | None = None,
        msg: IrcMsg | None = None,
    ) -> str:
        """Cancel all pending reminders for the caller in one shot.

        Snapshots the user's reminders then removes each — single atomic
        operation from the LLM's perspective so a recurring reminder can't
        slip in a fire between the model's tool calls.
        """
        user_reminders = self.owned_by(caller)
        for row in user_reminders:
            self.cancel(row.event_name)
        count = len(user_reminders)
        if irc is not None and msg is not None:
            self._host._react(irc, msg, "👍" if count else "👌")
        if count == 0:
            return "No pending reminders to cancel."
        if count == 1:
            return "Cancelled 1 reminder."
        return f"Cancelled {count} reminders."
