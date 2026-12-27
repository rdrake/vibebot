"""Plugin delivery: pending-task scheduling, result delivery/retry, wakeups, safety-poll."""

from __future__ import annotations

import threading
import time
from typing import TYPE_CHECKING

import pytest
from llm import delivery
from llm.assistant import ToolCallbackResult
from llm.delivery import Delivery
from llm.reminders import Reminders

from .conftest import joined, make_registry_side_effect, make_reminder_row

if TYPE_CHECKING:
    from pytest_mock import MockerFixture


class TestSafePrivmsg:
    """``delivery.privmsg`` neutralizes IRC command injection on the raw-queue path.

    Worker-thread sends (``Delivery.queue`` + raw ``ircmsgs.privmsg``) bypass the
    ``ircutils.safeArgument`` that ``irc.reply`` applies on the chat-loop path.
    Model- or user-derived bodies routed through ``delivery.privmsg`` must have
    CR/LF/NUL neutralized so they cannot smuggle a second IRC command onto the
    wire (the underlying ``IrcMsg`` ``assert`` vanishes under ``python -O``).
    """

    def test_strips_crlf_and_nul_from_body(self, plugin_env) -> None:
        """A body carrying CR/LF/NUL cannot smuggle a second IRC command."""
        plugin, _irc, _msg = plugin_env
        msg = delivery.privmsg("#chan", "ok\r\nQUIT :pwned\x00")
        body = msg.args[1]
        assert "\r" not in body
        assert "\n" not in body
        assert "\x00" not in body
        # Only the trailing CRLF terminator is a real line break on the wire.
        assert "\r\n" not in str(msg)[:-2]


class TestResultUsageData:
    """Test that result NamedTuples carry usage data for logging."""

    def test_image_result_carries_usage_data(self) -> None:
        """GIVEN ImageResult with usage WHEN accessed THEN data available for logging."""
        from llm.artist import ImageResult

        result = ImageResult(
            content="http://example.com/image.png",
            prompt_tokens=50,
            completion_tokens=0,
            cost=0.04,
            model="vertex/imagen-3",
        )
        assert result.prompt_tokens == 50
        assert result.completion_tokens == 0
        assert result.cost == 0.04
        assert result.model == "vertex/imagen-3"


class TestDeliveryLine:
    """A fired reminder or task goes out as exactly one IRC line."""

    @pytest.fixture
    def plugin(self, mocker: MockerFixture):
        """Create a minimal plugin for delivery testing."""
        from llm.plugin import LLM

        mocker.patch.object(LLM, "__init__", lambda self, irc: None)
        plugin = LLM.__new__(LLM)
        plugin.llm_service = mocker.MagicMock()
        plugin.llm_service.sanitize_output.side_effect = lambda x: x
        plugin.db = mocker.MagicMock()
        plugin.log = mocker.MagicMock()
        plugin._llm_executor = mocker.MagicMock()
        plugin._llm_executor.closing = False
        plugin.delivery = Delivery(plugin)
        return plugin

    def test_failed_save_keeps_the_whole_collapsed_line(
        self, plugin, mocker: MockerFixture
    ) -> None:
        """GIVEN a result too long for one line WHEN the pastebin
        save fails THEN the whole collapsed line goes out, not a bare teaser."""
        mocker.patch.object(plugin.delivery, "line_budget", return_value=100)
        plugin.llm_service.web.save_page.return_value = None
        content = "first part of the answer\n" + "word " * 40

        line = plugin.delivery.unattended_line("alice", content, "#test")

        assert line == delivery.collapse_lines(f"alice: {content}")

    def test_a_long_result_becomes_a_teaser_and_a_link(self, plugin, mocker: MockerFixture) -> None:
        """GIVEN a result too long for one line WHEN it is saved THEN the line
        carries the link and fits the budget."""
        mocker.patch.object(plugin.delivery, "line_budget", return_value=200)
        plugin.llm_service.web.save_page.return_value = "http://h/a.html"
        content = "\n\n".join(f"Paragraph {i}: " + "word " * 60 for i in range(6))

        line = plugin.delivery.unattended_line("alice", content, "#test")

        assert line.startswith("alice: ")
        assert line.endswith("http://h/a.html")
        assert "\n" not in line
        assert len(line.encode()) <= 200


class TestPendingTaskFns:
    """Phase 2 follow-up — unified `Reminders.tool_callbacks` wiring.

    Replaces the older split between `_reminder_fns` and
    `_scheduled_llm_task_fns`; the LLM-facing list/cancel surface now spans
    both reminders and scheduled tasks via a single helper.
    """

    def test_helper_returns_unified_callables_with_owner_identity_bound(
        self, mocker: MockerFixture
    ) -> None:
        """The helper closes over caller/irc/msg and dispatches to the
        right backend by id prefix."""
        from llm.identity import Caller, Identity
        from llm.persistence import ScheduledLlmTaskRow
        from llm.scheduled_tasks import ScheduleLlmTaskResult

        stand_in = mocker.MagicMock()
        reminders = Reminders(stand_in)
        for name in (
            "owned_by",
            "set_for_assistant",
            "delete_for_assistant",
            "clear_for_assistant",
        ):
            mocker.patch.object(reminders, name)
        stand_in.llm_service = mocker.MagicMock()
        stand_in.scheduled_tasks.schedule.return_value = ScheduleLlmTaskResult(
            status="ok",
            event_name="llm_task_xyz",
            fire_at=1700000000.0,
            message="Scheduled.",
            note=None,
        )
        stand_in.scheduled_tasks.owned_by.return_value = [
            ScheduledLlmTaskRow(
                id=1,
                event_name="llm_task_ev1",
                creator_nick="rdrake",
                account="rdrake_a",
                channel="#t",
                network="afternet",
                wire_msg=":rdrake!u@h PRIVMSG #t :@ask hi",
                prompt="check the build" * 4,  # >80 chars to verify truncation
                fire_at=1700000000.0,
                created_at=1699999000.0,
                chain_position=1,
                recurrence_seconds=300,
                recurrence_rrule=None,
                watch_mode=False,
            ),
        ]
        stand_in.scheduled_tasks.cancel.return_value = ScheduleLlmTaskResult(
            status="ok",
            event_name="llm_task_ev1",
            fire_at=0.0,
            message="Cancelled.",
            note=None,
        )
        # Reminder side: stub owned_by + the per-id helpers used
        # internally by cancel_pending_task_fn.
        reminders.owned_by.return_value = [
            make_reminder_row(
                event_name="llm_remind_rdrake_abc123",
                nick="rdrake",
                channel="#t",
                message="check build",
                fire_at=1_800_000_000.0,
            ),
        ]
        reminders.set_for_assistant.return_value = ToolCallbackResult(True, "I'll remind you.")
        reminders.delete_for_assistant.return_value = ToolCallbackResult(
            True, "Deleted reminder abc123."
        )
        reminders.clear_for_assistant.return_value = "Cancelled 1 reminder."

        helper = reminders.tool_callbacks
        caller = Caller(Identity(raw_nick="rdrake", account="rdrake_a"), "#t")
        irc = mocker.MagicMock()
        msg = mocker.MagicMock()
        fns = helper(caller=caller, irc=irc, msg=msg)

        assert set(fns.keys()) == {
            "set_reminder_fn",
            "schedule_llm_task_fn",
            "list_pending_tasks_fn",
            "cancel_pending_task_fn",
            "cancel_all_pending_tasks_fn",
        }

        # schedule_fn forwards keyword args and binds caller identity.
        out = fns["schedule_llm_task_fn"](when_natural="at 9am", prompt="ping me")
        assert out["status"] == "ok"
        assert out["event_name"] == "llm_task_xyz"
        stand_in.scheduled_tasks.schedule.assert_called_once_with(
            irc=irc,
            msg=msg,
            creator_nick="rdrake",
            account="rdrake_a",
            channel="#t",
            when_natural="at 9am",
            prompt="ping me",
            reply_target=None,
            user_tz=stand_in.clock.resolve.return_value,
        )
        # A user-initiated wall-clock schedule may probe the client clock.
        stand_in.clock.resolve.assert_called_once_with(caller.identity, irc=irc)

        # list_pending_tasks_fn merges reminders + scheduled tasks with
        # `kind` discriminators.
        listed = fns["list_pending_tasks_fn"]()
        assert {row["kind"] for row in listed} == {"reminder", "scheduled_task"}
        scheduled = next(r for r in listed if r["kind"] == "scheduled_task")
        assert scheduled["id"] == "llm_task_ev1"
        assert len(scheduled["description"]) <= 80
        assert scheduled["recurrence"] == "every 300s"
        reminder = next(r for r in listed if r["kind"] == "reminder")
        assert reminder["id"] == "abc123"
        assert reminder["description"] == "check build"
        assert reminder["channel"] == "#t"
        assert reminder["when"] == "2027-01-15T08:00:00Z"

        # cancel_pending_task_fn routes by id prefix to the right backend.
        cancelled = fns["cancel_pending_task_fn"]("llm_task_ev1")
        assert cancelled["status"] == "ok"
        assert cancelled["kind"] == "scheduled_task"
        stand_in.scheduled_tasks.cancel.assert_called_once_with(
            event_name="llm_task_ev1",
            creator_nick="rdrake",
            account="rdrake_a",
        )

        cancelled_reminder = fns["cancel_pending_task_fn"]("abc123")
        assert cancelled_reminder["kind"] == "reminder"
        reminders.delete_for_assistant.assert_called_once()

    def test_cancel_all_reports_only_the_tasks_that_went(self, mocker: MockerFixture) -> None:
        """The model repeats the count to the user, so it must be the truth.

        A task whose cancel failed still fires, and must not be counted.
        """
        from llm.identity import Caller, Identity
        from llm.scheduled_tasks import ScheduleLlmTaskResult

        stand_in = mocker.MagicMock()
        reminders = Reminders(stand_in)
        for name in (
            "owned_by",
            "set_for_assistant",
            "delete_for_assistant",
            "clear_for_assistant",
        ):
            mocker.patch.object(reminders, name)
        stand_in.scheduled_tasks.owned_by.return_value = [
            mocker.MagicMock(event_name=f"llm_task_{n}") for n in ("a", "b", "c")
        ]
        stand_in.scheduled_tasks.cancel.side_effect = [
            ScheduleLlmTaskResult(status=status, event_name=f"llm_task_{n}", message="")
            for n, status in (("a", "ok"), ("b", "error"), ("c", "ok"))
        ]
        reminders.clear_for_assistant.return_value = "Cancelled 1 reminder."
        fns = reminders.tool_callbacks(
            caller=Caller(Identity(raw_nick="rdrake", account="rdrake_a"), "#t"),
            irc=mocker.MagicMock(),
            msg=mocker.MagicMock(),
        )

        assert fns["cancel_all_pending_tasks_fn"]() == {
            "reminders_message": "Cancelled 1 reminder.",
            "scheduled_tasks_cancelled": 2,
        }

    def test_cancel_all_with_no_tasks_reports_zero(self, mocker: MockerFixture) -> None:
        from llm.identity import Caller, Identity

        stand_in = mocker.MagicMock()
        reminders = Reminders(stand_in)
        for name in (
            "owned_by",
            "set_for_assistant",
            "delete_for_assistant",
            "clear_for_assistant",
        ):
            mocker.patch.object(reminders, name)
        stand_in.scheduled_tasks.owned_by.return_value = []
        reminders.clear_for_assistant.return_value = "No reminders."
        fns = reminders.tool_callbacks(
            caller=Caller(Identity(raw_nick="rdrake", account="rdrake_a"), "#t"),
            irc=mocker.MagicMock(),
            msg=mocker.MagicMock(),
        )

        assert fns["cancel_all_pending_tasks_fn"]()["scheduled_tasks_cancelled"] == 0


class TestAgendaWakeup:
    """The one wakeup timer for reminders and scheduled tasks (real SQLite)."""

    @pytest.fixture
    def plugin(self, mock_irc, mocker: MockerFixture, llm_data_dir):
        from llm.plugin import LLM

        from .conftest import plugin_init_patches

        mocker.patch.object(LLM, "registryValue", side_effect=make_registry_side_effect())
        plugin_init_patches(mocker, mock_database=False)
        plugin = LLM(mock_irc)
        plugin.llm_service.sanitize_output.side_effect = lambda x: x
        return plugin

    @staticmethod
    def _armed(add_event) -> list[float]:
        return [
            c.args[1]
            for c in add_event.call_args_list
            if c.kwargs.get("name") == "llm_agenda_wakeup"
        ]

    def test_nothing_pending_arms_nothing(self, plugin, mocker: MockerFixture) -> None:
        add_event = mocker.patch("llm.plugin.schedule.addEvent")
        plugin.agenda_runner.arm()
        assert self._armed(add_event) == []

    def test_only_ever_moves_earlier(self, plugin, mocker: MockerFixture) -> None:
        """A later entry leaves the armed wakeup alone; an earlier one replaces it."""
        add_event = mocker.patch("llm.plugin.schedule.addEvent")
        now = time.time()
        plugin.db.save_reminder("llm_remind_a", "u", "#t", "a", now + 600)
        plugin.agenda_runner.arm()
        plugin.db.save_reminder("llm_remind_b", "u", "#t", "b", now + 900)
        plugin.agenda_runner.arm()
        plugin.db.save_reminder("llm_remind_c", "u", "#t", "c", now + 300)
        plugin.agenda_runner.arm()
        assert self._armed(add_event) == [now + 600, now + 300]

    def test_check_remove_add_is_serialised(self, plugin, mocker: MockerFixture) -> None:
        """GIVEN another thread mid-arm WHEN a second caller arrives THEN it
        waits, so an earlier wakeup is never lost and addEvent never trips
        Limnoria's duplicate-name assert (the race a5ea4a9 fixed for the queue)."""
        plugin.db.save_reminder("llm_remind_a", "u", "#t", "a", time.time() + 600)
        entered = threading.Event()
        release = threading.Event()

        def slow_add(*_args, **_kwargs):
            entered.set()
            release.wait(5)

        add_event = mocker.patch("llm.plugin.schedule.addEvent", side_effect=slow_add)
        first = threading.Thread(target=plugin.agenda_runner.arm)
        first.start()
        assert entered.wait(5)
        second = threading.Thread(target=plugin.agenda_runner.arm)
        second.start()
        second.join(0.2)
        assert second.is_alive()  # blocked on the lock, not racing addEvent
        release.set()
        first.join(5)
        second.join(5)
        assert add_event.call_count == 1

    def test_a_fire_that_raises_is_still_settled(self, plugin, mocker: MockerFixture) -> None:
        """A one-shot whose delivery blows up on the scheduler thread is
        removed rather than retried every second forever."""
        plugin.db.save_reminder("llm_remind_a", "u", "#t", "a", time.time() - 5)
        mocker.patch("llm.agenda_runner.world").ircs = [joined(mocker.MagicMock(), "#t")]
        mocker.patch.object(plugin.agenda_runner, "fire_reminder", side_effect=RuntimeError("boom"))

        plugin.agenda_runner.tick()

        assert plugin.db.get_reminder("llm_remind_a") is None

    def test_tick_does_nothing_while_closing(self, plugin, mocker: MockerFixture) -> None:
        plugin.db.save_reminder("llm_remind_a", "u", "#t", "a", time.time() - 5)
        fire = mocker.patch.object(plugin.agenda_runner, "fire_reminder")
        plugin._llm_executor.closing = True

        plugin.agenda_runner.tick()

        fire.assert_not_called()
        assert plugin.db.get_reminder("llm_remind_a") is not None
