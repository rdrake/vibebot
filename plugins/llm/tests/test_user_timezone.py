"""Per-user time zones: @tz, the CTCP TIME fallback, and reminder parsing.

Regression: on 2026-09-26 "remind me to strike tomorrow morning" fired at
09:00 UTC, which was 05:00 for the Ontario user who asked.
"""

from __future__ import annotations

import json
import threading
import time
from datetime import UTC, datetime, timedelta, timezone
from typing import TYPE_CHECKING
from zoneinfo import ZoneInfo

import pytest
from llm import agenda
from llm.agenda import next_rrule_fire
from llm.client_clock import ClientClock
from llm.identity import Caller, Identity
from llm.scheduled_tasks import ScheduledTasks
from llm.service import ReminderParseResult
from llm.usertz import SOURCE_CTCP, SOURCE_DEFAULT, SOURCE_SET, UTC_DEFAULT, UserTz

from .conftest import make_completion_response, make_reminder_row, put_reminder

if TYPE_CHECKING:
    from unittest.mock import MagicMock

    from pytest_mock import MockerFixture

TORONTO = ZoneInfo("America/Toronto")


def _replies(mock_irc: MagicMock) -> list[str]:
    return [c.args[0] for c in mock_irc.reply.call_args_list]


class TestTzCommand:
    @pytest.fixture(autouse=True)
    def _authenticated(self, plugin_env) -> None:
        plugin_env[1].state.nickToAccount.return_value = "testnick"

    def test_sets_valid_zone(self, plugin_env) -> None:
        plugin, mock_irc, mock_msg = plugin_env

        plugin.tz(mock_irc, mock_msg, ["America/Toronto"])

        plugin.db.save_user_timezone.assert_called_once_with("testnick", "America/Toronto")
        assert "America/Toronto (UTC-0" in _replies(mock_irc)[-1]

    def test_rejects_unknown_zone(self, plugin_env) -> None:
        plugin, mock_irc, mock_msg = plugin_env

        plugin.tz(mock_irc, mock_msg, ["EST-ish"])

        plugin.db.save_user_timezone.assert_not_called()
        assert "Unknown time zone" in _replies(mock_irc)[-1]

    def test_shows_current_zone(self, plugin_env) -> None:
        plugin, mock_irc, mock_msg = plugin_env
        plugin.db.get_user_timezone.return_value = "Europe/London"

        plugin.tz(mock_irc, mock_msg, [])

        assert _replies(mock_irc)[-1].startswith("Your time zone: Europe/London")

    def test_shows_none_set(self, plugin_env) -> None:
        plugin, mock_irc, mock_msg = plugin_env
        plugin.db.get_user_timezone.return_value = None

        plugin.tz(mock_irc, mock_msg, [])

        assert _replies(mock_irc) == [
            "No time zone set, so reminders use your client's clock or UTC. "
            "Set one with @tz <Area/City>, e.g. @tz America/Toronto"
        ]

    def test_clear(self, plugin_env) -> None:
        plugin, mock_irc, mock_msg = plugin_env
        plugin.db.delete_user_timezone.return_value = True

        plugin.tz(mock_irc, mock_msg, ["clear"])

        plugin.db.delete_user_timezone.assert_called_once_with("testnick")
        assert _replies(mock_irc)[-1] == "Time zone cleared."


class TestResolveUserTz:
    def test_accountless_caller_gets_utc_and_touches_nothing(self, plugin_env) -> None:
        """@tz and the clock offset key on account-or-nick: unauthenticated on
        nick rdrake, they would be account rdrake's. Fall back to UTC."""
        plugin, mock_irc, _ = plugin_env
        plugin.db.get_user_timezone.return_value = "America/Toronto"
        plugin.db.get_clock_offset.return_value = (3600, time.time())

        assert plugin.clock.resolve(Identity("rdrake", None), irc=mock_irc) == UTC_DEFAULT
        plugin.db.get_user_timezone.assert_not_called()
        plugin.db.get_clock_offset.assert_not_called()
        plugin.db.save_clock_offset.assert_not_called()
        plugin.clock._probe.assert_not_called()

    def test_accountless_reminder_parses_in_utc(self, plugin_env, mocker: MockerFixture) -> None:
        plugin, mock_irc, mock_msg = plugin_env
        plugin.db.get_user_timezone.return_value = "America/Toronto"
        plugin.llm_service.parse_reminder.return_value = ReminderParseResult(
            action="schedule", seconds=3600, message="x", confirmation="Set."
        )
        mocker.patch("llm.plugin.schedule.addEvent")

        plugin.reminders.schedule(
            mock_irc, mock_msg, Caller.from_row("rdrake", None, mock_msg.args[0]), "at 5pm x"
        )

        assert plugin.llm_service.parse_reminder.call_args.kwargs["user_tz"] == UTC_DEFAULT

    def test_stored_zone_wins_without_probing(self, plugin_env) -> None:
        plugin, mock_irc, _ = plugin_env
        plugin.db.get_user_timezone.return_value = "America/Toronto"

        tz = plugin.clock.resolve(Identity("rdrake", "rdrake"), irc=mock_irc)

        assert tz == UserTz(tz=TORONTO, source=SOURCE_SET)
        plugin.clock._probe.assert_not_called()

    def test_account_is_the_storage_key(self, plugin_env) -> None:
        plugin, mock_irc, _ = plugin_env

        plugin.clock.resolve(Identity("rd_phone", "rdrake"), irc=mock_irc)

        plugin.db.get_user_timezone.assert_called_once_with("rdrake")

    def test_falls_back_to_ctcp(self, plugin_env) -> None:
        plugin, mock_irc, _ = plugin_env
        offset = timezone(timedelta(hours=-4))
        plugin.clock._probe.return_value = offset

        tz = plugin.clock.resolve(Identity("rdrake", "rdrake"), irc=mock_irc)

        assert tz == UserTz(tz=offset, source=SOURCE_CTCP)
        plugin.clock._probe.assert_called_once_with(mock_irc, "rdrake")

    def test_no_irc_means_no_probe(self, plugin_env) -> None:
        plugin, _, _ = plugin_env

        assert plugin.clock.resolve(Identity("rdrake", "rdrake")) == UTC_DEFAULT
        plugin.clock._probe.assert_not_called()

    def test_fresh_answer_skips_probe(self, plugin_env) -> None:
        plugin, mock_irc, _ = plugin_env
        plugin.db.get_clock_offset.return_value = (3600, time.time())

        tz = plugin.clock.resolve(Identity("RDrake", "RDrake"), irc=mock_irc)

        assert tz == UserTz(tz=timezone(timedelta(hours=1)), source=SOURCE_CTCP)
        plugin.db.get_clock_offset.assert_called_once_with("RDrake")
        plugin.clock._probe.assert_not_called()

    def test_fresh_silence_is_utc_without_probe(self, plugin_env) -> None:
        plugin, mock_irc, _ = plugin_env
        plugin.db.get_clock_offset.return_value = (None, time.time())

        assert plugin.clock.resolve(Identity("rdrake", "rdrake"), irc=mock_irc) == UTC_DEFAULT
        plugin.clock._probe.assert_not_called()

    def test_week_old_answer_is_reprobed(self, plugin_env) -> None:
        plugin, mock_irc, _ = plugin_env
        plugin.db.get_clock_offset.return_value = (3600, time.time() - 8 * 86400)
        plugin.clock._probe.return_value = timezone(timedelta(hours=-5))

        tz = plugin.clock.resolve(Identity("rdrake", "rdrake"), irc=mock_irc)

        assert tz.tz == timezone(timedelta(hours=-5))
        plugin.db.save_clock_offset.assert_called_once_with("rdrake", -5 * 3600)

    def test_stale_answer_still_used_without_irc(self, plugin_env) -> None:
        # A recurring reminder rescheduling itself cannot probe; last week's
        # offset beats UTC.
        plugin, _, _ = plugin_env
        plugin.db.get_clock_offset.return_value = (-4 * 3600, 0.0)

        tz = plugin.clock.resolve(Identity("rdrake", "rdrake"))

        assert tz == UserTz(tz=timezone(timedelta(hours=-4)), source=SOURCE_CTCP)

    def test_probe_result_is_saved_under_account(self, plugin_env) -> None:
        plugin, mock_irc, _ = plugin_env
        plugin.clock._probe.return_value = timezone(timedelta(hours=-4))

        plugin.clock.resolve(Identity("rd_phone", "rdrake"), irc=mock_irc)

        plugin.clock._probe.assert_called_once_with(mock_irc, "rd_phone")
        plugin.db.save_clock_offset.assert_called_once_with("rdrake", -4 * 3600)

    def test_silence_is_saved(self, plugin_env) -> None:
        plugin, mock_irc, _ = plugin_env

        plugin.clock.resolve(Identity("rdrake", "rdrake"), irc=mock_irc)

        plugin.db.save_clock_offset.assert_called_once_with("rdrake", None)


class TestCtcpTimeProbe:
    """The real probe, with a NOTICE delivered from another thread."""

    @pytest.fixture
    def plugin(self, plugin_env, monkeypatch: pytest.MonkeyPatch):
        plugin, mock_irc, _ = plugin_env
        monkeypatch.setattr("llm.client_clock.REPLY_TIMEOUT", 2.0)
        return plugin, mock_irc

    @staticmethod
    def _notice(mocker: MockerFixture, sender: str, text: str, target: str = "testbot"):
        msg = mocker.MagicMock()
        msg.command = "NOTICE"
        msg.nick = sender
        msg.prefix = f"{sender}!user@host"
        msg.args = (target, text)
        return msg

    def _answer_when_sent(self, plugin, mock_irc, notice) -> None:
        """Deliver ``notice`` through inFilter once the probe has gone out."""

        def on_queue(_msg):
            threading.Thread(target=plugin.inFilter, args=(mock_irc, notice)).start()

        mock_irc.queueMsg.side_effect = on_queue

    def test_reads_offset_from_reply(self, plugin, mocker: MockerFixture) -> None:
        plugin, mock_irc = plugin
        local = datetime.now(UTC).astimezone(timezone(timedelta(hours=-4)))
        reply = f"\x01TIME {local.strftime('%a %b %d %H:%M:%S %Y')}\x01"
        self._answer_when_sent(plugin, mock_irc, self._notice(mocker, "rdrake", reply))

        offset = ClientClock._probe(plugin.clock, mock_irc, "rdrake")

        assert offset == timezone(timedelta(hours=-4))
        sent = mock_irc.queueMsg.call_args.args[0]
        assert sent.command == "PRIVMSG"
        assert sent.args == ("rdrake", "\x01TIME\x01")
        assert plugin.clock._waiters == {}

    def test_other_notices_do_not_answer_the_probe(self, plugin, mocker: MockerFixture) -> None:
        """GIVEN the probed client sends an auto-away NOTICE before its TIME
        reply WHEN the probe waits THEN only the TIME reply is read."""
        plugin, mock_irc = plugin
        local = datetime.now(UTC).astimezone(timezone(timedelta(hours=-4)))
        away = self._notice(mocker, "rdrake", "I am away right now")
        reply = self._notice(
            mocker, "rdrake", f"\x01TIME {local.strftime('%a %b %d %H:%M:%S %Y')}\x01"
        )

        def on_queue(_msg):
            def deliver() -> None:
                plugin.inFilter(mock_irc, away)
                plugin.inFilter(mock_irc, reply)

            threading.Thread(target=deliver).start()

        mock_irc.queueMsg.side_effect = on_queue

        assert ClientClock._probe(plugin.clock, mock_irc, "rdrake") == timezone(timedelta(hours=-4))

    def test_silence_is_none(self, plugin, monkeypatch: pytest.MonkeyPatch) -> None:
        plugin, mock_irc = plugin
        monkeypatch.setattr("llm.client_clock.REPLY_TIMEOUT", 0.0)

        assert ClientClock._probe(plugin.clock, mock_irc, "rdrake") is None
        assert plugin.clock._waiters == {}

    def test_reply_from_another_nick_is_ignored(
        self, plugin, mocker: MockerFixture, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        plugin, mock_irc = plugin
        forged = self._notice(mocker, "mallory", "\x01TIME Sat, 26 Sep 2026 09:00:00 +1400\x01")
        self._answer_when_sent(plugin, mock_irc, forged)
        monkeypatch.setattr("llm.client_clock.REPLY_TIMEOUT", 0.3)

        assert ClientClock._probe(plugin.clock, mock_irc, "rdrake") is None

    def test_unsolicited_reply_is_ignored(self, plugin, mocker: MockerFixture) -> None:
        plugin, mock_irc = plugin

        plugin.inFilter(mock_irc, self._notice(mocker, "rdrake", "\x01TIME 12:00:00\x01"))

        assert plugin.clock._waiters == {}


class TestScheduleReminderUsesZone:
    def test_zone_reaches_the_parser(self, plugin_env, mocker: MockerFixture) -> None:
        plugin, mock_irc, mock_msg = plugin_env
        plugin.db.get_user_timezone.return_value = "America/Toronto"
        plugin.llm_service.parse_reminder.return_value = ReminderParseResult(
            action="schedule", seconds=3600, message="strike", confirmation="Set."
        )
        mocker.patch("llm.plugin.schedule.addEvent")

        plugin.reminders.schedule(
            mock_irc,
            mock_msg,
            Caller.from_row("testnick", "testnick", mock_msg.args[0]),
            "tomorrow morning strike",
        )

        kwargs = plugin.llm_service.parse_reminder.call_args.kwargs
        assert kwargs["user_tz"] == UserTz(tz=TORONTO, source=SOURCE_SET)

    def test_relative_time_does_not_probe(self, plugin_env, mocker: MockerFixture) -> None:
        plugin, mock_irc, mock_msg = plugin_env
        plugin.llm_service.parse_reminder.return_value = ReminderParseResult(
            action="schedule", seconds=3600, message="x", confirmation="Set."
        )
        mocker.patch("llm.plugin.schedule.addEvent")

        plugin.reminders.schedule(
            mock_irc,
            mock_msg,
            Caller.from_row("Rubin", "Rubin", mock_msg.args[0]),
            "remind d0nk when its going to rain",
        )

        plugin.clock._probe.assert_not_called()
        assert plugin.llm_service.parse_reminder.call_args.kwargs["user_tz"] == UTC_DEFAULT

    def test_relative_time_still_uses_stored_answer(
        self, plugin_env, mocker: MockerFixture
    ) -> None:
        plugin, mock_irc, mock_msg = plugin_env
        offset = timezone(timedelta(hours=-4))
        plugin.db.get_clock_offset.return_value = (-4 * 3600, time.time())
        plugin.llm_service.parse_reminder.return_value = ReminderParseResult(
            action="schedule", seconds=3600, message="x", confirmation="Set."
        )
        mocker.patch("llm.plugin.schedule.addEvent")

        plugin.reminders.schedule(
            mock_irc, mock_msg, Caller.from_row("Rubin", "Rubin", mock_msg.args[0]), "in 1 hour x"
        )

        assert plugin.llm_service.parse_reminder.call_args.kwargs["user_tz"].tz == offset

    def test_wall_clock_time_probes(self, plugin_env, mocker: MockerFixture) -> None:
        plugin, mock_irc, mock_msg = plugin_env
        plugin.llm_service.parse_reminder.return_value = ReminderParseResult(
            action="schedule", seconds=3600, message="x", confirmation="Set."
        )
        mocker.patch("llm.plugin.schedule.addEvent")

        plugin.reminders.schedule(
            mock_irc, mock_msg, Caller.from_row("Rubin", "Rubin", mock_msg.args[0]), "at 5pm x"
        )

        plugin.clock._probe.assert_called_once_with(mock_irc, "Rubin")


class TestNextRruleFireInZone:
    # 2026-09-26 05:00 in Toronto (EDT, UTC-4).
    NOW = datetime(2026, 9, 26, 9, 0, tzinfo=UTC).timestamp()

    def test_survives_dst_change(self) -> None:
        # 2026-11-01 is the fall-back; 9am local is 14:00 UTC after it.
        after = datetime(2026, 11, 1, 12, 0, tzinfo=UTC).timestamp()
        nxt = next_rrule_fire("FREQ=DAILY;BYHOUR=9;BYMINUTE=0", after, TORONTO)
        assert datetime.fromtimestamp(nxt, UTC) == datetime(2026, 11, 1, 14, 0, tzinfo=UTC)

    def test_default_is_utc(self) -> None:
        nxt = next_rrule_fire("FREQ=DAILY;BYHOUR=10;BYMINUTE=0", self.NOW)
        assert datetime.fromtimestamp(nxt, UTC) == datetime(2026, 9, 26, 10, 0, tzinfo=UTC)


class TestParseReminderPrompt:
    @pytest.fixture
    def service(self, mocker: MockerFixture):
        from llm.service import LLMService

        plugin = mocker.MagicMock()
        plugin.registryValue.side_effect = lambda key, *args: {
            "assistantModel": "xai/grok-4.3",
            "timeout": 30,
        }.get(key, "")
        mocker.patch("llm.service.log")
        return LLMService(plugin)

    def _system_prompt(self, service, mocker: MockerFixture, user_tz: UserTz) -> str:
        completion = mocker.patch("llm.service.provider.chat")
        completion.return_value = make_completion_response(
            json.dumps({"action": "clarify", "confirmation": "When?"})
        )
        service.parse_reminder("tomorrow morning strike", user_tz=user_tz)
        messages = completion.call_args.kwargs["messages"]
        return next(m["content"] for m in messages if m["role"] == "system")

    def test_local_time_and_zone_in_prompt(self, service, mocker: MockerFixture) -> None:
        prompt = self._system_prompt(service, mocker, UserTz(tz=TORONTO, source=SOURCE_SET))

        assert "America/Toronto (UTC-0" in prompt
        assert "user's local time" in prompt
        assert "set note to null" in prompt
        # A zone the user set needs no disclaimer (reminders.md): only the
        # client-clock and UTC fallbacks say which one was used.
        assert "the user set this zone themselves" in prompt
        assert "Assuming UTC" not in prompt
        assert "client's clock" not in prompt

    def test_ctcp_offset_asks_for_tz_in_note(self, service, mocker: MockerFixture) -> None:
        offset = UserTz(tz=timezone(timedelta(hours=-4)), source=SOURCE_CTCP)
        prompt = self._system_prompt(service, mocker, offset)

        assert "UTC-04:00" in prompt
        assert "client's clock" in prompt

    def test_unknown_zone_says_utc_and_points_at_tz(self, service, mocker: MockerFixture) -> None:
        assert UTC_DEFAULT.source == SOURCE_DEFAULT
        prompt = self._system_prompt(service, mocker, UTC_DEFAULT)

        assert "Assuming UTC; set your zone with @tz" in prompt


class TestAgendaRescheduleUsesOwnerZone:
    def test_rrule_next_fire_uses_owner_zone(self, plugin_env) -> None:
        """A recurring reminder's next fire is 9am in its owner's stored zone,
        resolved without probing (a chain rescheduling itself is not the user
        asking)."""
        plugin, _, _ = plugin_env
        plugin.db.get_user_timezone.return_value = "America/Toronto"
        row = make_reminder_row(
            event_name="llm_remind_x",
            nick="rd_phone",
            account="rdrake",
            fire_at=time.time() - 1,
            recurrence_rrule="FREQ=DAILY;BYHOUR=9;BYMINUTE=0",
        )
        put_reminder(plugin, row)
        plugin.db.load_due_scheduled_llm_tasks.return_value = []

        plugin.agenda.claim_due()
        plugin.agenda.finish(agenda.Kind.REMINDER, "llm_remind_x", fired_at=time.time())

        plugin.db.get_user_timezone.assert_called_once_with("rdrake")
        name, fire_at = plugin.db.update_reminder_fire_at.call_args.args
        local = datetime.fromtimestamp(fire_at, TORONTO)
        assert (name, local.hour, local.minute) == ("llm_remind_x", 9, 0)
        plugin.clock._probe.assert_not_called()


class TestScheduledTaskUsesZone:
    @pytest.fixture
    def service(self, mocker: MockerFixture):
        from llm.service import LLMService

        plugin = mocker.MagicMock()
        plugin.registryValue.side_effect = lambda key, *args: {}.get(key, "")
        plugin.db.count_scheduled_llm_tasks_for.return_value = 0
        mocker.patch("llm.service.log")
        return LLMService(plugin)

    def test_zone_reaches_the_parser(self, service, mocker: MockerFixture) -> None:
        zone = UserTz(tz=TORONTO, source=SOURCE_SET)
        parse = mocker.patch.object(
            service,
            "parse_reminder",
            return_value=ReminderParseResult(action="clarify", confirmation="When?"),
        )
        msg = mocker.MagicMock()
        msg.tagged.return_value = None

        host = service.plugin
        host.llm_service = service
        ScheduledTasks(host).schedule(
            irc=mocker.MagicMock(),
            msg=msg,
            creator_nick="rdrake",
            account="rdrake",
            channel="#t",
            when_natural="every weekday at 9am",
            prompt="check the build",
            user_tz=zone,
        )

        assert parse.call_args.kwargs["user_tz"] == zone


class TestOwnerTz:
    def test_uses_stored_zone_without_probing(self, plugin_env) -> None:
        plugin, _, _ = plugin_env
        plugin.db.get_user_timezone.return_value = "America/Toronto"

        assert plugin.clock.owner_zone("rd_phone", "rdrake") == TORONTO
        plugin.db.get_user_timezone.assert_called_once_with("rdrake")
        plugin.clock._probe.assert_not_called()


class TestScheduleFnProbing:
    def _fns(self, plugin, mocker: MockerFixture, *, from_fire: bool):
        return plugin.reminders.tool_callbacks(
            caller=Caller(Identity("rdrake", "rdrake"), "#t"),
            irc=mocker.MagicMock(),
            msg=mocker.MagicMock(),
            pass_irc_msg_to_callbacks=not from_fire,
        )

    def test_user_request_may_probe(self, plugin_env, mocker: MockerFixture) -> None:
        plugin, _, _ = plugin_env
        self._fns(plugin, mocker, from_fire=False)["schedule_llm_task_fn"](
            when_natural="at 9am", prompt="x"
        )
        plugin.clock._probe.assert_called_once()

    def test_action_fire_does_not_probe(self, plugin_env, mocker: MockerFixture) -> None:
        plugin, _, _ = plugin_env
        self._fns(plugin, mocker, from_fire=True)["schedule_llm_task_fn"](
            when_natural="at 9am", prompt="x"
        )
        plugin.clock._probe.assert_not_called()

    def test_relative_time_does_not_probe(self, plugin_env, mocker: MockerFixture) -> None:
        plugin, _, _ = plugin_env
        self._fns(plugin, mocker, from_fire=False)["schedule_llm_task_fn"](
            when_natural="in 2 hours", prompt="check the build"
        )
        plugin.clock._probe.assert_not_called()
