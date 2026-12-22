"""What the bot does on connecting: the notice to its owner, and loading Rejoin."""

from __future__ import annotations

import re
from types import SimpleNamespace
from typing import TYPE_CHECKING

import pytest
from llm.startup import StartupNotice, build_info, ensure_rejoin_loaded

if TYPE_CHECKING:
    from unittest.mock import MagicMock

    from pytest_mock import MockerFixture


class TestStartupNotice:
    """One PM to the owner per connection, once the channels are joined."""

    @pytest.fixture
    def timers(self, mocker: MockerFixture) -> list:
        """What was handed to the scheduler, so a test can let the time pass."""
        waiting: list = []
        mocker.patch(
            "supybot.schedule.addEvent", side_effect=lambda f, _at, name=None: waiting.append(f)
        )
        return waiting

    @pytest.fixture
    def owners(self, mocker: MockerFixture) -> list:
        """The owner accounts, in the order the user database holds them."""
        names = ["rdrake"]
        users = mocker.patch("llm.startup.ircdb").users.users
        users.values.side_effect = lambda: [
            SimpleNamespace(name=name, capabilities=["owner"]) for name in names
        ]
        return names

    @pytest.fixture
    def irc(self, mocker: MockerFixture) -> MagicMock:
        irc = mocker.MagicMock()
        irc.nick = "vibebot"
        irc.state.channels = {"#one": None, "#two": None}
        irc.state.capabilities_ack = set()
        return irc

    @pytest.fixture
    def notice(self, mocker: MockerFixture, timers: list, owners: list) -> StartupNotice:
        return StartupNotice(mocker.MagicMock())

    @staticmethod
    def _sent_to(irc: MagicMock) -> list[str]:
        return [call.args[0].args[0] for call in irc.queueMsg.call_args_list]

    def test_it_waits_for_every_channel_then_goes_once(self, notice, irc, timers) -> None:
        notice.on_connected(irc)
        notice.on_join(irc, "vibebot", "#one")
        notice.on_join(irc, "vibebot", "#two")
        timers[0]()
        notice.on_joined(irc, "#one")
        assert self._sent_to(irc) == []

        notice.on_joined(irc, "#two")
        notice.on_joined(irc, "#two")
        assert self._sent_to(irc) == ["rdrake"]
        assert re.fullmatch(
            r"VibeBot started \| 2 channels \| \d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2} UTC",
            irc.queueMsg.call_args.args[0].args[1],
        )

    def test_someone_else_joining_is_not_waited_for(self, notice, irc, timers) -> None:
        notice.on_connected(irc)
        notice.on_join(irc, "alice", "#one")
        timers[0]()
        assert self._sent_to(irc) == ["rdrake"]

    def test_a_join_without_a_who_is_not_waited_for(self, notice, irc, timers) -> None:
        """No WHO is sent, so its end never comes and waiting would be for ever."""
        irc.state.capabilities_ack = {"account-tag", "extended-join"}
        notice.on_connected(irc)
        notice.on_join(irc, "vibebot", "#one")
        timers[0]()
        assert self._sent_to(irc) == ["rdrake"]

    def test_a_reconnect_starts_afresh(self, notice, irc, timers) -> None:
        notice.on_connected(irc)
        timers[0]()
        notice.on_join(irc, "vibebot", "#one")

        notice.on_connected(irc)
        timers[1]()
        assert self._sent_to(irc) == ["rdrake", "rdrake"]

    def test_an_owner_named_like_the_bot_is_passed_over(self, notice, irc, timers, owners) -> None:
        """That would be a PM to itself, which came back as a request."""
        owners[:] = ["VibeBot", "rdrake"]
        notice.on_connected(irc)
        timers[0]()
        assert self._sent_to(irc) == ["rdrake"]

    @pytest.mark.parametrize("names", [[], ["VibeBot"]])
    def test_nobody_to_tell(self, notice, irc, timers, owners, names) -> None:
        owners[:] = names
        notice.on_connected(irc)
        timers[0]()
        assert self._sent_to(irc) == []


class TestRejoinAutoload:
    """The bot may now trigger ChanServ, so its Rejoin companion must be running.

    On connect the LLM plugin loads Rejoin when bot.conf has never mentioned
    it, and leaves it alone when it is loaded or was switched off.
    """

    @pytest.fixture
    def edges(self, mocker: MockerFixture):
        import supybot.conf as conf
        import supybot.registry as registry

        log = mocker.MagicMock()
        irc = mocker.MagicMock()
        irc.getCallback = mocker.MagicMock(return_value=None)
        load_module = mocker.patch("supybot.plugin.loadPluginModule", return_value="rejoin-module")
        load_class = mocker.patch("supybot.plugin.loadPluginClass")
        register = mocker.patch.object(conf, "registerPlugin")
        mocker.patch.dict(registry._cache, {}, clear=False)
        registry._cache.pop("supybot.plugins.Rejoin", None)
        children = conf.supybot.plugins._children
        saved = children.pop("Rejoin", None)
        yield log, irc, load_module, load_class, register
        if saved is not None:
            children["Rejoin"] = saved

    def test_a_bot_conf_without_rejoin_gets_it_loaded_and_recorded(self, edges) -> None:
        log, irc, load_module, load_class, register = edges
        ensure_rejoin_loaded(irc, log)
        load_module.assert_called_once_with("Rejoin")
        load_class.assert_called_once_with(irc, "rejoin-module")
        register.assert_called_once_with("Rejoin", True)

    def test_a_loaded_rejoin_is_not_loaded_again(self, edges) -> None:
        log, irc, load_module, load_class, register = edges
        irc.getCallback.return_value = object()
        ensure_rejoin_loaded(irc, log)
        load_class.assert_not_called()

    def test_rejoin_switched_off_in_bot_conf_stays_off(self, edges) -> None:
        import supybot.registry as registry

        log, irc, load_module, load_class, register = edges
        registry._cache["supybot.plugins.Rejoin"] = "False"
        ensure_rejoin_loaded(irc, log)
        load_class.assert_not_called()

    def test_rejoin_unloaded_while_running_stays_unloaded(self, edges) -> None:
        import supybot.conf as conf
        import supybot.registry as reg

        log, irc, load_module, load_class, register = edges
        conf.supybot.plugins._children["Rejoin"] = reg.Boolean(False, "test")
        ensure_rejoin_loaded(irc, log)
        load_class.assert_not_called()

    def test_a_failed_load_is_logged_and_not_recorded(self, edges) -> None:
        log, irc, load_module, load_class, register = edges
        load_class.side_effect = ImportError("boom")
        ensure_rejoin_loaded(irc, log)
        register.assert_not_called()
        log.exception.assert_called_once()

    def test_connecting_runs_the_check(self, plugin_env, edges, mocker: MockerFixture) -> None:
        plugin, irc, _msg = plugin_env
        load_class = edges[3]
        irc.getCallback = mocker.MagicMock(return_value=None)
        plugin.do376(irc, mocker.MagicMock())
        load_class.assert_called_once_with(irc, "rejoin-module")


def test_the_build_info_does_without_git(mocker: MockerFixture) -> None:
    mocker.patch("subprocess.check_output", side_effect=FileNotFoundError("git"))
    assert re.fullmatch(r"v[^ ()]+", build_info())
