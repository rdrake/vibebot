"""Tests for the Rejoin plugin.

The scenarios are the outcomes of X3 ChanServ's ``roulette``/``shoot`` and
``spin`` toys, as the bot sees them on the wire: a KICK, a ban then a KICK,
a PART it did not send, and the numerics a refused JOIN brings back.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

import pytest
import supybot.conf as conf
import supybot.ircmsgs as ircmsgs
from rejoin.plugin import RETRY_DELAYS, Rejoin

NETWORK = "rejointest"
BOT = "vibebot"
CHANSERV = "ChanServ"


class FakeState:
    def __init__(self, channels: list[str]) -> None:
        self.channels = {c: object() for c in channels}


class FakeChannelPlugin:
    def __init__(self, always_rejoin: bool) -> None:
        self.always_rejoin = always_rejoin

    def registryValue(self, name, channel=None, network=None):  # noqa: N802
        assert name == "alwaysRejoin"
        return self.always_rejoin


class FakeIrc:
    """The edges of the Irc object the plugin touches: state, the send queue, callbacks."""

    def __init__(self, joined: list[str], channel_plugin: Any = None) -> None:
        self.nick = BOT
        self.network = NETWORK
        self.state = FakeState(joined)
        self.sent: list[ircmsgs.IrcMsg] = []
        self._channel_plugin = channel_plugin

    def queueMsg(self, msg: ircmsgs.IrcMsg) -> None:  # noqa: N802
        self.sent.append(msg)

    def getCallback(self, name: str) -> Any:  # noqa: N802
        assert name == "Channel"
        return self._channel_plugin

    def lines(self) -> list[str]:
        """Each sent message as command and arguments, without wire quoting."""
        out = []
        for m in self.sent:
            *head, last = m.args
            out.append(" ".join([m.command, *head, f":{last}" if m.command == "PRIVMSG" else last]))
        return out


class FakeRejoin(Rejoin):
    """Rejoin with a fake clock and scheduler and stubbed registry values."""

    def __init__(self, **values: Any) -> None:  # noqa: D107
        self._attempts = {}
        self.log = logging.getLogger("rejoin.test")
        self.values = {"enabled": True, "askChanServ": True, "chanServ": CHANSERV, **values}
        self.disabled: set[str] = set()
        self.now = 1000.0
        self.events: dict[str, tuple[float, Callable[[], None]]] = {}

    def registryValue(self, name, channel=None, network=None, *, value=True):  # noqa: N802
        assert network == NETWORK
        if name == "enabled" and channel in self.disabled:
            return False
        return self.values[name]

    def _now(self) -> float:
        return self.now

    def _add_event(self, f, when, name):
        assert name not in self.events, "an event was scheduled over a live one"
        self.events[name] = (when, f)

    def _remove_event(self, name):
        self.events.pop(name, None)

    def advance(self, seconds: float) -> None:
        """Move the clock and run every event that has come due."""
        self.now += seconds
        for name, (when, f) in sorted(self.events.items(), key=lambda kv: kv[1][0]):
            if when <= self.now:
                del self.events[name]
                f()


@pytest.fixture(autouse=True)
def configured_channels():
    """The bot's join list on the test network: #main, #keyed (key s3cret), #other."""
    group = conf.registerNetwork(NETWORK)
    group.channels.setValue(["#main", "#keyed", "#other"])
    group.channels.key.get("#keyed").setValue("s3cret")
    yield
    group.channels.setValue([])


def kick(channel: str, nick: str = BOT) -> ircmsgs.IrcMsg:
    return ircmsgs.IrcMsg(
        prefix=f"{CHANSERV}!X3@services",
        command="KICK",
        args=(channel, nick, "Reward for spinning the wheel of misfortune!"),
    )


def part(channels: str, nick: str = BOT) -> ircmsgs.IrcMsg:
    return ircmsgs.IrcMsg(prefix=f"{nick}!bot@host", command="PART", args=(channels,))


def join(channels: str, nick: str = BOT) -> ircmsgs.IrcMsg:
    return ircmsgs.IrcMsg(prefix=f"{nick}!bot@host", command="JOIN", args=(channels,))


def refusal(numeric: str, channel: str) -> ircmsgs.IrcMsg:
    return ircmsgs.IrcMsg(
        prefix="irc.server", command=numeric, args=(BOT, channel, "Cannot join channel")
    )


def invite(channel: str, by: str = CHANSERV) -> ircmsgs.IrcMsg:
    return ircmsgs.IrcMsg(prefix=f"{by}!X3@services", command="INVITE", args=(BOT, channel))


# -- kicks (kickall) ----------------------------------------------------------


def test_a_kick_from_a_configured_channel_is_rejoined_at_once():
    plugin, irc = FakeRejoin(), FakeIrc(["#other"])
    plugin.doKick(irc, kick("#main"))
    assert irc.lines() == ["JOIN #main"]


def test_the_rejoin_after_a_kick_carries_the_channel_key():
    plugin, irc = FakeRejoin(), FakeIrc([])
    plugin.doKick(irc, kick("#keyed"))
    assert irc.lines() == ["JOIN #keyed s3cret"]


def test_a_kick_of_someone_else_sends_nothing():
    plugin, irc = FakeRejoin(), FakeIrc(["#main"])
    plugin.doKick(irc, kick("#main", nick="someone"))
    assert irc.sent == []


def test_a_kick_from_a_channel_not_in_the_join_list_is_not_rejoined():
    plugin, irc = FakeRejoin(), FakeIrc([])
    plugin.doKick(irc, kick("#720"))
    assert irc.sent == []


def test_a_kick_from_a_channel_with_rejoin_disabled_is_not_rejoined():
    plugin, irc = FakeRejoin(), FakeIrc([])
    plugin.disabled.add("#main")
    plugin.doKick(irc, kick("#main"))
    assert irc.sent == []


def test_a_kick_the_channel_plugin_already_rejoins_is_not_joined_twice():
    plugin, irc = FakeRejoin(), FakeIrc([], channel_plugin=FakeChannelPlugin(True))
    plugin.doKick(irc, kick("#main"))
    assert irc.sent == []


def test_a_kick_is_rejoined_when_the_channel_plugin_has_always_rejoin_off():
    plugin, irc = FakeRejoin(), FakeIrc([], channel_plugin=FakeChannelPlugin(False))
    plugin.doKick(irc, kick("#main"))
    assert irc.lines() == ["JOIN #main"]


# -- forced parts (partall, randjoin) ------------------------------------------


def test_a_part_the_bot_did_not_ask_for_is_rejoined():
    plugin, irc = FakeRejoin(), FakeIrc([])
    plugin.doPart(irc, part("#main,#720,#other"))
    assert irc.lines() == ["JOIN #main", "JOIN #other"]


def test_a_part_by_someone_else_sends_nothing():
    plugin, irc = FakeRejoin(), FakeIrc(["#main"])
    plugin.doPart(irc, part("#main", nick="someone"))
    assert irc.sent == []


# -- refused joins (kickbanall) -------------------------------------------------


def test_a_ban_asks_chanserv_to_unban_and_invite():
    plugin, irc = FakeRejoin(), FakeIrc([])
    plugin.do474(irc, refusal("474", "#main"))
    assert irc.lines() == [
        f"PRIVMSG {CHANSERV} :UNBANME #main",
        f"PRIVMSG {CHANSERV} :INVITEME #main",
    ]


@pytest.mark.parametrize("numeric", ["471", "473", "475"])
def test_a_refusal_other_than_a_ban_asks_only_for_an_invite(numeric):
    plugin, irc = FakeRejoin(), FakeIrc([])
    getattr(plugin, f"do{numeric}")(irc, refusal(numeric, "#main"))
    assert irc.lines() == [f"PRIVMSG {CHANSERV} :INVITEME #main"]


def test_chanserv_is_not_asked_when_ask_chanserv_is_off():
    plugin, irc = FakeRejoin(askChanServ=False), FakeIrc([])
    plugin.do474(irc, refusal("474", "#main"))
    assert irc.sent == []
    assert len(plugin.events) == 1  # the retry still runs


def test_chanserv_is_not_asked_when_its_nick_is_blank():
    plugin, irc = FakeRejoin(chanServ=""), FakeIrc([])
    plugin.do474(irc, refusal("474", "#main"))
    assert irc.sent == []


def test_the_unban_request_goes_to_the_configured_chanserv_nick():
    plugin, irc = FakeRejoin(chanServ="X3"), FakeIrc([])
    plugin.do474(irc, refusal("474", "#main"))
    assert irc.lines()[0] == "PRIVMSG X3 :UNBANME #main"


def test_a_refused_join_is_retried_after_the_first_delay():
    plugin, irc = FakeRejoin(), FakeIrc([])
    plugin.do474(irc, refusal("474", "#main"))
    irc.sent.clear()
    plugin.advance(RETRY_DELAYS[0] - 1)
    assert irc.sent == []
    plugin.advance(1)
    assert irc.lines() == ["JOIN #main"]


def test_retries_back_off_then_give_up():
    plugin, irc = FakeRejoin(), FakeIrc([])
    waits = []
    for _ in RETRY_DELAYS:
        plugin.do474(irc, refusal("474", "#main"))
        ((when, _f),) = plugin.events.values()
        waits.append(when - plugin.now)
        plugin.advance(when - plugin.now)
    assert waits == list(RETRY_DELAYS)

    irc.sent.clear()
    plugin.do474(irc, refusal("474", "#main"))
    assert irc.sent == []
    assert plugin.events == {}


def test_a_retry_does_not_join_a_channel_the_bot_got_back_into_meanwhile():
    plugin, irc = FakeRejoin(), FakeIrc([])
    plugin.do474(irc, refusal("474", "#main"))
    irc.state.channels["#main"] = object()
    irc.sent.clear()
    plugin.advance(RETRY_DELAYS[0])
    assert irc.sent == []


def test_a_retry_does_not_join_a_channel_dropped_from_the_join_list_meanwhile():
    plugin, irc = FakeRejoin(), FakeIrc([])
    plugin.do474(irc, refusal("474", "#main"))
    conf.supybot.networks.get(NETWORK).channels().remove("#main")
    irc.sent.clear()
    plugin.advance(RETRY_DELAYS[0])
    assert irc.sent == []


def test_a_refusal_for_a_channel_not_in_the_join_list_is_ignored():
    plugin, irc = FakeRejoin(), FakeIrc([])
    plugin.do474(irc, refusal("474", "#720"))
    assert irc.sent == []
    assert plugin.events == {}


def test_a_refusal_for_a_channel_the_bot_is_in_is_ignored():
    plugin, irc = FakeRejoin(), FakeIrc(["#main"])
    plugin.do474(irc, refusal("474", "#main"))
    assert irc.sent == []
    assert plugin.events == {}


def test_joining_ends_the_recovery_and_its_retry():
    plugin, irc = FakeRejoin(), FakeIrc([])
    plugin.do474(irc, refusal("474", "#main"))
    plugin.doJoin(irc, join("#main"))
    assert plugin.events == {}
    # A later ban starts again from the first delay.
    plugin.do474(irc, refusal("474", "#main"))
    ((when, _f),) = plugin.events.values()
    assert when - plugin.now == RETRY_DELAYS[0]


def test_someone_else_joining_leaves_the_recovery_running():
    plugin, irc = FakeRejoin(), FakeIrc([])
    plugin.do474(irc, refusal("474", "#main"))
    plugin.doJoin(irc, join("#main", nick="someone"))
    assert len(plugin.events) == 1


def test_a_new_kick_restarts_the_backoff():
    plugin, irc = FakeRejoin(), FakeIrc([])
    plugin.do474(irc, refusal("474", "#main"))
    plugin.do474(irc, refusal("474", "#main"))
    plugin.doKick(irc, kick("#main"))
    assert plugin.events == {}
    plugin.do474(irc, refusal("474", "#main"))
    ((when, _f),) = plugin.events.values()
    assert when - plugin.now == RETRY_DELAYS[0]


# -- invites --------------------------------------------------------------------


def test_an_invite_to_a_missing_configured_channel_is_taken():
    plugin, irc = FakeRejoin(), FakeIrc([])
    plugin.doInvite(irc, invite("#keyed"))
    assert irc.lines() == ["JOIN #keyed s3cret"]


def test_an_invite_to_a_channel_not_in_the_join_list_is_not_taken():
    plugin, irc = FakeRejoin(), FakeIrc([])
    plugin.doInvite(irc, invite("#elsewhere", by="someone"))
    assert irc.sent == []


def test_an_invite_to_a_channel_the_bot_is_in_is_not_taken():
    plugin, irc = FakeRejoin(), FakeIrc(["#main"])
    plugin.doInvite(irc, invite("#main"))
    assert irc.sent == []


# -- the rejoin command ---------------------------------------------------------


def test_rejoin_joins_every_missing_configured_channel():
    plugin, irc = FakeRejoin(), FakeIrc(["#other", "#720"])
    assert plugin._rejoin_all(irc) == "Rejoining #keyed, #main."
    assert irc.lines() == ["JOIN #keyed s3cret", "JOIN #main"]


def test_rejoin_skips_channels_with_rejoin_disabled():
    plugin, irc = FakeRejoin(), FakeIrc([])
    plugin.disabled.add("#main")
    assert plugin._rejoin_all(irc) == "Rejoining #keyed, #other."


def test_rejoin_says_so_when_nothing_is_missing():
    plugin, irc = FakeRejoin(), FakeIrc(["#main", "#keyed", "#other"])
    assert plugin._rejoin_all(irc) == "I'm already in all my channels."
    assert irc.sent == []


def test_rejoin_restarts_a_recovery_that_gave_up():
    plugin, irc = FakeRejoin(), FakeIrc([])
    for _ in range(len(RETRY_DELAYS) + 1):
        plugin.do474(irc, refusal("474", "#main"))
        plugin.events.clear()
    plugin._rejoin_all(irc)
    irc.sent.clear()
    plugin.do474(irc, refusal("474", "#main"))
    assert irc.lines()[0] == f"PRIVMSG {CHANSERV} :UNBANME #main"
    ((when, _f),) = plugin.events.values()
    assert when - plugin.now == RETRY_DELAYS[0]


def test_reset_cancels_every_pending_retry():
    plugin, irc = FakeRejoin(), FakeIrc([])
    plugin.do474(irc, refusal("474", "#main"))
    plugin.do473(irc, refusal("473", "#other"))
    plugin.reset()
    assert plugin.events == {}
    assert plugin._attempts == {}


# -- the seams the fakes replace ------------------------------------------------


def test_the_real_scheduler_seams_add_and_cancel_an_event():
    import supybot.schedule as schedule

    plugin = FakeRejoin()
    name = "Rejoin.retry.seam-test"
    Rejoin._add_event(plugin, lambda: None, Rejoin._now(plugin) + 3600, name)
    assert name in schedule.schedule.events
    Rejoin._remove_event(plugin, name)
    assert name not in schedule.schedule.events
    Rejoin._remove_event(plugin, name)  # removing a gone event is not an error
