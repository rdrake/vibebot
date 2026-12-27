"""Rate limits: the sliding window, the tiers, and what is kept in memory."""

from __future__ import annotations

import threading

import pytest
from llm.rate_limits import RateLimits, tier_of
from llm.unattended import UnattendedTurns

NOW = 1000.0


@pytest.fixture
def limits(mocker) -> RateLimits:
    settings = {
        "askRateLimitCount": 15,
        "askRateLimitWindow": 60,
        "drawRateLimitCount": 3,
        "drawRateLimitWindow": 60,
        "drawUnregRateLimitCount": 1,
        "drawUnregRateLimitWindow": 600,
        "drawTrustedRateLimitCount": 0,
        "drawTrustedRateLimitWindow": 60,
    }
    host = mocker.MagicMock()
    host.registryValue.side_effect = settings.__getitem__
    return RateLimits(host)


def draw(limits: RateLimits, *seconds_ago: float, who: str = "alice", tier: str = "registered"):
    return [limits.use("draw", who, tier, now=NOW - ago) for ago in seconds_ago]


class TestTheWindow:
    def test_the_count_is_how_many_are_allowed(self, limits) -> None:
        """GIVEN a limit of 3 a minute WHEN four come in THEN the fourth is refused."""
        assert draw(limits, 30, 20, 10, 0) == [True, True, True, False]

    def test_uses_older_than_the_window_do_not_count(self, limits) -> None:
        draw(limits, 200, 199, 198)
        assert not limits.is_over("draw", "alice", "registered", now=NOW)

    def test_a_use_leaves_the_window_exactly_when_it_ends(self, limits) -> None:
        draw(limits, 60, 10, 5)
        assert limits.is_over("draw", "alice", "registered", now=NOW - 1)
        assert not limits.is_over("draw", "alice", "registered", now=NOW)

    def test_a_refused_try_counts_too(self, limits) -> None:
        """Hammering a command does not get it back sooner."""
        draw(limits, 59, 58, 57, 1)
        assert draw(limits, 0) == [False]
        # The first three are gone by now; the two refused tries are not.
        assert limits.use("draw", "alice", "registered", now=NOW + 10)
        assert not limits.use("draw", "alice", "registered", now=NOW + 11)

    def test_each_command_and_person_has_their_own(self, limits) -> None:
        draw(limits, 3, 2, 1)
        assert limits.is_over("draw", "alice", "registered", now=NOW)
        assert not limits.is_over("ask", "alice", "registered", now=NOW)
        assert not limits.is_over("draw", "bob", "registered", now=NOW)

    def test_a_refusal_is_logged_with_its_numbers(self, limits) -> None:
        draw(limits, 3, 2, 1, 0)
        assert limits._host.log.info.call_args.args[1:] == (
            "draw",
            "alice",
            "registered",
            4,
            3,
            60,
        )


class TestAsking:
    def test_is_over_never_spends_a_use(self, limits) -> None:
        for _ in range(10):
            assert not limits.is_over("draw", "alice", "registered", now=NOW)
        assert draw(limits, 0, 0, 0) == [True, True, True]

    @pytest.mark.parametrize(
        ("account", "refused"),
        [("alice", False), (None, True)],
        ids=["registered", "unregistered"],
    )
    def test_an_unattended_turn_asks_as_its_owner(self, mocker, account, refused) -> None:
        """Reminder actions and scheduled tasks go by the owner's @ask limit,
        and by the unregistered one for an owner with no account."""
        host = mocker.MagicMock()
        host.registryValue.side_effect = lambda name: 1 if "Unreg" in name else 60
        host.rate_limits = RateLimits(host)
        # A logged-out nick's uses count under "!nick" (Identity.key).
        host.rate_limits.use("ask", "!alice", "unregistered", now=NOW)
        host.rate_limits.use("ask", "alice", "registered", now=NOW)

        turns = UnattendedTurns(host)

        assert turns.rate_limited(account=account, nick="alice", now=NOW) is refused


class TestNoLimit:
    def test_a_count_of_zero_never_refuses_and_keeps_nothing(self, limits) -> None:
        """Nothing would ever prune what a tier with no limit left behind."""
        assert all(draw(limits, *range(50), tier="trusted"))
        assert not limits._uses

    def test_uses_from_before_the_limit_was_lifted_are_dropped(self, limits) -> None:
        draw(limits, 3, 2, 1)
        assert draw(limits, 0, tier="trusted") == [True]
        assert not limits._uses


class TestTiers:
    def test_each_tier_has_its_own_settings(self, limits) -> None:
        assert limits.limit("draw", "registered") == (3, 60)
        assert limits.limit("draw", "unregistered") == (1, 600)
        assert limits.limit("draw", "trusted") == (0, 60)

    @pytest.mark.parametrize(
        ("capabilities", "account", "expected"),
        [
            ({"owner", "admin", "trusted"}, None, "owner"),
            ({"admin", "trusted"}, None, "admin"),
            ({"trusted"}, None, "trusted"),
            (set(), "some_account", "registered"),
            (set(), None, "unregistered"),
        ],
    )
    def test_the_most_privileged_match_wins(self, mocker, capabilities, account, expected) -> None:
        mocker.patch(
            "llm.rate_limits.ircdb.checkCapability",
            side_effect=lambda _prefix, capability: capability in capabilities,
        )
        assert tier_of("nick!user@host", account) == expected


def test_concurrent_uses_are_all_counted(limits) -> None:
    """Commands run in threads: two at once must not both take the last use."""
    start = threading.Barrier(8)
    allowed: list[bool] = []

    def worker() -> None:
        start.wait(5)
        for _ in range(50):
            allowed.append(limits.use("ask", "alice", "registered", now=NOW))

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(10)
    assert sum(allowed) == 15
    assert len(allowed) == 400
