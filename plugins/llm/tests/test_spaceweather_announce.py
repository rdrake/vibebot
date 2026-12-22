"""The storm announcer: G3+ watches and sustained-Bz storm conditions.

Drives a real ``StormAnnouncer`` on a stubbed host (``Storms``).
Alerts, cloud cover and geocoding are stubbed; the solar wind is real
``Sample`` series fed through the real ``advance_episode``. No network.
"""

from __future__ import annotations

import json
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import pytest
from llm import aurora, spaceweather
from llm.spaceweather import Episode, Place, Sample

FIXTURES = Path(__file__).parent / "fixtures" / "spaceweather"
NOW = datetime(2026, 10, 11, 12, 0, tzinfo=UTC)
OTTAWA = Place("Ottawa, Ontario", 45.42, -75.70, "America/Toronto")
HOBART = Place("Hobart, Tasmania", -42.88, 147.33, "Australia/Hobart")


def _series(end: datetime, bz: float, *, minutes: int = 200, speed: float = 620.0):
    return [
        Sample(ts=end - timedelta(minutes=i), bz=bz, bt=abs(bz), speed=speed)
        for i in range(minutes - 1, -1, -1)
    ]


def _watch(serial: int, issue: str, days: str) -> dict:
    return {
        "product_id": "A30F",
        "message": (
            f"Space Weather Message Code: WATA30\r\nSerial Number: {serial}\r\n"
            f"Issue Time: {issue} UTC\r\n\r\nWATCH: Geomagnetic Storm Category G3 Predicted\n"
            f"Highest Storm Level Predicted by Day:\n{days}\n"
            "THIS SUPERSEDES ANY/ALL PRIOR WATCHES IN EFFECT\nComment: \r\n"
        ),
    }


G3_OCT12 = _watch(10, "2026 Oct 11 0600", "Oct 12:  G3 (Strong)   Oct 13:  G3 (Strong)   ")


NIGHT = datetime(2026, 10, 12, 1, 0, tzinfo=UTC)  # 21:00 EDT, dark in Ottawa
TORONTO = Place("Toronto, Ontario", 43.70, -79.42, "America/Toronto")


def _clouds_on(day: str) -> str:
    return f" Clouds night of {day}: Ottawa 40%."


class Storms:
    """A real ``StormAnnouncer`` with its host, geocoder and wind stubbed.

    - ``places``: label -> Place, None (no match) or an exception to raise
    - ``samples``: list of Samples, or an exception to raise
    - ``alerts``: what NOAA's alerts feed returns, or an exception to raise
    - ``queue_ok``: channel -> bool, what ``Delivery.queue`` returns
    - ``sent``: (channel, line) for every queued line
    """

    def __init__(self, mocker) -> None:
        self.channels = {"#a"}
        self.registry = {"auroraAnnounce": True, "auroraAnnouncePlaces": ["Ottawa"]}
        self.places = {"Ottawa": OTTAWA}
        self.samples = _series(NOW, 2.0)
        self.alerts = []
        self.queue_ok: dict[str, bool] = {}
        self.sent: list[tuple[str, str]] = []

        self.host = mocker.MagicMock()
        self.host.registryValue = lambda key, _channel=None: self.registry[key]
        mocker.patch("llm.delivery.joined_channels", side_effect=lambda: set(self.channels))
        self.irc_for_channel = mocker.patch("llm.delivery.irc_for_channel")
        self.host._llm_executor.closing = False
        self.host.delivery.queue = self._queue
        self.log = self.host.log

        self.feeds = aurora.Feeds()
        self.feeds.place = lambda label: self._get(self.places.get(label))
        self.feeds.samples = lambda _now: self._get(self.samples)
        self.announcer = aurora.StormAnnouncer(self.host, self.feeds)

    @staticmethod
    def _get(value):
        if isinstance(value, BaseException):
            raise value
        return value

    def _queue(self, _irc, msg) -> bool:
        ok = self.queue_ok.get(msg.args[0], True)
        if ok:
            self.sent.append(tuple(msg.args))
        return ok

    @property
    def state(self):
        return self.announcer.state


@pytest.fixture
def sw(mocker):
    """The announcer with #a watching Ottawa, quiet wind, no watches."""
    p = Storms(mocker)

    def fetch(url, **_kw):
        assert url.endswith(spaceweather.ALERTS_PATH)
        return p._get(p.alerts)

    p.fetch = mocker.patch("llm.spaceweather.fetch_json", side_effect=fetch)
    june = datetime(2026, 6, 1, tzinfo=UTC)  # through December: the polar tests
    p.series = mocker.patch(
        "llm.spaceweather.cloud_series",
        return_value=[(june + timedelta(hours=h), 40) for h in range(214 * 24)],
    )
    p.clouds = mocker.spy(spaceweather, "hours_within")
    return p


def _pass(p, now: datetime, *, alerts=None, wind=None) -> list:
    """Run one pass at ``now``; return the lines it sent."""
    if alerts is not None:
        p.alerts = alerts
    if wind is not None:
        p.samples = _series(now, wind)
    before = len(p.sent)
    p.announcer.announce(now)
    return p.sent[before:]


# --- seeding ------------------------------------------------------------------


def test_cold_start_seeds_watches_silently(sw) -> None:
    assert _pass(sw, NOW, alerts=[G3_OCT12]) == []
    assert sw.state.watches_seeded
    assert sw.state.announced_levels["#a"] == {date(2026, 10, 12): 3, date(2026, 10, 13): 3}
    assert _pass(sw, NOW + timedelta(minutes=5)) == []


def test_cold_start_mid_episode_silent(sw) -> None:
    assert _pass(sw, NIGHT, wind=-14.0) == []
    state = sw.state
    assert state.episode is not None
    assert state.episode_acked == {"#a": state.episode.start}
    assert _pass(sw, NIGHT + timedelta(minutes=5), wind=-14.0) == []


def test_feeds_seed_independently(sw) -> None:
    assert _pass(sw, NOW, alerts=spaceweather.FetchError("down")) == []
    assert sw.state.episode_seeded
    assert not sw.state.watches_seeded
    assert _pass(sw, NOW + timedelta(minutes=5), alerts=[G3_OCT12]) == []
    assert sw.state.watches_seeded
    assert _pass(sw, NOW + timedelta(minutes=10)) == []


def test_new_channel_seeded_silently_for_watches(sw) -> None:
    _pass(sw, NOW)
    sw.channels = {"#a", "#b"}
    sent = _pass(sw, NOW + timedelta(minutes=5), alerts=[G3_OCT12])
    assert [ch for ch, _ in sent] == ["#a"]  # #b arrived with the watch already out


# --- watches ------------------------------------------------------------------


def test_watch_announced_once(sw) -> None:
    _pass(sw, NOW)
    sent = _pass(sw, NOW + timedelta(minutes=5), alerts=[G3_OCT12])
    assert sent == [("#a", "🌌 NOAA G3 storm watch for Oct 12–13." + _clouds_on("Oct 12"))]
    assert _pass(sw, NOW + timedelta(minutes=10)) == []


def test_superseding_watch_same_level_not_reannounced(sw) -> None:
    _pass(sw, NOW)
    assert len(_pass(sw, NOW + timedelta(minutes=5), alerts=[G3_OCT12])) == 1
    reissue = _watch(11, "2026 Oct 11 1100", "Oct 12:  G3 (Strong)   Oct 13:  G3 (Strong)   ")
    assert _pass(sw, NOW + timedelta(minutes=10), alerts=[G3_OCT12, reissue]) == []


def test_upgrade_g3_to_g4_reannounced(sw) -> None:
    _pass(sw, NOW)
    _pass(sw, NOW + timedelta(minutes=5), alerts=[G3_OCT12])
    upgrade = _watch(11, "2026 Oct 11 1100", "Oct 12:  G4 (Severe)   Oct 13:  G3 (Strong)   ")
    sent = _pass(sw, NOW + timedelta(minutes=10), alerts=[G3_OCT12, upgrade])
    assert sent == [("#a", "🌌 NOAA G4 storm watch for Oct 12." + _clouds_on("Oct 12"))]
    downgrade = _watch(12, "2026 Oct 11 1130", "Oct 12:  G3 (Strong)   ")
    assert _pass(sw, NOW + timedelta(minutes=15), alerts=[downgrade]) == []


def test_g2_watch_below_min_level_ignored(sw, mocker) -> None:
    real = json.loads((FIXTURES / "alerts.json").read_text())  # serial 285: Oct 11 G2
    _pass(sw, NOW)
    assert _pass(sw, NOW + timedelta(minutes=5), alerts=real) == []
    mocker.patch.object(aurora, "MIN_WATCH_LEVEL", 2)  # the gate, not the parse
    sent = _pass(sw, NOW + timedelta(minutes=10))
    assert sent == [("#a", "🌌 NOAA G2 storm watch for Oct 11." + _clouds_on("Oct 11"))]


def test_partial_delivery_retries_only_failed_channel(sw) -> None:
    sw.channels = {"#a", "#b"}
    _pass(sw, NOW)
    sw.queue_ok = {"#b": False}
    sent = _pass(sw, NOW + timedelta(minutes=5), alerts=[G3_OCT12])
    assert [ch for ch, _ in sent] == ["#a"]
    sw.queue_ok = {}
    sent = _pass(sw, NOW + timedelta(minutes=10))
    assert [ch for ch, _ in sent] == ["#b"]


def test_watch_clouds_over_dark_window(sw) -> None:
    sw.registry["auroraAnnouncePlaces"] = ["Ottawa", "Sault_Ste._Marie"]
    sw.places = {"Ottawa": OTTAWA, "Sault Ste. Marie": spaceweather.FetchError("x")}
    _pass(sw, NOW)
    sent = _pass(sw, NOW + timedelta(minutes=5), alerts=[G3_OCT12])
    assert sent == [("#a", "🌌 NOAA G3 storm watch for Oct 12–13." + _clouds_on("Oct 12"))]
    assert sw.clouds.call_count == 1  # Sault Ste. Marie's lookup failed: left out


def test_watch_clouds_use_local_night_covering_the_utc_day(sw) -> None:
    """NOAA watch days are UTC days. In Toronto, UTC Oct 12 is mostly the
    local night of Oct 11 (23:43Z Oct 11 to 10:27Z Oct 12), not Oct 12's."""
    sw.announcer._night_clouds([("Toronto", TORONTO)], date(2026, 10, 12), now=NOW)
    kw = sw.clouds.call_args.kwargs
    assert datetime(2026, 10, 11, 23, 30, tzinfo=UTC) < kw["start"]
    assert kw["start"] < datetime(2026, 10, 11, 23, 59, tzinfo=UTC)
    assert datetime(2026, 10, 12, 10, 15, tzinfo=UTC) < kw["end"]
    assert kw["end"] < datetime(2026, 10, 12, 10, 40, tzinfo=UTC)
    later = datetime(2026, 10, 12, 2, 0, tzinfo=UTC)
    sw.announcer._night_clouds([("Toronto", TORONTO)], date(2026, 10, 12), now=later)
    assert sw.clouds.call_args.kwargs["start"] == later  # clipped to now
    assert sw.clouds.call_args.kwargs["end"] == kw["end"]


def test_watch_clouds_start_now_when_dark_already_began(sw) -> None:
    now = datetime(2026, 10, 12, 23, 58, tzinfo=UTC)  # Ottawa dark since about 23:43
    start, _end = aurora.dark_hours(OTTAWA, date(2026, 10, 12))
    assert start < now
    sw.announcer._night_clouds([("Ottawa", OTTAWA)], date(2026, 10, 12), now=now)
    kw = sw.clouds.call_args.kwargs
    assert kw["start"] == now
    assert kw["end"] > now


def test_watch_clouds_use_next_night_when_window_is_over(sw) -> None:
    now = datetime(2026, 10, 11, 20, 0, tzinfo=UTC)  # 07:00 in Hobart: the night is over
    _start, end = aurora.dark_hours(HOBART, date(2026, 10, 11))
    assert end <= now
    sw.announcer._night_clouds([("Hobart", HOBART)], date(2026, 10, 11), now=now)
    kw = sw.clouds.call_args.kwargs
    assert kw["start"] > now
    assert kw["start"] == aurora.dark_hours(HOBART, date(2026, 10, 12))[0]


def test_polar_places_cloud_windows(sw, mocker) -> None:
    tromso = Place("Tromsø, Troms", 69.65, 18.96, "Europe/Oslo")
    june = sw.announcer._night_clouds([("Tromsø", tromso)], date(2026, 6, 20), now=NOW)
    assert june == {"Tromsø": None}  # midnight sun: no dark window, no figure
    assert not sw.clouds.called
    dusk = datetime(2026, 12, 20, 12, 0, tzinfo=UTC)
    mocker.patch("llm.spaceweather.dark_window", return_value=(dusk, None))  # polar night
    december = sw.announcer._night_clouds([("Tromsø", tromso)], date(2026, 12, 20), now=NOW)
    assert december == {"Tromsø": 40}
    kw = sw.clouds.call_args.kwargs
    assert kw["end"] - kw["start"] == timedelta(hours=12)  # polar night: bounded


def test_departed_channels_and_past_dates_pruned(sw) -> None:
    sw.channels = {"#a", "#b"}
    _pass(sw, NOW, alerts=[G3_OCT12])
    sw.channels = {"#a"}
    _pass(sw, datetime(2026, 10, 13, 12, 0, tzinfo=UTC))
    assert sw.state.announced_levels == {"#a": {date(2026, 10, 13): 3}}


def test_unreadable_alerts_payload_skips_watches(sw) -> None:
    _pass(sw, NOW, alerts={"not": "a list"})
    assert not sw.state.watches_seeded
    assert sw.state.episode_seeded


# --- storm conditions -----------------------------------------------------------


def test_storm_held_in_daylight_then_released_at_dark(sw) -> None:
    day = datetime(2026, 10, 11, 16, 0, tzinfo=UTC)  # noon in Ottawa
    _pass(sw, day - timedelta(hours=1))
    assert _pass(sw, day, wind=-14.0) == []
    assert _pass(sw, day + timedelta(hours=2), wind=-14.0) == []
    (sent,) = _pass(sw, NIGHT, wind=-14.0)
    assert sent[0] == "#a"
    assert "Look north. Clouds now: Ottawa 40%." in sent[1]
    assert _pass(sw, NIGHT + timedelta(minutes=5), wind=-14.0) == []


def test_one_line_per_channel_per_episode(sw) -> None:
    sw.channels = {"#a", "#b"}
    _pass(sw, NIGHT)
    sent = []
    for i in range(1, 4):
        sent += _pass(sw, NIGHT + timedelta(minutes=5 * i), wind=-14.0)
    assert sorted(ch for ch, _ in sent) == ["#a", "#b"]
    assert sent[0][1].startswith("🌌 Aurora storm conditions: Bz -14 nT for 2h56m at 620 km/s")


def test_new_episode_after_end_announces_again(sw) -> None:
    _pass(sw, NIGHT)
    assert len(_pass(sw, NIGHT + timedelta(minutes=5), wind=-14.0)) == 1
    assert _pass(sw, NIGHT + timedelta(hours=2), wind=2.0) == []
    assert sw.state.episode is None
    assert sw.state.episode_acked  # kept: a storm resuming must stay told
    assert _pass(sw, NIGHT + timedelta(hours=5, minutes=10), wind=2.0) == []
    assert len(_pass(sw, NIGHT + timedelta(hours=9), wind=-14.0)) == 1  # >3 h later: new


def _storm_with_gap(sw, gap_minutes: int) -> tuple[list, list]:
    """180 min at -15, ``gap_minutes`` at +5, then -15 until the episode is
    running again; a pass every 5 min. Returns (lines sent, episode starts)."""
    sw.channels = {"#a", "#b"}
    sw.registry["auroraAnnouncePlaces"] = []  # always dark: the gap is the variable
    t0 = NIGHT - timedelta(hours=1)
    resume = 180 + gap_minutes

    def bz_at(minute: float) -> float:
        if minute < 0:
            return 2.0
        if minute < 180 or minute >= resume:
            return -15.0
        return 5.0

    sent: list = []
    starts: list = []
    now = NIGHT
    while now <= NIGHT + timedelta(minutes=resume + 200):
        count = int((now - t0).total_seconds() // 60) + 1
        sw.samples = [
            Sample(ts=(ts := t0 + timedelta(minutes=i)),
                   bz=bz_at((ts - NIGHT).total_seconds() / 60), bt=15.0, speed=620.0)
            for i in range(count)
        ]  # fmt: skip
        sent += _pass(sw, now)
        if sw.state.episode is not None:
            starts.append(sw.state.episode.start)
        now += timedelta(minutes=5)
    assert sw.state.episode is not None  # the storm did come back
    return sent, starts


@pytest.mark.parametrize("gap", [20, 90])
def test_northward_turn_within_window_is_the_same_storm(sw, gap) -> None:
    """A gap shorter than 3 h: one storm, one line per channel, and the
    duration still runs from the original start."""
    sent, starts = _storm_with_gap(sw, gap)
    assert sorted(ch for ch, _ in sent) == ["#a", "#b"]
    assert len(set(starts)) == 1


def test_northward_turn_past_window_is_a_new_storm(sw) -> None:
    sent, starts = _storm_with_gap(sw, 240)
    assert sorted(ch for ch, _ in sent) == ["#a", "#a", "#b", "#b"]
    assert len(set(starts)) == 2


def test_channel_new_mid_episode_acked_silently(sw) -> None:
    _pass(sw, NIGHT)
    assert len(_pass(sw, NIGHT + timedelta(minutes=5), wind=-14.0)) == 1
    sw.channels = {"#a", "#b"}
    assert _pass(sw, NIGHT + timedelta(minutes=10), wind=-14.0) == []
    assert sw.state.episode_acked["#b"] == sw.state.episode.start


def test_southern_places_look_south(sw) -> None:
    sw.registry["auroraAnnouncePlaces"] = ["Hobart"]
    sw.places = {"Hobart": HOBART}
    _pass(sw, NOW)
    night = datetime(2026, 10, 11, 13, 0, tzinfo=UTC)  # 00:00 AEDT
    (sent,) = _pass(sw, night, wind=-14.0)
    assert "Look south. Clouds now: Hobart 40%." in sent[1]


def test_unmatched_places_treated_as_placeless(sw) -> None:
    """A typo ("Otawa") must not block storm lines forever: no place raised,
    none resolved, so the channel is placeless (always dark, no clouds)."""
    sw.registry["auroraAnnouncePlaces"] = ["Otawa"]
    sw.places = {"Otawa": None}
    _pass(sw, NOW)
    (sent,) = _pass(sw, NOW + timedelta(minutes=5), wind=-14.0)  # daytime in Ottawa
    assert sent[1].endswith("Look north.")
    assert not sw.clouds.called
    sw.announcer._places("#a")
    assert sw.log.warning.call_count == 1  # warned once, not per pass


def test_geocode_outage_holds_storm_line(sw) -> None:
    sw.registry["auroraAnnouncePlaces"] = ["Ottawa", "Otawa"]
    sw.places = {"Ottawa": spaceweather.FetchError("down"), "Otawa": None}
    _pass(sw, NIGHT)
    assert _pass(sw, NIGHT + timedelta(minutes=5), wind=-14.0) == []  # transient: held
    sw.places = {"Ottawa": OTTAWA, "Otawa": None}
    (sent,) = _pass(sw, NIGHT + timedelta(minutes=10), wind=-14.0)
    assert sent[1].endswith("Clouds now: Ottawa 40%.")


def test_partial_cloud_window_is_none(sw) -> None:
    start = NIGHT
    end = NIGHT + timedelta(hours=8)
    sw.series.return_value = [(start + timedelta(hours=h), 10) for h in range(3)]
    assert sw.announcer._mean_cloud(OTTAWA, start, end, now=NOW) is None  # ends 6 h short


def test_cloud_window_ending_within_an_hour_of_series_end_counts(sw) -> None:
    start = NIGHT
    sw.series.return_value = [(start + timedelta(hours=h), 10) for h in range(8)]
    # Last row is start+7h; end at start+7h59m is within an hour of it.
    end = start + timedelta(hours=7, minutes=59)
    assert sw.announcer._mean_cloud(OTTAWA, start, end, now=NOW) == 10
    sw.feeds._cache.clear()
    assert sw.announcer._mean_cloud(OTTAWA, start, end + timedelta(minutes=2), now=NOW) is None


def test_cloud_failure_renders_question_mark(sw, mocker) -> None:
    sw.series.side_effect = spaceweather.FetchError("x")
    _pass(sw, NOW)
    (sent,) = _pass(sw, NIGHT, wind=-14.0)
    assert sent[1].endswith("Clouds now: Ottawa ?.")


def test_wind_outage_skips_only_storms(sw) -> None:
    sw.samples = spaceweather.InvalidPayload("bad")
    _pass(sw, NOW)
    assert sw.state.watches_seeded
    assert not sw.state.episode_seeded


def test_announce_off_fetches_nothing(sw) -> None:
    sw.registry["auroraAnnounce"] = False
    _pass(sw, NIGHT, alerts=[G3_OCT12], wind=-14.0)
    assert not sw.fetch.called
    assert not sw.state.watches_seeded
    assert not sw.state.episode_seeded


def test_no_places_announces_at_once_without_clouds(sw) -> None:
    sw.registry["auroraAnnouncePlaces"] = []
    _pass(sw, NOW)
    sent = _pass(sw, NOW + timedelta(minutes=5), alerts=[G3_OCT12], wind=-14.0)  # daytime
    assert sent == [
        ("#a", "🌌 NOAA G3 storm watch for Oct 12–13."),
        (
            "#a",
            "🌌 Aurora storm conditions: Bz -14 nT for 2h56m at 620 km/s "
            "(~40 min to Earth). Look north.",
        ),
    ]
    assert not sw.clouds.called


def test_pass_budget_stops_sending(sw, mocker) -> None:
    sw.channels = {"#a", "#b"}
    _pass(sw, NIGHT)
    clock = [0.0]
    mocker.patch("llm.aurora.time.monotonic", side_effect=lambda: clock[0])
    real_deliver = sw.announcer._send

    def slow_deliver(channel, line):
        clock[0] += aurora.PASS_BUDGET + 1
        return real_deliver(channel, line)

    sw.announcer._send = slow_deliver
    sent = _pass(sw, NIGHT + timedelta(minutes=5), alerts=[G3_OCT12], wind=-14.0)
    assert [ch for ch, _ in sent] == ["#a"]  # out of budget before #b, and before storms
    sent = _pass(sw, NIGHT + timedelta(minutes=10), wind=-14.0)
    assert [ch for ch, _ in sent] == ["#b"]


def test_unexpected_error_is_logged_not_raised(sw) -> None:
    sw.announcer.announce = lambda _now: (_ for _ in ()).throw(RuntimeError("boom"))
    sw.announcer.run()
    assert sw.log.error.called


def test_deliver_without_irc_returns_false(sw) -> None:
    sw.irc_for_channel.return_value = None
    assert sw.announcer._send("#a", "x") is False
    assert sw.sent == []


# --- rendering ------------------------------------------------------------------


def test_render_storm_line_exact() -> None:
    ep = Episode(
        start=NOW - timedelta(hours=3, minutes=10),
        min_bz=-14.0,
        latest_speed=620.0,
        mean_ey=None,
        lead_minutes=40,
    )
    line = spaceweather.render_storm_line(
        ep, now=NOW, clouds={"Ottawa": 10, "Toronto": 90}, direction="north"
    )
    assert line == (
        "🌌 Aurora storm conditions: Bz -14 nT for 3h10m at 620 km/s (~40 min to Earth). "
        "Look north. Clouds now: Ottawa 10%, Toronto 90%."
    )


def test_render_storm_line_without_speed_or_clouds() -> None:
    ep = Episode(
        start=NOW - timedelta(minutes=5),
        min_bz=-11.4,
        latest_speed=None,
        mean_ey=None,
        lead_minutes=None,
    )
    assert spaceweather.render_storm_line(ep, now=NOW, clouds={}, direction="south") == (
        "🌌 Aurora storm conditions: Bz -11 nT for 0h05m. Look south."
    )


@pytest.mark.parametrize(
    ("levels", "span"),
    [
        ({date(2026, 10, 12): 3}, "Oct 12"),
        ({date(2026, 10, 31): 3, date(2026, 11, 1): 4}, "Oct 31–Nov 1"),
        ({date(2026, 10, 12): 3, date(2026, 10, 14): 3}, "Oct 12, Oct 14"),
    ],
)
def test_render_watch_line_spans(levels, span) -> None:
    top = max(levels.values())
    assert spaceweather.render_watch_line(levels, {}) == f"🌌 NOAA G{top} storm watch for {span}."


def test_render_watch_line_unknown_cloud() -> None:
    line = spaceweather.render_watch_line({date(2026, 10, 12): 3}, {"Ottawa": None, "Toronto": 5})
    assert line.endswith("Clouds night of Oct 12: Ottawa ?, Toronto 5%.")


def test_watch_news_only_rises_at_or_above_min() -> None:
    levels = {date(2026, 10, 12): 4, date(2026, 10, 13): 3, date(2026, 10, 14): 2}
    told = {date(2026, 10, 12): 3, date(2026, 10, 13): 3}
    assert spaceweather.watch_news(levels, told, min_level=3) == {date(2026, 10, 12): 4}


def test_mean_cloud() -> None:
    assert spaceweather.mean_cloud([]) is None
    assert spaceweather.mean_cloud([(NOW, 10), (NOW, 21)]) == 16


# --- scheduling -----------------------------------------------------------------


def test_the_plugin_arms_the_announcer_and_tears_it_down(plugin_env, mocker) -> None:
    plugin, _irc, _msg = plugin_env
    assert plugin._storms.poller.event_name == "llm_spaceweather_poll"
    remove = mocker.spy(__import__("llm.polling", fromlist=["schedule"]).schedule, "removeEvent")
    plugin.die()
    assert any(c.args == ("llm_spaceweather_poll",) for c in remove.call_args_list)
