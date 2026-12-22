"""Aurora: the ``aurora`` tool and the storm announcer.

``spaceweather`` parses the feeds and does the astronomy. This module caches
them (``Feeds``), answers questions from them (``AuroraTool``) and tells
channels when a storm is worth going outside for (``StormAnnouncer``).
"""

from __future__ import annotations

import json
import logging
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import UTC, date, datetime, timedelta
from typing import TYPE_CHECKING, Any, Protocol
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from . import delivery, spaceweather
from .assistant import ToolResult
from .polling import Poller

if TYPE_CHECKING:
    import supybot.callbacks as callbacks

    from .executor import LLMExecutor

# How long each feed is reused, by the tool and the announcer alike.
RTSW_TTL = timedelta(minutes=2)
OVATION_TTL = timedelta(minutes=10)
KP_TTL = timedelta(hours=3)
ALERTS_TTL = timedelta(minutes=5)
CLOUDS_TTL = timedelta(hours=1)
OVATION_STALE = timedelta(minutes=60)
PLACE_HIT_TTL = 24 * 3600.0
PLACE_MISS_TTL = 3600.0

# Storm-conditions rule and the lowest watch level announced. Fixed by the
# developer, not the operator.
BZ_THRESHOLD_NT = -10.0
BZ_HOURS = 3.0
MIN_WATCH_LEVEL = 3
STORM_CLOUD_HOURS = 3
# An episode starting this soon after the last one ended is the same storm.
STORM_RESUME_WINDOW = timedelta(hours=3)

# One announcer pass every 5 minutes; a pass stops sending once it has run
# PASS_BUDGET seconds (geocodes and cloud fetches are sequential).
POLL_INTERVAL = 300
PASS_BUDGET = 60

OVATION_NOTE = (
    "poleward_max is the strongest aurora within 10° toward the pole; "
    "a stand-in for what is visible low on the horizon"
)


def _parse_iso_utc(tag: Any) -> datetime | None:
    """An ISO-8601 string as an aware UTC datetime; ``None`` if unreadable."""
    if not isinstance(tag, str):
        return None
    try:
        ts = datetime.fromisoformat(tag)
    except ValueError:
        return None
    return ts.replace(tzinfo=UTC) if ts.tzinfo is None else ts.astimezone(UTC)


def _swpc(path: str, max_bytes: int = spaceweather.MAX_BYTES) -> Any:
    return spaceweather.fetch_json(spaceweather.SWPC + path, max_bytes=max_bytes)


class Feeds:
    """Cached NOAA, geocoding and cloud feeds. Thread-safe."""

    def __init__(self) -> None:
        # Guards both dicts; never held across a network fetch.
        self._lock = threading.Lock()
        self._cache: dict[str, tuple[datetime, Any]] = {}
        self._places: dict[str, tuple[float, spaceweather.Place | None]] = {}

    def place(self, query: str) -> spaceweather.Place | None:
        """Geocode with a cache: hits 24 h, misses 1 h, FetchError never."""
        key = query.strip().casefold()
        now = time.monotonic()
        with self._lock:
            cached = self._places.get(key)
            if cached is not None:
                at, place = cached
                ttl = PLACE_HIT_TTL if place is not None else PLACE_MISS_TTL
                if now - at < ttl:
                    return place
        place = spaceweather.geocode(query.strip())
        with self._lock:
            self._places[key] = (now, place)
        return place

    def _cached[T](self, key: str, ttl: timedelta, now: datetime, loader: Callable[[], T]) -> T:
        """``loader()``'s value, reused while younger than ``ttl``.

        The lock is never held during ``loader()``, so two callers may both
        fetch on a cold key; the later store wins. Exceptions are not cached.
        """
        with self._lock:
            cached = self._cache.get(key)
        if cached is not None and now - cached[0] < ttl:
            return cached[1]
        value = loader()
        prefix = key.partition(":")[0] + ":" if ":" in key else None
        with self._lock:
            if prefix is not None:
                # Per-place keys: drop this family's expired entries so the
                # dict stays bounded by the places asked about within ``ttl``.
                for k in [
                    k
                    for k, (at, _v) in self._cache.items()
                    if k.startswith(prefix) and now - at >= ttl
                ]:
                    del self._cache[k]
            self._cache[key] = (now, value)
        return value

    def ovation_grid(self, now: datetime) -> dict:
        return self._cached(
            "ovation",
            OVATION_TTL,
            now,
            lambda: _swpc(spaceweather.OVATION_PATH, spaceweather.OVATION_MAX_BYTES),
        )

    def samples(self, now: datetime) -> list[spaceweather.Sample]:
        def load() -> list[spaceweather.Sample]:
            with ThreadPoolExecutor(max_workers=2, thread_name_prefix="aurora-rtsw") as pool:
                mag = pool.submit(_swpc, spaceweather.MAG_PATH)
                wind = pool.submit(_swpc, spaceweather.WIND_PATH)
                return spaceweather.parse_rtsw(mag.result(), wind.result())

        return self._cached("rtsw", RTSW_TTL, now, load)

    def kp_rows(self, now: datetime) -> Any:
        return self._cached("kp", KP_TTL, now, lambda: _swpc(spaceweather.KP_PATH))

    def alerts(self, now: datetime) -> Any:
        return self._cached("alerts", ALERTS_TTL, now, lambda: _swpc(spaceweather.ALERTS_PATH))

    def cloud_series(
        self, place: spaceweather.Place, *, now: datetime
    ) -> list[tuple[datetime, int]]:
        """The place's cached 5-day hourly cloud series, keyed by lat/lon to 2 dp."""
        lat, lon = round(place.lat, 2), round(place.lon, 2)
        return self._cached(
            f"clouds:{lat},{lon}",
            CLOUDS_TTL,
            now,
            lambda: spaceweather.cloud_series(lat, lon),
        )

    def cloud_rows(
        self, place: spaceweather.Place, start: datetime, end: datetime, *, now: datetime
    ) -> list[tuple[datetime, int]]:
        """Hourly cloud cover within ``[start, end]``, from the place's cached series."""
        return spaceweather.hours_within(self.cloud_series(place, now=now), start=start, end=end)


def _tonight(
    found: spaceweather.Place, now: datetime
) -> tuple[dict, ZoneInfo, tuple[datetime, datetime] | None]:
    """(``dark`` payload, place zone, UTC window to read clouds for or None)."""
    try:
        zone = ZoneInfo(found.tz)
        tz_name = found.tz
    except ZoneInfoNotFoundError, ValueError:
        zone, tz_name = ZoneInfo("UTC"), "UTC"
    local = now.astimezone(zone)
    # After dawn "tonight" is the coming night; before dawn, the night
    # still in progress.
    night = local.date()
    start, end = spaceweather.dark_window(found.lat, found.lon, night, tz_name)
    if local.hour < 12:
        prev = night - timedelta(days=1)
        p_start, p_end = spaceweather.dark_window(found.lat, found.lon, prev, tz_name)
        if p_start is not None and p_start <= now and (p_end is None or now < p_end):
            start, end = p_start, p_end
    if start is None:
        return {"never_dark": True, "tz": "local"}, zone, None
    dark: dict[str, Any] = {"from": start.astimezone(zone).strftime("%H:%M"), "tz": "local"}
    if end is None:
        dark["dark_until_dawn_not_found"] = True
    else:
        dark["until"] = end.astimezone(zone).strftime("%H:%M")
    return dark, zone, (start, end if end is not None else start + timedelta(hours=12))


class AuroraTool:
    """Answers "any aurora tonight?" for one place."""

    def __init__(self, feeds: Feeds, log: logging.Logger) -> None:
        self._feeds = feeds
        self._log = log

    def payload(self, place: str, *, now: datetime) -> dict:
        """Facts for the aurora tool. Each feed fails alone into ``unavailable``.

        The feeds are fetched concurrently on a per-call pool (not
        ``_llm_executor``: this already runs on one of its workers).
        """
        try:
            found = self._feeds.place(place)
        except spaceweather.FetchError as exc:
            self._log.warning("aurora: geocode failed for %r: %s", place, exc)
            return {"error": "place lookup is unavailable right now"}
        if found is None:
            return {"error": "couldn't find that place"}

        dark, zone, window = _tonight(found, now)
        errors = (spaceweather.FetchError, spaceweather.InvalidPayload)
        feeds: dict[str, tuple[Callable[[], dict], tuple[type[Exception], ...]]] = {
            "solar_wind": (lambda: self._solar_wind(now), errors),
            "ovation": (
                lambda: self._ovation(found, now),
                (*errors, KeyError, TypeError, ValueError),
            ),
            "kp": (lambda: self._kp(now), errors),
            "alerts": (lambda: self._alerts(now), errors),
        }
        if window is not None:
            start, end = window

            def clouds() -> dict:
                cover = self._feeds.cloud_rows(found, start, end, now=now)
                return {
                    "cloud_pct_while_dark": [
                        {"hour": ts.astimezone(zone).strftime("%H:00"), "pct": pct}
                        for ts, pct in cover
                    ]
                }

            feeds["clouds"] = (clouds, errors)

        out: dict[str, Any] = {"place": found.name, "lat": found.lat, "lon": found.lon}
        unavailable: list[str] = []
        with ThreadPoolExecutor(max_workers=5, thread_name_prefix="aurora") as pool:
            futures = {name: pool.submit(fn) for name, (fn, _caught) in feeds.items()}
            for name, fut in futures.items():
                if name == "clouds":
                    out["dark"] = dark
                try:
                    out.update(fut.result())
                except feeds[name][1] as exc:
                    self._log.warning("aurora: %s unavailable: %s", name, exc)
                    unavailable.append(name)
        if "dark" not in out:
            out["dark"] = dark

        if unavailable:
            out["unavailable"] = unavailable
        return out

    def _solar_wind(self, now: datetime) -> dict:
        samples = self._feeds.samples(now)
        newest_bz = max((s.ts for s in samples if s.bz is not None), default=None)
        if newest_bz is None or now - newest_bz > spaceweather.STALE_AFTER:
            raise spaceweather.FetchError("no Bz in the last 15 minutes")
        episode = spaceweather.advance_episode(
            None,
            samples,
            threshold_nt=BZ_THRESHOLD_NT,
            hours=BZ_HOURS,
            now=now,
        )
        bz = next((s.bz for s in reversed(samples) if s.bz is not None), None)
        speed = next((s.speed for s in reversed(samples) if s.speed is not None), None)
        return {
            "now": {
                "bz_nt": bz,
                "speed_kms": speed,
                "storm_minutes": (
                    int((now - episode.start).total_seconds() // 60) if episode else 0
                ),
                "lead_minutes": episode.lead_minutes if episode else None,
            }
        }

    def _ovation(self, found: spaceweather.Place, now: datetime) -> dict:
        hit = spaceweather.ovation_at(self._feeds.ovation_grid(now), found.lat, found.lon)
        observed = _parse_iso_utc(hit["observed"])
        ovation: dict[str, Any] = {
            "overhead_pct": hit["overhead_pct"],
            "poleward_max_pct": hit["poleward_max_pct"],
            "poleward_max_lat": hit["poleward_max_lat"],
            "valid_until": hit["forecast_time"],
            "note": OVATION_NOTE,
        }
        if observed is None or now - observed > OVATION_STALE:
            ovation["stale"] = True
        return {"ovation": ovation}

    def _kp(self, now: datetime) -> dict:
        return {
            "kp_next_24h": [
                {"start": b["start"].isoformat(), "kp": b["kp"], "scale": b["scale"]}
                for b in spaceweather.parse_kp(self._feeds.kp_rows(now), now=now)
            ]
        }

    def _alerts(self, now: datetime) -> dict:
        levels = spaceweather.effective_levels(
            spaceweather.parse_watches(self._feeds.alerts(now)), today=now.date()
        )
        top = max(levels.values(), default=0)
        if top < 1:
            return {}
        return {
            "active_watch": {
                "level": f"G{top}",
                "dates": sorted(d.isoformat() for d, lvl in levels.items() if lvl == top),
            }
        }

    def build(self) -> tuple[list[dict], dict[str, Callable[..., ToolResult]]]:
        """Build the ``aurora`` tool schema + handler."""
        schema = {
            "type": "function",
            "function": {
                "name": "aurora",
                "description": (
                    "Aurora / northern-lights odds for a place: NOAA aurora probability, "
                    "current solar wind, Kp for the next 24 h, when it gets dark, and "
                    "cloud cover while dark. If the user names no place, use one from "
                    "what you know about them; if you know none, ask."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "place": {
                            "type": "string",
                            "description": "City or place name, e.g. 'Toronto' or 'Tromsø'.",
                        }
                    },
                    "required": ["place"],
                },
            },
        }

        def handler(arguments: dict[str, Any]) -> ToolResult:
            place = arguments.get("place")
            if not isinstance(place, str) or not place.strip():
                return ToolResult(content=json.dumps({"error": "Give a place name."}))
            payload = self.payload(place, now=datetime.now(UTC))
            return ToolResult(content=json.dumps(payload))

        return [schema], {"aurora": handler}


def dark_hours(place: spaceweather.Place, night: date) -> tuple[datetime, datetime] | None:
    """``night``'s dark window; None when it never gets dark (or bad tz)."""
    try:
        start, end = spaceweather.dark_window(place.lat, place.lon, night, place.tz)
    except ZoneInfoNotFoundError, ValueError:
        return None
    if start is None:
        return None
    # Polar night: still dark at the end of the scan, so take 12 hours.
    return start, end if end is not None else start + timedelta(hours=12)


def utc_day_dark_hours(
    place: spaceweather.Place, day: date, *, now: datetime
) -> tuple[datetime, datetime] | None:
    """The remaining dark hours that go with UTC ``day`` at ``place``.

    NOAA watch days are UTC days, and a local night straddles two of them.
    The local night (``day`` - 1 or ``day``) overlapping the UTC day most is
    the one meant; hours before ``now`` are dropped, and if that night is
    already over the next one is used. None when it never gets dark.
    """
    lo = datetime.combine(day, datetime.min.time(), UTC)
    hi = lo + timedelta(days=1)
    nights = [dark_hours(place, day + timedelta(days=k)) for k in (-1, 0, 1)]
    best, best_overlap = None, timedelta(0)
    for i in (0, 1):
        window = nights[i]
        if window is None:
            continue
        overlap = min(window[1], hi) - max(window[0], lo)
        if overlap > best_overlap:
            best, best_overlap = i, overlap
    if best is None:
        return None
    for window in nights[best:]:
        if window is not None and window[1] > now:
            return max(window[0], now), window[1]
    return None


class AnnouncerHost(Protocol):
    """What the announcer uses from the plugin."""

    log: logging.Logger
    delivery: delivery.Delivery
    _llm_executor: LLMExecutor

    def registryValue(self, name: str, *args: Any) -> Any: ...  # noqa: N802
    def _all_known_channels(self) -> set[str]: ...
    def _irc_for_channel(self, channel: str) -> callbacks.Irc | None: ...


class StormAnnouncer:
    """Tells opted-in channels about G3+ storm watches and storm conditions.

    ``state`` is advanced by the poller only, one pass at a time, so it needs
    no lock.
    """

    def __init__(self, host: AnnouncerHost, feeds: Feeds) -> None:
        self._host = host
        self._feeds = feeds
        self.state = spaceweather.SwState()
        self._warned: set[str] = set()
        self.poller = Poller(host._llm_executor, "spaceweather_poll", POLL_INTERVAL, self.run)

    def run(self) -> None:
        """One scheduled pass. A pass must not raise into the executor."""
        try:
            self.announce(datetime.now(UTC))
        except Exception as e:
            self._host.log.error("Space weather poll failed: %s", e)

    def announce(self, now: datetime) -> None:
        """Storm watches, then storm conditions.

        Each feed fails alone: an unreadable alerts feed skips only the watch
        half, an unreadable solar wind only the episode half.
        """
        channels = self._channels()
        if not channels:
            return
        deadline = time.monotonic() + PASS_BUDGET
        errors = (spaceweather.FetchError, spaceweather.InvalidPayload)
        try:
            alerts = self._feeds.alerts(now)
            self._poll_watches(channels, alerts, now=now, deadline=deadline)
        except errors as exc:
            self._host.log.info("spaceweather: alerts unavailable, skipping watches: %s", exc)
        try:
            samples = self._feeds.samples(now)
        except errors as exc:
            self._host.log.info("spaceweather: solar wind unavailable, skipping storms: %s", exc)
        else:
            self._poll_episode(channels, samples, now=now, deadline=deadline)

    def _channels(self) -> list[str]:
        # Copy before iterating: channel state mutates under JOIN/PART on the IRC thread.
        return [
            channel
            for channel in sorted(self._host._all_known_channels())
            if self._host.registryValue("auroraAnnounce", channel)
        ]

    def _places(self, channel: str) -> tuple[list[tuple[str, spaceweather.Place]], bool]:
        """(label, place) for each configured place that resolves this pass,
        and whether any lookup raised.

        Labels are the configured names, never the geocoder's. A lookup
        failure skips the place for this pass only; a place that matches
        nothing is skipped (warned once).
        """
        out: list[tuple[str, spaceweather.Place]] = []
        failed = False
        for raw in self._host.registryValue("auroraAnnouncePlaces", channel) or []:
            label = raw.replace("_", " ").strip()
            if not label:
                continue
            try:
                place = self._feeds.place(label)
            except spaceweather.FetchError as exc:
                self._host.log.info("spaceweather: geocode failed for %r: %s", label, exc)
                failed = True
                continue
            if place is None:
                key = label.casefold()
                if key not in self._warned:
                    self._warned.add(key)
                    self._host.log.warning(
                        "spaceweather: auroraAnnouncePlaces entry %r in %s matches no place",
                        label,
                        channel,
                    )
                continue
            out.append((label, place))
        return out, failed

    def _mean_cloud(
        self, place: spaceweather.Place, start: datetime, end: datetime, *, now: datetime
    ) -> int | None:
        """Mean cloud over ``[start, end]``; None on failure or when the forecast
        ends more than an hour before ``end`` (a partial night is no figure)."""
        try:
            series = self._feeds.cloud_series(place, now=now)
        except spaceweather.FetchError as exc:
            self._host.log.info("spaceweather: cloud cover failed for %s: %s", place.name, exc)
            return None
        if not series or series[-1][0] < end - timedelta(hours=1):
            return None
        return spaceweather.mean_cloud(spaceweather.hours_within(series, start=start, end=end))

    def _night_clouds(
        self, places: list[tuple[str, spaceweather.Place]], day: date, *, now: datetime
    ) -> dict[str, int | None]:
        """Mean cloud over each place's remaining dark hours for UTC ``day``."""
        clouds: dict[str, int | None] = {}
        for label, place in places:
            window = utc_day_dark_hours(place, day, now=now)
            if window is None:
                clouds[label] = None  # no dark hours to report
                continue
            clouds[label] = self._mean_cloud(place, *window, now=now)
        return clouds

    def _poll_watches(
        self, channels: list[str], alerts: Any, *, now: datetime, deadline: float
    ) -> None:
        if not isinstance(alerts, list):
            raise spaceweather.InvalidPayload("alerts is not a list")
        state = self.state
        # NOAA watch days are UTC days.
        levels = spaceweather.effective_levels(spaceweather.parse_watches(alerts), today=now.date())
        if not state.watches_seeded:
            state.announced_levels = {ch: dict(levels) for ch in channels}
            state.watches_seeded = True
            return
        told_by_channel = state.announced_levels
        for ch in list(told_by_channel):
            if ch not in channels:
                del told_by_channel[ch]
        min_level = MIN_WATCH_LEVEL
        for ch in channels:
            if ch not in told_by_channel:
                told_by_channel[ch] = dict(levels)  # new channel: seed silently
                continue
            told = told_by_channel[ch]
            for d in [d for d in told if d < now.date()]:
                del told[d]
            news = spaceweather.watch_news(levels, told, min_level=min_level)
            if not news:
                continue
            if time.monotonic() > deadline or self._host._llm_executor.closing:
                return
            places, _failed = self._places(ch)
            clouds = self._night_clouds(places, min(news), now=now)
            line = spaceweather.render_watch_line(news, clouds)
            if self._send(ch, line):
                told.update(news)

    def _poll_episode(
        self,
        channels: list[str],
        samples: list[spaceweather.Sample],
        *,
        now: datetime,
        deadline: float,
    ) -> None:
        state = self.state
        episode = spaceweather.advance_episode(
            state.episode,
            samples,
            threshold_nt=BZ_THRESHOLD_NT,
            hours=BZ_HOURS,
            now=now,
        )
        previous = state.episode
        if previous is not None and episode is None:
            state.last_episode, state.last_end = previous, now
        elif previous is None and episode is not None:
            # Resume or new storm is decided here, when an episode starts, and
            # never by elapsed time while none runs: a resumed storm is only
            # detected hours after Bz turns south again.
            last, last_end = state.last_episode, state.last_end
            if (
                last is not None
                and last_end is not None
                and episode.start - last_end <= STORM_RESUME_WINDOW
            ):
                # A northward turn, not a new storm: keep the original start (so
                # its acks still hold and duration runs from it) and the deepest Bz.
                episode = replace(
                    episode, start=last.start, min_bz=min(episode.min_bz, last.min_bz)
                )
            else:
                state.episode_acked.clear()
                state.last_episode = state.last_end = None
        state.episode = episode
        seen, state.seen_channels = state.seen_channels, set(channels)
        if not state.episode_seeded:
            state.episode_acked = dict.fromkeys(channels, episode.start) if episode else {}
            state.episode_seeded = True
            return
        if episode is None:
            return  # acks kept: a resumed storm must stay told
        for ch in channels:
            if state.episode_acked.get(ch) == episode.start:
                continue
            if ch not in seen:  # arrived mid-episode: ack silently
                state.episode_acked[ch] = episode.start
                continue
            if time.monotonic() > deadline or self._host._llm_executor.closing:
                return
            places, failed = self._places(ch)
            if places:
                if not any(spaceweather.is_dark(p.lat, p.lon, now) for _l, p in places):
                    continue  # held until dark
            elif failed:
                continue  # lookup outage, nothing resolved: darkness unknown, retry
            # No usable places (none configured, or none match): always dark,
            # no cloud clause.
            direction = "south" if places and all(p.lat < 0 for _l, p in places) else "north"
            end = now + timedelta(hours=STORM_CLOUD_HOURS)
            clouds = {label: self._mean_cloud(p, now, end, now=now) for label, p in places}
            line = spaceweather.render_storm_line(
                episode, now=now, clouds=clouds, direction=direction
            )
            if self._send(ch, line):
                state.episode_acked[ch] = episode.start

    def _send(self, channel: str, line: str) -> bool:
        irc_conn = self._host._irc_for_channel(channel)
        if irc_conn is None:
            return False
        return self._host.delivery.queue(irc_conn, delivery.privmsg(channel, line))
