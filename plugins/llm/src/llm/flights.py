"""Where a plane is, from free, keyless public feeds.

- Positions: adsb.fi, then adsb.lol. Both relay what volunteers' ground
  receivers hear, so a plane over an ocean, or one that has not left, is
  simply absent. Absent never means landed.
- Airline flight numbers and routes: adsbdb. A route is what the flight number
  usually flies, and can be out of date.
- Airport names: aviationweather.gov's station list.

Nothing here imports Limnoria. ``flight_watch`` has the tools and the alerts.
"""

from __future__ import annotations

import math
import re
import threading
import time
import urllib.error
import urllib.parse
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from . import spaceweather
from .weather import AWC, TTLCache, compass, distance_nm

ADSB_FI = "https://opendata.adsb.fi/api/v2"
ADSB_LOL = "https://api.adsb.lol/v2"
ADSBDB = "https://api.adsbdb.com/v0"
ALLOWED_HOSTS = frozenset(
    {"opendata.adsb.fi", "api.adsb.lol", "api.adsbdb.com", "aviationweather.gov"}
)
USER_AGENT = "VibeBot/8 (flights; https://github.com/rdrake/vibebot)"
MAX_BYTES = 1024 * 1024

# adsb.fi allows one request a second and blocks an address that exceeds it.
ADSB_FI_SPACING = 1.1
# adsb.fi fails on a request for 1,900 and answers one for 1,100.
HEXES_PER_REQUEST = 500
POSITION_TTL = 30.0
ROUTE_TTL = 6 * 3600.0
AIRPORT_TTL = 24 * 3600.0

# A position older than this is reported as a sighting, not as "now".
STALE_SECONDS = 60
# Below this a plane that reports no "on ground" flag is taken to be parked or
# taxiing: many light aircraft send an altitude even on the ground.
TAXI_KNOTS = 30
ROTORCRAFT = "A7"
# How much longer than the direct line a route may be and still be believed.
# Long flights are given more room, because they bend around closed airspace.
LONG_ROUTE_NM = 3000
AT_AIRPORT_NM = 3.0
NEAR_AIRPORT_NM = 30.0

FetchError = spaceweather.FetchError
Fetch = Callable[[str], Any]


def default_fetch(url: str) -> Any:
    return spaceweather.fetch_json(
        url, max_bytes=MAX_BYTES, allowed_hosts=ALLOWED_HOSTS, user_agent=USER_AGENT
    )


def _num(value: Any) -> float | None:
    if not isinstance(value, int | float) or isinstance(value, bool) or not math.isfinite(value):
        return None
    return float(value)


def _text(value: Any, limit: int = 60) -> str:
    """Feed text as one short printable line; anyone can transmit a callsign."""
    if not isinstance(value, str):
        return ""
    return "".join(c for c in value if c.isprintable()).strip()[:limit]


# --- What people type ----------------------------------------------------------


_IDENT_RE = re.compile(r"[A-Z0-9]{1,4}-?[A-Z0-9]{1,6}")
_FLIGHT_RE = re.compile(r"([A-Z]{3}|[A-Z][A-Z0-9]|[0-9][A-Z])([0-9]{1,4}[A-Z]{0,2})")
_US_TAIL_RE = re.compile(r"N[1-9][0-9]{0,4}[A-Z]{0,2}")
# Countries whose tails are a one-letter prefix and four letters: the feeds
# need the hyphen that people leave out.
_BARE_TAIL_RE = re.compile(r"([CDFG])([A-Z]{4})")


def normalize(raw: str) -> str | None:
    """``"ac 772"`` as ``AC772``, ``"cfhbt"`` as ``C-FHBT``; None if it is neither
    a flight number nor a tail number."""
    ident = re.sub(r"[\s#]+", "", raw).upper()
    if bare := _BARE_TAIL_RE.fullmatch(ident):
        return f"{bare[1]}-{bare[2]}"
    named = "-" in ident or any(c.isdigit() for c in ident)
    return ident if named and _IDENT_RE.fullmatch(ident) else None


def is_tail(ident: str) -> bool:
    return "-" in ident or _US_TAIL_RE.fullmatch(ident) is not None


# --- Airports, routes and planes -----------------------------------------------


@dataclass(frozen=True)
class Airport:
    code: str
    name: str
    lat: float
    lon: float

    @property
    def label(self) -> str:
        return f"{self.name} ({self.code})"

    def miles_from(self, plane: Plane) -> float:
        return distance_nm((self.lat, self.lon), (plane.lat, plane.lon))


@dataclass(frozen=True)
class Route:
    origin: Airport
    destination: Airport

    def fits(self, plane: Plane) -> bool:
        """Whether a plane flying this route could be where ``plane`` is."""
        ends = (
            (self.origin.lat, self.origin.lon),
            (self.destination.lat, self.destination.lon),
        )
        direct = distance_nm(*ends)
        through = self.origin.miles_from(plane) + self.destination.miles_from(plane)
        slack = 1.5 if direct > LONG_ROUTE_NM else 1.1
        return through <= direct * slack + 50


@dataclass(frozen=True)
class Flight:
    """What a typed ident stands for."""

    ident: str
    callsigns: tuple[str, ...] = ()
    route: Route | None = None


@dataclass(frozen=True)
class Plane:
    callsign: str
    tail: str
    kind: str
    lat: float
    lon: float
    altitude_ft: int | None
    on_ground: bool
    speed_kt: float | None
    track: float | None
    climb_fpm: float | None
    seen_at: float
    owner: str = ""  # as registered: may be a bank, a lessor or a trust


def _airport_from(row: Any) -> Airport | None:
    if not isinstance(row, dict):
        return None
    lat, lon = _num(row.get("latitude")), _num(row.get("longitude"))
    code = _text(row.get("iata_code"), 4) or _text(row.get("icao_code"), 4)
    name = _text(row.get("municipality")) or _text(row.get("name"))
    if lat is None or lon is None or not code or not name:
        return None
    return Airport(code, name, lat, lon)


def parse_route(data: Any) -> tuple[str, Route | None]:
    """(ICAO callsign, route) from an adsbdb ``/callsign`` answer."""
    response = data.get("response") if isinstance(data, dict) else None
    row = response.get("flightroute") if isinstance(response, dict) else None
    if not isinstance(row, dict):
        return "", None
    origin, destination = _airport_from(row.get("origin")), _airport_from(row.get("destination"))
    route = Route(origin, destination) if origin and destination else None
    return _text(row.get("callsign_icao"), 10).upper(), route


def parse_plane(data: Any, *, now: float) -> Plane | None:
    """The most recently heard plane with a position in an ADS-B answer."""
    return max(parse_planes(data, now=now), key=lambda p: p.seen_at, default=None)


def parse_planes(data: Any, *, now: float) -> list[Plane]:
    """Every plane with a position in an ADS-B answer."""
    rows = data.get("ac") if isinstance(data, dict) else None
    if not isinstance(rows, list):
        raise FetchError("no aircraft list in the answer")
    return [p for p in (_plane_from(r, now) for r in rows) if p is not None]


def _plane_from(row: Any, now: float) -> Plane | None:
    if not isinstance(row, dict):
        return None
    lat, lon = _num(row.get("lat")), _num(row.get("lon"))
    if lat is None or lon is None:
        return None
    altitude, speed = _num(row.get("alt_baro")), _num(row.get("gs"))
    taxiing = speed is not None and speed < TAXI_KNOTS and row.get("category") != ROTORCRAFT
    return Plane(
        callsign=_text(row.get("flight"), 10),
        tail=_text(row.get("r"), 12),
        kind=_text(row.get("desc")) or _text(row.get("t"), 8),
        lat=lat,
        lon=lon,
        altitude_ft=int(altitude) if altitude is not None else None,
        on_ground=row.get("alt_baro") == "ground" or taxiing,
        speed_kt=speed,
        track=_num(row.get("track")),
        climb_fpm=_num(row.get("baro_rate")),
        seen_at=now - (_num(row.get("seen_pos")) or 0.0),
        owner=_text(row.get("ownOp"), 80),
    )


def parse_stations(data: Any) -> list[Airport]:
    """Airports in a station list: the sites that publish weather for pilots."""
    out = []
    for row in data if isinstance(data, list) else []:
        if not isinstance(row, dict) or "METAR" not in (row.get("siteType") or []):
            continue
        lat, lon = _num(row.get("lat")), _num(row.get("lon"))
        code = _text(row.get("iataId"), 4) or _text(row.get("icaoId"), 4)
        if lat is not None and lon is not None and code:
            out.append(Airport(code, _text(row.get("site")) or code, lat, lon))
    return out


# --- Reading the feeds ---------------------------------------------------------


class Flights:
    """Looks planes up. Thread-safe."""

    def __init__(
        self,
        fetch: Fetch | None = None,
        *,
        clock: Callable[[], float] = time.time,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._fetch: Fetch = fetch or (lambda url: default_fetch(url))
        self._clock = clock
        self._sleep = sleep
        self._cache = TTLCache(clock=clock)
        self._turn = threading.Lock()
        self._next_turn = 0.0

    def resolve(self, ident: str) -> Flight:
        """The callsigns an airline flight number may fly under, and its route.

        A tail number has neither. An outage at adsbdb loses the route, and for
        a two-letter airline code the callsign with it.
        """
        flight = _FLIGHT_RE.fullmatch(ident)
        if is_tail(ident) or flight is None:
            return Flight(ident)
        data = self._adsbdb(f"callsign/{ident}")
        callsign, route = parse_route(data)
        if callsign:
            return Flight(ident, (callsign,), route)
        code, number = flight.groups()
        if len(code) == 3:
            return Flight(ident, (ident,))
        data = self._adsbdb(f"airline/{code}")
        rows = data.get("response") if isinstance(data, dict) else None
        codes = [_text(r.get("icao"), 3) for r in rows or [] if isinstance(r, dict)]
        return Flight(ident, tuple(c + number for c in codes[:2] if c))

    def find(self, flight: Flight, *, thorough: bool = True) -> Plane | None:
        """The plane, or None when no receiver hears it now.

        adsb.lol allows 500 requests a day, so the background check
        (``thorough=False``) asks it only when adsb.fi fails.
        """
        # A tail like JA8089 reads as a flight number, so that is tried last.
        paths = [f"callsign/{callsign}" for callsign in flight.callsigns]
        paths.append(f"registration/{flight.ident}")
        for path in paths:
            key = f"{path} {thorough}"
            plane = self._cache.get(key, POSITION_TTL, lambda p=path: self._ask(p, thorough))
            if plane is not None:
                return plane
        return None

    def find_all(self, hexes: Sequence[str]) -> list[Plane]:
        """Every plane of these hex codes that is heard now."""
        planes: list[Plane] = []
        for start in range(0, len(hexes), HEXES_PER_REQUEST):
            path = "hex/" + ",".join(hexes[start : start + HEXES_PER_REQUEST])
            planes += self._cache.get(path, POSITION_TTL, lambda p=path: self._ask_all(p))
        return planes

    def _ask_all(self, path: str) -> list[Plane]:
        try:
            self._wait_for_turn()
            return parse_planes(self._fetch(f"{ADSB_FI}/{path}"), now=self._clock())
        except FetchError:
            return parse_planes(self._fetch(f"{ADSB_LOL}/{path}"), now=self._clock())

    def airport_near(self, plane: Plane) -> Airport | None:
        """The nearest airport within ``NEAR_AIRPORT_NM``; None also on an outage."""
        lat, lon = round(plane.lat, 1), round(plane.lon, 1)
        box = f"{lat - 0.5:.1f},{lon - 0.8:.1f},{lat + 0.5:.1f},{lon + 0.8:.1f}"
        url = f"{AWC}/stationinfo?bbox={box}&format=json"
        try:
            stations = self._cache.get(url, AIRPORT_TTL, lambda: parse_stations(self._fetch(url)))
        except FetchError:
            return None
        nearest = min(stations, key=lambda a: a.miles_from(plane), default=None)
        if nearest is None or nearest.miles_from(plane) > NEAR_AIRPORT_NM:
            return None
        return nearest

    def _ask(self, path: str, thorough: bool) -> Plane | None:
        try:
            self._wait_for_turn()
            plane = parse_plane(self._fetch(f"{ADSB_FI}/{path}"), now=self._clock())
            if plane is not None or not thorough:
                return plane
        except FetchError:
            return parse_plane(self._fetch(f"{ADSB_LOL}/{path}"), now=self._clock())
        try:
            return parse_plane(self._fetch(f"{ADSB_LOL}/{path}"), now=self._clock())
        except FetchError:
            return None  # adsb.fi did answer: not heard

    def _wait_for_turn(self) -> None:
        with self._turn:
            wait = self._next_turn - self._clock()
            if wait > 0:
                # Never longer than that, should the clock be set back.
                self._sleep(min(wait, ADSB_FI_SPACING))
            self._next_turn = self._clock() + ADSB_FI_SPACING

    def _adsbdb(self, path: str) -> Any:
        """An adsbdb answer, or None when it does not know or cannot be reached."""

        def load() -> Any:
            try:
                return self._fetch(f"{ADSBDB}/{urllib.parse.quote(path)}")
            except FetchError as exc:
                cause = exc.__cause__
                if isinstance(cause, urllib.error.HTTPError) and cause.code in (400, 404):
                    return None  # unknown, which is worth remembering
                raise

        try:
            return self._cache.get(path, ROUTE_TTL, load)
        except FetchError:
            return None


def describe(plane: Plane, flight: Flight, near: Airport | None, *, now: float) -> dict[str, Any]:
    """What the model is told about a plane."""
    out: dict[str, Any] = {
        "flight": flight.ident,
        "callsign": plane.callsign,
        "tail_number": plane.tail,
        "aircraft": plane.kind,
        "registered_owner": plane.owner,
        "on_ground": plane.on_ground,
        "altitude_ft": None if plane.on_ground else plane.altitude_ft,
        "ground_speed_kt": round(plane.speed_kt) if plane.speed_kt is not None else None,
        "heading": None if plane.on_ground else compass(plane.track),
        "climb_ft_per_min": None if plane.on_ground else plane.climb_fpm,
        "lat": round(plane.lat, 2),
        "lon": round(plane.lon, 2),
    }
    if near is not None:
        out["nearest_airport"] = near.label
        out["nearest_airport_nm"] = round(near.miles_from(plane))
    if now - plane.seen_at > STALE_SECONDS:
        out["position_age_seconds"] = round(now - plane.seen_at)
    if flight.route is not None and flight.route.fits(plane):
        out["usual_route"] = f"{flight.route.origin.label} to {flight.route.destination.label}"
        left = flight.route.destination.miles_from(plane)
        out["nm_to_destination"] = round(left)
        if not plane.on_ground and plane.speed_kt and plane.speed_kt > 100:
            out["estimated_minutes_to_arrival"] = round(left / plane.speed_kt * 60)
    return {k: v for k, v in out.items() if v not in (None, "")}
