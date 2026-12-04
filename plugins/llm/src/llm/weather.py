"""Weather for people on the ground and for pilots.

Two tool payloads, both built from free, keyless public feeds:

- :meth:`Weather.ground` — the official forecast and measured conditions
  from the US National Weather Service or Environment and Climate Change
  Canada (elsewhere, the nearest airport's METAR); conditions now, the next
  24 hours hour by hour and up to 16 days by day from Open-Meteo, asking
  first for the country's own model (:data:`NATIONAL_MODELS`); and official
  alerts in the US and Canada.
- :meth:`Weather.aviation` — METAR and TAF with flight categories from
  aviationweather.gov, freezing level and winds/temperatures aloft from the
  Open-Meteo pressure-level model data at each airport and along the route,
  G-AIRMETs, AIRMETs/SIGMETs, international SIGMETs and CWAs whose areas
  touch the route, recent PIREPs near it, and for US airports the aviation
  section of the NWS office's Area Forecast Discussion.

Nothing here imports Limnoria or ``service``: the plugin builds the tool
schemas and passes a :class:`Weather` its fetch function. Every feed fails
alone into the payload's ``unavailable`` list, so one dead source never sinks
the answer.
"""

from __future__ import annotations

import csv
import io
import json
import math
import re
import threading
import time
import urllib.parse
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from . import spaceweather

GEOCODE_URL = "https://geocoding-api.open-meteo.com/v1/search"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
AWC = "https://aviationweather.gov/api/data"
NWS_ALERTS_URL = "https://api.weather.gov/alerts/active"
ECCC_ALERTS_URL = "https://api.weather.gc.ca/collections/weather-alerts/items"
IEM_RAOB_URL = "https://mesonet.agron.iastate.edu/json/raob.py"
UWYO_URL = "https://weather.uwyo.edu/wsgi/sounding"
UWYO_TIMEOUT = 20.0

ALLOWED_HOSTS = frozenset(
    {
        "geocoding-api.open-meteo.com",
        "api.open-meteo.com",
        "aviationweather.gov",
        "api.weather.gov",
        "api.weather.gc.ca",
        "mesonet.agron.iastate.edu",
        "weather.uwyo.edu",
    }
)
USER_AGENT = "VibeBot/8 (weather; https://github.com/rdrake/vibebot)"
MAX_BYTES = 2 * 1024 * 1024

FetchError = spaceweather.FetchError

# A fetch takes a URL and returns decoded JSON, or None for "no data".
Fetch = Callable[[str], Any]


def default_fetch(url: str) -> Any:
    """The production fetch: fixed hosts, no redirects, gzip, 204 is None."""
    return spaceweather.fetch_json(
        url,
        max_bytes=MAX_BYTES,
        allowed_hosts=ALLOWED_HOSTS,
        user_agent=USER_AGENT,
        allow_empty=True,
        as_text=url.startswith(UWYO_URL),
        # Wyoming builds its CSV on request and can take 5-15 s.
        timeout=UWYO_TIMEOUT if url.startswith(UWYO_URL) else 10.0,
    )


# --- Small helpers -------------------------------------------------------------

_COMPASS = (
    "N NNE NE ENE E ESE SE SSE S SSW SW WSW W WNW NW NNW".split()  # noqa: SIM905
)

# WMO weather interpretation codes, as Open-Meteo reports them.
WMO_CODES: dict[int, str] = {
    0: "clear",
    1: "mainly clear",
    2: "partly cloudy",
    3: "overcast",
    45: "fog",
    48: "freezing fog",
    51: "light drizzle",
    53: "drizzle",
    55: "heavy drizzle",
    56: "light freezing drizzle",
    57: "freezing drizzle",
    61: "light rain",
    63: "rain",
    65: "heavy rain",
    66: "light freezing rain",
    67: "freezing rain",
    71: "light snow",
    73: "snow",
    75: "heavy snow",
    77: "snow grains",
    80: "light showers",
    81: "showers",
    82: "violent showers",
    85: "light snow showers",
    86: "snow showers",
    95: "thunderstorm",
    96: "thunderstorm with hail",
    99: "thunderstorm with heavy hail",
}

M_TO_FT = 3.28084


def _num(value: Any) -> float | None:
    """A finite float, or None for anything else (bools included)."""
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    f = float(value)
    return f if math.isfinite(f) else None


def compass(degrees: Any) -> str | None:
    d = _num(degrees)
    if d is None:
        return None
    return _COMPASS[round((d % 360) / 22.5) % 16]


def condition(code: Any) -> str | None:
    c = _num(code)
    return None if c is None else WMO_CODES.get(int(c), f"code {int(c)}")


def _round(value: Any, digits: int = 0) -> float | int | None:
    v = _num(value)
    if v is None:
        return None
    return round(v) if digits == 0 else round(v, digits)


def _hhmmz(ts: datetime) -> str:
    return ts.strftime("%d%H%MZ")


def _iso_z(ts: datetime) -> str:
    return ts.astimezone(UTC).strftime("%Y-%m-%dT%H:%MZ")


def _epoch(value: Any) -> datetime | None:
    v = _num(value)
    return None if v is None else datetime.fromtimestamp(v, UTC)


def _parse_iso(value: Any) -> datetime | None:
    if not isinstance(value, str) or not value:
        return None
    try:
        ts = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    return ts if ts.tzinfo else ts.replace(tzinfo=UTC)


def _clip(text: Any, limit: int) -> str | None:
    if not isinstance(text, str):
        return None
    flat = " ".join(text.split())
    return flat if len(flat) <= limit else flat[: limit - 1].rstrip() + "…"


# --- Geometry ------------------------------------------------------------------

EARTH_NM = 3440.065


@dataclass(frozen=True)
class Point:
    name: str
    lat: float
    lon: float
    # Open-Meteo model to prefer here (see NATIONAL_MODELS); best_match
    # fills any value it lacks.
    model: str = "best_match"


def distance_nm(a: tuple[float, float], b: tuple[float, float]) -> float:
    """Great-circle distance in nautical miles."""
    la1, lo1, la2, lo2 = map(math.radians, (a[0], a[1], b[0], b[1]))
    h = (
        math.sin((la2 - la1) / 2) ** 2
        + math.cos(la1) * math.cos(la2) * math.sin((lo2 - lo1) / 2) ** 2
    )
    return 2 * EARTH_NM * math.asin(min(1.0, math.sqrt(h)))


def intermediate(a: tuple[float, float], b: tuple[float, float], f: float) -> tuple[float, float]:
    """The point a fraction ``f`` of the way from ``a`` to ``b`` on the great circle."""
    la1, lo1, la2, lo2 = map(math.radians, (a[0], a[1], b[0], b[1]))
    d = distance_nm(a, b) / EARTH_NM
    if d == 0:
        return a
    sa = math.sin((1 - f) * d) / math.sin(d)
    sb = math.sin(f * d) / math.sin(d)
    x = sa * math.cos(la1) * math.cos(lo1) + sb * math.cos(la2) * math.cos(lo2)
    y = sa * math.cos(la1) * math.sin(lo1) + sb * math.cos(la2) * math.sin(lo2)
    z = sa * math.sin(la1) + sb * math.sin(la2)
    return (
        math.degrees(math.atan2(z, math.hypot(x, y))),
        math.degrees(math.atan2(y, x)),
    )


def along(stops: Sequence[tuple[float, float]], spacing_nm: float) -> list[tuple[float, float]]:
    """Points every ``spacing_nm`` or less along the legs, stops included."""
    out: list[tuple[float, float]] = [stops[0]] if stops else []
    for a, b in zip(stops, stops[1:], strict=False):
        steps = max(1, math.ceil(distance_nm(a, b) / spacing_nm))
        out.extend(intermediate(a, b, i / steps) for i in range(1, steps + 1))
    return out


def inside(lat: float, lon: float, ring: Sequence[tuple[float, float]]) -> bool:
    """Even-odd point-in-polygon on (lat, lon) vertices; fine for areas this size."""
    hit = False
    n = len(ring)
    for i in range(n):
        y1, x1 = ring[i]
        y2, x2 = ring[(i + 1) % n]
        if (y1 > lat) != (y2 > lat):
            x_cross = x1 + (lat - y1) * (x2 - x1) / (y2 - y1)
            if lon < x_cross:
                hit = not hit
    return hit


def ring_of(coords: Any) -> list[tuple[float, float]]:
    """aviationweather.gov ``coords`` ([{lat, lon}], numbers or strings) as (lat, lon)."""
    out: list[tuple[float, float]] = []
    if not isinstance(coords, list):
        return out
    for c in coords:
        if not isinstance(c, dict):
            continue
        try:
            lat, lon = float(c["lat"]), float(c["lon"])
        except KeyError, TypeError, ValueError:
            continue
        if math.isfinite(lat) and math.isfinite(lon):
            out.append((lat, lon))
    return out


# --- Cache ---------------------------------------------------------------------


class TTLCache:
    """A small thread-safe cache of loader results. Exceptions are not cached.

    The lock is never held while loading, so two cold callers may both fetch;
    the later store wins. At ``max_entries`` the oldest entry goes.
    """

    def __init__(self, *, clock: Callable[[], float] = time.monotonic, max_entries: int = 512):
        self._clock = clock
        self._max = max_entries
        self._lock = threading.Lock()
        self._data: dict[str, tuple[float, Any]] = {}

    def get(self, key: str, ttl: float | Callable[[Any], float], loader: Callable[[], Any]) -> Any:
        """``loader()``'s value, reused while younger than ``ttl``.

        ``ttl`` may be a function of the cached value, so a miss can be kept
        for less time than a hit.
        """
        now = self._clock()
        with self._lock:
            hit = self._data.get(key)
        if hit is not None:
            limit = ttl if isinstance(ttl, int | float) else ttl(hit[1])
            if now - hit[0] < limit:
                return hit[1]
        value = loader()
        with self._lock:
            self._data.pop(key, None)
            if len(self._data) >= self._max:
                oldest = min(self._data, key=lambda k: self._data[k][0])
                del self._data[oldest]
            self._data[key] = (now, value)
        return value


# --- Places --------------------------------------------------------------------


@dataclass(frozen=True)
class Place:
    name: str
    lat: float
    lon: float
    tz: str
    country_code: str


def _place_from(r: dict) -> Place:
    region = r.get("admin1") or r.get("country")
    name = f"{r['name']}, {region}" if region else str(r["name"])
    return Place(
        name,
        float(r["latitude"]),
        float(r["longitude"]),
        str(r.get("timezone") or "UTC"),
        str(r.get("country_code") or "").upper(),
    )


def geocode(fetch: Fetch, query: str) -> Place | None:
    """Resolve a place name via Open-Meteo; ``None`` when nothing matches.

    Open-Meteo searches names only, so "Portland, Maine" finds nothing. A
    qualifier after the first comma instead picks among the name's matches:
    the first whose region, country or country code starts with it.
    """
    name, _, qualifier = query.partition(",")
    name, qualifier = name.strip(), qualifier.strip().casefold()
    qs = urllib.parse.urlencode({"name": name, "count": 10 if qualifier else 1})
    data = fetch(f"{GEOCODE_URL}?{qs}")
    results = data.get("results") if isinstance(data, dict) else None
    if not isinstance(results, list) or not results:
        return None
    rows = [r for r in results if isinstance(r, dict)]
    if qualifier:
        quals = [q.strip() for q in qualifier.split(",") if q.strip()]

        def matches(r: dict) -> bool:
            fields = [
                str(r.get(k) or "").casefold()
                for k in ("admin1", "admin2", "country", "country_code")
            ]
            return all(any(f.startswith(q) for f in fields if f) for q in quals)

        rows = [r for r in rows if matches(r)] or rows
    try:
        return _place_from(rows[0])
    except (IndexError, KeyError, TypeError, ValueError) as exc:
        raise FetchError(f"unexpected geocoding result: {exc}") from exc


# --- Ground forecast -----------------------------------------------------------

_CURRENT = (
    "temperature_2m,apparent_temperature,relative_humidity_2m,precipitation,"
    "weather_code,cloud_cover,wind_speed_10m,wind_direction_10m,wind_gusts_10m"
)
_HOURLY = (
    "temperature_2m,apparent_temperature,precipitation_probability,precipitation,"
    "snowfall,weather_code,wind_speed_10m,wind_direction_10m,wind_gusts_10m"
)
_DAILY = (
    "weather_code,temperature_2m_max,temperature_2m_min,precipitation_sum,"
    "precipitation_probability_max,snowfall_sum,wind_speed_10m_max,"
    "wind_gusts_10m_max,wind_direction_10m_dominant,uv_index_max,sunrise,sunset"
)

UNITS = {
    "metric": {"temp": "°C", "wind": "km/h", "precip": "mm", "snow": "cm"},
    "imperial": {"temp": "°F", "wind": "mph", "precip": "in", "snow": "in"},
}


def forecast_url(place: Place, *, days: int, units: str, model: str = "best_match") -> str:
    params: dict[str, Any] = {
        "models": _models_param([model]),
        "latitude": round(place.lat, 3),
        "longitude": round(place.lon, 3),
        "current": _CURRENT,
        "hourly": _HOURLY,
        "daily": _DAILY,
        "timezone": "auto",
        "forecast_hours": 24,
        "forecast_days": days,
    }
    if units == "imperial":
        params |= {
            "temperature_unit": "fahrenheit",
            "wind_speed_unit": "mph",
            "precipitation_unit": "inch",
        }
    return f"{FORECAST_URL}?{urllib.parse.urlencode(params)}"


def _wind(speed: Any, direction: Any, gust: Any = None) -> str | None:
    s = _round(speed)
    if s is None:
        return None
    out = f"{compass(direction) or 'VRB'} {s}"
    g = _round(gust)
    if g is not None and g >= s + 10:
        out += f" gusting {g}"
    return out


def _series(block: Any, key: str, n: int, models: Sequence[str] = ()) -> list[Any]:
    """``n`` values of ``key``; with ``models``, the first model that has each.

    Open-Meteo suffixes every variable with the model's name when several are
    asked for (``temperature_2m_gem_seamless``); a model that lacks a value
    gives null there, and the next model in ``models`` fills it.
    """
    if not isinstance(block, dict):
        return [None] * n
    keys = [f"{key}_{m}" for m in models] + [key]
    cols = [v for k in keys if isinstance(v := block.get(k), list)]
    out: list[Any] = []
    for i in range(n):
        out.append(next((c[i] for c in cols if i < len(c) and c[i] is not None), None))
    return out


# Open-Meteo's best_match blends global models with regional ones, but it
# does not always lead with the national weather service's own model (GEM in
# Canada, MET Nordic in Scandinavia). These put the national model first;
# best_match fills whatever it lacks.
NATIONAL_MODELS: dict[str, tuple[str, str]] = {
    "US": ("gfs_seamless", "NOAA HRRR/GFS"),
    "CA": ("gem_seamless", "Environment Canada HRDPS/RDPS/GDPS"),
    "GB": ("ukmo_seamless", "UK Met Office UKV/Global"),
    "FR": ("meteofrance_seamless", "Météo-France AROME/ARPEGE"),
    "DE": ("icon_seamless", "DWD ICON-D2/EU"),
    "AT": ("icon_seamless", "DWD ICON-D2/EU"),
    "NL": ("knmi_seamless", "KNMI HARMONIE"),
    "DK": ("dmi_seamless", "DMI HARMONIE"),
    "NO": ("metno_seamless", "MET Norway Nordic"),
    "SE": ("metno_seamless", "MET Norway Nordic"),
    "FI": ("metno_seamless", "MET Norway Nordic"),
    "CH": ("meteoswiss_icon_seamless", "MeteoSwiss ICON-CH"),
    "JP": ("jma_seamless", "JMA MSM/GSM"),
}
BEST_MATCH_LABEL = "Open-Meteo best match (global models plus any regional one covering the place)"

# ICAO location-indicator prefixes for the countries above.
_ICAO_COUNTRY = (
    ("PA", "US"), ("PH", "US"), ("K", "US"), ("C", "CA"), ("EG", "GB"),
    ("LF", "FR"), ("ED", "DE"), ("ET", "DE"), ("LO", "AT"), ("EH", "NL"),
    ("EK", "DK"), ("EN", "NO"), ("ES", "SE"), ("EF", "FI"), ("LS", "CH"),
    ("RJ", "JP"), ("RO", "JP"),
)  # fmt: skip


def model_for_country(country_code: str) -> tuple[str, str]:
    """(Open-Meteo model, label) for a country; best_match elsewhere."""
    return NATIONAL_MODELS.get(country_code.upper(), ("best_match", BEST_MATCH_LABEL))


def country_for_station(icao: str) -> str:
    return next((cc for prefix, cc in _ICAO_COUNTRY if icao.startswith(prefix)), "")


def model_for_station(icao: str) -> str:
    """The national model for an airport, by its ICAO prefix."""
    return model_for_country(country_for_station(icao))[0]


def _models_param(preferred: Iterable[str]) -> str:
    seen = [m for m in dict.fromkeys(preferred) if m != "best_match"]
    return ",".join([*seen, "best_match"])


def shape_forecast(data: Any, model: str = "best_match") -> dict:
    """Open-Meteo's answer, trimmed to what a reply needs. Times are local.

    Values come from ``model`` where it has them and from best_match where
    it doesn't.
    """
    if not isinstance(data, dict):
        raise FetchError("unexpected forecast shape")
    models = [model, "best_match"] if model != "best_match" else ["best_match"]
    out: dict[str, Any] = {}
    cur = data.get("current")
    if isinstance(cur, dict):

        def c(key: str) -> Any:
            return _series({k: [v] for k, v in cur.items()}, key, 1, models)[0]

        out["now"] = {
            "time": cur.get("time"),
            "condition": condition(c("weather_code")),
            "temp": _round(c("temperature_2m")),
            "feels_like": _round(c("apparent_temperature")),
            "humidity_pct": _round(c("relative_humidity_2m")),
            "cloud_pct": _round(c("cloud_cover")),
            "precip_last_15min": _round(c("precipitation"), 1),
            "wind": _wind(c("wind_speed_10m"), c("wind_direction_10m"), c("wind_gusts_10m")),
        }
    hourly = data.get("hourly")
    times = hourly.get("time") if isinstance(hourly, dict) else None
    if isinstance(times, list):
        n = len(times)
        cols = {k: _series(hourly, k, n, models) for k in _HOURLY.split(",")}
        out["next_24h"] = [
            {
                "time": times[i],
                "condition": condition(cols["weather_code"][i]),
                "temp": _round(cols["temperature_2m"][i]),
                "feels_like": _round(cols["apparent_temperature"][i]),
                "precip_chance_pct": _round(cols["precipitation_probability"][i]),
                "precip": _round(cols["precipitation"][i], 1),
                "snow": _round(cols["snowfall"][i], 1) or None,
                "wind": _wind(
                    cols["wind_speed_10m"][i],
                    cols["wind_direction_10m"][i],
                    cols["wind_gusts_10m"][i],
                ),
            }
            for i in range(n)
        ]
    daily = data.get("daily")
    dtimes = daily.get("time") if isinstance(daily, dict) else None
    if isinstance(dtimes, list):
        n = len(dtimes)
        cols = {k: _series(daily, k, n, models) for k in _DAILY.split(",")}
        out["days"] = [
            {
                "date": dtimes[i],
                "condition": condition(cols["weather_code"][i]),
                "high": _round(cols["temperature_2m_max"][i]),
                "low": _round(cols["temperature_2m_min"][i]),
                "precip_chance_pct": _round(cols["precipitation_probability_max"][i]),
                "precip": _round(cols["precipitation_sum"][i], 1),
                "snow": _round(cols["snowfall_sum"][i], 1) or None,
                "wind_max": _wind(
                    cols["wind_speed_10m_max"][i],
                    cols["wind_direction_10m_dominant"][i],
                    cols["wind_gusts_10m_max"][i],
                ),
                "uv_max": _round(cols["uv_index_max"][i], 1),
                "sunrise": (cols["sunrise"][i] or "")[11:] or None,
                "sunset": (cols["sunset"][i] or "")[11:] or None,
            }
            for i in range(n)
        ]
    if not out:
        raise FetchError("forecast had no current, hourly or daily block")
    tz = data.get("timezone")
    if isinstance(tz, str):
        out["timezone"] = tz
    return {k: _drop_none(v) for k, v in out.items()}


def _drop_none(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _drop_none(v) for k, v in value.items() if v is not None}
    if isinstance(value, list):
        return [_drop_none(v) for v in value]
    return value


# --- Alerts --------------------------------------------------------------------

ALERT_TEXT_CHARS = 500
MAX_ALERTS = 6


def nws_alerts_url(lat: float, lon: float) -> str:
    qs = urllib.parse.urlencode({"point": f"{lat:.4f},{lon:.4f}", "status": "actual"})
    return f"{NWS_ALERTS_URL}?{qs}"


def parse_nws_alerts(data: Any, *, now: datetime) -> list[dict]:
    """Active NWS alerts at a point, most severe first."""
    feats = data.get("features") if isinstance(data, dict) else None
    if not isinstance(feats, list):
        raise FetchError("unexpected NWS alerts shape")
    rank = {"Extreme": 0, "Severe": 1, "Moderate": 2, "Minor": 3}
    out: list[tuple[int, dict]] = []
    for f in feats:
        p = f.get("properties") if isinstance(f, dict) else None
        if not isinstance(p, dict) or not p.get("event"):
            continue
        ends = _parse_iso(p.get("ends")) or _parse_iso(p.get("expires"))
        if ends is not None and ends <= now:
            continue
        out.append(
            (
                rank.get(p.get("severity"), 4),
                _drop_none(
                    {
                        "source": "NWS",
                        "event": p.get("event"),
                        "severity": p.get("severity"),
                        "headline": _clip(p.get("headline"), 200),
                        "from": p.get("onset") or p.get("effective"),
                        "until": p.get("ends") or p.get("expires"),
                        "text": _clip(p.get("description"), ALERT_TEXT_CHARS),
                        "instruction": _clip(p.get("instruction"), 200),
                    }
                ),
            )
        )
    out.sort(key=lambda t: t[0])
    return [a for _r, a in out[:MAX_ALERTS]]


def eccc_alerts_url(lat: float, lon: float) -> str:
    pad = 0.02
    qs = urllib.parse.urlencode(
        {
            "f": "json",
            "lang": "en",
            "limit": 50,
            "bbox": f"{lon - pad:.4f},{lat - pad:.4f},{lon + pad:.4f},{lat + pad:.4f}",
        }
    )
    return f"{ECCC_ALERTS_URL}?{qs}"


def _geojson_rings(geom: Any) -> list[list[tuple[float, float]]]:
    """Outer rings of a GeoJSON Polygon/MultiPolygon as (lat, lon) lists."""
    if not isinstance(geom, dict):
        return []
    coords = geom.get("coordinates")
    polys = (
        [coords]
        if geom.get("type") == "Polygon"
        else coords
        if geom.get("type") == "MultiPolygon"
        else []
    )
    rings: list[list[tuple[float, float]]] = []
    for poly in polys if isinstance(polys, list) else []:
        if not isinstance(poly, list) or not poly or not isinstance(poly[0], list):
            continue
        ring = []
        for pt in poly[0]:
            if isinstance(pt, list) and len(pt) >= 2:
                lon, lat = _num(pt[0]), _num(pt[1])
                if lat is not None and lon is not None:
                    ring.append((lat, lon))
        if len(ring) >= 3:
            rings.append(ring)
    return rings


def parse_eccc_alerts(data: Any, *, lat: float, lon: float, now: datetime) -> list[dict]:
    """Environment Canada alerts whose area contains the point, warnings first."""
    feats = data.get("features") if isinstance(data, dict) else None
    if not isinstance(feats, list):
        raise FetchError("unexpected ECCC alerts shape")
    rank = {"warning": 0, "watch": 1, "advisory": 2, "statement": 3}
    seen: set[tuple[Any, Any]] = set()
    out: list[tuple[int, dict]] = []
    for f in feats:
        if not isinstance(f, dict):
            continue
        p = f.get("properties")
        if not isinstance(p, dict) or not p.get("alert_name_en"):
            continue
        if str(p.get("status_en") or "").casefold() == "ended":
            continue
        expires = _parse_iso(p.get("expiration_datetime"))
        if expires is not None and expires <= now:
            continue
        if not any(inside(lat, lon, r) for r in _geojson_rings(f.get("geometry"))):
            continue
        key = (p.get("alert_code"), p.get("publication_datetime"))
        if key in seen:
            continue
        seen.add(key)
        out.append(
            (
                rank.get(str(p.get("alert_type") or "").casefold(), 4),
                _drop_none(
                    {
                        "source": "Environment Canada",
                        "event": p.get("alert_name_en"),
                        "type": p.get("alert_type"),
                        "area": p.get("feature_name_en"),
                        "from": p.get("validity_datetime") or p.get("publication_datetime"),
                        "until": p.get("event_end_datetime") or p.get("expiration_datetime"),
                        "text": _clip(p.get("alert_text_en"), ALERT_TEXT_CHARS),
                    }
                ),
            )
        )
    out.sort(key=lambda t: t[0])
    return [a for _r, a in out[:MAX_ALERTS]]


# --- Official forecasts and observations ------------------------------------
#
# The national weather services' own forecasts are written by forecasters who
# know the local effects a model misses (lake-effect bands, sea breezes,
# valley fog), and their observations are measured, not modelled.

NWS_API = "https://api.weather.gov"
ECCC_CITYPAGE_URL = "https://api.weather.gc.ca/collections/citypageweather-realtime/items"
MAX_OFFICIAL_PERIODS = 14
OFFICIAL_TEXT_CHARS = 400
OBS_MAX_AGE = timedelta(hours=3)
AFD_AVIATION_CHARS = 1800


def nws_points_url(lat: float, lon: float) -> str:
    return f"{NWS_API}/points/{lat:.4f},{lon:.4f}"


def parse_nws_points(data: Any) -> dict[str, str]:
    """The forecast, station-list URLs and office id for a point."""
    p = data.get("properties") if isinstance(data, dict) else None
    if not isinstance(p, dict):
        raise FetchError("unexpected NWS points shape")
    out = {}
    for key in ("forecast", "forecastHourly", "observationStations"):
        url = p.get(key)
        if isinstance(url, str) and url.startswith(NWS_API + "/"):
            out[key] = url
    office = p.get("cwa") or p.get("gridId")
    if isinstance(office, str) and re.fullmatch(r"[A-Z]{3}", office):
        out["office"] = office
    return out


def shape_nws_forecast(data: Any, *, periods: int) -> dict:
    p = data.get("properties") if isinstance(data, dict) else None
    rows = p.get("periods") if isinstance(p, dict) else None
    if not isinstance(rows, list):
        raise FetchError("unexpected NWS forecast shape")
    out = []
    for r in rows[:periods]:
        if not isinstance(r, dict):
            continue
        pop = r.get("probabilityOfPrecipitation")
        out.append(
            _drop_none(
                {
                    "name": r.get("name"),
                    "temp": r.get("temperature"),
                    "wind": " ".join(
                        str(v) for v in (r.get("windDirection"), r.get("windSpeed")) if v
                    )
                    or None,
                    "precip_chance_pct": pop.get("value") if isinstance(pop, dict) else None,
                    "forecast": _clip(r.get("detailedForecast"), OFFICIAL_TEXT_CHARS),
                }
            )
        )
    if not out:
        raise FetchError("NWS forecast had no periods")
    return {"issued": p.get("updateTime"), "periods": out}


HOURLY_HOURS = 24


def shape_nws_hourly(data: Any, *, now: datetime) -> list[dict]:
    """The NWS hourly forecast for the next 24 hours; times local to the place."""
    p = data.get("properties") if isinstance(data, dict) else None
    rows = p.get("periods") if isinstance(p, dict) else None
    if not isinstance(rows, list):
        raise FetchError("unexpected NWS hourly shape")
    out = []
    for r in rows:
        if not isinstance(r, dict):
            continue
        end = _parse_iso(r.get("endTime"))
        if end is not None and end <= now:
            continue
        pop = r.get("probabilityOfPrecipitation")
        start = str(r.get("startTime") or "")
        out.append(
            _drop_none(
                {
                    "time": start[:16] or None,
                    "condition": r.get("shortForecast") or None,
                    "temp": r.get("temperature"),
                    "precip_chance_pct": pop.get("value") if isinstance(pop, dict) else None,
                    "wind": " ".join(
                        str(v) for v in (r.get("windDirection"), r.get("windSpeed")) if v
                    )
                    or None,
                }
            )
        )
        if len(out) == HOURLY_HOURS:
            break
    return out


def nws_first_station(data: Any) -> str:
    """The nearest observing station's URL from a gridpoint's station list."""
    urls = data.get("observationStations") if isinstance(data, dict) else None
    for url in urls if isinstance(urls, list) else []:
        if isinstance(url, str) and url.startswith(NWS_API + "/stations/"):
            return url
    raise FetchError("NWS gave no observation station")


def _qv(props: dict, key: str) -> float | None:
    """A value from an NWS quantitative-value object (``{"value": …}``)."""
    v = props.get(key)
    return _num(v.get("value")) if isinstance(v, dict) else None


def _c_to(units: str, c: float | None) -> float | int | None:
    if c is None:
        return None
    return _round(c * 9 / 5 + 32) if units == "imperial" else _round(c)


def _kmh_to(units: str, kmh: float | None) -> float | int | None:
    if kmh is None:
        return None
    return _round(kmh / 1.609344) if units == "imperial" else _round(kmh)


def _too_old(ts: datetime | None, now: datetime) -> bool:
    return ts is None or now - ts > OBS_MAX_AGE


def shape_nws_observation(data: Any, *, units: str, now: datetime) -> dict | None:
    """The station's latest observation in the asked units; None when stale."""
    p = data.get("properties") if isinstance(data, dict) else None
    if not isinstance(p, dict):
        raise FetchError("unexpected NWS observation shape")
    ts = _parse_iso(p.get("timestamp"))
    if _too_old(ts, now):
        return None
    vis_m = _qv(p, "visibility")
    vis = (
        None
        if vis_m is None
        else _round(vis_m / 1609.344, 1)
        if units == "imperial"
        else _round(vis_m / 1000, 1)
    )
    feels = _qv(p, "windChill")
    if feels is None:
        feels = _qv(p, "heatIndex")
    return _drop_none(
        {
            "station": " ".join(str(x) for x in (p.get("stationId"), p.get("stationName")) if x)
            or None,
            "time": p.get("timestamp"),
            "condition": p.get("textDescription") or None,
            "temp": _c_to(units, _qv(p, "temperature")),
            "feels_like": _c_to(units, feels),
            "dewpoint": _c_to(units, _qv(p, "dewpoint")),
            "humidity_pct": _round(_qv(p, "relativeHumidity")),
            "wind": _wind(
                _kmh_to(units, _qv(p, "windSpeed")),
                _qv(p, "windDirection"),
                _kmh_to(units, _qv(p, "windGust")),
            ),
            "visibility": vis,
        }
    )


def nws_afd_url(office: str) -> str:
    return f"{NWS_API}/products/types/AFD/locations/{office}/latest"


def parse_afd_aviation(data: Any) -> dict | None:
    """The .AVIATION section of an Area Forecast Discussion, or None."""
    if not isinstance(data, dict):
        raise FetchError("unexpected AFD shape")
    text = data.get("productText")
    if not isinstance(text, str):
        raise FetchError("AFD had no text")
    m = re.search(r"^\.AVIATION\b[^\n]*\n(.*?)(?:^&&|^\.[A-Z][A-Z /]+\.\.\.)", text, re.S | re.M)
    if not m:
        return None
    body = re.sub(
        r"Forecaster Confidence Levels\.*.*?greater than 60 percent\.?", "", m.group(1), flags=re.S
    )
    office = str(data.get("issuingOffice") or "")
    return _drop_none(
        {
            "office": office[1:] if len(office) == 4 else office or None,
            "issued": data.get("issuanceTime"),
            "text": _clip(body, AFD_AVIATION_CHARS),
        }
    )


def eccc_citypage_url(lat: float, lon: float, pad: float = 0.4) -> str:
    """City pages in a box around the point. Each page is ~40 KB, so the box
    starts small (a dozen pages near Toronto) and widens only when empty."""
    qs = urllib.parse.urlencode(
        {
            "f": "json",
            "lang": "en",
            "limit": 30,
            "bbox": f"{lon - pad:.4f},{lat - pad:.4f},{lon + pad:.4f},{lat + pad:.4f}",
        }
    )
    return f"{ECCC_CITYPAGE_URL}?{qs}"


def _en(value: Any) -> Any:
    """ECCC's bilingual ``{"en": …, "fr": …}`` leaves, English side."""
    return value.get("en") if isinstance(value, dict) else value


def _eccc_value(block: Any, *path: str) -> Any:
    for key in path:
        block = block.get(key) if isinstance(block, dict) else None
    return _en(block)


def nearest_citypage(data: Any, *, lat: float, lon: float) -> dict | None:
    """The ECCC city page closest to the point, or None."""
    feats = data.get("features") if isinstance(data, dict) else None
    if not isinstance(feats, list):
        raise FetchError("unexpected ECCC city page shape")
    best: tuple[float, dict] | None = None
    for f in feats:
        geom = f.get("geometry") if isinstance(f, dict) else None
        coords = geom.get("coordinates") if isinstance(geom, dict) else None
        if not isinstance(coords, list) or len(coords) < 2:
            continue
        flon, flat = _num(coords[0]), _num(coords[1])
        if flat is None or flon is None or not isinstance(f.get("properties"), dict):
            continue
        d = distance_nm((lat, lon), (flat, flon))
        if best is None or d < best[0]:
            best = (d, f["properties"])
    return best[1] if best else None


def shape_eccc_forecast(p: dict, *, periods: int) -> dict | None:
    rows = _eccc_value(p, "forecastGroup", "forecasts")
    out = []
    for r in (rows if isinstance(rows, list) else [])[:periods]:
        name = _eccc_value(r, "period", "textForecastName")
        text = _eccc_value(r, "textSummary")
        if name and text:
            out.append({"name": name, "forecast": _clip(text, OFFICIAL_TEXT_CHARS)})
    if not out:
        return None
    return _drop_none(
        {
            "city": _eccc_value(p, "name"),
            "issued": _eccc_value(p, "forecastGroup", "timestamp"),
            "periods": out,
            "units_note": "Environment Canada writes its forecasts in metric",
        }
    )


def shape_eccc_hourly(p: dict, *, now: datetime) -> list[dict]:
    """Environment Canada's hourly forecast (metric; times UTC)."""
    group = p.get("hourlyForecastGroup")
    rows = group.get("hourlyForecasts") if isinstance(group, dict) else None
    out = []
    for r in rows if isinstance(rows, list) else []:
        if not isinstance(r, dict):
            continue
        ts = _parse_iso(_en(r.get("timestamp")))
        if ts is None or ts + timedelta(hours=1) <= now:
            continue
        speed = _eccc_value(r, "wind", "speed", "value")
        out.append(
            _drop_none(
                {
                    "time": _iso_z(ts),
                    "condition": _eccc_value(r, "condition") or None,
                    "temp": _round(_eccc_value(r, "temperature", "value")),
                    "precip_chance_pct": _round(_eccc_value(r, "lop", "value")),
                    "wind": " ".join(
                        str(v) for v in (_eccc_value(r, "wind", "direction", "value"), speed) if v
                    )
                    + " km/h"
                    if speed is not None
                    else None,
                }
            )
        )
        if len(out) == HOURLY_HOURS:
            break
    return out


def shape_eccc_observation(p: dict, *, units: str, now: datetime) -> dict | None:
    cur = p.get("currentConditions")
    if not isinstance(cur, dict):
        return None
    stamp = _eccc_value(cur, "timestamp")
    if _too_old(_parse_iso(stamp), now):
        return None
    code = _eccc_value(cur, "station", "code")
    return _drop_none(
        {
            "station": " ".join(
                str(x)
                for x in ((code or "").upper() or None, _eccc_value(cur, "station", "value"))
                if x
            )
            or None,
            "time": stamp,
            "condition": _eccc_value(cur, "condition") or None,
            "temp": _c_to(units, _num(_eccc_value(cur, "temperature", "value"))),
            "dewpoint": _c_to(units, _num(_eccc_value(cur, "dewpoint", "value"))),
            "humidity_pct": _round(_eccc_value(cur, "relativeHumidity", "value")),
            "wind": _wind(
                _kmh_to(units, _num(_eccc_value(cur, "wind", "speed", "value"))),
                _eccc_value(cur, "wind", "bearing", "value"),
                _kmh_to(units, _num(_eccc_value(cur, "wind", "gust", "value"))),
            ),
            "pressure_kpa": _num(_eccc_value(cur, "pressure", "value")),
            "pressure_tendency": _eccc_value(cur, "pressure", "tendency"),
        }
    )


def metar_bbox_url(lat: float, lon: float, pad: float = 0.5) -> str:
    return f"{AWC}/metar?bbox={lat - pad:.2f},{lon - pad:.2f},{lat + pad:.2f},{lon + pad:.2f}&format=json"


def nearest_metar_observation(
    data: Any, *, lat: float, lon: float, units: str, now: datetime
) -> dict | None:
    """The closest fresh METAR to a point, as a ground observation."""
    best: tuple[float, dict] | None = None
    for m in data if isinstance(data, list) else []:
        if not isinstance(m, dict):
            continue
        mlat, mlon = _num(m.get("lat")), _num(m.get("lon"))
        if mlat is None or mlon is None or _too_old(_epoch(m.get("obsTime")), now):
            continue
        d = distance_nm((lat, lon), (mlat, mlon))
        if best is None or d < best[0]:
            best = (d, m)
    if best is None:
        return None
    dist, m = best
    wspd_kt, wgst_kt = _num(m.get("wspd")), _num(m.get("wgst"))
    obs = _epoch(m.get("obsTime"))
    return _drop_none(
        {
            "station": " ".join(str(x) for x in (m.get("icaoId"), m.get("name")) if x) or None,
            "distance_km": round(dist * 1.852),
            "time": _iso_z(obs) if obs else None,
            "weather": m.get("wxString") or None,
            "sky": _clouds_text(m.get("clouds")),
            "temp": _c_to(units, _num(m.get("temp"))),
            "dewpoint": _c_to(units, _num(m.get("dewp"))),
            "wind": _wind(
                _kmh_to(units, None if wspd_kt is None else wspd_kt * 1.852),
                m.get("wdir") if m.get("wdir") != "VRB" else None,
                _kmh_to(units, None if wgst_kt is None else wgst_kt * 1.852),
            ),
            "raw_metar": m.get("rawOb"),
        }
    )


# --- Aviation: METAR / TAF -----------------------------------------------------

_STATION_RE = re.compile(r"^[A-Z0-9]{3,4}$")
MAX_STATIONS = 6


def normalize_stations(raw: Iterable[Any]) -> tuple[list[str], list[str]]:
    """(valid ICAO-style ids, deduped and capped; rejected inputs)."""
    ok: list[str] = []
    bad: list[str] = []
    for item in raw:
        s = str(item).strip().upper() if isinstance(item, str) else ""
        if _STATION_RE.match(s):
            if s not in ok:
                ok.append(s)
        else:
            bad.append(str(item)[:20])
    return ok[:MAX_STATIONS], bad


def _vis_sm(value: Any) -> float | None:
    """aviationweather.gov visibility: a number of SM, or a string like '10+' / '6+'."""
    v = _num(value)
    if v is not None:
        return v
    if isinstance(value, str):
        m = re.match(r"^\s*P?(\d+(?:\.\d+)?)\+?\s*$", value)
        if m:
            return float(m.group(1))
    return None


def _vis_out(value: Any) -> float | str | None:
    """Visibility as reported: '10+' stays a string so 'more than' survives."""
    if isinstance(value, str) and value.strip().endswith("+"):
        return value.strip()
    return _vis_sm(value)


def ceiling_ft(clouds: Any, vert_vis: Any = None) -> int | None:
    """Lowest broken/overcast layer (or vertical visibility) in ft AGL."""
    bases = []
    if isinstance(clouds, list):
        for c in clouds:
            if isinstance(c, dict) and c.get("cover") in ("BKN", "OVC", "OVX"):
                b = _num(c.get("base"))
                if b is not None:
                    bases.append(int(b))
    vv = _num(vert_vis)
    if vv is not None:
        # Decoded TAF vertVis is in ft; METAR VV is reported as a cloud layer.
        bases.append(int(vv))
    return min(bases) if bases else None


_CATS = ("LIFR", "IFR", "MVFR", "VFR")


def flight_category(ceiling: int | None, vis: float | None) -> str | None:
    """FAA flight category from ceiling (ft AGL) and visibility (SM).

    LIFR: ceiling < 500 or vis < 1. IFR: < 1000 or < 3. MVFR: ≤ 3000 or ≤ 5.
    Unknown when neither is known; with one known, that one decides.
    """
    if ceiling is None and vis is None:
        return None

    def by_cig(c: int) -> int:
        return 0 if c < 500 else 1 if c < 1000 else 2 if c <= 3000 else 3

    def by_vis(v: float) -> int:
        return 0 if v < 1 else 1 if v < 3 else 2 if v <= 5 else 3

    levels = []
    if ceiling is not None:
        levels.append(by_cig(ceiling))
    if vis is not None:
        levels.append(by_vis(vis))
    return _CATS[min(levels)]


def _clouds_text(clouds: Any) -> str | None:
    if not isinstance(clouds, list) or not clouds:
        return None
    parts = []
    for c in clouds:
        if not isinstance(c, dict) or not c.get("cover"):
            continue
        base = _num(c.get("base"))
        parts.append(c["cover"] if base is None else f"{c['cover']}{int(base) // 100:03d}")
    return " ".join(parts) or None


def _kt_wind(wdir: Any, wspd: Any, wgst: Any = None) -> str | None:
    s = _round(wspd)
    if s is None:
        return None
    d = "VRB" if wdir == "VRB" else f"{int(_num(wdir) or 0):03d}"
    out = f"{d}/{s}kt"
    g = _round(wgst)
    return out + f" G{g}" if g else out


def shape_metar(m: dict, *, now: datetime) -> dict:
    obs = _epoch(m.get("obsTime"))
    cig = ceiling_ft(m.get("clouds"))
    vis = _vis_sm(m.get("visib"))
    return _drop_none(
        {
            "raw": m.get("rawOb"),
            "observed": _iso_z(obs) if obs else None,
            "age_min": int((now - obs).total_seconds() // 60) if obs else None,
            "flight_category": m.get("fltCat") or flight_category(cig, vis),
            "wind": _kt_wind(m.get("wdir"), m.get("wspd"), m.get("wgst")),
            "visibility_sm": _vis_out(m.get("visib")),
            "ceiling_ft_agl": cig,
            "clouds": _clouds_text(m.get("clouds")),
            "weather": m.get("wxString") or None,
            "temp_c": _num(m.get("temp")),
            "dewpoint_c": _num(m.get("dewp")),
            "altimeter_hpa": _num(m.get("altim")),
        }
    )


def shape_taf(t: dict, *, now: datetime) -> dict:
    periods = []
    fcsts = t.get("fcsts")
    for f in fcsts if isinstance(fcsts, list) else []:
        if not isinstance(f, dict):
            continue
        start, end = _epoch(f.get("timeFrom")), _epoch(f.get("timeTo"))
        if end is not None and end <= now:
            continue
        cig = ceiling_ft(f.get("clouds"), f.get("vertVis"))
        vis = _vis_sm(f.get("visib"))
        kind = f.get("fcstChange")
        prob = _num(f.get("probability"))
        periods.append(
            _drop_none(
                {
                    "from": _hhmmz(start) if start else None,
                    "to": _hhmmz(end) if end else None,
                    "change": f"{kind}{int(prob) if prob else ''}" if kind else None,
                    "flight_category": flight_category(cig, vis),
                    "wind": _kt_wind(f.get("wdir"), f.get("wspd"), f.get("wgst")),
                    "visibility_sm": _vis_out(f.get("visib")),
                    "ceiling_ft_agl": cig,
                    "clouds": _clouds_text(f.get("clouds")),
                    "weather": f.get("wxString") or None,
                    "wind_shear": (
                        f"WS{int(_num(f.get('wshearHgt')) or 0):03d}/"
                        f"{int(_num(f.get('wshearDir')) or 0):03d}"
                        f"{int(_num(f.get('wshearSpd')) or 0)}KT"
                        if _num(f.get("wshearHgt")) is not None
                        else None
                    ),
                }
            )
        )
    issued = _parse_iso(t.get("issueTime"))
    return _drop_none(
        {
            "raw": t.get("rawTAF"),
            "issued": _iso_z(issued) if issued else None,
            "periods": periods,
        }
    )


# --- Aviation: aloft -----------------------------------------------------------

LEVELS_HPA = (925, 850, 700, 600, 500, 400, 300)
_ALOFT_FIELDS = ("temperature", "relative_humidity", "wind_speed", "wind_direction")


def aloft_url(points: Sequence[Point], *, hours: int) -> str:
    hourly = ["freezing_level_height", "temperature_2m"]
    for lvl in LEVELS_HPA:
        hourly += [f"{f}_{lvl}hPa" for f in (*_ALOFT_FIELDS, "geopotential_height")]
    params = {
        "latitude": ",".join(f"{p.lat:.3f}" for p in points),
        "longitude": ",".join(f"{p.lon:.3f}" for p in points),
        "hourly": ",".join(hourly),
        "models": _models_param(p.model for p in points),
        "wind_speed_unit": "kn",
        "timezone": "GMT",
        "timeformat": "unixtime",
        "forecast_hours": hours,
    }
    return f"{FORECAST_URL}?{urllib.parse.urlencode(params)}"


def zero_crossings(profile: Sequence[tuple[float, float]]) -> list[int]:
    """Heights (ft MSL) where temperature crosses 0 °C, bottom up.

    ``profile`` is (height ft MSL, temp °C), any order. A surface already
    below freezing is reported as crossing 0 at the surface height so that
    "freezing from the ground up" is explicit. More than one height means an
    inversion: a warm layer above a cold one (the freezing-rain setup).
    """
    pts = sorted(profile)
    out: list[int] = []
    if pts and pts[0][1] <= 0:
        out.append(round(pts[0][0]))
    for (h1, t1), (h2, t2) in zip(pts, pts[1:], strict=False):
        if (t1 > 0) != (t2 > 0) and t1 != t2:
            out.append(round(h1 + (0 - t1) * (h2 - h1) / (t2 - t1)))
    return [round(h / 100) * 100 for h in out]


def shape_aloft(loc: dict, *, point: Point, at: datetime, series_hours: int) -> dict:
    """One location's aloft data at ``at`` plus a 3-hourly freezing-level series."""
    hourly = loc.get("hourly")
    times = hourly.get("time") if isinstance(hourly, dict) else None
    if not isinstance(times, list) or not times:
        raise FetchError("aloft: no hourly data")
    stamps = [_epoch(t) for t in times]
    idx = min(
        (i for i, s in enumerate(stamps) if s is not None),
        key=lambda i: abs(((stamps[i] or at) - at).total_seconds()),
    )

    models = [point.model, "best_match"] if point.model != "best_match" else ["best_match"]

    def col(name: str) -> list[Any]:
        return _series(hourly, name, len(times), models)

    def own(name: str) -> list[Any]:
        """The preferred model's values only, with no best_match fill."""
        return _series(hourly, name, len(times), [point.model])

    elev_m = _num(loc.get("elevation")) or 0.0
    elev_ft = elev_m * M_TO_FT
    t2m_col = col("temperature_2m")
    gh_cols = {lvl: col(f"geopotential_height_{lvl}hPa") for lvl in LEVELS_HPA}
    t_cols = {lvl: col(f"temperature_{lvl}hPa") for lvl in LEVELS_HPA}

    def profile_at(i: int) -> list[tuple[float, float]]:
        prof: list[tuple[float, float]] = []
        if (t := _num(t2m_col[i])) is not None:
            prof.append((elev_ft, t))
        for lvl in LEVELS_HPA:
            gh, temp = _num(gh_cols[lvl][i]), _num(t_cols[lvl][i])
            if gh is not None and gh > elev_m and temp is not None:
                prof.append((gh * M_TO_FT, temp))
        return prof

    levels = []
    profile = profile_at(idx)
    t2m = _num(t2m_col[idx])
    for lvl in LEVELS_HPA:
        gh = _num(gh_cols[lvl][idx])
        temp = _num(t_cols[lvl][idx])
        if gh is None or gh <= elev_m:
            continue  # below ground here
        ft = gh * M_TO_FT
        wdir = _num(col(f"wind_direction_{lvl}hPa")[idx])
        wspd = _num(col(f"wind_speed_{lvl}hPa")[idx])
        levels.append(
            _drop_none(
                {
                    "hpa": lvl,
                    "ft_msl": round(ft / 100) * 100,
                    "wind": f"{round(wdir) % 360:03d}/{round(wspd)}kt"
                    if wdir is not None and wspd is not None
                    else None,
                    "temp_c": _round(temp),
                    "rh_pct": _round(col(f"relative_humidity_{lvl}hPa")[idx]),
                }
            )
        )
    # The preferred model's own freezing level; where it publishes none (GEM
    # doesn't), the lowest 0 °C crossing in its own profile, so the series
    # never mixes two models' answers.
    fz = own("freezing_level_height")
    series = []
    for i in range(idx, min(len(times), idx + series_hours + 1), 3):
        s = stamps[i]
        if s is None:
            continue
        v = _num(fz[i])
        if v is not None:
            ft = round(v * M_TO_FT / 100) * 100
        else:
            crossings = zero_crossings(profile_at(i))
            if not crossings:
                continue
            ft = crossings[0]
        series.append({"time": _hhmmz(s), "ft_msl": ft})
    return _drop_none(
        {
            "name": point.name,
            "lat": round(point.lat, 2),
            "lon": round(point.lon, 2),
            "valid": _hhmmz(valid) if (valid := stamps[idx]) else None,
            "surface_ft_msl": round(elev_ft),
            "surface_temp_c": _round(t2m),
            "zero_c_crossings_ft_msl": zero_crossings(profile) or None,
            "freezing_level_ft_msl": series or None,
            "levels": levels,
        }
    )


# --- Aviation: balloon soundings ------------------------------------------------
#
# Radiosondes go up at 00Z and 12Z from about 800 sites worldwide. The bundled
# list (raob_stations.json: WMO id, lat, lon, name, and the Iowa State
# Mesonet id where IEM archives the site) comes from NOAA's IGRA station list,
# filtered to sites reporting in 2026. US sites are read from the Mesonet's
# JSON; the rest from the University of Wyoming's archive, which serves CSV
# and turns callers away when busy.

SOUNDING_RADIUS_NM = 200
MAX_SOUNDINGS = 3
SOUNDING_LEVELS_HPA = (850, 700, 500)
# A sounding is published an hour or two after launch; until then, use the one before.
SOUNDING_LAG = timedelta(hours=2)


@dataclass(frozen=True)
class RaobStation:
    wmo: str
    lat: float
    lon: float
    name: str
    iem: str | None = None


def _load_raob_stations() -> list[RaobStation]:
    path = Path(__file__).with_name("raob_stations.json")
    return [RaobStation(*row) for row in json.loads(path.read_text())]


RAOB_STATIONS: list[RaobStation] = _load_raob_stations()


def nearest_raob(
    lat: float, lon: float, *, radius_nm: float = SOUNDING_RADIUS_NM
) -> tuple[float, RaobStation] | None:
    best: tuple[float, RaobStation] | None = None
    for st in RAOB_STATIONS:
        if abs(st.lat - lat) > radius_nm / 60 + 0.1:
            continue
        d = distance_nm((lat, lon), (st.lat, st.lon))
        if d <= radius_nm and (best is None or d < best[0]):
            best = (d, st)
    return best


def sounding_cycles(now: datetime) -> list[datetime]:
    """The two most recent 00Z/12Z launches whose data should be out by now."""
    ready = now - SOUNDING_LAG
    latest = ready.replace(hour=ready.hour - ready.hour % 12, minute=0, second=0, microsecond=0)
    return [latest, latest - timedelta(hours=12)]


def iem_raob_url(station: str, cycle: datetime) -> str:
    return f"{IEM_RAOB_URL}?ts={cycle:%Y%m%d%H%M}&station={station}"


def uwyo_url(wmo: str, cycle: datetime) -> str:
    qs = urllib.parse.urlencode(
        {"datetime": f"{cycle:%Y-%m-%d %H:%M:%S}", "id": wmo, "type": "TEXT:CSV"}
    )
    return f"{UWYO_URL}?{qs}"


# (pressure hPa, height m MSL, temp °C, wind direction °, wind kt)
SoundingRow = tuple[float, float, float | None, float | None, float | None]


def parse_iem_raob(data: Any) -> list[SoundingRow]:
    profiles = data.get("profiles") if isinstance(data, dict) else None
    if not isinstance(profiles, list):
        raise FetchError("unexpected IEM sounding shape")
    if not profiles or not isinstance(profiles[0], dict):
        return []
    rows: list[SoundingRow] = []
    for lv in profiles[0].get("profile") or []:
        if not isinstance(lv, dict):
            continue
        pres, hght = _num(lv.get("pres")), _num(lv.get("hght"))
        if pres is None or hght is None:
            continue
        rows.append((pres, hght, _num(lv.get("tmpc")), _num(lv.get("drct")), _num(lv.get("sknt"))))
    return rows


_MS_TO_KT = 1.943844


def parse_uwyo_csv(text: Any) -> list[SoundingRow]:
    """Wyoming's per-second CSV; an answer that isn't CSV means no sounding."""
    if not isinstance(text, str) or not text.startswith("time,"):
        return []
    rows: list[SoundingRow] = []
    reader = csv.reader(io.StringIO(text))
    header = [h.strip() for h in next(reader)]
    try:
        ip, ih, it = (
            header.index(k) for k in ("pressure_hPa", "geopotential height_m", "temperature_C")
        )
        idr, isp = header.index("wind direction_degree"), header.index("wind speed_m/s")
    except ValueError as exc:
        raise FetchError(f"unexpected Wyoming columns: {exc}") from exc
    for rec in reader:
        if len(rec) < len(header):
            continue
        pres, hght = _num_text(rec[ip]), _num_text(rec[ih])
        if pres is None or hght is None:
            continue
        spd = _num_text(rec[isp])
        rows.append(
            (
                pres,
                hght,
                _num_text(rec[it]),
                _num_text(rec[idr]),
                None if spd is None else spd * _MS_TO_KT,
            )
        )
    return rows


def _num_text(value: str) -> float | None:
    try:
        return float(value)
    except ValueError:
        return None


def sounding_freezing_levels(rows: Sequence[SoundingRow]) -> list[int]:
    """0 °C crossings (ft MSL) in a measured profile, bottom up.

    A balloon reports every second, so a layer sitting near 0 °C crosses it
    over and over by a tenth of a degree. Temperatures are averaged per 100 m
    first, and a pair of crossings less than 1,000 ft apart (a sliver, or
    noise) is dropped. A surface at or below 0 °C reports the surface first,
    as :func:`zero_crossings` does.
    """
    bins: dict[int, list[float]] = {}
    for _p, h, t, _d, _s in rows:
        if t is not None:
            bins.setdefault(int(h // 100), []).append(t)
    if not bins:
        return []
    prof = [((k * 100 + 50) * M_TO_FT, sum(v) / len(v)) for k, v in sorted(bins.items())]
    surface = min((h for _p, h, t, _d, _s in rows if t is not None), default=None)
    first_t = next(
        (t for _p, h, t, _d, _s in sorted(rows, key=lambda r: r[1]) if t is not None), None
    )
    cross: list[float] = []
    for (h1, t1), (h2, t2) in zip(prof, prof[1:], strict=False):
        if (t1 > 0) != (t2 > 0) and t1 != t2:
            x = h1 + (0 - t1) * (h2 - h1) / (t2 - t1)
            if cross and x - cross[-1] < 1000:
                cross.pop()
            else:
                cross.append(x)
    out = [round(h / 100) * 100 for h in cross]
    if surface is not None and first_t is not None and first_t <= 0:
        out.insert(0, round(surface * M_TO_FT / 100) * 100)
    return out


def shape_sounding(
    rows: Sequence[SoundingRow],
    *,
    station: RaobStation,
    cycle: datetime,
    near: str,
    distance: float,
    source: str,
) -> dict:
    levels = []
    for lvl in SOUNDING_LEVELS_HPA:
        cand = [r for r in rows if abs(r[0] - lvl) <= 3 and r[2] is not None]
        if not cand:
            continue
        p, h, t, d, k = min(cand, key=lambda r: abs(r[0] - lvl))
        levels.append(
            _drop_none(
                {
                    "hpa": lvl,
                    "ft_msl": round(h * M_TO_FT / 100) * 100,
                    "temp_c": _round(t),
                    "wind": f"{round(d) % 360:03d}/{round(k)}kt"
                    if d is not None and k is not None
                    else None,
                }
            )
        )
    sfc = min(rows, key=lambda r: r[1])
    return _drop_none(
        {
            "station": f"{station.wmo} {station.name}",
            "near": near,
            "distance_nm": round(distance),
            "launched": _hhmmz(cycle),
            "source": source,
            "surface_ft_msl": round(sfc[1] * M_TO_FT),
            "surface_temp_c": _round(sfc[2]),
            "zero_c_crossings_ft_msl": sounding_freezing_levels(rows) or None,
            "levels": levels or None,
        }
    )


# --- Aviation: hazards ---------------------------------------------------------


def _hundreds(value: Any) -> str | None:
    """G-AIRMET heights in hundreds of feet: '240' is '24000 ft'; 'SFC' and 'FZL' stay."""
    if value is None or value == "":
        return None
    s = str(value).strip().upper()
    if s.isdigit():
        return f"{int(s) * 100} ft"
    return s


def _ft(value: Any) -> str | None:
    v = _num(value)
    return None if v is None else f"{int(v)} ft"


def hazard_areas(
    *,
    gairmet: Any,
    airsigmet: Any,
    isigmet: Any,
    cwa: Any,
    now: datetime,
) -> list[dict]:
    """Every current hazard area, normalised; each keeps its (lat, lon) ring."""
    out: list[dict] = []
    for g in gairmet if isinstance(gairmet, list) else []:
        if not isinstance(g, dict) or g.get("geometryType", g.get("geom")) != "AREA":
            continue
        if g.get("hazard") == "FZLVL":
            continue  # contour lines, not areas
        exp = _epoch(g.get("expireTime"))
        if exp is not None and exp <= now:
            continue
        hz = str(g.get("hazard") or "")
        out.append(
            {
                "ring": ring_of(g.get("coords")),
                "info": _drop_none(
                    {
                        "source": f"G-AIRMET {g.get('product') or ''}".strip(),
                        "hazard": "MULTIPLE FREEZING LEVELS" if hz == "M_FZLVL" else hz,
                        "severity": g.get("severity"),
                        "due_to": g.get("due_to"),
                        "base": _hundreds(g.get("base")),
                        "top": _hundreds(g.get("top")),
                        "freezing_level": (
                            f"{_hundreds(g.get('fzlbase'))} to {_hundreds(g.get('fzltop'))}"
                            if g.get("fzlbase") or g.get("fzltop")
                            else None
                        ),
                        "valid": g.get("validTime"),
                    }
                ),
            }
        )
    for a in airsigmet if isinstance(airsigmet, list) else []:
        if not isinstance(a, dict):
            continue
        start, end = _epoch(a.get("validTimeFrom")), _epoch(a.get("validTimeTo"))
        if (end is not None and end <= now) or (start is not None and start > now):
            continue
        out.append(
            {
                "ring": ring_of(a.get("coords")),
                "info": _drop_none(
                    {
                        "source": a.get("airSigmetType"),
                        "hazard": a.get("hazard"),
                        "base": _ft(a.get("altitudeLow1")),
                        "top": _ft(a.get("altitudeHi1")),
                        "until": _hhmmz(end) if end else None,
                        "text": _clip(a.get("rawAirSigmet"), 300),
                    }
                ),
            }
        )
    for s in isigmet if isinstance(isigmet, list) else []:
        if not isinstance(s, dict) or str(s.get("icaoId") or "").startswith("KKCI"):
            continue  # US domestic SIGMETs already come from airsigmet
        start, end = _epoch(s.get("validTimeFrom")), _epoch(s.get("validTimeTo"))
        if (end is not None and end <= now) or (start is not None and start > now):
            continue
        out.append(
            {
                "ring": ring_of(s.get("coords")),
                "info": _drop_none(
                    {
                        "source": f"SIGMET {s.get('firName') or s.get('firId') or ''}".strip(),
                        "hazard": " ".join(x for x in (s.get("qualifier"), s.get("hazard")) if x),
                        "base": _ft(s.get("base")),
                        "top": _ft(s.get("top")),
                        "until": _hhmmz(end) if end else None,
                        "text": _clip(s.get("rawSigmet"), 300),
                    }
                ),
            }
        )
    for c in cwa if isinstance(cwa, list) else []:
        if not isinstance(c, dict):
            continue
        start, end = _epoch(c.get("validTimeFrom")), _epoch(c.get("validTimeTo"))
        if (end is not None and end <= now) or (start is not None and start > now):
            continue
        out.append(
            {
                "ring": ring_of(c.get("coords")),
                "info": _drop_none(
                    {
                        "source": f"CWA {c.get('name') or c.get('cwsu') or ''}".strip(),
                        "hazard": " ".join(x for x in (c.get("qualifier"), c.get("hazard")) if x),
                        "base": _ft(c.get("base")),
                        "top": _ft(c.get("top")),
                        "until": _hhmmz(end) if end else None,
                        "text": _clip(c.get("rawText"), 300),
                    }
                ),
            }
        )
    return [h for h in out if len(h["ring"]) >= 3]


MAX_HAZARDS = 12


def hazards_touching(
    areas: Sequence[dict], *, stations: Sequence[Point], route: Sequence[tuple[float, float]]
) -> list[dict]:
    """The areas that contain a station or a point on the route, each once."""
    out: list[dict] = []
    for h in areas:
        ring = h["ring"]
        lats = [p[0] for p in ring]
        lons = [p[1] for p in ring]
        box = (min(lats), max(lats), min(lons), max(lons))

        def hit(lat: float, lon: float, box: tuple = box, ring: list = ring) -> bool:
            return box[0] <= lat <= box[1] and box[2] <= lon <= box[3] and inside(lat, lon, ring)

        at = [s.name for s in stations if hit(s.lat, s.lon)]
        on_route = any(hit(lat, lon) for lat, lon in route)
        if at or on_route:
            info = dict(h["info"])
            if at:
                info["covers"] = at
            if on_route:
                info["on_route"] = True
            out.append(info)
    return out[:MAX_HAZARDS]


PIREP_RADIUS_NM = 40
MAX_PIREPS = 10


def nearby_pireps(data: Any, *, check: Sequence[tuple[float, float]], now: datetime) -> list[dict]:
    """PIREPs within ``PIREP_RADIUS_NM`` of any check point, newest first.

    Reports of icing or turbulence come before plain ones at the cap.
    """
    rows: list[tuple[bool, datetime, dict]] = []
    for p in data if isinstance(data, list) else []:
        if not isinstance(p, dict):
            continue
        lat, lon, obs = _num(p.get("lat")), _num(p.get("lon")), _epoch(p.get("obsTime"))
        if lat is None or lon is None or obs is None or not p.get("rawOb"):
            continue
        if not any(distance_nm((lat, lon), c) <= PIREP_RADIUS_NM for c in check):
            continue
        notable = bool(p.get("icgInt1") or (p.get("tbInt1") not in (None, "", "NEG")))
        rows.append(
            (
                notable,
                obs,
                {
                    "age_min": int((now - obs).total_seconds() // 60),
                    "aircraft": p.get("acType") or None,
                    "raw": _clip(p.get("rawOb"), 200),
                },
            )
        )
    rows.sort(key=lambda r: (not r[0], -r[1].timestamp()))
    picked = rows[:MAX_PIREPS]
    picked.sort(key=lambda r: -r[1].timestamp())
    return [_drop_none(r[2]) for r in picked]


# --- Service -------------------------------------------------------------------


def _by_icao(rows: Any) -> dict[str, dict]:
    """aviationweather.gov rows keyed by upper-case ICAO id; junk skipped."""
    if not isinstance(rows, list):
        return {}
    return {
        r["icaoId"].upper(): r
        for r in rows
        if isinstance(r, dict) and isinstance(r.get("icaoId"), str)
    }


def _elev_ft(row: dict | None) -> int | None:
    """Station elevation (the feeds give metres) in feet."""
    m = _num(row.get("elev")) if row else None
    return None if m is None else round(m * M_TO_FT)


class Weather:
    """Builds both payloads with per-feed caching. Thread-safe."""

    GEOCODE_HIT_TTL = 24 * 3600.0
    GEOCODE_MISS_TTL = 3600.0
    FORECAST_TTL = 15 * 60.0
    ALERTS_TTL = 5 * 60.0
    METAR_TTL = 5 * 60.0
    TAF_TTL = 15 * 60.0
    STATION_TTL = 24 * 3600.0
    ALOFT_TTL = 30 * 60.0
    HAZARD_TTL = 10 * 60.0
    PIREP_TTL = 10 * 60.0
    OFFICIAL_TTL = 30 * 60.0
    OBS_TTL = 10 * 60.0
    AFD_TTL = 30 * 60.0
    SOUNDING_TTL = 12 * 3600.0
    SOUNDING_MISS_TTL = 20 * 60.0

    # Points for aloft data: every station plus route points this far apart,
    # with at most MAX_ALOFT_POINTS in all. Hazard checks use a finer spacing.
    ALOFT_SPACING_NM = 75.0
    MAX_ALOFT_POINTS = 10
    HAZARD_SPACING_NM = 15.0
    MAX_HOURS_AHEAD = 48
    FREEZING_SERIES_HOURS = 12

    def __init__(
        self,
        fetch: Fetch = default_fetch,
        *,
        clock: Callable[[], float] = time.monotonic,
        log: Any = None,
    ) -> None:
        self._fetch = fetch
        self._cache = TTLCache(clock=clock)
        self._log = log

    def _warn(self, fmt: str, *args: Any) -> None:
        if self._log is not None:
            self._log.warning(fmt, *args)

    # -- places --

    def place(self, query: str) -> Place | None:
        key = "geo:" + query.strip().casefold()

        return self._cache.get(
            key,
            lambda p: self.GEOCODE_HIT_TTL if p is not None else self.GEOCODE_MISS_TTL,
            lambda: geocode(self._fetch, query.strip()),
        )

    # -- ground --

    def ground(self, query: str, *, days: int = 7, units: str = "metric", now: datetime) -> dict:
        days = max(1, min(16, int(days)))
        units = units if units in UNITS else "metric"
        try:
            place = self.place(query)
        except FetchError as exc:
            self._warn("weather: geocode failed for %r: %s", query, exc)
            return {"error": "place lookup is unavailable right now"}
        if place is None:
            return {"error": "couldn't find that place"}

        model, model_label = model_for_country(place.country_code)
        periods = min(MAX_OFFICIAL_PERIODS, days * 2)
        lat, lon = place.lat, place.lon
        feeds: dict[str, Callable[[], Any]] = {
            "forecast": lambda: self._cache.get(
                f"fc:{lat:.2f},{lon:.2f}:{days}:{units}:{model}",
                self.FORECAST_TTL,
                lambda: shape_forecast(
                    self._fetch(forecast_url(place, days=days, units=units, model=model)), model
                ),
            ),
        }
        cc = place.country_code
        if cc == "US":
            feeds["alerts"] = lambda: self._cache.get(
                f"nws:{lat:.2f},{lon:.2f}",
                self.ALERTS_TTL,
                lambda: self._fetch(nws_alerts_url(lat, lon)),
            )
            nws_units = "us" if units == "imperial" else "si"
            feeds["nws_forecast"] = lambda: self._cache.get(
                f"nwsfc:{lat:.2f},{lon:.2f}:{nws_units}",
                self.OFFICIAL_TTL,
                lambda: self._fetch(f"{self._nws_point(lat, lon)['forecast']}?units={nws_units}"),
            )
            feeds["nws_hourly"] = lambda: self._cache.get(
                f"nwshr:{lat:.2f},{lon:.2f}:{nws_units}",
                self.OFFICIAL_TTL,
                lambda: self._fetch(
                    f"{self._nws_point(lat, lon)['forecastHourly']}?units={nws_units}"
                ),
            )
            feeds["nws_observed"] = lambda: self._cache.get(
                f"nwsobs:{lat:.2f},{lon:.2f}",
                self.OBS_TTL,
                lambda: self._fetch(
                    nws_first_station(
                        self._cache.get(
                            f"nwsstn:{lat:.2f},{lon:.2f}",
                            self.STATION_TTL,
                            lambda: self._fetch(self._nws_point(lat, lon)["observationStations"]),
                        )
                    )
                    + "/observations/latest"
                ),
            )
        elif cc == "CA":
            feeds["alerts"] = lambda: self._cache.get(
                f"eccc:{lat:.2f},{lon:.2f}",
                self.ALERTS_TTL,
                lambda: self._fetch(eccc_alerts_url(lat, lon)),
            )
            feeds["environment_canada"] = lambda: self._cache.get(
                f"citypage:{lat:.2f},{lon:.2f}", self.OBS_TTL, lambda: self._citypage(lat, lon)
            )
        else:
            feeds["observed"] = lambda: self._cache.get(
                f"metarbox:{lat:.2f},{lon:.2f}",
                self.METAR_TTL,
                lambda: self._fetch(metar_bbox_url(lat, lon)),
            )
        results, unavailable = self._run(feeds, "weather")

        out: dict[str, Any] = {"place": place.name, "units": UNITS[units]}
        official: dict | None = None
        observed: dict | None = None
        if "nws_forecast" in results:
            try:
                official = shape_nws_forecast(results["nws_forecast"], periods=periods)
                official = {"source": "US National Weather Service", **official}
            except FetchError as exc:
                self._warn("weather: NWS forecast unparseable: %s", exc)
                unavailable.append("nws_forecast")
        if "nws_hourly" in results:
            try:
                hourly = shape_nws_hourly(results["nws_hourly"], now=now)
                if hourly:
                    official = {"source": "US National Weather Service", **(official or {})}
                    official["hourly"] = hourly
            except FetchError as exc:
                self._warn("weather: NWS hourly unparseable: %s", exc)
                unavailable.append("nws_hourly")
        if "nws_observed" in results:
            try:
                observed = shape_nws_observation(results["nws_observed"], units=units, now=now)
                observed = observed and {"source": "NWS (measured)", **observed}
            except FetchError as exc:
                self._warn("weather: NWS observation unparseable: %s", exc)
                unavailable.append("nws_observed")
        if page := results.get("environment_canada"):
            official = shape_eccc_forecast(page, periods=periods)
            official = official and {"source": "Environment Canada", **official}
            if official and (hourly := shape_eccc_hourly(page, now=now)):
                official["hourly"] = hourly
                official["hourly_note"] = "hourly times are UTC"
            observed = shape_eccc_observation(page, units=units, now=now)
            observed = observed and {"source": "Environment Canada (measured)", **observed}
        if "observed" in results:
            observed = nearest_metar_observation(
                results["observed"], lat=lat, lon=lon, units=units, now=now
            )
            observed = observed and {"source": "nearest airport METAR (measured)", **observed}
        if official:
            out["official_forecast"] = official
        if observed:
            out["observed_now"] = observed
        if "forecast" in results:
            out["model"] = model_label
            out.update(results["forecast"])
        if "alerts" in results:
            try:
                out["alerts"] = (
                    parse_nws_alerts(results["alerts"], now=now)
                    if cc == "US"
                    else parse_eccc_alerts(results["alerts"], lat=lat, lon=lon, now=now)
                )
            except FetchError as exc:
                self._warn("weather: alerts unparseable: %s", exc)
                unavailable.append("alerts")
        elif "alerts" not in feeds:
            out["alerts_note"] = "official alerts are only checked in the US and Canada"
        if "forecast" not in results and not official and not observed:
            return {"error": "no forecast source is answering right now"}
        if unavailable:
            out["unavailable"] = sorted(unavailable)
        return out

    def _citypage(self, lat: float, lon: float) -> dict | None:
        """The nearest Environment Canada city page's properties, or None."""
        for pad in (0.4, 1.2):
            page = nearest_citypage(self._fetch(eccc_citypage_url(lat, lon, pad)), lat=lat, lon=lon)
            if page is not None:
                return page
        return None

    def _nws_point(self, lat: float, lon: float) -> dict[str, str]:
        """The NWS gridpoint URLs for a point; raises when the NWS has none."""
        got = self._cache.get(
            f"nwspt:{lat:.2f},{lon:.2f}",
            self.STATION_TTL,
            lambda: parse_nws_points(self._fetch(nws_points_url(lat, lon))),
        )
        if not got:
            raise FetchError("NWS has no gridpoint here")
        return got

    # -- aviation --

    def _stations(self, ids: Sequence[str]) -> dict[str, dict]:
        key = "stn:" + ",".join(sorted(ids))
        data = self._cache.get(
            key,
            self.STATION_TTL,
            lambda: self._fetch(f"{AWC}/stationinfo?ids={','.join(ids)}&format=json"),
        )
        out: dict[str, dict] = {}
        for s in data if isinstance(data, list) else []:
            if isinstance(s, dict) and isinstance(s.get("icaoId"), str):
                out[s["icaoId"].upper()] = s
        return out

    def aviation(
        self,
        stations: Sequence[str],
        *,
        route: bool = False,
        hours_ahead: int = 0,
        now: datetime,
    ) -> dict:
        ids, rejected = normalize_stations(stations)
        if not ids:
            return {"error": "give one or more ICAO airport identifiers, e.g. KBOS or CYYZ"}
        hours_ahead = max(0, min(self.MAX_HOURS_AHEAD, int(hours_ahead)))

        def awc(name: str, path: str, ttl: float) -> Callable[[], Any]:
            return lambda: self._cache.get(
                f"{name}:{path}", ttl, lambda: self._fetch(f"{AWC}/{path}")
            )

        # The station list, METARs and TAFs come together; each carries the
        # airport's position, so losing the station list costs nothing.
        asked = ",".join(ids)
        first, unavailable = self._run(
            {
                "stationinfo": lambda: self._stations(ids),
                "metar": awc("metar", f"metar?ids={asked}&format=json", self.METAR_TTL),
                "taf": awc("taf", f"taf?ids={asked}&format=json", self.TAF_TTL),
            },
            "aviation",
        )
        info: dict[str, dict] = first.get("stationinfo") or {}
        metars = _by_icao(first.get("metar"))
        tafs = _by_icao(first.get("taf"))

        found: list[Point] = []
        for sid in ids:
            for src in (info.get(sid), metars.get(sid), tafs.get(sid)):
                lat, lon = (_num(src.get("lat")), _num(src.get("lon"))) if src else (None, None)
                if lat is not None and lon is not None:
                    found.append(Point(sid, lat, lon, model_for_station(sid)))
                    break
        missing = [sid for sid in ids if sid not in {p.name for p in found}]
        if not found:
            if len(unavailable) == 3:
                return {"error": "aviationweather.gov is not answering right now"}
            return {"error": f"no weather station found for {', '.join(ids)}"}

        stops = [(p.lat, p.lon) for p in found]
        use_route = route and len(found) >= 2
        aloft_points = self._aloft_points(found) if use_route else list(found)
        check = along(stops, self.HAZARD_SPACING_NM) if use_route else stops
        at = now.replace(minute=0, second=0, microsecond=0) + timedelta(hours=hours_ahead)
        hours = hours_ahead + self.FREEZING_SERIES_HOURS + 2

        pad = 1.0
        lats = [c[0] for c in check]
        lons = [c[1] for c in check]
        bbox = f"{min(lats) - pad:.2f},{min(lons) - pad:.2f},{max(lats) + pad:.2f},{max(lons) + pad:.2f}"

        feeds: dict[str, Callable[[], Any]] = {
            "aloft": lambda: self._cache.get(
                "aloft:" + ";".join(f"{p.lat:.2f},{p.lon:.2f}" for p in aloft_points) + f":{hours}",
                self.ALOFT_TTL,
                lambda: self._fetch(aloft_url(aloft_points, hours=hours)),
            ),
            "gairmet": awc("gairmet", "gairmet?format=json", self.HAZARD_TTL),
            "airsigmet": awc("airsigmet", "airsigmet?format=json", self.HAZARD_TTL),
            "isigmet": awc("isigmet", "isigmet?format=json", self.HAZARD_TTL),
            "cwa": awc("cwa", "cwa?format=json", self.HAZARD_TTL),
            "pireps": awc("pirep", f"pirep?bbox={bbox}&age=2&format=json", self.PIREP_TTL),
        }
        # The NWS forecasters' aviation discussion for the departure and
        # destination, when they are in the US.
        # The nearest balloon launch to each end (and the middle of a route).
        anchors = [found[0], found[-1]]
        if use_route:
            anchors.append(aloft_points[len(aloft_points) // 2])
        picks: dict[str, tuple[str, float, RaobStation]] = {}
        for a in [*anchors, *found[1:-1]]:
            hit = nearest_raob(a.lat, a.lon)
            if hit and hit[1].wmo not in picks and len(picks) < MAX_SOUNDINGS:
                picks[hit[1].wmo] = (a.name, hit[0], hit[1])
        for wmo, (_near, _d, st) in picks.items():
            feeds[f"sounding_{wmo}"] = lambda st=st: self._sounding(st, now)
        us = [p for p in found if country_for_station(p.name) == "US"]
        for p in dict.fromkeys(us[:1] + us[-1:]):
            feeds[f"afd_{p.name}"] = lambda p=p: self._afd(p)
        results, more = self._run(feeds, "aviation")
        unavailable += more
        results |= {k: v for k, v in first.items() if k in ("metar", "taf")}

        out: dict[str, Any] = {"units": "ft, kt, SM, °C; times UTC (Z)"}
        out["stations"] = [
            _drop_none(
                {
                    "id": p.name,
                    "name": (info.get(p.name) or metars.get(p.name) or {}).get("site")
                    or (metars.get(p.name) or tafs.get(p.name) or {}).get("name"),
                    "elevation_ft": _elev_ft(info.get(p.name) or metars.get(p.name)),
                    "metar": shape_metar(metars[p.name], now=now) if p.name in metars else None,
                    "taf": shape_taf(tafs[p.name], now=now) if p.name in tafs else None,
                    "no_taf": True if "taf" in results and p.name not in tafs else None,
                }
            )
            for p in found
        ]

        if "aloft" in results:
            try:
                out["aloft"] = self._shape_aloft(results["aloft"], aloft_points, at=at)
                used = dict.fromkeys(
                    model_for_country(country_for_station(p.name))[1] for p in found
                )
                out["aloft_source"] = (
                    "model forecast via Open-Meteo, not an observed sounding: " + "; ".join(used)
                )
            except FetchError as exc:
                self._warn("aviation: aloft unparseable: %s", exc)
                unavailable.append("aloft")

        hazard_feeds = ("gairmet", "airsigmet", "isigmet", "cwa")
        if any(f in results for f in hazard_feeds):
            areas = hazard_areas(
                gairmet=results.get("gairmet"),
                airsigmet=results.get("airsigmet"),
                isigmet=results.get("isigmet"),
                cwa=results.get("cwa"),
                now=now,
            )
            out["hazards"] = hazards_touching(
                areas, stations=found, route=check if use_route else []
            )
            out["hazards_note"] = (
                "G-AIRMETs, AIRMETs and CWAs cover the US only; SIGMETs are worldwide"
            )
        if "pireps" in results:
            out["pireps"] = nearby_pireps(results["pireps"], check=check, now=now)
        soundings = []
        for wmo, (near, dist, st) in picks.items():
            got = results.get(f"sounding_{wmo}")
            if got:
                cycle, rows, source = got
                soundings.append(
                    shape_sounding(
                        rows, station=st, cycle=cycle, near=near, distance=dist, source=source
                    )
                )
        if soundings:
            out["soundings"] = soundings
            out["soundings_note"] = (
                "measured by weather balloons at the launch time shown; the atmosphere "
                "has moved on since, so compare with the model aloft data"
            )
        elif not picks:
            out["soundings_note"] = f"no balloon launch site within {SOUNDING_RADIUS_NM} NM"
        discussions: dict[str, dict] = {}
        for name in [k for k in results if k.startswith("afd_")]:
            try:
                got = parse_afd_aviation(results[name])
            except FetchError as exc:
                self._warn("aviation: %s unparseable: %s", name, exc)
                unavailable.append(name)
                continue
            if got:
                discussions.setdefault(got.get("office") or name, got)
        if discussions:
            out["nws_aviation_discussion"] = list(discussions.values())

        if missing:
            out["not_found"] = missing
        if rejected:
            out["ignored"] = rejected
        if route and len(found) < 2:
            out["route_note"] = "a route needs at least two airports that were found"
        if unavailable:
            out["unavailable"] = sorted(unavailable)
        return out

    def _sounding(
        self, st: RaobStation, now: datetime
    ) -> tuple[datetime, list[SoundingRow], str] | None:
        """The latest published sounding from a site, or None if neither of
        the last two launches is out."""
        for cycle in sounding_cycles(now):
            if st.iem:
                url, parse = iem_raob_url(st.iem, cycle), parse_iem_raob
                source = "NWS radiosonde via Iowa State Mesonet"
            else:
                url, parse = uwyo_url(st.wmo, cycle), parse_uwyo_csv
                source = "radiosonde via University of Wyoming"
            rows = self._cache.get(
                f"raob:{st.wmo}:{cycle:%Y%m%d%H}",
                lambda r: self.SOUNDING_TTL if r else self.SOUNDING_MISS_TTL,
                lambda url=url, parse=parse: parse(self._fetch(url)),
            )
            if rows:
                return cycle, rows, source
        return None

    def _afd(self, p: Point) -> Any:
        office = self._nws_point(p.lat, p.lon).get("office")
        if not office:
            raise FetchError(f"no NWS office for {p.name}")
        return self._cache.get(
            f"afd:{office}", self.AFD_TTL, lambda: self._fetch(nws_afd_url(office))
        )

    def _aloft_points(self, found: Sequence[Point]) -> list[Point]:
        """The stations plus points between them, at most MAX_ALOFT_POINTS in all.

        Points sit about ALOFT_SPACING_NM apart; a long route spreads them
        wider rather than dropping its far end.
        """
        legs = [
            distance_nm((a.lat, a.lon), (b.lat, b.lon))
            for a, b in zip(found, found[1:], strict=False)
        ]
        room = max(0, self.MAX_ALOFT_POINTS - len(found))
        spacing = self.ALOFT_SPACING_NM
        while sum(max(0, math.ceil(leg / spacing) - 1) for leg in legs) > room:
            spacing *= 1.25
        points: list[Point] = [found[0]]
        for (a, b), leg in zip(zip(found, found[1:], strict=False), legs, strict=True):
            steps = max(1, math.ceil(leg / spacing))
            for i in range(1, steps):
                lat, lon = intermediate((a.lat, a.lon), (b.lat, b.lon), i / steps)
                near = a if i / steps < 0.5 else b
                name = f"{a.name}-{b.name} {round(leg * i / steps)} NM"
                points.append(Point(name, lat, lon, near.model))
            points.append(b)
        return points

    def _shape_aloft(self, data: Any, points: Sequence[Point], *, at: datetime) -> list[dict]:
        locs = data if isinstance(data, list) else [data]
        if len(locs) != len(points) or not all(isinstance(loc, dict) for loc in locs):
            raise FetchError("aloft: location count mismatch")
        return [
            shape_aloft(loc, point=p, at=at, series_hours=self.FREEZING_SERIES_HOURS)
            for loc, p in zip(locs, points, strict=True)
        ]

    def _run(
        self, feeds: dict[str, Callable[[], Any]], tag: str
    ) -> tuple[dict[str, Any], list[str]]:
        """Run feeds concurrently; failures land in the second value by name."""
        results: dict[str, Any] = {}
        unavailable: list[str] = []
        with ThreadPoolExecutor(max_workers=len(feeds), thread_name_prefix=tag) as pool:
            futures = {name: pool.submit(fn) for name, fn in feeds.items()}
            for name, fut in futures.items():
                try:
                    results[name] = fut.result()
                except (FetchError, KeyError, TypeError, ValueError) as exc:
                    self._warn("%s: %s unavailable: %s", tag, name, exc)
                    unavailable.append(name)
        return results, unavailable
