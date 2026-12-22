"""Ground and aviation weather: parsing, geometry, payloads, caching, wiring.

Fixtures under ``fixtures/weather/`` are real responses captured on
2026-12-04 around 19:10Z from aviationweather.gov, api.weather.gov,
api.weather.gc.ca and Open-Meteo. No network.
"""

from __future__ import annotations

import json
import urllib.parse
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from llm import weather as wx
from llm import weather_tools
from llm.weather import FetchError, Point

from .conftest import make_registry_side_effect

FIXTURES = Path(__file__).parent / "fixtures" / "weather"
NOW = datetime(2026, 12, 4, 19, 15, tzinfo=UTC)

BOS = (42.3606, -71.0097)
JFK = (40.6399, -73.7787)


def fixture(name: str) -> Any:
    return json.loads((FIXTURES / name).read_text())


# --- Geometry ---------------------------------------------------------------


def test_distance_boston_to_jfk_is_about_160_nm() -> None:
    # Published great-circle distance BOS-JFK: 162 NM.
    assert 158 < wx.distance_nm(BOS, JFK) < 166


def test_intermediate_is_on_the_way_and_halves_the_distance() -> None:
    mid = wx.intermediate(BOS, JFK, 0.5)
    whole = wx.distance_nm(BOS, JFK)
    assert wx.distance_nm(BOS, mid) == pytest.approx(whole / 2, rel=1e-6)
    assert wx.distance_nm(mid, JFK) == pytest.approx(whole / 2, rel=1e-6)


def test_along_spaces_points_no_wider_than_asked_and_ends_at_the_stop() -> None:
    pts = wx.along([BOS, JFK], 15.0)
    assert pts[0] == BOS
    assert wx.distance_nm(pts[-1], JFK) < 1e-6
    gaps = [wx.distance_nm(a, b) for a, b in zip(pts, pts[1:], strict=False)]
    assert max(gaps) <= 15.0
    assert len(pts) == 12  # ceil(162 / 15) = 11 steps


def test_inside_square_and_outside() -> None:
    sq = [(0.0, 0.0), (0.0, 10.0), (10.0, 10.0), (10.0, 0.0)]
    assert wx.inside(5, 5, sq)
    assert not wx.inside(15, 5, sq)
    assert not wx.inside(5, -1, sq)


# --- Flight category, ceiling, visibility -------------------------------------


@pytest.mark.parametrize(
    ("ceiling", "vis", "cat"),
    [
        (499, 10, "LIFR"),
        (500, 10, "IFR"),
        (999, 10, "IFR"),
        (1000, 10, "MVFR"),
        (3000, 10, "MVFR"),
        (3001, 10, "VFR"),
        (None, 0.75, "LIFR"),
        (None, 1, "IFR"),
        (None, 2.5, "IFR"),
        (None, 3, "MVFR"),
        (None, 5, "MVFR"),
        (None, 6, "VFR"),
        (5000, 2, "IFR"),  # the worse of the two decides
        (None, None, None),
    ],
)
def test_flight_category_follows_faa_thresholds(ceiling, vis, cat) -> None:
    assert wx.flight_category(ceiling, vis) == cat


def test_ceiling_is_lowest_broken_or_overcast_layer_not_scattered() -> None:
    clouds = [
        {"cover": "SCT", "base": 700},
        {"cover": "BKN", "base": 1500},
        {"cover": "OVC", "base": 900},
    ]
    assert wx.ceiling_ft(clouds) == 900
    assert wx.ceiling_ft([{"cover": "FEW", "base": 300}]) is None
    assert wx.ceiling_ft([], vert_vis=200) == 200


def test_visibility_plus_values_keep_more_than() -> None:
    assert wx._vis_sm("10+") == 10.0
    assert wx._vis_out("10+") == "10+"
    assert wx._vis_out(2.5) == 2.5


# --- METAR / TAF ---------------------------------------------------------------


def test_metar_shape_from_live_kbos() -> None:
    kbos = next(m for m in fixture("metar.json") if m["icaoId"] == "KBOS")
    out = wx.shape_metar(kbos, now=NOW)

    assert out["raw"].startswith("METAR KBOS 041854Z")
    assert out["flight_category"] == "VFR"
    assert out["observed"] == "2026-12-04T18:54Z"
    assert out["age_min"] == 21
    assert out["wind"] == "080/9kt"
    assert out["visibility_sm"] == "10+"
    assert out["ceiling_ft_agl"] == 22000
    assert out["clouds"] == "FEW170 OVC220"


def test_metar_without_fltcat_gets_one_computed() -> None:
    m = {"rawOb": "X", "visib": 2, "clouds": [{"cover": "OVC", "base": 800}]}
    assert wx.shape_metar(m, now=NOW)["flight_category"] == "IFR"


def test_taf_drops_periods_already_over_and_decodes_the_rest() -> None:
    kbos = next(t for t in fixture("taf.json") if t["icaoId"] == "KBOS")
    later = NOW + timedelta(hours=12)  # 0715Z on the 5th
    periods = wx.shape_taf(kbos, now=later)["periods"]

    assert all(p["to"] > "050715Z" for p in periods)
    tempo = next(p for p in periods if p.get("change") == "TEMPO")
    assert tempo["flight_category"] == "LIFR"  # 2SM BR OVC004
    assert tempo["ceiling_ft_agl"] == 400


# --- Aloft ---------------------------------------------------------------------


def test_zero_crossings_single_level() -> None:
    # 10 °C at the surface, -10 °C at 10,000 ft: 0 °C at 5,000 ft.
    assert wx.zero_crossings([(0, 10.0), (10000, -10.0)]) == [5000]


def test_zero_crossings_show_a_warm_layer_aloft() -> None:
    # Freezing-rain setup: cold at the ground, warm nose, cold again above.
    profile = [(0, -2.0), (2000, -1.0), (4000, 3.0), (8000, -5.0)]
    assert wx.zero_crossings(profile) == [0, 2500, 5500]


def _aloft_location(*, elevation: float, times: list[int], t2m: float, fz_m: float) -> dict:
    hourly: dict[str, list[Any]] = {
        "time": times,
        "freezing_level_height": [fz_m + 100 * i for i in range(len(times))],
        "temperature_2m": [t2m] * len(times),
    }
    heights = {925: 760, 850: 1500, 700: 3000, 600: 4200, 500: 5600, 400: 7200, 300: 9200}
    temps = {925: 8, 850: 4, 700: -6, 600: -12, 500: -22, 400: -34, 300: -48}
    for lvl, gh in heights.items():
        hourly[f"geopotential_height_{lvl}hPa"] = [gh] * len(times)
        hourly[f"temperature_{lvl}hPa"] = [temps[lvl]] * len(times)
        hourly[f"wind_speed_{lvl}hPa"] = [20.4] * len(times)
        hourly[f"wind_direction_{lvl}hPa"] = [271] * len(times)
        hourly[f"relative_humidity_{lvl}hPa"] = [90] * len(times)
    return {"elevation": elevation, "hourly": hourly}


def test_shape_aloft_freezing_level_series_and_levels() -> None:
    start = int(NOW.replace(minute=0).timestamp())
    times = [start + 3600 * i for i in range(16)]
    loc = _aloft_location(elevation=3.0, times=times, t2m=12.0, fz_m=3500.0)
    out = wx.shape_aloft(
        loc, point=Point("KBOS", *BOS), at=NOW + timedelta(hours=2), series_hours=12
    )

    assert out["valid"] == "042100Z"
    # 3500 m is 11,483 ft; the series starts at the valid hour, every 3 h.
    assert out["freezing_level_ft_msl"][0] == {"time": "042100Z", "ft_msl": 12100}
    assert [s["time"] for s in out["freezing_level_ft_msl"]] == [
        "042100Z",
        "050000Z",
        "050300Z",
        "050600Z",
        "050900Z",
    ]
    lvl850 = next(lv for lv in out["levels"] if lv["hpa"] == 850)
    assert lvl850 == {"hpa": 850, "ft_msl": 4900, "wind": "271/20kt", "temp_c": 4, "rh_pct": 90}
    # 4 °C at 1500 m and -6 °C at 3000 m: 0 °C at 2100 m, about 6,900 ft.
    assert out["zero_c_crossings_ft_msl"] == [6900]


def test_shape_aloft_skips_levels_below_the_ground() -> None:
    start = int(NOW.replace(minute=0).timestamp())
    loc = _aloft_location(elevation=1600.0, times=[start], t2m=0.0, fz_m=1600.0)
    out = wx.shape_aloft(loc, point=Point("KDEN", 39.86, -104.67), at=NOW, series_hours=12)

    assert [lv["hpa"] for lv in out["levels"]] == [700, 600, 500, 400, 300]


# --- Hazards and PIREPs --------------------------------------------------------


def _areas(now: datetime = NOW) -> list[dict]:
    return wx.hazard_areas(
        gairmet=fixture("gairmet.json"),
        airsigmet=fixture("airsigmet.json"),
        isigmet=[],
        cwa=[],
        now=now,
    )


def test_icing_gairmet_covering_a_station_reports_its_freezing_band() -> None:
    station = Point("KMGW", 39.5, -80.5)  # inside the 2C icing area
    hits = wx.hazards_touching(_areas(), stations=[station], route=[])

    ice = next(h for h in hits if h["hazard"] == "ICE")
    assert ice["covers"] == ["KMGW"]
    assert ice["freezing_level"] == "9000 ft to 14000 ft"
    assert ice["base"] == "FZL"
    assert ice["top"] == "24000 ft"
    assert "on_route" not in ice


def test_hazard_on_the_route_but_not_at_either_end_is_reported() -> None:
    ends = [Point("A", 38.0, -82.5), Point("B", 41.0, -78.0)]
    route = wx.along([(38.0, -82.5), (41.0, -78.0)], 15.0)
    hits = wx.hazards_touching(_areas(), stations=ends, route=route)

    ice = [h for h in hits if h["hazard"] == "ICE"]
    assert ice and ice[0].get("on_route") is True


def test_expired_hazards_are_dropped() -> None:
    later = NOW + timedelta(hours=6)  # every fixture G-AIRMET expires 21Z
    assert not [a for a in _areas(later) if a["info"]["source"].startswith("G-AIRMET")]


def test_freezing_level_contour_lines_are_not_areas() -> None:
    assert not [a for a in _areas() if a["info"]["hazard"] == "FZLVL"]


def test_pireps_near_the_route_only_and_newest_first() -> None:
    near_pou = [(41.79, -74.35)]  # the POU report
    out = wx.nearby_pireps(fixture("pirep.json"), check=near_pou, now=NOW)

    assert out
    assert "POU UA" in out[0]["raw"]
    assert all(r["age_min"] >= 0 for r in out)
    assert wx.nearby_pireps(fixture("pirep.json"), check=[(0.0, 0.0)], now=NOW) == []


# --- Ground: forecast and alerts -----------------------------------------------


def test_shape_forecast_from_live_toronto() -> None:
    out = wx.shape_forecast(fixture("openmeteo_forecast_toronto.json"))

    assert out["timezone"] == "America/Toronto"
    assert out["now"]["condition"] == "overcast"
    assert out["now"]["temp"] == 8
    assert out["now"]["feels_like"] == 3
    assert out["now"]["wind"] == "E 26 gusting 47"
    assert [h["precip_chance_pct"] for h in out["next_24h"]] == [11, 49, 85]
    assert out["next_24h"][2]["condition"] == "drizzle"
    day = out["days"][0]
    assert (day["high"], day["low"], day["precip"]) == (10, 4, 5.5)
    assert day["sunset"] == "16:41"
    assert "snow" not in day  # 0 cm is left out


def test_wind_without_a_real_gust_has_no_gust() -> None:
    assert wx._wind(20, 270, 25) == "W 20"
    assert wx._wind(20, 270, 30) == "W 20 gusting 30"


def test_shape_forecast_rejects_an_empty_answer() -> None:
    with pytest.raises(FetchError):
        wx.shape_forecast({"latitude": 1})


def test_nws_alerts_most_severe_first_and_ended_dropped() -> None:
    data = fixture("nws_alerts_ak.json")
    alerts = wx.parse_nws_alerts(data, now=NOW)
    assert alerts[0]["severity"] == "Severe"
    assert alerts[-1]["severity"] == "Moderate"

    # The Winter Weather Advisory ends 15:00 AKST (00:00Z on the 5th).
    later = datetime(2026, 12, 5, 0, 30, tzinfo=UTC)
    events = [a["event"] for a in wx.parse_nws_alerts(data, now=later)]
    assert "Winter Weather Advisory" not in events
    assert "Winter Storm Watch" in events


def test_eccc_alert_only_for_the_area_containing_the_point_and_not_ended() -> None:
    data = fixture("eccc_alerts.json")
    val_dor = wx.parse_eccc_alerts(data, lat=48.10, lon=-77.78, now=NOW)
    assert [a["area"] for a in val_dor] == ["Val d'Or - Louvicourt area"]
    assert val_dor[0]["event"] == "special weather statement"

    # (48.9, -78.0) is in the Amos area, whose statement has ended.
    assert wx.parse_eccc_alerts(data, lat=48.9, lon=-78.0, now=NOW) == []


# --- Geocoding -------------------------------------------------------------------

PORTLANDS = {
    "results": [
        {
            "name": "Portland",
            "latitude": 45.52,
            "longitude": -122.68,
            "country_code": "US",
            "admin1": "Oregon",
            "timezone": "America/Los_Angeles",
        },
        {
            "name": "Portland",
            "latitude": 43.66,
            "longitude": -70.26,
            "country_code": "US",
            "admin1": "Maine",
            "timezone": "America/New_York",
        },
    ]
}


def test_geocode_qualifier_picks_the_matching_region() -> None:
    urls: list[str] = []

    def fetch(url: str) -> Any:
        urls.append(url)
        return PORTLANDS

    place = wx.geocode(fetch, "Portland, Maine")
    assert place is not None
    assert place.name == "Portland, Maine"
    assert place.country_code == "US"
    q = urllib.parse.parse_qs(urllib.parse.urlsplit(urls[0]).query)
    assert q["name"] == ["Portland"]  # the qualifier is not sent


def test_geocode_without_qualifier_takes_the_first() -> None:
    place = wx.geocode(lambda _u: PORTLANDS, "Portland")
    assert place is not None and place.name == "Portland, Oregon"


def test_geocode_miss_is_none() -> None:
    assert wx.geocode(lambda _u: {"generationtime_ms": 1}, "Nowhereville") is None


# --- The service: routing, caching, failure isolation ---------------------------

TORONTO = {
    "name": "Toronto",
    "latitude": 43.65,
    "longitude": -79.38,
    "country_code": "CA",
    "admin1": "Ontario",
    "timezone": "America/Toronto",
}
BOSTON = {**TORONTO, "name": "Boston", "admin1": "Massachusetts", "country_code": "US"}
PARIS = {**TORONTO, "name": "Paris", "admin1": "Île-de-France", "country_code": "FR"}


NWS_ROUTES: dict[str, Any] = {
    f"{wx.NWS_API}/points/": fixture("nws_points_boston.json"),
    f"{wx.NWS_API}/gridpoints/BOX/71,101/forecast/hourly": fixture("nws_hourly_boston_si.json"),
    f"{wx.NWS_API}/gridpoints/BOX/71,101/forecast": fixture("nws_forecast_boston_si.json"),
    f"{wx.NWS_API}/gridpoints/BOX/71,101/stations": fixture("nws_stations_box.json"),
    f"{wx.NWS_API}/stations/KBOS/observations/latest": fixture("nws_obs_kbos.json"),
    f"{wx.NWS_API}/products/types/AFD/locations/BOX/latest": fixture("nws_afd_box.json"),
}


class Router:
    """A fake fetch: URL prefix → response, counting calls."""

    def __init__(self, routes: dict[str, Any]) -> None:
        self.routes = routes
        self.calls: list[str] = []

    def __call__(self, url: str) -> Any:
        self.calls.append(url)
        for prefix, value in self.routes.items():
            if url.startswith(prefix):
                if isinstance(value, Exception):
                    raise value
                return value(url) if callable(value) else value
        raise AssertionError(f"unexpected fetch {url}")

    def count(self, prefix: str) -> int:
        return sum(1 for c in self.calls if c.startswith(prefix))


class Clock:
    def __init__(self) -> None:
        self.t = 1000.0

    def __call__(self) -> float:
        return self.t


def _ground_router(geo: dict) -> Router:
    return Router(
        {
            wx.GEOCODE_URL: {"results": [geo]},
            wx.FORECAST_URL: fixture("openmeteo_forecast_toronto.json"),
            wx.NWS_ALERTS_URL: fixture("nws_alerts_ak.json"),
            wx.ECCC_ALERTS_URL: {"type": "FeatureCollection", "features": []},
            **NWS_ROUTES,
            wx.ECCC_CITYPAGE_URL: fixture("eccc_citypage_toronto.json"),
            f"{wx.AWC}/metar?bbox=": fixture("metar.json"),
        }
    )


def test_ground_in_canada_checks_environment_canada_not_nws() -> None:
    r = _ground_router(TORONTO)
    out = wx.Weather(r).ground("Toronto", now=NOW)

    assert out["place"] == "Toronto, Ontario"
    assert out["units"]["temp"] == "°C"
    assert out["alerts"] == []
    assert r.count(wx.ECCC_ALERTS_URL) == 1
    assert r.count(wx.NWS_ALERTS_URL) == 0
    assert "unavailable" not in out


def test_ground_in_the_us_checks_nws_and_asks_for_imperial_units() -> None:
    r = _ground_router(BOSTON)
    out = wx.Weather(r).ground("Boston", units="imperial", now=NOW)

    assert out["units"]["temp"] == "°F"
    assert out["alerts"][0]["source"] == "NWS"
    fc = next(c for c in r.calls if c.startswith(wx.FORECAST_URL))
    q = urllib.parse.parse_qs(urllib.parse.urlsplit(fc).query)
    assert q["temperature_unit"] == ["fahrenheit"]
    assert q["wind_speed_unit"] == ["mph"]
    assert q["precipitation_unit"] == ["inch"]


def test_ground_elsewhere_says_alerts_are_not_checked() -> None:
    r = _ground_router(PARIS)
    out = wx.Weather(r).ground("Paris", now=NOW)

    assert "alerts" not in out
    assert "US and Canada" in out["alerts_note"]
    assert r.count(wx.NWS_ALERTS_URL) == r.count(wx.ECCC_ALERTS_URL) == 0


def test_ground_days_are_clamped_to_what_open_meteo_serves() -> None:
    r = _ground_router(TORONTO)
    w = wx.Weather(r)
    w.ground("Toronto", days=40, now=NOW)
    w.ground("Toronto", days=0, now=NOW)
    days = [
        urllib.parse.parse_qs(urllib.parse.urlsplit(c).query)["forecast_days"][0]
        for c in r.calls
        if c.startswith(wx.FORECAST_URL)
    ]
    assert days == ["16", "1"]


def test_ground_alerts_down_still_gives_the_forecast() -> None:
    r = _ground_router(TORONTO)
    r.routes[wx.ECCC_ALERTS_URL] = FetchError("down")
    out = wx.Weather(r).ground("Toronto", now=NOW)

    assert out["unavailable"] == ["alerts"]
    assert out["now"]["temp"] == 8


def test_ground_unknown_place_and_dead_geocoder() -> None:
    r = Router({wx.GEOCODE_URL: {}})
    assert wx.Weather(r).ground("Xyzzy", now=NOW) == {"error": "couldn't find that place"}
    r = Router({wx.GEOCODE_URL: FetchError("down")})
    assert "unavailable" in wx.Weather(r).ground("Toronto", now=NOW)["error"]


def test_forecast_is_cached_for_fifteen_minutes() -> None:
    r = _ground_router(TORONTO)
    clock = Clock()
    w = wx.Weather(r, clock=clock)
    w.ground("Toronto", now=NOW)
    clock.t += 14 * 60
    w.ground("toronto ", now=NOW)
    assert r.count(wx.FORECAST_URL) == 1
    assert r.count(wx.GEOCODE_URL) == 1
    clock.t += 2 * 60
    w.ground("Toronto", now=NOW)
    assert r.count(wx.FORECAST_URL) == 2


def test_geocode_miss_is_retried_after_an_hour_but_a_hit_is_kept() -> None:
    r = Router({wx.GEOCODE_URL: {}})
    clock = Clock()
    w = wx.Weather(r, clock=clock)
    w.place("Xyzzy")
    clock.t += 59 * 60
    w.place("Xyzzy")
    assert r.count(wx.GEOCODE_URL) == 1
    clock.t += 2 * 60
    w.place("Xyzzy")
    assert r.count(wx.GEOCODE_URL) == 2


def _aloft_for(url: str) -> Any:
    q = urllib.parse.parse_qs(urllib.parse.urlsplit(url).query)
    n = len(q["latitude"][0].split(","))
    start = int(NOW.replace(minute=0).timestamp())
    times = [start + 3600 * i for i in range(int(q["forecast_hours"][0]))]
    locs = [_aloft_location(elevation=3.0, times=times, t2m=12.0, fz_m=3500.0) for _ in range(n)]
    return locs if n > 1 else locs[0]


def _aviation_router(**overrides: Any) -> Router:
    routes: dict[str, Any] = {
        f"{wx.AWC}/stationinfo": fixture("stationinfo.json"),
        f"{wx.AWC}/metar": fixture("metar.json"),
        f"{wx.AWC}/taf": fixture("taf.json"),
        f"{wx.AWC}/gairmet": fixture("gairmet.json"),
        f"{wx.AWC}/airsigmet": fixture("airsigmet.json"),
        f"{wx.AWC}/isigmet": [],
        f"{wx.AWC}/cwa": [],
        f"{wx.AWC}/pirep": fixture("pirep.json"),
        wx.FORECAST_URL: _aloft_for,
        **NWS_ROUTES,
        wx.IEM_RAOB_URL: fixture("iem_raob_okx.json"),
        wx.UWYO_URL: (FIXTURES / "uwyo_71722.csv").read_text(),
    }
    for key, value in overrides.items():
        routes[f"{wx.AWC}/{key}" if key != "aloft" else wx.FORECAST_URL] = value
    return Router(routes)


def test_aviation_route_samples_between_the_airports() -> None:
    r = _aviation_router()
    out = wx.Weather(r).aviation(["KBOS", "KJFK"], route=True, now=NOW)

    assert [s["id"] for s in out["stations"]] == ["KBOS", "KJFK"]
    names = [a["name"] for a in out["aloft"]]
    assert names[0] == "KBOS" and names[-1] == "KJFK"
    assert len(names) == 4  # 162 NM at ~75 NM spacing: 2 points between
    assert names[1].startswith("KBOS-KJFK ")
    assert "not an observed sounding" in out["aloft_source"]
    assert out["stations"][0]["metar"]["flight_category"] == "VFR"


def test_aviation_without_route_reads_aloft_at_the_airports_only() -> None:
    r = _aviation_router()
    out = wx.Weather(r).aviation(["KBOS", "KJFK"], now=NOW)
    assert [a["name"] for a in out["aloft"]] == ["KBOS", "KJFK"]


def test_a_long_route_keeps_its_last_airport_within_the_point_cap() -> None:
    w = wx.Weather(Router({}))
    found = [Point("KBOS", *BOS), Point("KLAX", 33.94, -118.41), Point("PHNL", 21.32, -157.92)]
    pts = w._aloft_points(found)
    assert len(pts) <= w.MAX_ALOFT_POINTS
    assert [p.name for p in pts if " NM" not in p.name] == ["KBOS", "KLAX", "PHNL"]


def test_aviation_one_dead_feed_is_named_and_the_rest_answer() -> None:
    r = _aviation_router(taf=FetchError("down"), aloft=FetchError("429"))
    out = wx.Weather(r).aviation(["KBOS"], now=NOW)

    assert out["unavailable"] == ["aloft", "taf"]
    assert "metar" in out["stations"][0]
    assert "taf" not in out["stations"][0]
    assert "aloft" not in out


def test_aviation_unknown_and_malformed_ids() -> None:
    r = _aviation_router()
    out = wx.Weather(r).aviation(["KBOS", "ZZZZ", "not an airport"], now=NOW)

    assert out["not_found"] == ["ZZZZ"]
    assert out["ignored"] == ["not an airport"]
    assert wx.Weather(r).aviation(["???"], now=NOW)["error"]


def test_aviation_route_needs_two_found_airports() -> None:
    out = wx.Weather(_aviation_router()).aviation(["KBOS", "ZZZZ"], route=True, now=NOW)
    assert "route_note" in out


def test_aviation_hours_ahead_moves_the_aloft_valid_time() -> None:
    r = _aviation_router()
    out = wx.Weather(r).aviation(["KBOS"], hours_ahead=5, now=NOW)
    assert out["aloft"][0]["valid"] == "050000Z"
    fc = next(c for c in r.calls if c.startswith(wx.FORECAST_URL))
    q = urllib.parse.parse_qs(urllib.parse.urlsplit(fc).query)
    assert q["wind_speed_unit"] == ["kn"]
    assert q["forecast_hours"] == ["19"]  # 5 ahead + 12 of series + 2 spare


def test_station_list_is_capped_and_deduped() -> None:
    ok, bad = wx.normalize_stations(
        ["kbos", "KBOS", "A", "KJFK", "CYYZ", "EGLL", "LFPG", "KSFO", "KLAX"]
    )
    assert ok == ["KBOS", "KJFK", "CYYZ", "EGLL", "LFPG", "KSFO"]
    assert bad == ["A"]


# --- Fetch -------------------------------------------------------------------------


def test_default_fetch_refuses_hosts_outside_the_weather_sources() -> None:
    with pytest.raises(FetchError, match="host not allowed"):
        wx.default_fetch("https://example.com/api")
    with pytest.raises(FetchError, match="host not allowed"):
        wx.default_fetch("http://aviationweather.gov/api/data/metar")


class _Resp:
    def __init__(self, body: bytes) -> None:
        self.body = body
        self.headers: dict[str, str] = {}

    def __enter__(self) -> _Resp:
        return self

    def __exit__(self, *_a: object) -> None:
        return None

    def read(self, _n: int) -> bytes:
        return self.body


class _Opener:
    def __init__(self, body: bytes) -> None:
        self.body = body
        self.req: Any = None

    def open(self, req: Any, timeout: float | None = None) -> _Resp:  # noqa: ARG002
        self.req = req
        return _Resp(self.body)


def test_empty_body_is_no_data_only_when_allowed() -> None:
    from llm import spaceweather

    url = "https://aviationweather.gov/api/data/metar?ids=ZZZZ"
    opener = _Opener(b"")
    assert (
        spaceweather.fetch_json(
            url,
            max_bytes=100,
            opener=opener,
            allowed_hosts=wx.ALLOWED_HOSTS,
            user_agent=wx.USER_AGENT,
            allow_empty=True,
        )
        is None
    )
    assert opener.req.get_header("User-agent") == wx.USER_AGENT
    with pytest.raises(FetchError):
        spaceweather.fetch_json(
            url, max_bytes=100, opener=_Opener(b""), allowed_hosts=wx.ALLOWED_HOSTS
        )


# --- Plugin wiring -------------------------------------------------------------------


def test_handlers_validate_and_pass_arguments(plugin_env, mocker) -> None:
    plugin, _irc, _msg = plugin_env
    ground = mocker.patch.object(plugin._weather, "ground", return_value={"place": "X"})
    aviation = mocker.patch.object(plugin._weather, "aviation", return_value={"stations": []})
    schemas, handlers = weather_tools.build(plugin._weather, plugin.log)

    assert [s["function"]["name"] for s in schemas] == ["weather", "aviation_weather"]
    assert json.loads(handlers["weather"]({"place": " "}).content)["error"]
    assert json.loads(handlers["aviation_weather"]({}).content)["error"]

    handlers["weather"]({"place": "Boston", "units": "imperial", "days": True})
    assert ground.call_args.kwargs["units"] == "imperial"
    assert ground.call_args.kwargs["days"] == 7  # a bool is not a day count

    handlers["aviation_weather"]({"stations": "KBOS, KJFK", "route": "yes", "hours_ahead": 3})
    assert aviation.call_args.args[0] == ["KBOS", "KJFK"]
    assert aviation.call_args.kwargs["route"] is False  # only a real true
    assert aviation.call_args.kwargs["hours_ahead"] == 3


def test_weather_tools_are_advertised_on_ask(plugin_env) -> None:
    from llm.service import AssistantResult, Spend

    plugin, irc, msg = plugin_env
    plugin.registryValue.side_effect = make_registry_side_effect()
    irc.state.nickToAccount.return_value = "test_account"
    plugin.llm_service.detect_images.return_value = []
    plugin.llm_service.assistant_completion.side_effect = None
    plugin.llm_service.assistant_completion.return_value = AssistantResult(
        content="ok",
        grounding_used=False,
        spend=Spend(prompt_tokens=1, completion_tokens=1, cost=0.0),
        model="m",
    )
    plugin.ask(irc, msg, ["freezing level between Boston and New York?"])
    kwargs = plugin.llm_service.assistant_completion.call_args.kwargs

    names = [t["function"]["name"] for t in kwargs["extra_tools"]]
    assert "weather" in names and "aviation_weather" in names
    assert {"weather", "aviation_weather"} <= set(kwargs["extra_handlers"])


def test_aviation_without_the_station_list_places_airports_from_their_metars() -> None:
    r = _aviation_router(stationinfo=FetchError("down"))
    out = wx.Weather(r).aviation(["KBOS", "KJFK"], route=True, now=NOW)

    assert [s["id"] for s in out["stations"]] == ["KBOS", "KJFK"]
    assert out["stations"][0]["elevation_ft"] == 13  # METAR elev 4 m
    assert out["unavailable"] == ["stationinfo"]
    assert len(out["aloft"]) == 4


def test_aviation_with_aviationweather_down_says_so() -> None:
    down = FetchError("down")
    r = _aviation_router(stationinfo=down, metar=down, taf=down)
    out = wx.Weather(r).aviation(["KBOS"], now=NOW)
    assert out == {"error": "aviationweather.gov is not answering right now"}


def test_a_handler_that_blows_up_returns_a_named_tool_error(plugin_env, mocker) -> None:
    plugin, _irc, _msg = plugin_env
    mocker.patch.object(plugin._weather, "aviation", side_effect=ZeroDivisionError("x"))
    mocker.patch.object(plugin._weather, "ground", side_effect=RuntimeError("x"))
    _schemas, handlers = weather_tools.build(plugin._weather, plugin.log)

    out = json.loads(handlers["aviation_weather"]({"stations": ["KBOS"]}).content)
    assert out == {"error": "aviation lookup failed: ZeroDivisionError"}
    out = json.loads(handlers["weather"]({"place": "Boston"}).content)
    assert out == {"error": "weather lookup failed: RuntimeError"}


# --- National models -------------------------------------------------------------


@pytest.mark.parametrize(
    ("icao", "model"),
    [
        ("KBOS", "gfs_seamless"),
        ("PANC", "gfs_seamless"),
        ("CYYZ", "gem_seamless"),
        ("EGLL", "ukmo_seamless"),
        ("LFPG", "meteofrance_seamless"),
        ("EDDF", "icon_seamless"),
        ("ENGM", "metno_seamless"),
        ("RJTT", "jma_seamless"),
        ("ZBAA", "best_match"),
        ("PKWA", "best_match"),  # Marshall Islands, not Alaska
    ],
)
def test_airports_get_their_countrys_own_model(icao: str, model: str) -> None:
    assert wx.model_for_station(icao) == model


def test_forecast_prefers_the_national_model_and_fills_gaps_from_best_match() -> None:
    data = {
        "current": {
            "time": "2026-12-04T14:00",
            "temperature_2m_gem_seamless": 6.6,
            "temperature_2m_best_match": 9.0,
            "relative_humidity_2m_gem_seamless": None,
            "relative_humidity_2m_best_match": 80,
        },
    }
    now = wx.shape_forecast(data, "gem_seamless")["now"]
    assert now["temp"] == 7
    assert now["humidity_pct"] == 80


def test_aloft_without_a_model_freezing_level_uses_that_models_profile() -> None:
    # GEM publishes no freezing_level_height. Its own profile (4 °C at 1500 m,
    # -6 °C at 3000 m: 0 °C near 2100 m, 6,900 ft) sets the level, not the
    # best_match column (3500 m, 11,500 ft).
    start = int(NOW.replace(minute=0).timestamp())
    times = [start + 3600 * i for i in range(4)]
    loc = _aloft_location(elevation=3.0, times=times, t2m=12.0, fz_m=3500.0)
    hourly = loc["hourly"]
    for key in [k for k in hourly if k not in ("time", "freezing_level_height")]:
        hourly[f"{key}_gem_seamless"] = hourly.pop(key)
    hourly["freezing_level_height_best_match"] = hourly.pop("freezing_level_height")
    hourly["freezing_level_height_gem_seamless"] = [None] * len(times)

    out = wx.shape_aloft(
        loc, point=Point("CYYZ", 43.68, -79.63, "gem_seamless"), at=NOW, series_hours=3
    )
    assert out["freezing_level_ft_msl"][0]["ft_msl"] == 6900


def test_a_route_asks_for_each_airports_model() -> None:
    r = _aviation_router()
    wx.Weather(r).aviation(["KBOS", "CYOO"], route=True, now=NOW)
    fc = next(c for c in r.calls if c.startswith(wx.FORECAST_URL))
    q = urllib.parse.parse_qs(urllib.parse.urlsplit(fc).query)
    assert q["models"] == ["gfs_seamless,gem_seamless,best_match"]


# --- Official forecasts and observations -------------------------------------------


def test_ground_in_the_us_adds_the_nws_forecast_and_the_measured_conditions() -> None:
    r = _ground_router(BOSTON)
    out = wx.Weather(r).ground("Boston", now=NOW)

    official = out["official_forecast"]
    assert official["source"] == "US National Weather Service"
    assert official["periods"][1] == {
        "name": "Tonight",
        "temp": 7,
        "wind": "SE 19 km/h",
        "precip_chance_pct": 100,
        "forecast": "Rain showers between midnight and 4am, then rain showers and areas of "
        "fog. Cloudy, with a low around 7. Southeast wind around 19 km/h. Chance of "
        "precipitation is 100%. New rainfall amounts less than 0.5 cm possible.",
    }
    assert len(official["periods"]) == 14  # 7 days, day and night
    obs = out["observed_now"]
    assert obs["station"] == "KBOS Boston, Logan International Airport"
    assert (obs["temp"], obs["dewpoint"], obs["wind"]) == (10, 4, "E 17")
    assert out["model"] == "NOAA HRRR/GFS"
    assert r.count(f"{wx.NWS_API}/gridpoints/BOX/71,101/forecast?units=si") == 1


def test_us_measured_conditions_follow_imperial_units() -> None:
    r = _ground_router(BOSTON)
    out = wx.Weather(r).ground("Boston", units="imperial", days=1, now=NOW)

    # 10 °C is 50 °F; 16.668 km/h is 10.4 mph; 16,093 m is 10 mi.
    obs = out["observed_now"]
    assert (obs["temp"], obs["wind"], obs["visibility"]) == (50, "E 10", 10.0)
    assert len(out["official_forecast"]["periods"]) == 2
    assert r.count(f"{wx.NWS_API}/gridpoints/BOX/71,101/forecast?units=us") == 1


def test_stale_observations_are_left_out() -> None:
    later = NOW + timedelta(hours=4)
    out = wx.Weather(_ground_router(BOSTON)).ground("Boston", now=later)
    assert "observed_now" not in out


def test_ground_in_canada_adds_the_environment_canada_city_forecast() -> None:
    r = _ground_router(TORONTO)
    out = wx.Weather(r).ground("Toronto", now=NOW)

    official = out["official_forecast"]
    assert official["source"] == "Environment Canada"
    assert official["city"] == "Toronto"
    assert official["periods"][0] == {
        "name": "Today",
        "forecast": "Cloudy. Periods of rain beginning this afternoon. Wind east 20 km/h "
        "gusting to 40. High 9. UV index 1 or low.",
    }
    obs = out["observed_now"]
    assert obs["station"] == "YYZ Toronto Pearson Int'l Airport"
    assert (obs["condition"], obs["temp"], obs["wind"]) == ("Light Rain", 7, "E 18 gusting 29")
    assert out["model"] == "Environment Canada HRDPS/RDPS/GDPS"
    assert r.count(wx.NWS_API + "/points") == 0


def test_ground_elsewhere_reads_the_nearest_airport_and_the_national_model() -> None:
    r = _ground_router(PARIS)  # Paris's name on Toronto's coordinates
    out = wx.Weather(r).ground("Paris", now=NOW)

    obs = out["observed_now"]
    assert obs["station"] == "CYOO Oshawa Arpt, ON, CA"
    # 17 kt is 31 km/h, 26 kt is 48.
    assert obs["wind"] == "E 31 gusting 48"
    assert out["model"] == "Météo-France AROME/ARPEGE"
    fc = next(c for c in r.calls if c.startswith(wx.FORECAST_URL))
    assert "models=meteofrance_seamless%2Cbest_match" in fc
    assert r.count(wx.NWS_API) == r.count(wx.ECCC_CITYPAGE_URL) == 0


def test_nws_down_still_gives_the_model_forecast() -> None:
    r = _ground_router(BOSTON)
    r.routes[f"{wx.NWS_API}/points/"] = FetchError("down")
    out = wx.Weather(r).ground("Boston", now=NOW)

    assert out["unavailable"] == ["nws_forecast", "nws_hourly", "nws_observed"]
    assert "official_forecast" not in out
    assert out["now"]["temp"] == 8


def test_official_forecast_alone_is_still_an_answer() -> None:
    r = _ground_router(TORONTO)
    r.routes[wx.FORECAST_URL] = FetchError("429")
    out = wx.Weather(r).ground("Toronto", now=NOW)
    assert out["unavailable"] == ["forecast"]
    assert out["official_forecast"]["periods"]

    r.routes[wx.ECCC_CITYPAGE_URL] = FetchError("down")
    assert "error" in wx.Weather(r).ground("Toronto", now=NOW)


def test_aviation_adds_the_nws_aviation_discussion_once_per_office() -> None:
    r = _aviation_router()
    out = wx.Weather(r).aviation(["KBOS", "KJFK"], route=True, now=NOW)

    (afd,) = out["nws_aviation_discussion"]  # both points answer BOX here
    assert afd["office"] == "BOX"
    assert afd["text"].startswith("18z TAF Update... Through this evening...High confidence.")
    assert "Forecaster Confidence Levels" not in afd["text"]
    assert ".MARINE" not in afd["text"]
    assert "aloft_source" in out and "NOAA HRRR/GFS" in out["aloft_source"]


def test_aviation_outside_the_us_skips_the_nws() -> None:
    r = _aviation_router()
    out = wx.Weather(r).aviation(["CYOO"], now=NOW)
    assert "nws_aviation_discussion" not in out
    assert r.count(wx.NWS_API) == 0


def test_afd_without_an_aviation_section_is_none() -> None:
    afd = {"issuingOffice": "KBOX", "productText": ".SYNOPSIS...\nRain.\n&&\n"}
    assert wx.parse_afd_aviation(afd) is None


def test_a_place_far_from_any_city_page_widens_the_search_once() -> None:
    r = _ground_router(TORONTO)
    pages = iter(
        [{"type": "FeatureCollection", "features": []}, fixture("eccc_citypage_toronto.json")]
    )
    r.routes[wx.ECCC_CITYPAGE_URL] = lambda _url: next(pages)
    out = wx.Weather(r).ground("Toronto", now=NOW)

    assert out["official_forecast"]["city"] == "Toronto"
    boxes = [
        urllib.parse.parse_qs(urllib.parse.urlsplit(c).query)["bbox"][0]
        for c in r.calls
        if c.startswith(wx.ECCC_CITYPAGE_URL)
    ]
    assert boxes == ["-79.7800,43.2500,-78.9800,44.0500", "-80.5800,42.4500,-78.1800,44.8500"]


# --- Balloon soundings ------------------------------------------------------------


def _raob(wmo: str) -> wx.RaobStation:
    return next(s for s in wx.RAOB_STATIONS if s.wmo == wmo)


def test_station_list_knows_where_balloons_go_up() -> None:
    upton = _raob("72501")
    assert (upton.name, upton.iem) == ("Upton, NY", "KOKX")
    assert _raob("71722").iem is None  # Maniwaki: Wyoming only
    assert not any(s.wmo == "74494" for s in wx.RAOB_STATIONS)  # Chatham closed in 2021
    d, st = wx.nearest_raob(*JFK) or (None, None)
    assert st is not None and st.wmo == "72501" and 40 < d < 50


def test_no_balloon_site_within_reach() -> None:
    assert wx.nearest_raob(-40.0, -130.0) is None  # the open South Pacific


@pytest.mark.parametrize(
    ("now", "cycles"),
    [
        (datetime(2026, 12, 4, 19, 15, tzinfo=UTC), ["041200Z", "040000Z"]),
        # 13:00Z: the 12Z sounding may not be out yet, so start with 00Z.
        (datetime(2026, 12, 4, 13, 0, tzinfo=UTC), ["040000Z", "031200Z"]),
        (datetime(2026, 12, 4, 1, 0, tzinfo=UTC), ["031200Z", "030000Z"]),
    ],
)
def test_sounding_cycles_wait_for_publication(now: datetime, cycles: list[str]) -> None:
    assert [wx._hhmmz(c) for c in wx.sounding_cycles(now)] == cycles


def test_measured_freezing_level_from_an_nws_sounding() -> None:
    rows = wx.parse_iem_raob(fixture("iem_raob_okx.json"))
    # Upton's 12Z sounding crosses 0 °C once, near 3,483 m (11,428 ft).
    assert wx.sounding_freezing_levels(rows) == [11400]


def test_noisy_balloon_data_still_shows_freezing_at_the_surface_and_a_warm_layer() -> None:
    rows = wx.parse_uwyo_csv((FIXTURES / "uwyo_71722.csv").read_text())
    # Maniwaki 12Z: -3.4 °C at the surface (200 m, 656 ft), above 0 from about
    # 4,800 ft, and back to 0 around 9,100 ft once the near-0 noise settles.
    assert wx.sounding_freezing_levels(rows) == [700, 4800, 9100]
    out = wx.shape_sounding(
        rows,
        station=_raob("71722"),
        cycle=datetime(2026, 12, 4, 12, tzinfo=UTC),
        near="CYOW",
        distance=59.6,
        source="radiosonde via University of Wyoming",
    )
    assert out["station"] == "71722 Maniwaki"
    assert (out["launched"], out["distance_nm"], out["surface_temp_c"]) == ("041200Z", 60, -3)
    assert [lv["hpa"] for lv in out["levels"]] == [850, 700, 500]


def test_a_paired_dip_through_zero_is_noise() -> None:
    def row(h: float, t: float) -> wx.SoundingRow:
        return (1000.0 - h / 10, h, t, None, None)

    # Warm to 1,500 m, a 200 m wobble below 0 at 2,000 m, then cold from 3,000 m.
    rows = [row(0, 5), row(1500, 1), row(1950, -0.2), row(2150, 0.3), row(3000, -4)]
    assert len(wx.sounding_freezing_levels(rows)) == 1


def test_wyoming_text_that_is_not_csv_means_no_sounding() -> None:
    assert wx.parse_uwyo_csv("Can't get 71722 Maniwaki observations at 2026-12-04 12:00") == []
    assert wx.parse_iem_raob({"profiles": []}) == []


def test_aviation_shows_the_nearest_soundings_to_each_end() -> None:
    r = _aviation_router()
    out = wx.Weather(r).aviation(["KBOS", "KJFK"], route=True, now=NOW)

    stations = [(s["station"], s["near"]) for s in out["soundings"]]
    assert stations == [("74389 Gray, ME", "KBOS"), ("72501 Upton, NY", "KJFK")]
    assert out["soundings"][1]["zero_c_crossings_ft_msl"] == [11400]
    assert "measured" in out["soundings_note"]


def test_a_sounding_not_out_yet_falls_back_to_the_one_before() -> None:
    def iem(url: str) -> Any:
        return {"profiles": []} if "ts=202612041200" in url else fixture("iem_raob_okx.json")

    r = _aviation_router()
    r.routes[wx.IEM_RAOB_URL] = iem
    out = wx.Weather(r).aviation(["KJFK"], now=NOW)
    assert out["soundings"][0]["launched"] == "040000Z"
    assert r.count(wx.IEM_RAOB_URL) == 2


def test_wyoming_busy_fails_the_sounding_feed() -> None:
    r = _aviation_router()
    r.routes[wx.UWYO_URL] = FetchError("HTTPError: HTTP Error 503: Too Busy")
    w = wx.Weather(r)
    with pytest.raises(FetchError):
        w._sounding(_raob("71722"), NOW)


def test_soundings_are_cached_by_launch() -> None:
    r = _aviation_router()
    clock = Clock()
    w = wx.Weather(r, clock=clock)
    w.aviation(["KJFK"], now=NOW)
    clock.t += 3 * 3600
    w.aviation(["KJFK"], now=NOW)
    assert r.count(wx.IEM_RAOB_URL) == 1


# --- Official hourly forecasts ------------------------------------------------------


def test_us_hourly_forecast_comes_from_the_nws() -> None:
    out = wx.Weather(_ground_router(BOSTON)).ground("Boston", now=NOW)
    hourly = out["official_forecast"]["hourly"]
    assert len(hourly) == 24
    assert hourly[0] == {
        "time": "2026-12-04T15:00",
        "condition": "Partly Sunny",
        "temp": 9,
        "precip_chance_pct": 0,
        "wind": "E 17 km/h",
    }


def test_canadian_hourly_forecast_comes_from_environment_canada() -> None:
    out = wx.Weather(_ground_router(TORONTO)).ground("Toronto", now=NOW)
    official = out["official_forecast"]
    assert official["hourly"][0] == {
        "time": "2026-12-04T21:00Z",
        "condition": "Periods of rain",
        "temp": 7,
        "precip_chance_pct": 100,
        "wind": "SE 20 km/h",
    }
    assert official["hourly_note"] == "hourly times are UTC"


def test_past_hours_are_dropped_from_the_hourly_forecast() -> None:
    later = NOW + timedelta(hours=3)  # 22:15Z, 17:15 in Boston
    out = wx.Weather(_ground_router(BOSTON)).ground("Boston", now=later)
    assert out["official_forecast"]["hourly"][0]["time"] == "2026-12-04T17:00"
