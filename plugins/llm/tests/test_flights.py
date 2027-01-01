"""What ``flights`` makes of idents, feeds and routes."""

from __future__ import annotations

import urllib.error
from email.message import Message
from typing import Any

import pytest
from llm import flights
from llm.turn import FLIGHT_QUESTION_RE


@pytest.mark.parametrize(
    ("typed", "ident"),
    [
        ("ac 772", "AC772"),
        ("#BA99", "BA99"),
        ("n123ab", "N123AB"),
        ("cfhbt", "C-FHBT"),
        ("SE-RSF", "SE-RSF"),
        ("hello", None),
        ("", None),
        ("../../v2/all", None),
        ("AC772?x=1", None),
    ],
)
def test_normalize(typed: str, ident: str | None) -> None:
    assert flights.normalize(typed) == ident


def plane(**fields: Any) -> flights.Plane:
    row = {"lat": 43.7, "lon": -79.6, "alt_baro": 30000, "gs": 400.0} | fields
    found = flights.parse_plane({"ac": [row]}, now=1000.0)
    assert found is not None
    return found


@pytest.mark.parametrize(
    ("fields", "on_ground"),
    [
        ({"alt_baro": "ground", "gs": 90.0}, True),
        ({"alt_baro": 550, "gs": 12.0}, True),  # no ground flag, but taxiing
        ({"alt_baro": 550, "gs": 12.0, "category": "A7"}, False),  # a hovering helicopter
        ({"alt_baro": 550, "gs": None}, False),
        ({"alt_baro": 550, "gs": 60.0}, False),
    ],
)
def test_on_ground(fields: dict[str, Any], on_ground: bool) -> None:
    assert plane(**fields).on_ground is on_ground


def test_the_most_recently_heard_of_two_planes_wins() -> None:
    rows = [
        {"lat": 1.0, "lon": 1.0, "seen_pos": 40},
        {"lat": 2.0, "lon": 2.0, "seen_pos": 1},
        {"flight": "no position"},
    ]
    found = flights.parse_plane({"ac": rows}, now=100.0)
    assert found is not None and (found.lat, found.seen_at) == (2.0, 99.0)


def test_an_answer_with_no_aircraft_list_is_an_outage_not_an_empty_sky() -> None:
    with pytest.raises(flights.FetchError):
        flights.parse_plane({"msg": "maintenance"}, now=0.0)


def test_control_characters_in_a_callsign_never_reach_irc() -> None:
    assert plane(flight="AC\r\nQUIT\x02").callsign == "ACQUIT"


def place(lat: float, lon: float) -> flights.Airport:
    return flights.Airport("X", "X", lat, lon)


WINDSOR, CANCUN = place(42.28, -82.96), place(21.04, -86.87)
AMSTERDAM, CHARLESTON = place(52.31, 4.76), place(32.9, -80.04)
LONDON, TOKYO = place(51.47, -0.45), place(35.55, 139.78)


@pytest.mark.parametrize(
    ("origin", "destination", "where", "fits"),
    [
        (WINDSOR, CANCUN, {"lat": 32.0, "lon": -85.0}, True),
        (WINDSOR, CANCUN, {"lat": 43.65, "lon": -79.82}, False),  # WJA9486, seen over Toronto
        (AMSTERDAM, CHARLESTON, {"lat": 43.69, "lon": -79.64}, True),
        (LONDON, TOKYO, {"lat": 41.0, "lon": 60.0}, True),  # south of Russia
    ],
)
def test_a_route_is_believed_only_where_the_plane_could_be_flying_it(
    origin: flights.Airport, destination: flights.Airport, where: dict[str, float], fits: bool
) -> None:
    route = flights.Route(origin, destination)
    assert route.fits(plane(**where)) is fits
    told = flights.describe(plane(**where), flights.Flight("X1", (), route), None, now=1000.0)
    assert ("usual_route" in told) is fits
    assert ("estimated_minutes_to_arrival" in told) is fits


def test_an_old_position_is_reported_with_its_age() -> None:
    seen = plane(seen_pos=300)
    told = flights.describe(seen, flights.Flight("X1"), None, now=1000.0)
    assert told["position_age_seconds"] == 300


def not_found(url: str) -> flights.FetchError:
    error = flights.FetchError("404")
    error.__cause__ = urllib.error.HTTPError(url, 404, "Not Found", Message(), None)
    return error


def test_a_flight_with_no_known_route_still_gets_its_airlines_callsign() -> None:
    """adsbdb has no route for it and no answer for short numbers such as WS1."""

    def fetch(url: str) -> Any:
        if url.endswith("/airline/WS"):
            return {"response": [{"icao": "WJA"}]}
        raise not_found(url)

    assert flights.Flights(fetch).resolve("WS1").callsigns == ("WJA1",)


def test_an_outage_at_the_route_lookup_is_not_remembered() -> None:
    answers: list[Any] = [
        flights.FetchError("timeout"),
        {"response": {"flightroute": {"callsign_icao": "ACA772"}}},
    ]

    def fetch(url: str) -> Any:
        if "/airline/" in url:
            raise flights.FetchError("timeout")
        answer = answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    source = flights.Flights(fetch)
    assert source.resolve("AC772").callsigns == ()
    assert source.resolve("AC772").callsigns == ("ACA772",)


def test_a_tail_that_reads_like_a_flight_number_is_found_as_a_tail() -> None:
    def fetch(url: str) -> Any:
        if "adsbdb" in url:
            raise not_found(url)
        return {"ac": [{"lat": 1.0, "lon": 2.0}] if url.endswith("registration/JA8089") else []}

    source = flights.Flights(fetch, sleep=lambda _s: None)
    assert source.find(source.resolve("JA8089")) is not None


def test_requests_to_adsb_fi_are_kept_a_second_apart() -> None:
    """It allows one a second and blocks an address that sends more."""
    now = [1000.0]
    asked: list[float] = []

    def fetch(url: str) -> Any:
        if "adsb.fi" in url:
            asked.append(now[0])
        return {"ac": []}

    def sleep(seconds: float) -> None:
        now[0] += seconds

    source = flights.Flights(fetch, clock=lambda: now[0], sleep=sleep)
    for tail in ("N1", "N2", "N3"):
        source.find(flights.Flight(tail))
    assert len(asked) == 3
    assert min(b - a for a, b in zip(asked, asked[1:], strict=False)) > 1.0


@pytest.mark.parametrize(
    ("question", "about_one_plane"),
    [
        ("find flight AC772", True),
        ("look up tail number C-FHBT", True),
        ("find plane N12345", True),
        ("find flights to Cancun", False),
        ("latest news on flight delays", False),
    ],
)
def test_only_a_question_about_one_plane_skips_the_web_search(
    question: str, about_one_plane: bool
) -> None:
    assert bool(FLIGHT_QUESTION_RE.search(question)) is about_one_plane
