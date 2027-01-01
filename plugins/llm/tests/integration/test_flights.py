"""Asking where a flight is, and being told when it lands. Only the feeds are faked."""

from __future__ import annotations

import gzip
import json
import urllib.error
from email.message import Message
from pathlib import Path
from typing import Any
from uuid import uuid4

import pytest
from llm import fleets, flights, spaceweather

from .bot import CHANNEL, NICK, LiveBot, running_bot

MINUTE = 60
HOUR = 60 * MINUTE

TORONTO = {"lat": 43.68, "lon": -79.63}
NEWARK = {"lat": 40.69, "lon": -74.17}
OVER_LAKE_ONTARIO = {"lat": 43.3, "lon": -78.5}


def airport(iata: str, city: str, where: dict[str, float]) -> dict[str, Any]:
    return {
        "iata_code": iata,
        "municipality": city,
        "latitude": where["lat"],
        "longitude": where["lon"],
    }


class Sky:
    """The live feeds: what is heard now, and the two reference lookups."""

    def __init__(self) -> None:
        self.planes: dict[str, dict[str, Any]] = {}  # by what it is looked up as
        self.fleet: dict[str, dict[str, Any]] = {}  # by hex code
        self.down: set[str] = set()  # hosts that do not answer
        self.asked: list[str] = []

    def has(self, **fields: Any) -> None:
        """AC772, which is C-FHBT, is heard like this from now on."""
        plane = {"flight": "ACA772  ", "r": "C-FHBT", "desc": "AIRBUS A220-300", "gs": 430.0}
        self.planes = dict.fromkeys(("ACA772", "C-FHBT"), plane | {"seen_pos": 0.2} | fields)

    def loses_it(self) -> None:
        self.planes = {}

    def fetch(self, url: str) -> Any:
        self.asked.append(url)
        host, path = url.removeprefix("https://").split("/", 1)
        if host in self.down:
            raise flights.FetchError("down")
        if host == "api.adsbdb.com":
            if path == "v0/callsign/AC772":
                route = {
                    "callsign_icao": "ACA772",
                    "origin": airport("YYZ", "Toronto", TORONTO),
                    "destination": airport("EWR", "Newark", NEWARK),
                }
                return {"response": {"flightroute": route}}
            raise flights.FetchError("404") from urllib.error.HTTPError(
                url, 404, "Not Found", Message(), None
            )
        if host == "aviationweather.gov":
            return [
                {"iataId": "YYZ", "site": "Toronto/Pearson Intl", "siteType": ["METAR"], **TORONTO},
                {"iataId": "EWR", "site": "Newark/Liberty Intl", "siteType": ["METAR"], **NEWARK},
            ]
        if "/hex/" in path:
            found = [self.fleet[h] for h in path.rsplit("/", 1)[1].split(",") if h in self.fleet]
            return {"ac": found}
        plane = self.planes.get(path.rsplit("/", 1)[1])
        return {"ac": [plane] if plane else []}


@pytest.fixture
def sky(monkeypatch: pytest.MonkeyPatch) -> Sky:
    sky = Sky()
    monkeypatch.setattr(flights, "default_fetch", sky.fetch)
    monkeypatch.setattr(flights, "ADSB_FI_SPACING", 0.0)
    return sky


def ask(bot: LiveBot, tool: str, **arguments: str) -> dict[str, Any]:
    """Alice asks for ``tool``; what the model is told."""
    bot.model.will_call(tool, **arguments)
    bot.model.will_say(uuid4().hex)  # a reply much like the last one is asked for again
    bot.hears("alice", f"{NICK}: {arguments}", account="alice")
    return json.loads(bot.model.requests[-1]["messages"][-1]["content"])


def test_a_flight_in_the_air_is_found_by_its_number_or_its_tail(bot: LiveBot, sky: Sky) -> None:
    sky.has(alt_baro=31000, **OVER_LAKE_ONTARIO)
    by_number = ask(bot, "flight_status", ident="ac 772")
    assert by_number["altitude_ft"] == 31000
    assert by_number["usual_route"] == "Toronto (YYZ) to Newark (EWR)"
    assert 30 < by_number["estimated_minutes_to_arrival"] < 40  # 245 nm at 430 kt
    by_tail = ask(bot, "flight_status", ident="cfhbt")
    assert (by_tail["tail_number"], by_tail["altitude_ft"]) == ("C-FHBT", 31000)


def test_an_answer_about_a_flight_is_marked_as_live_data(bot: LiveBot, sky: Sky) -> None:
    sky.has(alt_baro=31000, **OVER_LAKE_ONTARIO)
    bot.model.will_call("flight_status", ident="AC772")
    bot.model.will_say("Over Lake Ontario.")
    [said] = bot.hears("alice", f"{NICK}: where is AC772?")
    assert said == "📡 Over Lake Ontario."


def test_a_flight_nobody_hears_is_not_called_landed(bot: LiveBot, sky: Sky) -> None:
    told = ask(bot, "flight_status", ident="AC772")
    assert told["found"] is False
    assert "Do not say it has landed" in told["note"]


def test_the_second_feed_answers_when_the_first_is_down(bot: LiveBot, sky: Sky) -> None:
    sky.has(alt_baro=31000, **OVER_LAKE_ONTARIO)
    sky.down = {"opendata.adsb.fi"}
    assert ask(bot, "flight_status", ident="AC772")["altitude_ft"] == 31000
    sky.down.add("api.adsb.lol")
    bot.later(HOUR)
    assert "error" in ask(bot, "flight_status", ident="AC772")


def test_a_watch_says_when_the_plane_takes_off_and_when_it_lands(bot: LiveBot, sky: Sky) -> None:
    sky.has(alt_baro="ground", **TORONTO)
    assert ask(bot, "watch_flight", ident="AC772")["status"] == "ok"
    assert bot.later(6 * MINUTE) == []
    sky.has(alt_baro=2500, baro_rate=1800, **TORONTO)
    [said] = bot.later(6 * MINUTE)
    assert said.startswith("alice: AC772 has taken off near Toronto/Pearson")
    sky.has(alt_baro=31000, **OVER_LAKE_ONTARIO)
    assert bot.later(6 * MINUTE) == []
    sky.has(alt_baro="ground", gs=12.0, **NEWARK)
    [said] = bot.later(6 * MINUTE)
    assert said == "alice: AC772 has landed at Newark/Liberty Intl (EWR)."
    assert bot.later(6 * MINUTE) == []
    assert ask(bot, "watch_flight", action="list")["watching"] == []


def test_a_private_plane_that_reports_no_ground_flag_has_landed_when_it_taxis(
    bot: LiveBot, sky: Sky
) -> None:
    sky.has(alt_baro=3000, **OVER_LAKE_ONTARIO)
    ask(bot, "watch_flight", ident="C-FHBT")
    sky.has(alt_baro=550, gs=8.0, **TORONTO)
    [said] = bot.later(2 * MINUTE)
    assert "C-FHBT has landed at Toronto" in said


def test_a_diversion_names_where_it_was_going(bot: LiveBot, sky: Sky) -> None:
    sky.has(alt_baro=31000, **OVER_LAKE_ONTARIO)
    ask(bot, "watch_flight", ident="AC772")
    sky.has(alt_baro="ground", gs=5.0, **TORONTO)
    [said] = bot.later(6 * MINUTE)
    assert "landed at Toronto" in said
    assert "usually flies to Newark (EWR)" in said


def test_a_plane_lost_at_cruising_height_is_never_said_to_have_landed(
    bot: LiveBot, sky: Sky
) -> None:
    sky.has(alt_baro=37000, lat=52.0, lon=-35.0)
    ask(bot, "watch_flight", ident="C-FHBT")
    sky.loses_it()
    assert bot.later(6 * HOUR) == []
    [said] = bot.later(19 * HOUR)
    assert "without seeing it land" in said and "52.0°N 35.0°W" in said
    assert bot.later(HOUR) == []


def test_a_plane_lost_on_approach_has_probably_landed(bot: LiveBot, sky: Sky) -> None:
    sky.has(alt_baro=1800, baro_rate=-900, lat=40.75, lon=-74.1)
    ask(bot, "watch_flight", ident="AC772")
    sky.loses_it()
    assert bot.later(5 * MINUTE) == []
    [said] = bot.later(6 * MINUTE)
    assert "probably landed" in said and "Newark" in said


def test_a_plane_lost_while_climbing_away_is_still_watched(bot: LiveBot, sky: Sky) -> None:
    sky.has(alt_baro=1800, baro_rate=2000, **TORONTO)
    ask(bot, "watch_flight", ident="AC772")
    sky.loses_it()
    assert bot.later(HOUR) == []
    assert ask(bot, "watch_flight", action="list")["watching"] == ["AC772"]


def test_a_flight_that_never_shows_up_ends_with_a_word(bot: LiveBot, sky: Sky) -> None:
    ask(bot, "watch_flight", ident="AC772")
    assert bot.later(23 * HOUR) == []
    [said] = bot.later(2 * HOUR)
    assert "never saw AC772" in said


def test_a_flight_still_in_the_air_after_a_day_is_followed_down(bot: LiveBot, sky: Sky) -> None:
    ask(bot, "watch_flight", ident="AC772")
    sky.has(alt_baro=31000, **OVER_LAKE_ONTARIO)
    assert "in the air" in bot.later(23 * HOUR)[0]
    assert bot.later(2 * HOUR) == []
    sky.has(alt_baro="ground", gs=5.0, **NEWARK)
    assert "landed at Newark" in bot.later(6 * MINUTE)[0]


def test_an_outage_of_the_feeds_is_not_a_landing(bot: LiveBot, sky: Sky) -> None:
    sky.has(alt_baro=1800, baro_rate=-900, **NEWARK)
    ask(bot, "watch_flight", ident="AC772")
    sky.down = {"opendata.adsb.fi", "api.adsb.lol"}
    assert bot.later(HOUR) == []
    sky.down = set()
    sky.has(alt_baro="ground", gs=5.0, **NEWARK)
    assert "landed at Newark" in bot.later(6 * MINUTE)[0]


def test_a_landing_while_the_bot_is_offline_is_said_when_it_is_back(bot: LiveBot, sky: Sky) -> None:
    sky.has(alt_baro=1800, **NEWARK)
    ask(bot, "watch_flight", ident="AC772")
    bot.cut_off()
    sky.has(alt_baro="ground", gs=5.0, **NEWARK)
    bot.later(2 * MINUTE)
    sky.loses_it()
    bot.reconnect(CHANNEL)
    [said] = bot.later(2 * MINUTE)
    assert "landed at Newark" in said
    assert bot.later(2 * MINUTE) == []


def test_a_watch_survives_a_restart(tmp_path: Path, sky: Sky) -> None:
    sky.has(alt_baro=31000, **OVER_LAKE_ONTARIO)
    with running_bot(tmp_path) as bot:
        ask(bot, "watch_flight", ident="AC772")
        bot.stop()
        sky.has(alt_baro="ground", gs=5.0, **NEWARK)
        bot.start(CHANNEL)
        assert "landed at Newark" in bot.later(6 * MINUTE)[0]


def test_a_watch_asked_for_in_private_is_answered_in_private(bot: LiveBot, sky: Sky) -> None:
    sky.has(alt_baro=1800, **NEWARK)
    bot.model.will_call("watch_flight", ident="AC772")
    bot.model.will_say("Will do.")
    bot.hears("alice", "tell me when AC772 lands", to=NICK)
    sky.has(alt_baro="ground", gs=5.0, **NEWARK)
    bot.sent()
    bot.later(2 * MINUTE)
    [msg] = bot.sent()
    assert msg.args[0] == "alice" and "landed at Newark" in msg.args[1]


def test_a_person_may_cancel_only_their_own_watch(bot: LiveBot, sky: Sky) -> None:
    sky.has(alt_baro=1800, **NEWARK)
    ask(bot, "watch_flight", ident="AC772")
    bot.model.will_call("watch_flight", ident="AC772", action="cancel")
    bot.model.will_say("No.")
    bot.hears("bob", f"{NICK}: cancel it")
    assert "error" in bot.model.requests[-1]["messages"][-1]["content"]
    assert ask(bot, "watch_flight", ident="ac772", action="cancel")["status"] == "ok"
    sky.has(alt_baro="ground", gs=5.0, **NEWARK)
    assert bot.later(6 * MINUTE) == []


def test_one_person_may_watch_two_flights(bot: LiveBot, sky: Sky) -> None:
    for ident in ("N1", "N2"):
        assert ask(bot, "watch_flight", ident=ident)["status"] == "ok"
    assert "already watching" in ask(bot, "watch_flight", ident="N2", action="watch")["message"]
    assert "error" in ask(bot, "watch_flight", ident="N3")
    assert ask(bot, "watch_flight", action="list")["watching"] == ["N1", "N2"]


def test_a_watch_that_could_never_fire_is_refused(bot: LiveBot, sky: Sky) -> None:
    assert "which airline" in ask(bot, "watch_flight", ident="QQ123")["error"]
    sky.down = {"opendata.adsb.fi", "api.adsb.lol"}
    assert "can't be reached" in ask(bot, "watch_flight", ident="AC772")["error"]
    assert ask(bot, "watch_flight", action="list")["watching"] == []


def test_ten_flights_are_watched_at_most(bot: LiveBot, sky: Sky) -> None:
    for i in range(10):
        bot.model.will_call("watch_flight", ident=f"N{i + 1}")
        bot.model.will_say(uuid4().hex)
        bot.hears(f"person{i // 2}", f"{NICK}: watch {i}")
    assert "too many" in ask(bot, "watch_flight", ident="N99")["error"]


def test_nothing_is_fetched_while_nothing_is_watched(bot: LiveBot, sky: Sky) -> None:
    bot.later(HOUR)
    assert sky.asked == []


def test_background_checks_spare_the_feed_with_a_daily_limit(bot: LiveBot, sky: Sky) -> None:
    """adsb.lol allows 500 requests a day; ten absent flights would use 2,880."""
    ask(bot, "watch_flight", ident="AC772")
    sky.asked.clear()
    bot.later(6 * MINUTE)
    assert any("adsb.fi" in url for url in sky.asked)
    assert not any("adsb.lol" in url for url in sky.asked)


REGISTER = """\
a00001;N101QS;E55P;00;;2019;NETJETS SALES INC;
a00002;N102QS;E55P;00;;2019;NETJETS SALES INC;
a00003;N103QS;B738;00;BOEING 737-800;2019;NETJETS SALES INC;
a00004;N1PP;C172;00;;1980;PILOT PAT;
"""


@pytest.fixture
def register(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(fleets, "default_fetch", lambda _url: gzip.compress(REGISTER.encode()))


@pytest.mark.usefixtures("register")
def test_a_companys_planes_in_the_air_are_listed(bot: LiveBot, sky: Sky) -> None:
    sky.fleet = {
        "a00001": {"flight": "EJA101", "r": "N101QS", "alt_baro": 41000, **OVER_LAKE_ONTARIO},
        "a00002": {"flight": "EJA102", "r": "N102QS", "alt_baro": "ground", **NEWARK},
    }
    told = ask(bot, "company_aircraft", company="NetJets")
    assert told["registered_to"] == ["NETJETS SALES INC: 3 tail numbers"]
    assert told["in_the_air"] == 1
    assert told["heard_on_the_ground"] == 1
    assert [p["tail_number"] for p in told["flying"]] == ["N101QS"]


@pytest.mark.usefixtures("register")
def test_a_person_cannot_be_looked_up_by_name(bot: LiveBot, sky: Sky) -> None:
    sky.fleet = {"a00004": {"r": "N1PP", "alt_baro": 4000, **NEWARK}}
    told = ask(bot, "company_aircraft", company="Pilot Pat")
    assert list(told) == ["error"]
    assert sky.asked == []


def test_an_answer_names_the_registered_owner(bot: LiveBot, sky: Sky) -> None:
    sky.has(alt_baro=31000, ownOp="AIR CANADA", **OVER_LAKE_ONTARIO)
    assert ask(bot, "flight_status", ident="AC772")["registered_owner"] == "AIR CANADA"


@pytest.mark.usefixtures("register")
def test_a_companys_planes_can_be_narrowed_to_a_place_and_a_type(
    bot: LiveBot, sky: Sky, monkeypatch: pytest.MonkeyPatch
) -> None:
    sky.fleet = {
        "a00001": {"r": "N101QS", "alt_baro": 9000, "lat": 41.5, "lon": -74.2},
        "a00002": {"r": "N102QS", "alt_baro": 9000, **TORONTO},
        "a00003": {"r": "N103QS", "alt_baro": 9000, **NEWARK},
    }
    places = {"results": [{"name": "Newark", "latitude": 40.7, "longitude": -74.2}]}
    monkeypatch.setattr(spaceweather, "fetch_json", lambda *_a, **_k: places)
    near = ask(bot, "company_aircraft", company="NetJets", near="Newark")
    assert [p["tail_number"] for p in near["flying"]] == ["N103QS", "N101QS"]  # closest first
    only = ask(bot, "company_aircraft", company="NetJets", aircraft="737")
    assert [p["tail_number"] for p in only["flying"]] == ["N103QS"]
    places["results"] = []
    assert "error" in ask(bot, "company_aircraft", company="NetJets", near="Nowhere")


@pytest.mark.usefixtures("register")
def test_a_large_fleet_is_counted_and_ten_planes_are_listed(
    bot: LiveBot, sky: Sky, monkeypatch: pytest.MonkeyPatch
) -> None:
    codes = [f"b{i:05x}" for i in range(40)]
    rows = "\n".join(f"{code};N{code};A359;00;;2019;BIG AIRLINES INC;" for code in codes)
    monkeypatch.setattr(fleets, "default_fetch", lambda _url: gzip.compress(rows.encode()))
    sky.fleet = {code: {"r": code, "t": "A359", "alt_baro": 9000, **NEWARK} for code in codes}
    told = ask(bot, "company_aircraft", company="Big Airlines")
    assert (told["in_the_air"], len(told["flying"])) == (40, 10)
    assert told["flying_by_type"] == {"A359": 40}
