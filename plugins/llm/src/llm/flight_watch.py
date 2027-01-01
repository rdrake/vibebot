"""Flights: the ``flight_status``, ``watch_flight`` and ``company_aircraft`` tools,
and the alerts.

``flights`` reads the feeds. A watch is a row in the database, so it survives a
restart; one poller checks them all. A watch says when the plane is in the air
and when it lands, then ends. Silence from the feed is never called a landing:
receivers are on the ground and planes drop out of their range.
"""

from __future__ import annotations

import logging
import threading
import time
from collections import Counter
from typing import TYPE_CHECKING, Any, Protocol

from . import delivery, fleets, flights
from .assistant import ExtraTools, ToolResult
from .identity import Identity
from .irc_lookup import network_of
from .persistence import FlightWatch
from .polling import Poller
from .weather import distance_nm

if TYPE_CHECKING:
    from supybot import callbacks

    from .executor import LLMExecutor
    from .identity import Caller
    from .persistence import LLMDatabase
    from .weather import Weather

WATCHES_PER_PERSON = 2
WATCHES_IN_ALL = 10

# One pass a minute; a plane is looked up every minute while it is low enough
# to land soon, and every five otherwise.
POLL_INTERVAL = 60
CRUISE_INTERVAL = 300
LOW_FT = 10_000
# A plane lost this long, low, descending and near an airport, has probably landed.
LOST_SECONDS = 600
DESCENT_FPM = 200

WATCH_SECONDS = 24 * 3600
# A plane still in the air after that is followed until it lands, up to here.
WATCH_LIMIT_SECONDS = 48 * 3600
STILL_TRACKED_SECONDS = 3600
# How long a last line waits for the bot to get back to where it is due.
OUTBOX_SECONDS = 72 * 3600

_IDENT = {
    "type": "string",
    "description": (
        "An airline flight number (AC772, BA99), a callsign (ACA772) or an "
        "aircraft's tail number (C-FHBT, N12345). Keep a tail number's hyphen."
    ),
}
_STATUS_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "flight_status",
        "description": (
            "Where a flight or aircraft is right now, private planes included: "
            "position, height, speed, nearest airport, and for an airline flight its "
            "usual route and a rough time to arrival, and the registered owner when known, "
            "which can be a bank or a trust and says nothing about who is aboard. Live ADS-B, so use it instead of "
            "a web search or memory. It has no schedules, delays, gates or history: say "
            "so if asked. The arrival time is distance over speed: call it an estimate. "
            "Work out from lat and lon what the plane is over."
        ),
        "parameters": {"type": "object", "properties": {"ident": _IDENT}, "required": ["ident"]},
    },
}
_WATCH_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "watch_flight",
        "description": (
            "Tell the asker here when a flight or aircraft takes off and lands. "
            "action='watch' (default) starts a watch; action='cancel' stops one; "
            "action='list' shows the asker's watches. A watch ends at the landing or "
            "after 24 hours."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "ident": _IDENT,
                "action": {"type": "string", "enum": ["watch", "cancel", "list"]},
            },
        },
    },
}

_COMPANY_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "company_aircraft",
        "description": (
            "The planes a company, airline, agency or other organization has registered "
            "in its name, and where the ones heard now are. Use the name as registered, "
            "from its start: FedEx is 'Federal Express'. It cannot search for a person, "
            "so never pass one's name. Planes leased or held in a trust are not under "
            "the company's name, and the register keeps reserved and retired tail numbers, "
            "so never give the number registered as the size of the fleet. Hundreds can be "
            "in the air: answer with totals and a few examples, and set near or aircraft "
            "when the question names a place or a type."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "company": {"type": "string", "description": "e.g. 'NetJets', 'Air Canada'."},
                "near": {
                    "type": "string",
                    "description": (
                        "Only planes within 200 nm of this city, closest first: 'Atlanta', "
                        "'Portland, Maine'."
                    ),
                },
                "aircraft": {
                    "type": "string",
                    "description": "Only this model, by its number: 'A350', '737', 'CRJ'.",
                },
            },
            "required": ["company"],
        },
    },
}
# Four requests to adsb.fi; only drone makers and the largest airlines have more.
MOST_PLANES_ASKED = 2000
PLANES_LISTED = 10
NEAR_NM = 200

_BAD_IDENT = {"error": "give a flight number like AC772 or a tail number like C-FHBT"}
_OUTAGE = {"error": "live flight data can't be reached right now"}
_NOT_HEARD = (
    "No receiver hears it now. It may not have left, may have landed, or may be out of "
    "range, as over an ocean. Some airlines also fly under a callsign that differs from "
    "the flight number; the tail number finds those. Do not say it has landed."
)


class Host(Protocol):
    """What this module uses from the plugin."""

    db: LLMDatabase
    log: logging.Logger
    delivery: delivery.Delivery
    _llm_executor: LLMExecutor
    _weather: Weather


def _place(lat: float, lon: float) -> str:
    return f"{abs(lat):.1f}°{'N' if lat >= 0 else 'S'} {abs(lon):.1f}°{'E' if lon >= 0 else 'W'}"


class FlightWatches:
    def __init__(self, host: Host) -> None:
        self._host = host
        self._flights = flights.Flights()
        self._fleets = fleets.Fleets()
        self._adding = threading.Lock()
        self.poller = Poller(host._llm_executor, "flight_poll", POLL_INTERVAL, self.run)

    # -- the tools ------------------------------------------------------------

    def build_tools(self, irc: callbacks.Irc, caller: Caller) -> ExtraTools:
        def flight_status(arguments: dict[str, Any]) -> ToolResult:
            return ToolResult.of(self._status(str(arguments.get("ident") or "")))

        def watch_flight(arguments: dict[str, Any]) -> ToolResult:
            action = str(arguments.get("action") or "watch").strip().lower()
            ident = str(arguments.get("ident") or "")
            return ToolResult.of(self._watch(network_of(irc), caller, action, ident))

        def company_aircraft(arguments: dict[str, Any]) -> ToolResult:
            return ToolResult.of(
                self._company(
                    *(str(arguments.get(k) or "") for k in ("company", "near", "aircraft"))
                )
            )

        return [_STATUS_SCHEMA, _WATCH_SCHEMA, _COMPANY_SCHEMA], {
            "company_aircraft": company_aircraft,
            "flight_status": flight_status,
            "watch_flight": watch_flight,
        }

    def _status(self, raw: str) -> dict[str, Any]:
        ident = flights.normalize(raw)
        if ident is None:
            return _BAD_IDENT
        now = time.time()
        flight = self._flights.resolve(ident)
        try:
            plane = self._flights.find(flight)
        except flights.FetchError as exc:
            self._host.log.warning("flight_status: %s failed: %s", ident, exc)
            return _OUTAGE
        if plane is None:
            answer: dict[str, Any] = {"flight": ident, "found": False, "note": _NOT_HEARD}
            if flight.route is not None:
                route = flight.route
                answer["usual_route"] = f"{route.origin.label} to {route.destination.label}"
            return answer
        return flights.describe(plane, flight, self._flights.airport_near(plane), now=now)

    def _company(self, name: str, near: str, kind: str) -> dict[str, Any]:
        try:
            fleet = self._fleets.find(name, kind)
            if fleet is None:
                return {
                    "error": "no company or organization with several planes is registered under "
                    "that name; try its legal name. People can't be searched for."
                }
            place = self._host._weather.place(near) if near.strip() else None
            if near.strip() and place is None:
                return {"error": f"couldn't find a place called {near}"}
            asked = fleet.hexes[:MOST_PLANES_ASKED]
            planes = self._flights.find_all(asked)
        except fleets.TooBroadError:
            return {"error": "too many companies start with that; give more of the name"}
        except flights.FetchError as exc:
            self._host.log.warning("company_aircraft: %r failed: %s", name, exc)
            return _OUTAGE

        def miles(plane: flights.Plane) -> float:
            if place is None:
                return 0.0
            return distance_nm((place.lat, place.lon), (plane.lat, plane.lon))

        planes = [p for p in planes if miles(p) <= NEAR_NM]
        flying = sorted(
            (p for p in planes if not p.on_ground), key=lambda p: (miles(p), p.callsign or p.tail)
        )
        listed = []
        for p in flying[:PLANES_LISTED]:
            row = {
                "callsign": p.callsign,
                "tail_number": p.tail,
                "aircraft": p.kind,
                "altitude_ft": p.altitude_ft,
                "lat": round(p.lat, 1),
                "lon": round(p.lon, 1),
            }
            listed.append(row | ({"nm_away": round(miles(p))} if place is not None else {}))
        answer: dict[str, Any] = {
            "registered_to": [
                f"{owner}: {count} tail numbers" for owner, count in fleet.owners[:5]
            ],
            "in_the_air": len(flying),
            "heard_on_the_ground": len(planes) - len(flying),
            "flying_by_type": dict(Counter(p.kind for p in flying).most_common(5)),
            "flying": listed,
        }
        if place is not None:
            answer["within_200_nm_of"] = place.name
        if kind.strip():
            answer["only_aircraft"] = kind.strip()
        if len(flying) > PLANES_LISTED:
            answer["note"] = f"flying lists {PLANES_LISTED} of {len(flying)}"
        if len(asked) < len(fleet.hexes):
            answer["note_partial"] = f"only {len(asked)} of {len(fleet.hexes)} planes were checked"
        return answer

    def _watch(self, network: str, caller: Caller, action: str, raw: str) -> dict[str, Any]:
        mine = [
            w
            for w in self._host.db.flight_watches()
            if w.network == network
            and not w.ended
            and caller.identity.owns(Identity(w.nick, w.account))
        ]
        if action == "list":
            return {"status": "ok", "watching": [w.ident for w in mine]}
        ident = flights.normalize(raw)
        if ident is None:
            return _BAD_IDENT
        if action == "cancel":
            found = [w for w in mine if w.ident == ident]
            for w in found:
                self._host.db.delete_flight_watch(w.id)
            if not found:
                return {"error": f"you were not watching {ident}"}
            return {"status": "ok", "message": f"stopped watching {ident}"}
        if action != "watch":
            return {"error": "action must be watch, cancel or list"}
        if any(w.ident == ident and w.target == caller.reply_target for w in mine):
            return {"status": "ok", "message": f"already watching {ident}"}
        if len(mine) >= WATCHES_PER_PERSON:
            return {"error": f"you already watch {len(mine)} flights; cancel one first"}

        now = time.time()
        flight = self._flights.resolve(ident)
        try:
            plane = self._flights.find(flight)
        except flights.FetchError as exc:
            self._host.log.warning("watch_flight: %s failed: %s", ident, exc)
            return _OUTAGE
        if plane is None and not flight.callsigns and not flights.is_tail(ident):
            return {
                "error": f"can't tell which airline {ident} is; give its callsign, like ACA772, "
                "or the tail number"
            }
        watch = FlightWatch(
            id=0,
            network=network,
            target=caller.reply_target,
            nick=caller.identity.raw_nick,
            account=caller.identity.account,
            ident=ident,
            created_at=now,
            checked_at=now,
        )
        flying = plane is not None and not plane.on_ground
        if plane is not None and flying:
            watch = _sighted(watch, plane)
        with self._adding:
            if len(self._host.db.flight_watches()) >= WATCHES_IN_ALL:
                return {"error": "too many flights are being watched; try again later"}
            self._host.db.add_flight_watch(watch)
        self._host.log.info("watch_flight: %s on %s for %s", ident, network, watch.nick)
        if flying:
            message = f"{ident} is in the air; {watch.nick} will be told here when it lands"
        else:
            message = (
                f"{ident} is not in the air that I can see; {watch.nick} will be told here "
                "when it is, and when it lands"
            )
        return {"status": "ok", "message": message}

    # -- the alerts -----------------------------------------------------------

    def run(self) -> None:
        """One scheduled pass. One watch failing must not stop the others."""
        for watch in self._host.db.flight_watches():
            if self._host._llm_executor.closing:
                return
            try:
                self._check(watch, time.time())
            except Exception:
                self._host.log.exception("flight watch on %s failed", watch.ident)

    def _check(self, watch: FlightWatch, now: float) -> None:
        low = watch.flying and watch.altitude_ft is not None and watch.altitude_ft < LOW_FT
        # Half a pass of slack, so a pass that runs early does not skip a turn.
        interval = (POLL_INTERVAL if low else CRUISE_INTERVAL) - POLL_INTERVAL / 2
        if not watch.ended and now - watch.checked_at >= interval:
            watch = self._advance(watch, now)._replace(checked_at=now)
            self._host.db.update_flight_watch(watch)
        if watch.outbox:
            self._say(watch, now)

    def _advance(self, watch: FlightWatch, now: float) -> FlightWatch:
        """``watch`` after one look at the feed, with what there is to say in its outbox."""
        flight = self._flights.resolve(watch.ident)
        try:
            plane = self._flights.find(flight, thorough=False)
        except flights.FetchError as exc:
            self._host.log.info("flight watch: %s unavailable: %s", watch.ident, exc)
            return self._expire(watch, now)
        if plane is None:
            return self._missing(watch, now)
        if plane.on_ground:
            if not watch.flying:
                return self._expire(watch, now)
            return watch._replace(outbox=self._landed(plane, flight), ended=True)
        seen = _sighted(watch, plane)
        if not watch.flying:
            seen = seen._replace(outbox=self._in_the_air(seen, plane))
        return self._expire(seen, now)

    def _in_the_air(self, watch: FlightWatch, plane: flights.Plane) -> str:
        height = f" at {plane.altitude_ft:,} ft" if plane.altitude_ft is not None else ""
        leaving = plane.altitude_ft is not None and plane.altitude_ft < LOW_FT
        near = self._flights.airport_near(plane) if leaving and not watch.descending else None
        if near is not None:
            return f"{watch.ident} has taken off near {near.label}. I'll say when it lands."
        return f"{watch.ident} is in the air{height}. I'll say when it lands."

    def _landed(self, plane: flights.Plane, flight: flights.Flight) -> str:
        near = self._flights.airport_near(plane)
        line = f"{flight.ident} is on the ground at {_place(plane.lat, plane.lon)}."
        if near is not None:
            miles = near.miles_from(plane)
            line = f"{flight.ident} has landed at {near.label}."
            if miles > flights.AT_AIRPORT_NM:
                line = f"{flight.ident} has landed {miles:.0f} nm from {near.label}."
        route = flight.route
        if (
            route is not None
            and route.fits(plane)
            and route.destination.miles_from(plane) > flights.NEAR_AIRPORT_NM
        ):
            line += f" It usually flies to {route.destination.label}."
        return line

    def _missing(self, watch: FlightWatch, now: float) -> FlightWatch:
        """The feed has no such plane: still on its way, or down where nobody hears it."""
        if (
            watch.flying
            and watch.descending
            and watch.seen_at is not None
            and now - watch.seen_at >= LOST_SECONDS
            and watch.altitude_ft is not None
            and watch.altitude_ft < LOW_FT
        ):
            last = self._last_position(watch)
            near = self._flights.airport_near(last)
            if near is not None:
                minutes = round((now - watch.seen_at) / 60)
                line = (
                    f"I lost {watch.ident} {minutes} minutes ago, coming down through "
                    f"{watch.altitude_ft:,} ft {near.miles_from(last):.0f} nm from "
                    f"{near.label}. It has probably landed."
                )
                return watch._replace(outbox=line, ended=True)
        return self._expire(watch, now)

    def _last_position(self, watch: FlightWatch) -> flights.Plane:
        return flights.Plane(
            callsign="",
            tail="",
            kind="",
            lat=watch.lat or 0.0,
            lon=watch.lon or 0.0,
            altitude_ft=watch.altitude_ft,
            on_ground=False,
            speed_kt=None,
            track=None,
            climb_fpm=None,
            seen_at=watch.seen_at or 0.0,
        )

    def _expire(self, watch: FlightWatch, now: float) -> FlightWatch:
        """End a watch that has run its time, and say so: silence would read as
        "still in the air"."""
        age = now - watch.created_at
        tracked = (
            watch.flying
            and watch.seen_at is not None
            and now - watch.seen_at < STILL_TRACKED_SECONDS
        )
        if age < WATCH_SECONDS or (tracked and age < WATCH_LIMIT_SECONDS):
            return watch
        line = f"I never saw {watch.ident} in the air, so I've stopped watching it."
        if watch.flying and watch.seen_at is not None:
            hours = round((now - watch.seen_at) / 3600)
            line = (
                f"I've stopped watching {watch.ident} without seeing it land. I last saw it "
                f"{hours} hours ago at {_place(watch.lat or 0.0, watch.lon or 0.0)}."
            )
        return watch._replace(outbox=line, ended=True)

    def _say(self, watch: FlightWatch, now: float) -> None:
        """Send the outbox, or leave it for the next pass if its place is out of reach."""
        irc = delivery.irc_for(watch.target, watch.network)
        if irc is None:
            if now - watch.created_at > OUTBOX_SECONDS:
                self._host.db.delete_flight_watch(watch.id)
            return
        # Settled before it is sent: a line lost is better than one repeated.
        if not watch.ended:
            self._host.db.update_flight_watch(watch._replace(outbox=""))
        elif not self._host.db.delete_flight_watch(watch.id):
            return  # cancelled meanwhile
        self._host.delivery.queue(
            irc, delivery.privmsg(watch.target, f"{watch.nick}: {watch.outbox}")
        )


def _sighted(watch: FlightWatch, plane: flights.Plane) -> FlightWatch:
    climb = plane.climb_fpm or 0.0
    # An approach levels off between descents, so level flight changes nothing.
    descending = climb < -DESCENT_FPM or (watch.descending and climb <= DESCENT_FPM)
    return watch._replace(
        flying=True,
        seen_at=plane.seen_at,
        lat=plane.lat,
        lon=plane.lon,
        altitude_ft=plane.altitude_ft,
        descending=descending,
    )
