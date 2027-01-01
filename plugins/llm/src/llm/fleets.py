"""Which planes a company or organisation has, from the public registers.

The feeds can't be searched by owner, so this reads the aircraft database that
ADS-B sites share (built from Mictronics' and national registers) and keeps
the hex codes of the planes whose owner matches.

Companies only. The registers also name private owners, and a lookup from a
person's name to where they are flying would let anyone on IRC follow them. An
owner is searchable only if the name has a word companies use and the owner has
several planes, which also leaves out the shell company around a family's one.

Nothing here imports Limnoria.
"""

from __future__ import annotations

import http.client
import re
import time
import urllib.request
import zlib
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass

from .flights import USER_AGENT, FetchError
from .redirects import no_redirect_opener
from .weather import TTLCache

REGISTER_URL = "https://raw.githubusercontent.com/wiedehopf/tar1090-db/csv/aircraft.csv.gz"
REGISTER_TTL = 24 * 3600.0
MAX_BYTES = 40 * 1024 * 1024
MAX_UNPACKED = 300 * 1024 * 1024

FEWEST_PLANES = 3
# A name that fits more owners than this says too little: "air", "first".
MOST_OWNERS = 25

# Without one of these an owner is taken for a person.
COMPANY_WORDS = frozenset(
    [
        "INC",
        "INCORPORATED",
        "LLC",
        "CORP",
        "CORPORATION",
        "CO",
        "COMPANY",
        "LTD",
        "LIMITED",
        "LP",
        "LLP",
        "PLC",
        "GMBH",
        "PTY",
        "AIR",
        "AIRLINE",
        "AIRLINES",
        "AIRWAYS",
        "AVIATION",
        "AEROSPACE",
        "HELICOPTERS",
        "SERVICES",
        "UNIVERSITY",
        "COLLEGE",
        "SCHOOL",
        "HOSPITAL",
        "FOUNDATION",
        "GOVERNMENT",
        "DEPARTMENT",
        "DEPT",
        "AGENCY",
        "ADMINISTRATION",
        "MINISTRY",
        "FORCE",
        "ARMY",
        "NAVY",
        "GUARD",
        "POLICE",
        "SHERIFF",
        "PATROL",
        "COUNTY",
        "CITY",
        "STATE",
        "PROVINCE",
    ]
)

Fetch = Callable[[str], bytes]


def default_fetch(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})  # noqa: S310
    try:
        with no_redirect_opener().open(request, timeout=20) as response:
            body = response.read(MAX_BYTES + 1)
    except (OSError, http.client.HTTPException) as exc:
        raise FetchError(f"{type(exc).__name__}: {exc}") from exc
    if len(body) > MAX_BYTES:
        raise FetchError(f"register exceeds {MAX_BYTES} bytes")
    return body


@dataclass(frozen=True)
class Fleet:
    """The planes of every owner a name fits; ``owners`` is largest first.

    ``hexes`` holds only the aircraft type asked for; ``owners`` counts them all.
    """

    owners: tuple[tuple[str, int], ...]
    hexes: tuple[str, ...]


class TooBroadError(Exception):
    """The name fits too many owners to mean one company."""


def _words(name: str) -> list[str]:
    return re.sub(r"[^A-Z0-9 ]", " ", name.upper().replace("'", "").replace(".COM", " COM")).split()


def _squash(text: str) -> str:
    """``"Airbus A-350"`` as ``AIRBUSA350``: types are hyphenated as the register likes."""
    return re.sub(r"[^A-Z0-9]", "", text.upper())


def _unpack(packed: bytes) -> str:
    try:
        unpacker = zlib.decompressobj(wbits=zlib.MAX_WBITS | 16)
        text = unpacker.decompress(packed, MAX_UNPACKED)
        if unpacker.unconsumed_tail or not unpacker.eof:
            raise FetchError("the register is cut short or too large")
    except zlib.error as exc:
        raise FetchError(f"unreadable register: {exc}") from exc
    return text.decode("utf-8", "replace")


class Fleets:
    """Finds fleets by company name. Thread-safe.

    The register is kept packed (9 MB) and scanned for each question, which
    takes about a second; an index of it would hold the whole register in memory.
    """

    def __init__(
        self, fetch: Fetch | None = None, *, clock: Callable[[], float] = time.time
    ) -> None:
        self._fetch: Fetch = fetch or (lambda url: default_fetch(url))
        self._cache = TTLCache(clock=clock)

    def find(self, name: str, kind: str = "") -> Fleet | None:
        """The fleet of the company ``name``; None when there is none to show.

        ``kind`` keeps one type: "A350" and "737" match every variant.

        Raises:
            FetchError: The register can't be read.
            TooBroadError: The name fits too many companies.
        """
        wanted = _words(name)
        if len("".join(wanted)) < 3:
            return None
        packed = self._cache.get("register", REGISTER_TTL, lambda: self._fetch(REGISTER_URL))
        model = _squash(kind)
        planes: dict[str, list[str]] = defaultdict(list)
        right_kind: set[str] = set()
        for line in _unpack(packed).splitlines():
            # hex;tail;type;flags;description;year;owner;
            if wanted[0] not in line.upper():
                continue
            fields = line.split(";")
            if len(fields) < 7 or not re.fullmatch(r"[0-9A-Fa-f]{6}", fields[0]):
                continue
            owner = _words(fields[6])
            if owner[: len(wanted)] == wanted and COMPANY_WORDS.intersection(owner):
                code = fields[0].lower()
                planes[" ".join(owner)].append(code)
                if model in _squash(f"{fields[2]} {fields[4]}"):
                    right_kind.add(code)
        fleets = {o: hexes for o, hexes in planes.items() if len(hexes) >= FEWEST_PLANES}
        if not fleets:
            return None
        if len(fleets) > MOST_OWNERS:
            raise TooBroadError
        largest = sorted(fleets, key=lambda o: (-len(fleets[o]), o))
        return Fleet(
            owners=tuple((o, len(fleets[o])) for o in largest),
            hexes=tuple(h for o in largest for h in fleets[o] if h in right_kind),
        )
