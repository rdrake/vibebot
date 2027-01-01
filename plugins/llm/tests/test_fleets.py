"""Which owners in the aircraft register can be searched for, and what comes back."""

from __future__ import annotations

import gzip

import pytest
from llm import fleets
from llm.flights import FetchError


def register(**owners: int) -> bytes:
    """A packed register in which each owner (``_`` is a space) has that many planes."""
    lines = []
    for owner, count in owners.items():
        for _ in range(count):
            code = f"{len(lines) + 0xA00000:06X}"
            lines.append(f"{code};N{len(lines)};C172;00;;2001;{owner.replace('_', ' ')};")
    return gzip.compress("\n".join(lines).encode())


def find(name: str, **owners: int) -> fleets.Fleet | None:
    return fleets.Fleets(lambda _url: register(**owners)).find(name)


@pytest.mark.parametrize("name", ["Air Canada", "air canada", "AIR-CANADA"])
def test_a_company_is_found_by_the_start_of_its_name(name: str) -> None:
    fleet = find(name, Air_Canada=4, AIR_CANADA_ROUGE_LP=3, PassionAir_Canada_Inc=5)
    assert fleet is not None
    assert fleet.owners == (("AIR CANADA", 4), ("AIR CANADA ROUGE LP", 3))
    assert len(fleet.hexes) == 7
    assert fleet.hexes[0] == "a00000"  # lower case, as the feeds need it


@pytest.mark.parametrize(("kind", "planes"), [("C172", 4), ("c-172", 4), ("737", 0), ("", 4)])
def test_a_fleet_can_be_narrowed_to_a_type(kind: str, planes: int) -> None:
    fleet = fleets.Fleets(lambda _url: register(Big_Air_Inc=4)).find("Big Air", kind)
    assert fleet is not None and len(fleet.hexes) == planes


@pytest.mark.parametrize("owner", ["GATES_STEVEN", "GATES,_Ross_Howard", "GATES_FAMILY_TRUST"])
def test_a_persons_planes_are_never_found_however_many_they_have(owner: str) -> None:
    assert find("Gates", **{owner: 9}) is None


def test_a_company_with_one_or_two_planes_is_not_found() -> None:
    """It is often one family's plane."""
    assert find("Gates", GATES_AIR_LLC=2) is None


def test_part_of_a_word_is_not_a_match() -> None:
    assert find("Gate", GATES_AIR_LLC=5) is None


def test_a_name_too_short_to_mean_anything_finds_nothing() -> None:
    assert find("A", A_LLC=5) is None
    assert find("", A_LLC=5) is None


def test_a_name_that_fits_many_companies_is_refused() -> None:
    with pytest.raises(fleets.TooBroadError):
        find("first", **{f"FIRST_{i}_LLC": 3 for i in range(30)})


@pytest.mark.parametrize("damage", [b"<html>", register(A_LLC=3)[:-12]])
def test_a_damaged_register_is_an_outage_not_an_empty_one(damage: bytes) -> None:
    with pytest.raises(FetchError):
        fleets.Fleets(lambda _url: damage).find("NetJets")
