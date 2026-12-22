"""Poller lifecycle and the read-cache / lifecycle-state ownership split."""

from __future__ import annotations

import pytest
from llm import status_monitor, statuspage


def green_snapshot(fetched_at: float = 1000.0, *, incidents=()) -> statuspage.Snapshot:
    return statuspage.Snapshot(
        page_name="Claude",
        page_url="https://status.claude.com",
        indicator="minor" if incidents else "none",
        description="Partial System Outage" if incidents else "All Systems Operational",
        components={"Claude API (api.anthropic.com)": "operational"},
        incidents={i.id: i for i in incidents},
        fetched_at=fetched_at,
    )


def incident(incident_id="inc1") -> statuspage.IncidentView:
    return statuspage.IncidentView(
        id=incident_id,
        name="Elevated error rates on Claude Opus 4.5",
        status="investigating",
        impact="minor",
        affected_components=("Claude API (api.anthropic.com)",),
        started_at=None,
        created_at=None,
        latest_update_body="We are investigating.",
        latest_update_at=None,
    )


@pytest.fixture
def status(status, mocker):
    """The shared harness with the announcing mocked: these tests stop at the poll."""
    status.announcer.announce = mocker.Mock(return_value=0)
    return status


class TestOwnershipSplit:
    def test_inline_fetch_does_not_advance_lifecycle_state(self, status):
        """The defect two reviewers found independently: a user's query must
        not consume the announcement."""
        status.announcer.run()  # cold start, seeds empty
        assert status.announcer.state[CLAUDE].seeded is True

        status.snapshot = green_snapshot(2000.0, incidents=[incident()])
        status.now = 2000.0  # clear the 30s fetch floor
        status.pages.refresh(CLAUDE)  # the tool's inline path

        assert status.pages.snapshots[CLAUDE].incidents, "read cache refreshed"
        assert status.announcer.state[CLAUDE].active == {}, "lifecycle state untouched"

    def test_incident_seen_first_by_the_tool_is_still_announced(self, status):
        status.announcer.run()
        status.snapshot = green_snapshot(2000.0, incidents=[incident()])
        status.now = 2000.0  # clear the 30s fetch floor
        status.pages.refresh(CLAUDE)
        status.announcer.run()
        assert status.announcer.announce.call_count == 1
        delta = status.announcer.announce.call_args[0][1]
        assert [i.id for i in delta.opened] == ["inc1"]


class TestDeltaReachesTheAnnouncer:
    """The poll's own gate on calling ``announce``.

    Every other announcer test calls ``announce`` directly with a
    hand-built Delta, so the branch that decides whether to call it at all was
    never covered from this side.
    """

    def test_an_all_clear_alone_still_reaches_the_announcer(self, status):
        """Observed in prod: incident hdynq1pc0fn8 cleared at 00:27:36 on
        2026-08-15 with the bot live and in the channel, and #clanker heard
        nothing. The resolved branch was added inside ``announce``
        while the caller stayed gated on ``delta.opened``, so an incident that
        cleared in a pass where nothing new opened was parked in
        ``pending_resolved`` and never spoken."""
        status.snapshot = green_snapshot(1000.0, incidents=[incident()])
        status.announcer.run()  # cold start seeds inc1 as live
        status.announcer.announce.reset_mock()

        status.snapshot = green_snapshot(2000.0)  # inc1 gone from the unresolved set
        status.announcer.run()

        assert status.announcer.announce.call_count == 1
        delta = status.announcer.announce.call_args[0][1]
        assert [i.id for i in delta.resolved] == ["inc1"]
        assert delta.opened == ()

    def test_a_quiet_poll_does_not_call_the_announcer(self, status):
        """The gate still has to gate: nothing opened and nothing cleared must
        not spend a pass in the announcer."""
        status.snapshot = green_snapshot(1000.0, incidents=[incident()])
        status.announcer.run()
        status.announcer.announce.reset_mock()

        status.snapshot = green_snapshot(2000.0, incidents=[incident()])
        status.announcer.run()

        assert status.announcer.announce.call_count == 0


class TestFailureHandling:
    def test_fetch_error_retains_last_good_state(self, status):
        status.snapshot = green_snapshot(1000.0, incidents=[incident()])
        status.announcer.run()
        before_active = dict(status.announcer.state[CLAUDE].active)

        status.fetch_error = statuspage.FetchError("boom")
        status.announcer.run()

        assert status.announcer.state[CLAUDE].active == before_active, (
            "state must not advance on failure"
        )
        assert CLAUDE in status.pages.snapshots

    def test_invalid_payload_does_not_seed(self, status):
        status.fetch_error = statuspage.InvalidPayload("garbage")
        status.announcer.run()
        assert CLAUDE not in status.announcer.state, "a bad body is not a cold start"

    def test_poll_swallows_unexpected_errors(self, status):
        status.fetch_error = RuntimeError("unexpected")
        status.announcer.run()  # must not raise

    def test_fetch_error_logs_at_info_not_warning(self, status):
        """Transient and self-healing: a network blip, a timeout, a 5xx. The
        next poll retries on its own — this must not page anyone."""
        status.fetch_error = statuspage.FetchError("boom")
        status.announcer.run()
        assert status.host.log.info.call_count == 1
        assert status.host.log.warning.call_count == 0

    def test_invalid_payload_logs_at_warning_not_info(self, status):
        """Structural, not transient: the page's vocabulary moved under a
        still-strict guard. A page that parsed yesterday and rejects today
        needs a human, not a silent retry — it must not share FetchError's
        log level."""
        status.fetch_error = statuspage.InvalidPayload("garbage")
        status.announcer.run()
        assert status.host.log.warning.call_count == 1
        assert status.host.log.info.call_count == 0


class TestFetchFloor:
    def test_inline_fetch_respects_the_floor(self, status):
        status.pages.last_fetch = {CLAUDE: 999.0}
        status.now = 1000.0
        before = len(status.fetched)
        status.pages.refresh(CLAUDE)
        assert len(status.fetched) == before, "inside the 30s floor, serve cache"

    def test_inline_fetch_proceeds_past_the_floor(self, status):
        status.pages.last_fetch = {CLAUDE: 900.0}
        status.now = 1000.0
        before = len(status.fetched)
        status.pages.refresh(CLAUDE)
        assert len(status.fetched) == before + 1


class TestDisabled:
    def test_empty_url_disables_polling(self, status):
        status.registry["statusPageUrls"] = []
        before = len(status.fetched)
        status.announcer.run()
        assert len(status.fetched) == before


class TestNotModified:
    def test_304_with_cache_returns_cached_snapshot_with_new_timestamp(self, status, mocker):
        cached = green_snapshot(1000.0)
        status.pages.snapshots = {CLAUDE: cached}
        status.now = 2000.0
        mocker.patch(
            "llm.status_monitor.statuspage.fetch_summary",
            return_value=statuspage.FetchResult(
                not_modified=True, payload=None, etag='W/"a"', modified=None
            ),
        )
        snap = status.real_fetch(CLAUDE)
        assert snap.fetched_at == 2000.0
        assert snap.incidents == cached.incidents
        assert snap.etag == cached.etag

    def test_304_with_no_cache_raises_fetch_error(self, status, mocker):
        status.pages.snapshots = {}
        mocker.patch(
            "llm.status_monitor.statuspage.fetch_summary",
            return_value=statuspage.FetchResult(
                not_modified=True, payload=None, etag=None, modified=None
            ),
        )
        with pytest.raises(statuspage.FetchError):
            status.real_fetch(CLAUDE)


class TestSourceList:
    def test_canonicalizes_dedupes_and_preserves_order(self, status):
        status.registry["statusPageUrls"] = [
            "https://status.claude.com/",
            "https://www.githubstatus.com",
            "HTTPS://STATUS.CLAUDE.COM",
        ]
        assert list(status.pages.named().values()) == [
            "https://status.claude.com",
            "https://www.githubstatus.com",
        ]

    def test_unusable_entries_are_dropped_not_fatal(self, status):
        status.registry["statusPageUrls"] = [
            "not a url",
            "https://www.githubstatus.com",
        ]
        assert list(status.pages.named().values()) == ["https://www.githubstatus.com"]

    def test_caps_at_max_sources(self, status):
        status.registry["statusPageUrls"] = [f"https://status{i}.example.com" for i in range(9)]
        assert len(list(status.pages.named().values())) == status_monitor.MAX_PAGES


CLAUDE = "https://status.claude.com"
GITHUB = "https://www.githubstatus.com"
CF = "https://www.cloudflarestatus.com"


class TestPerSourceState:
    def test_pruning_clears_every_keyed_structure(self, status):
        """Pruning only the lifecycle state would leave the other five growing without
        bound — the 5-source cap bounds the configured set, not the historical
        one."""
        status.announcer.state = {GITHUB: statuspage.StatusState(seeded=True)}
        status.pages.snapshots = {GITHUB: green_snapshot(1000.0)}
        status.pages.last_fetch = {GITHUB: 1000.0}
        status.pages.history_cache = {GITHUB: ()}
        status.pages.history_at = {GITHUB: 1000.0}
        status.pages.history_failed_at = {GITHUB: 1000.0}

        status.registry["statusPageUrls"] = []
        status.announcer.run()

        for held in (
            status.announcer.state,
            status.pages.snapshots,
            status.pages.last_fetch,
            status.pages.history_cache,
            status.pages.history_at,
            status.pages.history_failed_at,
        ):
            assert held == {}

    def test_pruning_keeps_configured_sources(self, status):
        status.announcer.state = {
            CLAUDE: statuspage.StatusState(seeded=True),
            GITHUB: statuspage.StatusState(seeded=True),
        }
        status.registry["statusPageUrls"] = [CLAUDE, GITHUB]
        status.announcer.run()
        assert set(status.announcer.state) == {CLAUDE, GITHUB}

    def test_fetch_floor_is_per_source(self, status):
        """One source's inline fetch must not suppress another's."""
        status.now = 1000.0
        status.pages.last_fetch = {CLAUDE: 1000.0}
        status.pages.refresh(GITHUB)
        assert len(status.fetched) == 1, "GitHub blocked by Claude's floor"
        status.pages.refresh(CLAUDE)
        assert len(status.fetched) == 1, "Claude's own floor did not hold"


class TestPassDeadline:
    def test_a_slow_source_defers_the_rest_and_sets_the_cursor(self, status):
        """A budget checked only between sources bounds nothing; the deferred
        source must be where the next pass starts."""
        status.registry["statusPageUrls"] = [CLAUDE, GITHUB]

        def slow_fetch(source, *, deadline=None):
            status.fetched.append(source)
            status.mono += 44.0  # burn nearly the whole 45s budget
            return green_snapshot(status.now)

        status.pages.fetch = slow_fetch
        status.announcer.run()

        assert status.fetched == [CLAUDE], "second source should be deferred"
        assert status.announcer.cursor == GITHUB, "next pass must resume at GitHub"

    def test_next_pass_starts_at_the_cursor(self, status):
        status.registry["statusPageUrls"] = [CLAUDE, GITHUB]
        status.announcer.cursor = GITHUB
        status.announcer.run()
        assert status.fetched == [GITHUB, CLAUDE]

    def test_a_completed_pass_clears_the_cursor(self, status):
        status.registry["statusPageUrls"] = [CLAUDE, GITHUB]
        status.announcer.run()
        assert status.announcer.cursor is None

    def test_a_cursor_no_longer_configured_restarts_at_the_head(self, status):
        status.registry["statusPageUrls"] = [CLAUDE]
        status.announcer.cursor = "https://gone.example.com"
        status.announcer.run()
        assert status.fetched == [CLAUDE]

    def test_a_failing_source_does_not_pin_the_head_of_the_rotation(self, status):
        """Advancing the cursor only on success would let one broken page
        starve every source behind it, forever."""
        status.registry["statusPageUrls"] = [CLAUDE, GITHUB]

        def failing_first(source, *, deadline=None):
            status.fetched.append(source)
            if source == CLAUDE:
                raise statuspage.FetchError("boom")
            return green_snapshot(status.now)

        status.pages.fetch = failing_first
        status.announcer.run()
        assert status.fetched == [CLAUDE, GITHUB], "GitHub must still be polled"
        assert status.announcer.cursor is None


class TestSourceIsolation:
    def test_one_dead_source_does_not_stop_the_others(self, status):
        status.registry["statusPageUrls"] = [CLAUDE, GITHUB]

        def half_broken(source, *, deadline=None):
            status.fetched.append(source)
            if source == CLAUDE:
                raise statuspage.FetchError("unreachable")
            return green_snapshot(status.now, incidents=[incident()])

        status.pages.fetch = half_broken
        status.announcer.run()

        assert CLAUDE not in status.pages.snapshots
        assert GITHUB in status.pages.snapshots
        assert status.announcer.state[GITHUB].seeded is True

    def test_state_does_not_leak_between_sources(self, status):
        status.registry["statusPageUrls"] = [CLAUDE, GITHUB]
        status.announcer.run()  # cold start seeds both empty

        def github_only_incident(source, *, deadline=None):
            status.fetched.append(source)
            if source == GITHUB:
                return green_snapshot(status.now, incidents=[incident("gh1")])
            return green_snapshot(status.now)

        status.pages.fetch = github_only_incident
        status.announcer.run()

        assert "gh1" in status.announcer.state[GITHUB].active
        assert status.announcer.state[CLAUDE].active == {}


class TestShutdownDuringAPass:
    def test_unload_stops_the_pass_before_the_next_source(self, status):
        """die() waits only 2s for running jobs, and the poll does not check
        closing today — a multi-source pass would keep fetching and running
        billed rewrites long after unload."""
        status.registry["statusPageUrls"] = [CLAUDE, GITHUB]

        def close_after_first(source, *, deadline=None):
            status.fetched.append(source)
            status.host._llm_executor.closing = True
            return green_snapshot(status.now)

        status.pages.fetch = close_after_first
        status.announcer.run()
        assert status.fetched == [CLAUDE]


class TestDeadlinePropagation:
    """The budget must reach the work, not just gate the loop between sources."""

    def test_timeout_cap_is_bounded_and_shrinks_across_sources(self, status):
        status.registry["statusPageUrls"] = [CLAUDE, GITHUB]
        caps = []

        def recording_fetch(source, *, deadline=None):
            status.fetched.append(source)
            caps.append(deadline - status.mono)
            status.mono += 10.0
            return green_snapshot(status.now)

        status.pages.fetch = recording_fetch
        status.announcer.run()

        assert len(caps) == 2
        assert caps[0] <= status_monitor.PASS_BUDGET, (
            "the first cap must not exceed the pass budget"
        )
        assert caps[1] < caps[0], "the second source's cap must reflect what the first spent"

    def test_low_remaining_budget_forces_template_only(self, status):
        status.registry["statusPageUrls"] = [CLAUDE, GITHUB]
        status.announcer.run()  # cold start seeds both sources quiet

        def burn_then_incident(source, *, deadline=None):
            status.fetched.append(source)
            if source == CLAUDE:
                status.mono += 30.0  # 45s budget - 30s = 15s left, under the 20s reserve
                return green_snapshot(status.now)
            return green_snapshot(status.now, incidents=[incident()])

        status.pages.fetch = burn_then_incident
        status.announcer.run()

        assert status.announcer.announce.call_args.kwargs["template_only"] is True

    def test_timeout_cap_bounds_the_real_fetch_call(self, status, mocker):
        """The caller-computed cap is worthless unless the callee's socket
        timeout actually shrinks to match it. This calls the real
        fetch, not the harness's fake, and asserts what reaches
        statuspage.fetch_summary."""
        status.registry["timeout"] = 30  # above the cap, so the cap must be what wins
        cached = green_snapshot(1000.0)
        status.pages.snapshots = {CLAUDE: cached}
        mock_fetch = mocker.patch(
            "llm.status_monitor.statuspage.fetch_summary",
            return_value=statuspage.FetchResult(
                not_modified=True, payload=None, etag=None, modified=None
            ),
        )
        timeout_cap = 5.0  # below both the registry timeout and the 30s ceiling

        status.real_fetch(CLAUDE, deadline=status.mono + timeout_cap)

        assert mock_fetch.call_args.kwargs["timeout"] <= timeout_cap


class TestAnnouncerIsReachedPerSource:
    def test_each_source_announces_its_own_incident(self, status):
        status.registry["statusPageUrls"] = [CLAUDE, GITHUB]
        status.announcer.run()  # cold start seeds both

        def both_broken(source, *, deadline=None):
            status.fetched.append(source)
            name = "c1" if source == CLAUDE else "g1"
            return green_snapshot(status.now, incidents=[incident(name)])

        status.pages.fetch = both_broken
        status.announcer.announce.reset_mock()
        status.announcer.announce.return_value = 1
        status.announcer.run()

        announced = {
            call.args[0]: [i.id for i in call.args[1].opened]
            for call in status.announcer.announce.call_args_list
        }
        assert announced == {CLAUDE: ["c1"], GITHUB: ["g1"]}


THIRD = "https://status.example.com"


class TestGlobalLineBudget:
    """MAX_LINES_PER_PASS is only enforced by the pass on the
    caller side of the announcer seam (lines_left -= self._poll_page(...)).
    Nothing on the callee side proves the budget actually shrinks across
    sources or stops a source once it is spent."""

    def test_second_source_receives_the_shrunk_budget(self, status):
        status.registry["statusPageUrls"] = [CLAUDE, GITHUB]
        status.announcer.run()  # cold start seeds both, quiet

        def both_incident(source, *, deadline=None):
            status.fetched.append(source)
            name = "c1" if source == CLAUDE else "g1"
            return green_snapshot(status.now, incidents=[incident(name)])

        status.pages.fetch = both_incident
        status.announcer.announce.reset_mock()
        status.announcer.announce.return_value = 4  # MAX_LINES_PER_PASS (5) - 4 = 1 left
        status.announcer.run()

        assert status.announcer.announce.call_count == 2
        assert status.announcer.announce.call_args_list[1].kwargs["lines_left"] == 1

    def test_a_third_source_is_never_announced_once_the_budget_is_spent(self, status):
        status.registry["statusPageUrls"] = [CLAUDE, GITHUB, THIRD]
        status.announcer.run()  # cold start seeds all three, quiet

        def all_incidents(source, *, deadline=None):
            status.fetched.append(source)
            name = {CLAUDE: "c1", GITHUB: "g1", THIRD: "t1"}[source]
            return green_snapshot(status.now, incidents=[incident(name)])

        status.pages.fetch = all_incidents
        status.announcer.announce.reset_mock()
        status.announcer.announce.return_value = 4  # first source alone exhausts the budget
        status.announcer.run()

        assert status.announcer.announce.call_count == 2, (
            "the third source must not be announced once lines_left is spent"
        )
        announced_sources = {call.args[0] for call in status.announcer.announce.call_args_list}
        assert THIRD not in announced_sources


class TestPageGrammar:
    """A bare URL stays valid and takes its host as its name, which is what
    statusPageUrls entries did before names existed."""

    def test_named_and_bare_entries_both_parse(self, status):
        status.registry["statusPageUrls"] = [
            "Claude=https://status.claude.com",
            "https://www.githubstatus.com",
        ]
        assert status.pages.named() == {
            "Claude": "https://status.claude.com",
            "www.githubstatus.com": "https://www.githubstatus.com",
        }

    @pytest.mark.parametrize(
        "entry",
        [
            "=https://status.claude.com",  # empty name
            "has space=https://x.example",  # impossible in a space list, but explicit
            "toolongname" * 5 + "=https://x.example",
            "bad!name=https://x.example",
            "Name=not a url",
            "Name=ftp://x.example",
            "Name=https://x.example/path",
        ],
    )
    def test_unusable_entries_are_dropped_not_fatal(self, status, entry):
        status.registry["statusPageUrls"] = [entry, "Good=https://status.claude.com"]
        assert status.pages.named() == {"Good": "https://status.claude.com"}

    def test_duplicate_name_keeps_the_first(self, status):
        status.registry["statusPageUrls"] = [
            "Dup=https://status.claude.com",
            "dup=https://www.githubstatus.com",
        ]
        assert status.pages.named() == {"Dup": "https://status.claude.com"}

    def test_two_names_one_canonical_source_drops_the_later(self, status):
        """A silent skip would show the operator a valid-looking entry in
        @config that never appears in the enum."""
        status.registry["statusPageUrls"] = [
            "Foo=https://status.claude.com",
            "Bar=https://status.claude.com/",
        ]
        assert status.pages.named() == {"Foo": "https://status.claude.com"}

    def test_long_bare_host_is_still_polled(self, status):
        """A bare URL's derived name used to be checked against
        PAGE_NAME_RE unmodified: a >32-char host (some AWS regional
        status hosts are exactly this shape) hit `continue` before the page
        was ever added, so it silently stopped being polled. [Finding 1]"""
        long_host_url = "https://status.us-gov-west-1.amazonaws.com"
        assert len(status_monitor.page_host(long_host_url)) > 32, (
            "fixture must exercise the >32 case"
        )
        status.registry["statusPageUrls"] = [long_host_url]
        named = status.pages.named()
        assert list(named.values()) == [long_host_url], (
            "the long-host bare URL must still be polled"
        )

    def test_bare_urls_differing_only_by_port_both_survive(self, status):
        """Two distinct canonical sources (different ports) used to derive
        the same name from urlparse(...).hostname alone, so the second was
        dropped as a duplicate name even though both were configured.
        [Finding 1]"""
        status.registry["statusPageUrls"] = ["https://x.example", "https://x.example:8443"]
        named = status.pages.named()
        assert len(named) == 2, "both ports must survive as distinct pages"
        assert len(set(named)) == 2, "the derived names must be distinct"
        assert set(named.values()) == {"https://x.example", "https://x.example:8443"}


class TestEnumIsConfigOnly:
    """The central design invariant: selector names come from operator config
    alone, never from a fetched payload. The design's first version was
    rejected specifically for deriving the enum from a snapshot's page_name
    — a compromised or renamed page could otherwise capture another page's
    selector. Nothing pinned this before; a regression seeding names from
    the read cache turned no test red. [Finding 2]"""

    def test_named_pages_ignores_fetched_page_name_even_after_a_poll(self, status):
        status.registry["statusPageUrls"] = [
            "Claude=https://status.claude.com",
            "CF=https://www.cloudflarestatus.com",
        ]

        before = status.pages.named()
        assert before == {"Claude": CLAUDE, "CF": CF}

        # The polled page's own page_name — untrusted, third-party — happens
        # to equal the OTHER configured page's operator-chosen name. This is
        # the exact shape an attacker or a careless page rename could
        # produce. Setting _fake_snapshot (not just pre-seeding the cache
        # directly) matters: the pass's own fetch would otherwise
        # overwrite a pre-seeded entry with an unpoisoned one before the
        # assertion below ever sees it.
        spoofed = statuspage.Snapshot(
            page_name="CF",
            page_url=CLAUDE,
            indicator="none",
            description="All Systems Operational",
            components={},
            incidents={},
            fetched_at=status.now,
        )
        status.snapshot = spoofed

        status.announcer.run()

        assert status.pages.snapshots[CLAUDE].page_name == "CF", (
            "fixture must actually poison the read cache"
        )

        after = status.pages.named()
        assert after == {"Claude": CLAUDE, "CF": CF}, (
            "a fetched page_name must never capture another page's configured selector"
        )
        assert list(after) == list(before), "poll-driven cache fills must not reorder the enum"
