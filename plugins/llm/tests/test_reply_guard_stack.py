"""Tests for the reply-guard table itself.

The individual detectors have their own suites; this one pins the properties
the *table* is responsible for:

* order, because the first guard to fire wins the turn;
* the split around the invented-image check, which may rewrite the reply;
* fall-through, because an exhausted guard has to yield to the next one
  rather than swallowing the turn.
"""

from __future__ import annotations

from llm.profile import PROFILE_CHAT
from llm.reply_guards import (
    POST_IMAGE_REPLY_GUARDS,
    PRE_IMAGE_REPLY_GUARDS,
    REPLY_GUARDS,
    ReplyGuardContext,
)
from llm.turn import run_reply_guards


def _ctx(content: str, **over: object) -> ReplyGuardContext:
    """A context that trips nothing unless a field is overridden."""
    base: dict[str, object] = {
        "content": content,
        "prompt": "unrelated prompt",
        "route_profile": PROFILE_CHAT,
        "prior_replies": (),
    }
    base.update(over)
    return ReplyGuardContext(**base)  # type: ignore[arg-type]


class TestTableShape:
    """The table is the contract; pin what the loop relies on."""

    def test_order_is_the_documented_order(self) -> None:
        """Order is behaviour — the first guard to fire wins the turn."""
        assert [g.key for g in PRE_IMAGE_REPLY_GUARDS] == ["echo"]
        assert [g.key for g in POST_IMAGE_REPLY_GUARDS] == [
            "safety_refusal",
            "degraded",
            "repeat",
        ]

    def test_keys_are_unique_across_both_halves(self) -> None:
        """The retry ledger is keyed by guard key, so collisions would share budget."""
        keys = [g.key for g in PRE_IMAGE_REPLY_GUARDS + POST_IMAGE_REPLY_GUARDS]
        assert len(keys) == len(set(keys))
        assert set(REPLY_GUARDS) == set(keys)


class TestDetectorsAreScopedCorrectly:
    """Each detector reads only what it should from the context."""

    def test_repeat_compares_against_prior_replies(self) -> None:
        """With no anchors there is nothing to near-duplicate."""
        line = "The stinky lads charged the gym in a cloud of gammon fumes."
        guard = REPLY_GUARDS["repeat"]
        assert guard.detect(_ctx(line, prior_replies=(line,)))
        assert not guard.detect(_ctx(line, prior_replies=()))

    def test_echo_compares_against_the_prompt(self) -> None:
        """The echo guard is the only one that reads ctx.prompt."""
        guard = REPLY_GUARDS["echo"]
        echoed = "what is the capital of france"
        assert guard.detect(_ctx(echoed, prompt=echoed))
        assert not guard.detect(_ctx("Paris.", prompt=echoed))


class TestRunReplyGuards:
    """The driver: budget, fall-through, and what it appends."""

    def test_clean_reply_fires_nothing(self, make_service) -> None:  # type: ignore[no-untyped-def]
        """A good reply survives every guard and the caller does not re-roll."""
        svc, _plugin = make_service(assistantModel="gpt-4")
        messages: list[dict] = []
        spent = dict.fromkeys(REPLY_GUARDS, 0)
        fired = run_reply_guards(
            svc.log,
            POST_IMAGE_REPLY_GUARDS,
            _ctx("Here's your bacon, Jordan."),
            spent,
            messages,
            model="gpt-4",
            channel="#afternet",
        )
        assert fired is False
        assert messages == []
        assert set(spent.values()) == {0}

    def test_firing_spends_budget_and_seeds_the_nudge(self, make_service) -> None:  # type: ignore[no-untyped-def]
        """The rejected reply goes back with its nudge, and budget is spent."""
        svc, _plugin = make_service(assistantModel="gpt-4")
        messages: list[dict] = []
        spent = dict.fromkeys(REPLY_GUARDS, 0)
        refusal = "I can't help with that."

        fired = run_reply_guards(
            svc.log,
            POST_IMAGE_REPLY_GUARDS,
            _ctx(refusal),
            spent,
            messages,
            model="gpt-4",
            channel="#afternet",
        )

        assert fired is True
        assert spent["safety_refusal"] == 1
        assert messages[0] == {"role": "assistant", "content": refusal}
        assert messages[1]["role"] == "user"
        assert messages[1]["content"] == REPLY_GUARDS["safety_refusal"].nudge

    def test_exhausted_guard_falls_through_to_the_next(self, make_service) -> None:  # type: ignore[no-untyped-def]
        """Budget is checked before the detector, so a spent guard yields."""
        svc, _plugin = make_service(assistantModel="gpt-4")
        spent = dict.fromkeys(REPLY_GUARDS, 0)
        spent["safety_refusal"] = REPLY_GUARDS["safety_refusal"].max_retries
        # Trips safety_refusal (already spent) AND repeat (still has budget).
        refusal = "I can't help with that."
        messages: list[dict] = []

        fired = run_reply_guards(
            svc.log,
            POST_IMAGE_REPLY_GUARDS,
            _ctx(refusal, prior_replies=(refusal,)),
            spent,
            messages,
            model="gpt-4",
            channel="#afternet",
        )

        assert fired is True
        assert spent["safety_refusal"] == 1, "exhausted guard must not spend again"
        assert spent["repeat"] == 1, "the next eligible guard should have fired"
        assert messages[1]["content"] == REPLY_GUARDS["repeat"].nudge

    def test_all_exhausted_delivers_the_reply(self, make_service) -> None:  # type: ignore[no-untyped-def]
        """After every budget is gone the reply is delivered, not errored."""
        svc, _plugin = make_service(assistantModel="gpt-4")
        spent = {k: g.max_retries for k, g in REPLY_GUARDS.items()}
        messages: list[dict] = []
        fired = run_reply_guards(
            svc.log,
            POST_IMAGE_REPLY_GUARDS,
            _ctx("I can't help with that."),
            spent,
            messages,
            model="gpt-4",
            channel="#afternet",
        )
        assert fired is False
        assert messages == []
