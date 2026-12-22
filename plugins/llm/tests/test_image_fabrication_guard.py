"""Tests for the fabricated-image-URL guard.

The stale-image guard caught the model REPOSTING a real image URL out of
history after generate_image failed. This covers the sibling failure it could
not see: the model skipping the tool entirely and INVENTING a URL.

Observed in #afternet on 2026-08-01, in the same minute as a genuine success:

    20:28:58  draw a wizard         -> paste.boxlabs.uk/img/img_6a6e571adf508.jpg   (20s, real)
    20:29:49  draw rdrake ...       -> irc.rdrake.org/llm/image/<slug>.png          (2s, invented)

The invented URLs 404 -- no such directory, no such files -- and there was no
op=image_generation in the log for either. Every structural check passed them
through, because the old detector only recognised the mint filename shape
(``img_<hex>.<ext>``) and a fabrication does not look minted: findall returned
nothing, so the reply read as clean. Worse, the guard was gated on the image
tool having FAILED, which is exactly what does not happen when the model never
calls it.

So detection matches any image URL and filters by host, and the guard runs
unconditionally. A fabrication is recoverable, so it forces the tool and
retries rather than apologising.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from llm.assistant import ToolCallbackResult
from llm.reply_guards import (
    IMAGE_FABRICATION_FALLBACK,
    MAX_IMAGE_FABRICATION_RETRIES,
    drop_urls,
    input_text,
    unminted_image_urls,
)
from llm.service import LLMService

from .conftest import make_completion_response, make_tool_call

if TYPE_CHECKING:
    from pytest_mock import MockerFixture

OWN_HOSTS = frozenset({"irc.rdrake.org", "paste.boxlabs.uk"})
# Shape the model invented: our host, but a path and filename scheme that has
# never existed.
FABRICATED = "https://irc.rdrake.org/llm/image/9c8e7f4b-rdrake-dismantling-vibebot.png"
# Shape _save_image_bytes actually returns.
REAL_MINTED = "https://paste.boxlabs.uk/img/img_6a6e571adf508.jpg"


# The shape the Grok chat model invented on 2026-12-11 with tool_calls=0: an
# extension-less link on a host that serves only generated images.
OAI_FABRICATED = "https://files.oaiusercontent.com/file-abc123fartboy?se=2026-12-11&sig=mno012pqr"


class TestUnmintedDetection:
    """The detector must see invented URLs, not just mint-shaped ones."""

    def test_flags_fabricated_url_on_our_host(self) -> None:
        """The exact URL from #afternet is caught, even when the input quotes it."""
        assert unminted_image_urls(FABRICATED, set(), OWN_HOSTS, FABRICATED) == [FABRICATED]

    def test_unseen_url_is_caught_without_any_own_host(self) -> None:
        """An unset httpUrlBase leaves the host set empty; provenance still
        catches a link the model was never given."""
        assert unminted_image_urls(FABRICATED, set(), frozenset(), "") == [FABRICATED]

    def test_accepts_the_url_this_turn_minted(self) -> None:
        """A real generated image is not a fabrication."""
        assert not unminted_image_urls(f"here you go: {REAL_MINTED}", {REAL_MINTED}, OWN_HOSTS, "")

    def test_flags_mint_shaped_url_regardless_of_host(self) -> None:
        """The original host-independent check survives the widening, even
        for a mint-shaped link the input carries (a stale repost)."""
        stale = "https://elsewhere.example/llm/img_6a669cbcbc700.jpg"
        assert unminted_image_urls(stale, set(), frozenset(), stale) == [stale]

    def test_passes_another_bot_image_the_model_was_given(self) -> None:
        """Someone else's image link that is in the input is legitimate."""
        other = "https://www.larrystrong.com/img-gen/gi_20260801_picard.jpg"
        seen = f"<LarryBot> {other}"
        assert not unminted_image_urls(f"look: {other}", set(), OWN_HOSTS, seen)

    def test_flags_a_foreign_image_link_nobody_gave_the_model(self) -> None:
        """2026-12-09: an invented cdn.discordapp.com link with a placeholder id."""
        fake = "https://cdn.discordapp.com/attachments/123456789/987654321/image.png"
        assert unminted_image_urls(f"here: {fake}", set(), OWN_HOSTS, "draw a cat") == [fake]

    def test_flags_extensionless_link_on_an_image_cdn(self) -> None:
        """2026-12-11: the oaiusercontent fakes carry no file extension, and
        sentence punctuation after them is not part of the link."""
        reply = f"Here's your boy: {OAI_FABRICATED}."
        assert unminted_image_urls(reply, set(), OWN_HOSTS, "draw a boy") == [OAI_FABRICATED]

    def test_extensionless_link_on_an_ordinary_host_is_not_an_image(self) -> None:
        """A web page link the model invents is not this guard's business:
        forcing generate_image would answer it with a picture."""
        assert not unminted_image_urls("see https://example.com/article", set(), OWN_HOSTS, "")

    def test_plain_reply_has_nothing_to_flag(self) -> None:
        """A reply with no image URL is never a fabrication."""
        assert not unminted_image_urls("no image for you", set(), OWN_HOSTS, "")

    def test_empty_content_is_safe(self) -> None:
        """Empty content short-circuits without touching the regexes."""
        assert unminted_image_urls("", set(), OWN_HOSTS, "") == []


class TestInputText:
    """Provenance counts what the model was given, never what it said."""

    def test_the_bot_own_earlier_reply_is_not_provenance(self) -> None:
        """2026-12-11: the same invented link went out four times, copied from
        the bot's own history. An assistant turn must not vouch for it."""
        messages = [
            {"role": "user", "content": "draw cheese"},
            {"role": "assistant", "content": OAI_FABRICATED},
            {"role": "user", "content": "draw it again"},
        ]
        assert OAI_FABRICATED not in input_text(messages)

    def test_user_tool_and_pasted_image_parts_count(self) -> None:
        """Text from users and tools, and the URL of a pasted image, all count."""
        pasted = "https://i.example/cat.png"
        messages = [
            {"role": "system", "content": "sys"},
            {"role": "tool", "tool_call_id": "t1", "content": "result https://r.example/a.jpg"},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "what is this"},
                    {"type": "image_url", "image_url": {"url": pasted}},
                    "not a part",
                ],
            },
        ]
        text = input_text(messages)
        assert "https://r.example/a.jpg" in text
        assert pasted in text
        assert "what is this" in text


def test_drop_urls_removes_only_the_named_links() -> None:
    """The real image stays; the invented one and its gap go."""
    reply = f"{REAL_MINTED}  and  {OAI_FABRICATED}"
    assert drop_urls(reply, [OAI_FABRICATED]) == f"{REAL_MINTED} and"


class TestFabricationForcesTheTool:
    """Recovery: the user asked for a picture, so produce one."""

    @pytest.fixture
    def service(self, make_service) -> LLMService:  # type: ignore[no-untyped-def]
        svc, _plugin = make_service(
            assistantModel="xai/grok-4.3", httpUrlBase="https://irc.rdrake.org/llm"
        )
        return svc

    def test_invented_url_is_retried_with_the_tool_forced(
        self, service: LLMService, mocker: MockerFixture
    ) -> None:
        """The #afternet sequence, recovered: fabrication -> forced call -> real image."""
        responses = [
            # Step 1: the model writes a URL without calling anything.
            make_completion_response(FABRICATED),
            # Step 2: forced to call generate_image.
            make_completion_response(
                None, tool_calls=[make_tool_call("generate_image", {"prompt": "rdrake"})]
            ),
            make_completion_response(f"Here you go: {REAL_MINTED}"),
        ]
        captured_kwargs: list[dict] = []

        def fake_completion(**kwargs: object) -> object:
            captured_kwargs.append(kwargs)
            return responses[len(captured_kwargs) - 1]

        mocker.patch("llm.service.provider.chat", side_effect=fake_completion)

        result = service.assistant_completion(
            prompt="draw rdrake dismantling you",
            nick="ibutsu",
            channel="#afternet",
            db=mocker.MagicMock(),
            context=mocker.MagicMock(),
            bot_nick="VibeBot",
            capabilities=frozenset({"llm.ask", "llm.draw"}),
            account="ibutsu",
            draw_fn=lambda _p, **_kw: ToolCallbackResult(True, REAL_MINTED),
        )

        assert FABRICATED not in (result.content or "")
        assert REAL_MINTED in (result.content or "")
        # The retry must actually force the tool, not merely ask again.
        assert captured_kwargs[1].get("tool_choice") == {
            "type": "function",
            "function": {"name": "generate_image"},
        }

    def test_the_tool_is_forced_for_one_step_only(
        self, service: LLMService, mocker: MockerFixture
    ) -> None:
        """A forced draw that fails must not be forced again on every later
        step: each one is another billed image attempt."""
        responses = [
            make_completion_response(FABRICATED),
            make_completion_response(
                None, tool_calls=[make_tool_call("generate_image", {"prompt": "rdrake"})]
            ),
            make_completion_response("The filter blocked that one, sorry."),
        ]
        captured_kwargs: list[dict] = []

        def fake_completion(**kwargs: object) -> object:
            captured_kwargs.append(kwargs)
            return responses[len(captured_kwargs) - 1]

        mocker.patch("llm.service.provider.chat", side_effect=fake_completion)
        draws: list[str] = []

        def draw_fn(prompt: str, **_kw: object) -> ToolCallbackResult:
            draws.append(prompt)
            return ToolCallbackResult(False, "Content blocked by safety filters")

        service.assistant_completion(
            prompt="draw rdrake dismantling you",
            nick="ibutsu",
            channel="#afternet",
            db=mocker.MagicMock(),
            context=mocker.MagicMock(),
            bot_nick="VibeBot",
            capabilities=frozenset({"llm.ask", "llm.draw"}),
            account="ibutsu",
            draw_fn=draw_fn,
        )

        assert len(captured_kwargs) == 3
        assert captured_kwargs[1].get("tool_choice") == {
            "type": "function",
            "function": {"name": "generate_image"},
        }
        assert "tool_choice" not in captured_kwargs[2]
        assert draws == ["rdrake"]

    def test_unrecovered_fabrication_becomes_an_honest_failure(
        self, service: LLMService, mocker: MockerFixture
    ) -> None:
        """A model that keeps inventing gets replaced, not published.

        An invented link is worse than an admitted failure: it 404s, and
        nothing about the reply looks wrong to the user.
        """
        mocker.patch(
            "llm.service.provider.chat",
            side_effect=lambda **_: make_completion_response(FABRICATED),
        )

        result = service.assistant_completion(
            prompt="draw rdrake dismantling you",
            nick="ibutsu",
            channel="#afternet",
            db=mocker.MagicMock(),
            context=mocker.MagicMock(),
            bot_nick="VibeBot",
        )

        assert FABRICATED not in (result.content or "")
        assert result.content == IMAGE_FABRICATION_FALLBACK
        assert MAX_IMAGE_FABRICATION_RETRIES == 1

    def test_without_the_image_tool_the_link_is_replaced_not_forced(
        self, service: LLMService, mocker: MockerFixture
    ) -> None:
        """Forcing a tool the request does not carry is a provider 400.

        With draw unavailable (no image key), the invented link must become
        the fallback line in one step, with no tool_choice naming
        generate_image.
        """
        mocker.patch.object(service, "draw_unavailable_reason", return_value="no key")
        captured_kwargs: list[dict] = []

        def fake_completion(**kwargs: object) -> object:
            captured_kwargs.append(kwargs)
            return make_completion_response(FABRICATED)

        mocker.patch("llm.service.provider.chat", side_effect=fake_completion)

        result = service.assistant_completion(
            prompt="draw rdrake dismantling you",
            nick="ibutsu",
            channel="#afternet",
            db=mocker.MagicMock(),
            context=mocker.MagicMock(),
            bot_nick="VibeBot",
        )

        assert result.content == IMAGE_FABRICATION_FALLBACK
        assert len(captured_kwargs) == 1
        assert "tool_choice" not in captured_kwargs[0]

    def test_genuine_image_reply_is_untouched(
        self, service: LLMService, mocker: MockerFixture
    ) -> None:
        """The guard must not interfere with a real generated image."""
        responses = [
            make_completion_response(
                None, tool_calls=[make_tool_call("generate_image", {"prompt": "a wizard"})]
            ),
            make_completion_response(REAL_MINTED),
        ]
        calls: list[object] = []

        def fake_completion(**kwargs: object) -> object:
            calls.append(kwargs)
            return responses[len(calls) - 1]

        mocker.patch("llm.service.provider.chat", side_effect=fake_completion)

        result = service.assistant_completion(
            prompt="draw a wizard",
            nick="rdrake",
            channel="#afternet",
            db=mocker.MagicMock(),
            context=mocker.MagicMock(),
            bot_nick="VibeBot",
            capabilities=frozenset({"llm.ask", "llm.draw"}),
            account="rdrake",
            draw_fn=lambda _p, **_kw: ToolCallbackResult(True, REAL_MINTED),
        )

        assert REAL_MINTED in (result.content or "")
        # A successful draw short-circuits after generate_image, so it costs
        # exactly one completion. Pinning that catches the guard forcing a
        # needless extra step (and another image charge) on a clean turn.
        assert len(calls) == 1


class TestForeignHostFabrication:
    """The 2026-12-11 failures: invented links on hosts that are not ours."""

    @pytest.fixture
    def service(self, make_service) -> LLMService:  # type: ignore[no-untyped-def]
        svc, _plugin = make_service(
            assistantModel="xai/grok-4-1-fast-non-reasoning",
            httpUrlBase="https://irc.rdrake.org/llm",
        )
        return svc

    def test_invented_oaiusercontent_link_forces_a_real_draw(
        self, service: LLMService, mocker: MockerFixture
    ) -> None:
        """ "draw cheese" came back as a made-up files.oaiusercontent.com link
        with tool_calls=0. Now the tool is forced and the real image goes out."""
        responses = [
            make_completion_response(f"Here's your cheese: {OAI_FABRICATED}"),
            make_completion_response(
                None, tool_calls=[make_tool_call("generate_image", {"prompt": "cheese"})]
            ),
        ]
        captured_kwargs: list[dict] = []

        def fake_completion(**kwargs: object) -> object:
            captured_kwargs.append(kwargs)
            return responses[len(captured_kwargs) - 1]

        mocker.patch("llm.service.provider.chat", side_effect=fake_completion)

        result = service.assistant_completion(
            prompt="draw cheese",
            nick="fc43",
            channel="#afternet",
            db=mocker.MagicMock(),
            context=mocker.MagicMock(),
            bot_nick="VibeBot",
            capabilities=frozenset({"llm.ask", "llm.draw"}),
            account="fc43",
            draw_fn=lambda _p, **_kw: ToolCallbackResult(True, REAL_MINTED),
        )

        assert result.content == REAL_MINTED
        assert captured_kwargs[1].get("tool_choice") == {
            "type": "function",
            "function": {"name": "generate_image"},
        }

    def test_a_real_image_survives_an_invented_one_beside_it(
        self, service: LLMService, mocker: MockerFixture
    ) -> None:
        """2026-12-09: real draws plus an invented cdn.discordapp.com link in
        the same reply. The invented link goes; the real picture stays."""
        fake = "https://cdn.discordapp.com/attachments/123456789/987654321/image.png"
        responses = [
            make_completion_response(
                None,
                tool_calls=[
                    make_tool_call("generate_image", {"prompt": "a wizard"}),
                    make_tool_call("no_such_tool", {}),
                ],
            ),
            make_completion_response(f"{REAL_MINTED} {fake}"),
        ]
        calls: list[object] = []

        def fake_completion(**kwargs: object) -> object:
            calls.append(kwargs)
            return responses[len(calls) - 1]

        mocker.patch("llm.service.provider.chat", side_effect=fake_completion)

        result = service.assistant_completion(
            prompt="draw a wizard",
            nick="rdrake",
            channel="#afternet",
            db=mocker.MagicMock(),
            context=mocker.MagicMock(),
            bot_nick="VibeBot",
            capabilities=frozenset({"llm.ask", "llm.draw"}),
            account="rdrake",
            draw_fn=lambda _p, **_kw: ToolCallbackResult(True, REAL_MINTED),
        )

        assert REAL_MINTED in (result.content or "")
        assert fake not in (result.content or "")
        assert result.content != IMAGE_FABRICATION_FALLBACK
