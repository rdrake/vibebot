"""Image URLs pasted into @ask reach the vision model once validated."""

from __future__ import annotations

from typing import TYPE_CHECKING

from .conftest import make_completion_response

if TYPE_CHECKING:
    from pytest_mock import MockerFixture

PNG = b"\x89PNG\r\n\x1a\n"


def test_only_public_image_links_are_fetched(make_service, mocker: MockerFixture) -> None:
    service, _plugin = make_service(assistantModel="xai/grok-4.3")
    mocker.patch("llm.pictures.resolves_to_public", return_value=True)
    fetch = mocker.patch("llm.pictures.download", return_value=(PNG, "png"))
    mocker.patch("llm.service.provider.chat", return_value=make_completion_response("Cats."))

    service.assistant_completion(
        prompt="what are these?",
        images=["https://x.example/a.png", "javascript:alert(1).png", "https://x.example/b.jpg"],
        nick="ibutsu",
        channel="#afternet",
        db=mocker.MagicMock(),
        context=mocker.MagicMock(),
        bot_nick="VibeBot",
        capabilities=frozenset({"llm.ask"}),
        account="ibutsu",
    )

    assert [call.args[0] for call in fetch.call_args_list] == [
        "https://x.example/a.png",
        "https://x.example/b.jpg",
    ]
