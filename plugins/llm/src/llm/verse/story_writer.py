"""Writes one illustrated story page: the tale, its pictures, the HTML."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING, Any, NamedTuple

from ..artist import IMAGE_MODEL, ImageResult
from ..json_reply import extract_json_object
from ..pages import embed_illustrations, strip_images

if TYPE_CHECKING:
    from ..service import LLMService

_MAX_CHARS = 6000  # story length before the pictures go in
_IMAGE_TIMEOUT = 45  # seconds per picture
_DRAWN_AT_ONCE = 5

_SYSTEM_PROMPT = (
    "You produce an ILLUSTRATED page for the user's brief. Pick the mode that fits:\n"
    "- STORY: a tale, saga, myth, or recap — tell a vivid illustrated short story "
    "IN CHARACTER (persona below).\n"
    "- EXPLAINER: a request to explain, teach, or break down a concept ('explain "
    "X', 'how does Y work', 'a guide to Z') — write a clear, ACCURATE illustrated "
    "explainer: short labelled sections, the key ideas or steps depicted as "
    "diagrams or scenes that make them click. Teach honestly; do NOT fictionalize "
    "the facts. Use the persona's voice if one is given, but accuracy comes first.\n"
    "Write the prose, then choose the moments or ideas most worth illustrating.\n\n"
    "Respond with ONLY a single JSON object, no prose outside it, no code fence:\n"
    '{{"title": str, "style": str, "story_markdown": str, '
    '"illustrations": [{{"id": int, "caption": str, "image_prompt": str}}]}}\n'
    "{illustration_rules} For EACH illustration you DO include, put a matching "
    "[[illustration:N]] marker INLINE in story_markdown at the moment or idea it "
    "depicts, AND a corresponding entry in illustrations with the same integer id. "
    "image_prompt is a concrete, vivid "
    "visual description — for an explainer, the diagram or scene that makes the "
    "idea clear; for a story, the setting/characters/action/mood — not a caption. "
    "\nSTYLE: pick ONE cohesive visual style for the whole page and put it in "
    "'style' — the art medium and palette (e.g. 'muted watercolour storybook, "
    "warm earth tones'), PLUS a one-line fixed appearance for each recurring "
    "character (e.g. 'the Stinky Lads: three grubby teen boys in mud-caked "
    "football kit'). This exact 'style' string is prepended to EVERY illustration, "
    "so it is what keeps the art and the characters looking the same panel to "
    "panel. Do NOT repeat the style or those appearance details inside each "
    "image_prompt — keep image_prompt about the specific moment only. "
    "Keep it under {max_chars} characters."
    "{world}"
    "\n\nPERSONA:\n{persona}"
)

#: Injected before PERSONA when the storybook is drawn from a verse channel that
#: has canon. Grounds the freeform generator in the established cast so it uses
#: the real characters instead of inventing names. Empty string otherwise.
_WORLD_TEMPLATE = (
    "\n\nWORLD & CAST — these characters already exist in this world. Use them by "
    "name and keep them true to their descriptions; do NOT invent new names or "
    "backstories for anyone listed here:\n{roster}"
)


class StorybookResult(NamedTuple):
    """A published story. ``cost`` is the pictures; the text\'s is not known here."""

    url: str
    title: str
    image_count: int
    dropped: int
    cost: float = 0.0
    model: str = ""


def _illustration_rules(max_images: int) -> str:
    """The image-budget clause of the storybook prompt, scaled to ``max_images``.

    An ambient verse tale is prose-first (0-1 images) — the writing carries it;
    only an explicit "illustrate"/@story request opens the generous, several-
    picture storybook (>=2). This keeps the model from cramming pictures into a
    tale the user wanted mostly as text.
    """
    if max_images <= 0:
        return (
            "Rules: this is a PROSE page — write a full, vivid tale of about five "
            "paragraphs and include NO illustrations. Return an empty "
            '"illustrations" list and put no [[illustration:N]] markers in the text.'
        )
    if max_images == 1:
        return (
            "Rules: this is a PROSE-FIRST tale — the WRITING carries it. Write a "
            "full, vivid story of about five paragraphs. Include AT MOST ONE "
            "illustration, and only for the single strongest moment; zero "
            "illustrations is perfectly fine."
        )
    return (
        "Rules: illustrate GENEROUSLY — most pages want several pictures, not one. "
        f"Aim for 2 to {max_images} illustrations across the key beats or sections; "
        "a single picture usually undersells it, and zero is a failure."
    )


def parse_story(obj: object) -> dict[str, Any] | None:
    """Partial-tolerant validation. Requires title + story_markdown; drops
    malformed illustration entries rather than failing the whole story."""
    if not isinstance(obj, dict):
        return None
    title = obj.get("title")
    story = obj.get("story_markdown")
    if (
        not isinstance(title, str)
        or not title.strip()
        or not isinstance(story, str)
        or not story.strip()
    ):
        return None
    illos = []
    for it in obj.get("illustrations") or []:
        if (
            isinstance(it, dict)
            and isinstance(it.get("id"), int)
            and isinstance(it.get("caption"), str)
            and isinstance(it.get("image_prompt"), str)
            and it["image_prompt"].strip()
        ):
            illos.append(
                {
                    "id": it["id"],
                    "caption": it["caption"],
                    "image_prompt": it["image_prompt"],
                }
            )
    style = obj.get("style")
    style = style.strip() if isinstance(style, str) else ""
    return {
        "title": title.strip(),
        "style": style,
        "story_markdown": story,
        "illustrations": illos,
    }


class StoryWriter:
    def __init__(self, service: LLMService) -> None:
        self._service = service

    def write(
        self,
        brief: str,
        *,
        channel: str,
        persona: str,
        world_context: str = "",
        scene_context: str = "",
        max_images: int | None = None,
    ) -> StorybookResult | None:
        """Write, illustrate and publish a story page, or None if there is no page.

        ``world_context`` is the canon roster, so the tale uses the established
        cast. ``scene_context`` is a ``nick: line`` transcript of the recent
        scene, so a thin brief ("recap today") has something to draw on.

        A picture the filter refuses is left out rather than reworded, and the
        story still ships.
        """
        service = self._service
        if max_images is None:
            max_images = int(service.plugin.registryValue("verseStorybookMaxImages", channel))
        story = self._compose(
            brief,
            channel=channel,
            persona=persona,
            world_context=world_context,
            scene_context=scene_context,
            max_images=max_images,
        )
        if story is None:
            service.log.info("storybook: story generation returned nothing (brief=%r)", brief)
            return None
        wanted = story["illustrations"][:max_images]
        dropped = len(story["illustrations"]) - len(wanted)
        results = self._illustrate(wanted, story["style"])
        drawn = {
            it["id"]: (it["caption"], service.web.image_ref(result.url))
            for it, result in results
            if result.url and not result.error
        }
        service.log.info(
            "storybook: title=%r drew %i/%i illustrations, %i over the cap",
            story["title"],
            len(drawn),
            len(wanted),
            dropped,
        )
        body = strip_images(story["story_markdown"])[:_MAX_CHARS]
        embedded, used = embed_illustrations(body, drawn)
        title = story["title"]
        url = service.web.save_page(f"# {title}\n\n{embedded}\n", title=title, style="story")
        if not url:
            return None
        return StorybookResult(
            url=url,
            title=title,
            image_count=len(used),
            dropped=dropped,
            cost=sum(result.cost for _, result in results),
            model=IMAGE_MODEL,
        )

    def _illustrate(
        self, wanted: list[dict[str, Any]], style: str
    ) -> list[tuple[dict[str, Any], ImageResult]]:
        """Draw every picture at once. One that fails is a result with ``error``."""
        service = self._service
        # The image model remembers nothing between pictures, so the story's own
        # style line goes on every prompt to keep the cast looking like itself.
        # Capped: a long one would crowd out the scene.
        style = style[:200] or "storybook illustration, painted fairytale style"

        def draw(it: dict[str, Any]) -> tuple[dict[str, Any], ImageResult]:
            try:
                result = service.artist.draw_once(
                    f"{style}: {it['image_prompt']}", timeout=_IMAGE_TIMEOUT
                )
            except Exception as e:  # noqa: BLE001 — one bad picture must not sink the page
                error = service._sanitize(str(e))[:200]
                # A refusal can still have been charged.
                cost = service._billed_failure_cost(e, IMAGE_MODEL)
                result = ImageResult(content=error, error=error, cost=cost)
            result = result or ImageResult(content="", error="no picture came back")
            if result.error:
                service.log.warning("storybook: image id=%s failed: %s", it["id"], result.error)
            return it, result

        with ThreadPoolExecutor(_DRAWN_AT_ONCE, thread_name_prefix="storybook-img") as pool:
            return list(pool.map(draw, wanted))

    def _compose(
        self,
        brief: str,
        *,
        channel: str,
        persona: str,
        world_context: str = "",
        scene_context: str = "",
        max_images: int = 3,
    ) -> dict[str, Any] | None:
        """The story as :func:`parse_story` returns it, or None after three tries.

        Not the roleplay path: its overlay forbids Markdown, and its refusal
        check would trip on a dramatic title.
        """
        system = _SYSTEM_PROMPT.format(
            illustration_rules=_illustration_rules(max_images),
            max_chars=_MAX_CHARS,
            persona=persona or "",
            world=_WORLD_TEMPLATE.format(roster=world_context) if world_context.strip() else "",
        )
        user = brief or "Tell an illustrated story drawn from the recent scene."
        if scene_context.strip():
            user = (
                f"{user}\n\nRECENT SCENE (what actually happened — draw on it, "
                f"do not quote it verbatim):\n{scene_context}"
            )
        nudge = ""
        for _attempt in range(3):
            raw = self._service._ask_completion(system + nudge, user, channel)
            story = parse_story(extract_json_object(raw))
            if story is not None:
                return story
            nudge = "\n\nIMPORTANT: emit ONLY the JSON object — no prose, no fence."
        return None
