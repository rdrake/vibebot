"""Making memes: the ``make_meme`` tool, and the work behind ``@meme``.

``meme`` parses requests and resolves template names; ``meme_render`` draws.
This module puts them together with the models: one picks a template when the
user named none, another generates or edits the picture. It hosts the result
and books the usage.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from typing import TYPE_CHECKING, Any, Protocol

from supybot.i18n import PluginInternationalization

from . import meme, meme_picker, meme_render, meme_topics
from .assistant import ToolResult
from .pictures import download

if TYPE_CHECKING:
    from pathlib import Path

    from PIL import Image

    from .artist import MemePicture
    from .identity import Caller
    from .persistence import LLMDatabase
    from .service import LLMService

_ = PluginInternationalization("LLM")

# Parallel picture generations for one meme; the starter pack has four.
PICTURE_WORKERS = 4

TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "make_meme",
        "description": (
            "Make a meme and return the image URL. Two "
            "modes: the user names a template and gives captions "
            "(template + lines), or the user asks for a meme about "
            "something (brief) and the tool picks the template and "
            "writes the captions. Returns an error listing similar "
            "template names when a named template is unknown."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "template": {
                    "type": "string",
                    "description": (
                        "The meme's name exactly as the user wrote it, e.g. "
                        "'drake', 'distracted boyfriend', 'this is fine' — or "
                        "an image URL the user pasted, to caption that image. "
                        "Do not choose one yourself."
                    ),
                },
                "lines": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": (
                        "The captions in order, top to bottom / left to "
                        "right, verbatim from the user. Empty when the user "
                        "gave none."
                    ),
                },
                "brief": {
                    "type": "string",
                    "description": (
                        "What the meme should be about, in the user's words, "
                        "when they did not name a template. Leave template "
                        "empty in that case."
                    ),
                },
                "draw": {
                    "type": "string",
                    "description": (
                        "Only if the user asked to change the picture itself: "
                        "what to put in a blank photo area, or who/what to "
                        "swap in ('make the boyfriend a sysadmin'). For a "
                        "template with several picture areas, one description "
                        "per area separated by ' | '. Costs a draw per "
                        "picture; omit otherwise."
                    ),
                },
            },
            "required": [],
        },
    },
}


class MemeHost(Protocol):
    """What this module uses from the plugin."""

    log: logging.Logger
    db: LLMDatabase
    llm_service: LLMService

    def registryValue(self, name: str, *args: Any) -> Any: ...  # noqa: N802


class MemeMaker:
    """Turns a request into a hosted image. Most methods return ``(url, error)``; one is set."""

    def __init__(self, host: MemeHost) -> None:
        self._host = host

    def catalog(self) -> meme.MemeCatalog | None:
        """The bundled template catalog plus topic tags and aliases. None
        only when ``memes/templates.json`` is missing from the install."""
        catalog = meme.bundled_catalog()
        if catalog is None:
            self._host.log.warning("meme: templates unavailable: %s missing", meme.CATALOG_PATH)
            return None
        catalog = catalog.with_keywords(meme_topics.TOPICS)
        aliases = meme.parse_aliases(self._host.registryValue("memeAliases") or [])
        return catalog.with_aliases(aliases) if aliases else catalog

    def names_template(self, query: str, *, has_lines: bool) -> bool:
        """True when the user chose the template, so the picker stays out.

        An image URL or an exact id/name always counts. A fuzzy match
        ("willy wonka" → Condescending Wonka) counts only when captions came
        with it: "@meme y'all got any more of them flamethrowers" also
        fuzzy-matches yallgot, and it is a request, not a name.

        With no catalog there is nothing to pick from either: True sends the
        request straight to ``_make``, which says so once, instead of
        spending a grounding call on a picker that cannot run.
        """
        if meme.is_http_url(query.strip()):
            return True
        catalog = self.catalog()
        if catalog is None:
            return True
        if catalog.exact(query) is not None:
            return True
        return has_lines and catalog.resolve(query) is not None

    def make(
        self,
        caller: Caller,
        template_query: str,
        lines: list[str],
        options: meme.MemeOptions | None = None,
        *,
        named: bool = True,
        context: str | None = None,
    ) -> tuple[str | None, str]:
        """Render a named template, or let the picker choose one.

        The picker runs only when ``template_query`` names nothing the
        catalog knows — '@meme waiting for CI', or a miss with captions
        ('@meme how did you get so strong | ...'). When the picker declines
        and the user had ``named`` a template, the resolver's did-you-mean
        list follows its reason; a brief gets the reason alone.
        """
        if self.names_template(template_query, has_lines=any(x.strip() for x in lines)):
            return self._make(caller, template_query, lines, options)
        request = " | ".join(x for x in [template_query, *lines] if x)
        if options and options.draw:
            # The chat model's picture instruction is the subject of the
            # meme; without it the picker captioned a costume "My Meme".
            request = f"{request}\nPicture: {options.draw}"
        hosted, error = self._pick(caller, request, options, context=context)
        if hosted is None and named:
            _hosted, resolver_error = self._make(caller, template_query, lines, options)
            error = f"{error} {resolver_error}"
        return hosted, error

    def build_tool(
        self, caller: Caller
    ) -> tuple[list[dict[str, Any]], dict[str, Callable[[dict[str, Any]], ToolResult]]]:
        """Build the ``make_meme`` tool schema + handler.

        The model transcribes the template name the user said. A miss comes back
        as an error with suggestions for it to relay.
        """

        def handler(arguments: dict[str, Any]) -> ToolResult:
            template = arguments.get("template") or ""
            lines = arguments.get("lines") or []
            brief = arguments.get("brief") or ""
            if not (
                isinstance(template, str) and isinstance(lines, list) and isinstance(brief, str)
            ):
                return ToolResult(
                    content=json.dumps(
                        {"error": "template and brief must be strings and lines a list"}
                    )
                )
            lines = [str(line) for line in lines][: meme.MAX_LINES]
            draw = arguments.get("draw")
            options = meme.MemeOptions(
                draw=draw.strip() if isinstance(draw, str) and draw.strip() else None,
            )
            self._host.log.info(
                "make_meme: template=%r brief=%r lines=%s", template, brief[:80], len(lines)
            )
            if not (template.strip() or brief.strip()):
                return ToolResult(content=json.dumps({"error": "Give a template or a brief."}))
            hosted, error = self.make(
                caller,
                template.strip() or brief.strip(),
                lines,
                options,
                named=bool(template.strip()),
            )
            if hosted is None:
                return ToolResult(content=json.dumps({"error": error}))
            return ToolResult(content=json.dumps({"status": "ok", "message": hosted}))

        return [TOOL_SCHEMA], {"make_meme": handler}

    def _pick(
        self,
        caller: Caller,
        request: str,
        options: meme.MemeOptions | None = None,
        *,
        context: str | None = None,
    ) -> tuple[str | None, str]:
        """Let the meme model pick the template and captions, then render.

        Runs only when the user named no template the catalog knows. The
        pick is validated by :func:`meme.parse_pick` before anything renders;
        the picker's own completion is booked as a ``meme`` usage row under
        its model, beside the $0 row the render writes. Success is
        ``url — id | line | line`` so the channel sees what was chosen and
        can redo it by hand.
        """
        catalog = self.catalog()
        if catalog is None:
            return None, _("Meme templates are unavailable right now.")
        pick = meme_picker.pick_template(
            self._host.llm_service,
            request,
            catalog_brief=meme.catalog_brief(
                catalog,
                request,
                popular=meme.SEARCH_BRIEF_POPULAR,
                matches=meme.SEARCH_BRIEF_MATCHES,
            ),
            channel=caller.reply_target,
            context=context,
            search=lambda query: meme.search_brief(catalog, query),
        )
        self._log_usage(
            caller,
            pick.model,
            prompt=request,
            error=pick.error,
            cost=pick.cost,
            tokens=(pick.prompt_tokens, pick.completion_tokens),
        )
        if pick.error:
            return None, pick.error
        choice = meme.parse_pick(pick.content, catalog)
        self._host.log.info("meme_pick: request=%r -> %s", request[:120], choice)
        if isinstance(choice, str):
            return None, choice
        options = options or meme.MemeOptions()
        if choice.draw and not options.draw:
            options = replace(options, draw=choice.draw)
        hosted, error = self._make(caller, choice.template.id, choice.lines, options)
        if hosted is None:
            return None, error
        return f"{hosted} — {' | '.join([choice.template.id, *choice.lines])}", ""

    def _make(
        self,
        caller: Caller,
        template_query: str,
        lines: list[str],
        options: meme.MemeOptions | None = None,
    ) -> tuple[str | None, str]:
        """Resolve, render, host. ``(url, error)``; one is set.

        Shared by @meme and the make_meme tool so an unknown name or a wrong
        caption count reads the same in both places.

        Writes one $0 usage row per render, under model ``meme-render``:
        free, but media generation is attributable, and @usage should count a
        meme the way it counts a draw. A resolver miss never renders and gets
        no row, same as a draw prompt that fails validation.
        """
        options = options or meme.MemeOptions()
        catalog = self.catalog()
        if catalog is None:
            return None, _("Meme templates are unavailable right now.")
        plan = meme.plan_meme(catalog, template_query, lines, options)
        if plan.error or plan.lines is None or plan.template is None:
            return None, plan.error or _("Could not build that meme.")
        self._host.log.info("meme: template=%s lines=%s", plan.template.id, len(lines))
        # A template with picture slots gets generated pictures masked into
        # its blanks before the captions go on; any other template keeps the
        # whole-image edit below.
        pictures: list[Image.Image | None] = []
        picture_note = ""
        if options.draw and plan.template.slots:
            pictures, picture_note = self._slot_pictures(caller, plan.template, options.draw)
        hosted, error = self._render(plan.template, plan.lines, options, pictures)
        self._log_usage(
            caller, "meme-render", prompt=" | ".join([plan.template.id, *lines]), error=error
        )
        if not hosted:
            return None, error
        if picture_note:
            return f"{hosted} — {picture_note}", ""
        if options.draw and not plan.template.slots:
            return self._edit(caller, hosted, options.draw), ""
        return hosted, ""

    def _render(
        self,
        template: meme.MemeTemplate,
        lines: list[str],
        options: meme.MemeOptions,
        pictures: list[Image.Image | None] | None = None,
    ) -> tuple[str | None, str]:
        """Draw the captions and host the PNG. ``(url, error)``; one is set.

        ``pictures`` go into the template's slots first, so the captions sit
        on top. A custom template's image is fetched through the same
        guarded downloader as any untrusted URL.
        """
        source: Path | bytes | None = template.image
        if template.background:
            fetched = download(template.background, log=self._host.log)
            if fetched is None:
                return None, _("Could not fetch that image.")
            source = fetched[0]
        if source is None:
            return None, _("That template has no image.")
        try:
            image = meme_render.load_image(source)
            if pictures and template.slots:
                image = meme_render.insert_pictures(image, template.slots, pictures)
            png = meme_render.render(
                image,
                template.boxes,
                lines,
                font=options.font,
                layout_top=options.layout_top,
            )
        except Exception:
            self._host.log.exception("meme: render failed for %s", template.id)
            return None, _("Could not draw that meme.")
        hosted = self._host.llm_service.web.save_image(png, "png")
        return (hosted, "") if hosted else (None, _("Could not save that meme."))

    def _slot_pictures(
        self, caller: Caller, template: meme.MemeTemplate, draw: str
    ) -> tuple[list[Image.Image | None], str]:
        """One generated picture per slot, and a note if any failed.

        Each slot's picture is generated at the aspect ratio nearest its
        box, in parallel, and booked as its own ``meme`` usage row under the
        image model. A failed slot stays blank and the note says why: the
        captions are the meme, the pictures are extras.
        """
        assert template.image is not None
        base = meme_render.load_image(template.image)
        drawings = meme.slot_drawings(draw, len(template.slots))
        # One generation per distinct description, reused for every slot
        # that asks for it: "same" must show the same picture twice.
        first_slot: dict[str, int] = {}
        for index, drawing in enumerate(drawings):
            first_slot.setdefault(drawing, index)

        def one(drawing: str) -> MemePicture:
            width, height = meme_render.slot_size(base, template.slots[first_slot[drawing]])
            ratio = meme.nearest_aspect_ratio(width, height)
            return self._host.llm_service.artist.picture(drawing, aspect_ratio=ratio)

        unique = list(first_slot)
        workers = min(PICTURE_WORKERS, len(unique))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            results = dict(zip(unique, pool.map(one, unique), strict=True))
        made: dict[str, Image.Image | None] = {}
        errors: list[str] = []
        for drawing, result in results.items():
            self._log_usage(
                caller, result.model, prompt=drawing, error=result.error, cost=result.cost
            )
            picture = None
            if result.data:
                try:
                    picture = meme_render.load_image(result.data)
                except Exception:
                    self._host.log.exception("meme: generated picture unreadable")
            if picture is None:
                errors.append(result.error or "no picture")
            made[drawing] = picture
        self._host.log.info(
            "meme_pictures: template=%s slots=%s generated=%s failed=%s",
            template.id,
            len(template.slots),
            len(made),
            len(errors),
        )
        pictures = [made[drawing] for drawing in drawings]
        if not errors:
            return pictures, ""
        if len(errors) == len(made):
            return pictures, f"picture not added: {errors[0]}"
        return pictures, f"{len(errors)} of {len(made)} pictures not added: {errors[0]}"

    def _edit(self, caller: Caller, hosted: str, draw: str) -> str:
        """Send the captioned meme through the edit model; the line to post.

        The captions are already pixels, so a refusal costs the picture and
        not the meme: the reply is the captioned URL with a note. The edit's
        own row goes into the usage table under the edit model, beside the
        $0 render row, at what xAI reported (or the list price).
        """
        result = self._host.llm_service.artist.edit(hosted, draw)
        self._log_usage(caller, result.model, prompt=draw, error=result.error, cost=result.cost)
        self._host.log.info("meme_edit: draw=%r -> %s", draw[:120], result.error or result.url)
        if result.error or not result.url:
            return f"{hosted} — picture not added: {result.error or 'no image'}"
        return result.url

    def _log_usage(
        self,
        caller: Caller,
        model: str,
        *,
        prompt: str,
        error: str | None,
        cost: float = 0.0,
        tokens: tuple[int, int] = (0, 0),
    ) -> None:
        """Book one ``meme`` usage row. A failure here never costs the user the meme."""
        try:
            self._host.db.log_usage(
                caller.identity.raw_nick,
                caller.reply_target,
                "meme",
                model,
                *tokens,
                cost,
                prompt=prompt[:200],
                status="error" if error else "success",
                error_detail=(error or "")[:200],
            )
        except Exception:
            self._host.log.exception("meme usage logging failed")
