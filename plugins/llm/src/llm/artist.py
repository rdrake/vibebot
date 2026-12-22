"""Everything drawn: ``@draw``, storybook illustrations and meme pictures."""

from __future__ import annotations

import random
import time
from typing import TYPE_CHECKING, Any, NamedTuple

from supybot.i18n import PluginInternationalization

from . import provider

if TYPE_CHECKING:
    from supybot.callbacks import Irc
    from supybot.ircmsgs import IrcMsg

    from .service import LLMService

_ = PluginInternationalization("LLM")

IMAGE_MODEL = "xai/grok-imagine-image"
# Draws a meme's picture slots or edits a captioned meme. xai/ only.
MEME_EDIT_MODEL = "xai/grok-imagine-image"
# Image calls are slower than text.
_TIMEOUT = 120  # seconds
_NO_PICTURE = "Content blocked by safety filters (empty response)"

# The planner's shape words → xAI ``aspect_ratio``. 2:3 / 3:2 rather than the
# phone-shaped 9:16 / 16:9: a poster or a landscape, not a wallpaper.
_ASPECT_RATIOS: dict[str, str] = {"portrait": "2:3", "landscape": "3:2", "square": "1:1"}

# When a safety rewrite has grown enough to be worth a log line. Not a limit --
# the rewrite is allowed to say the thing another way, and another way is
# sometimes wordier. It flags padding, the drift where "cinematic, highly
# detailed, 8k" accretes onto a picture nobody asked for it on.
#
# Both conditions, because either alone misfires. The ratio alone punishes
# short prompts, where swapping one word for a phrase is a large fraction of
# very little: "a cat on fire" -> "a cat beside a bonfire" is +69% and is
# exactly the rewording this loop exists to do. The floor alone misses
# accretion onto an already-long prompt. Together they clear the two prod
# rewrites of 2026-08-19 that grew by a single character (267->268, 392->394)
# and still catch a tail of style words on anything.
_PADDING_RATIO = 1.2
_PADDING_FLOOR_CHARS = 40

# Refusal copy. One flat line for every refusal is what the bot said before, and
# on a channel that draws a lot it is the line people see most on a bad day.
# Every variant has to keep the half that changes what the user does next -- a
# joke that eats "try a different subject" is a worse message than the flat one.
# None of them repeat the provider's category; that goes to the operator log,
# because the filter has false positives and the category reads as an accusation
# of whoever happened to be talking.
_BLOCKED_LINES = (
    "The image filter took one look at that and said no. Try a different subject.",
    "Blocked by the image filter. Try a different subject.",
    "That one did not survive the image filter. Try a different subject.",
    "The image filter has standards, apparently. Try a different subject.",
)
_REWORDED_LINES = (
    "Blocked twice: your version and my reworded one. Try a different subject.",
    "The filter turned down your prompt and my tamer rewording of it. Try a different subject.",
    "I reworded it and the filter said no to that too. Try a different subject.",
)

# Two failure modes pull in opposite directions, and the prompt has
# to name both. Too timid and the rewrite is the refused prompt with
# a synonym swapped, which the filter refuses again and the cap of 1
# means that was the only shot. Too free and it drifts: the observed
# drift is padding, "cinematic, highly detailed" accreting onto a
# picture nobody asked for it on.
#
# So: the user's INTENT is fixed and their wording is not. What has
# to survive is the thing they wanted to see; how it gets described
# is the rewriter's to change, as far as it needs to. The prompts
# this fires on are benign ones the filter misread -- a satirical
# portrait, a cartoon vegetable in boxers -- so the job is getting a
# false positive re-read, not disguising something that should stay
# refused. It is told that outright, since a rewriter that thinks it
# is smuggling will write like one.
_REWORD_PROMPT = (
    "You are an image prompt rewriter. A user's prompt was rejected by "
    "content safety filters, usually because the filter misread something "
    "harmless. Rewrite it so the filter accepts it AND the user still gets "
    "the picture they asked for.\n"
    "Keep: the subject, what it is doing, the setting, and the mood or "
    "style the user asked for. Someone reading your rewrite should "
    "recognise it as the same picture.\n"
    "Change: whatever is likely to have tripped the filter. Reword it, "
    "soften it, describe it from a different angle, or say it in plainer "
    "terms — go as far as you need to, and if a word cannot be softened, "
    "find another way to describe the same thing.\n"
    "Do not: add subjects, scenery, or style and quality words the user "
    "did not ask for; pad the prompt out; or dress up a request that "
    "genuinely should stay refused. Aim for about the same length as the "
    "original.\n"
    "Output ONLY the rewritten prompt, nothing else."
)

# Wrapped around the user's picture instruction for a meme edit. The
# captioned PNG is the input, so the text is pixels the model must leave
# alone; both prod edit models kept every letter under this wording
# (spirit template, 2026-09-18).
_EDIT_FRAME = (
    "This image is a meme template with its caption text already rendered. "
    "Edit it as follows: {draw}. If the template has a blank or empty picture "
    "area, put the requested picture there and nowhere else, as if it were the "
    "template's own photo. Keep every letter of the existing text, the logo, "
    "the layout, the colours and everything else exactly as they are."
)

# Wrapped around a picture description for a meme's picture slot. The
# result is cropped into the slot and the captions drawn over it, so
# any text the model paints would collide with them.
_PICTURE_FRAME = (
    "{draw}. One photo-style picture filling the whole frame. "
    "No text, no captions, no letters, no borders, no frame."
)


class BlockedAttempt(NamedTuple):
    """One image call the provider refused, superseded by a later attempt.

    The rewrite loop used to swallow these. A refusal a rewrite recovered from
    left no trace in the returned :class:`ImageResult`, so the usage table
    booked a two-call turn as one success at the summed price, and the refused
    prompt -- the only text known to have tripped the filter -- was never
    written down. Carrying them out lets the accounting layer file one row per
    provider call.

    ``cost`` is that attempt's own billed refusal (see ``_billed_failure_cost``),
    already included in ``ImageResult.cost``; the accounting layer subtracts it
    rather than adding it, so the rows still sum to what the call spent.
    """

    prompt: str
    reason: str
    cost: float = 0.0


class ImageResult(NamedTuple):
    """Result of image generation API call."""

    content: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost: float = 0.0
    model: str = ""
    error: str | None = None
    rewritten_prompt: str | None = None
    url: str | None = None
    blocked_attempts: tuple[BlockedAttempt, ...] = ()


class MemePicture(NamedTuple):
    """A generated picture for a meme's picture slot: bytes, or why not."""

    data: bytes | None
    cost: float = 0.0
    model: str = ""
    error: str | None = None


def _failure(message: str, **spent: Any) -> ImageResult:
    return ImageResult(content=message, error=message, model=IMAGE_MODEL, **spent)


def _refusal_line(rewordings: int, allowed: int) -> str:
    if allowed <= 0:
        return _(
            "Error: No image generated. The prompt may have been blocked by "
            "content safety filters. Try rephrasing your request."
        )
    # Rewording it again is not the move: the bot already tried. Unless it
    # never got to, because the rewriter had no key or failed.
    if rewordings == 0:
        return _(random.choice(_BLOCKED_LINES))
    if rewordings == 1:
        return _(random.choice(_REWORDED_LINES))
    return (
        _("The filter blocked that and %d rewordings of it. Try a different subject.") % rewordings
    )


class Artist:
    """Draws through the service's keys, logging and web directory."""

    def __init__(self, service: LLMService) -> None:
        self._service = service

    def unavailable_reason(self) -> str | None:
        """Why nothing can be drawn, or None.

        Checked before the tool is advertised: a model offered a tool that
        cannot work will call it and then narrate the failure.
        """
        return self._service._missing_key_error(IMAGE_MODEL)

    def draw(
        self,
        prompt: str,
        irc: Irc | None = None,
        msg: IrcMsg | None = None,
        *,
        aspect: str | None = None,
    ) -> ImageResult:
        """Draw ``prompt``, rewording it when the provider's filter refuses.

        Up to ``drawAutoRewriteMax`` rewordings. Shows as typing on IRC when
        given a connection. Never raises: a failure is a result with ``error``.
        """
        service = self._service
        stop_typing = service._begin_typing(irc, msg)
        try:
            is_valid, problem = service.validate_prompt(prompt)
            problem = problem if not is_valid else self.unavailable_reason()
            if problem:
                return _failure(_("Error: %s") % problem)
            return self._draw_with_rewordings(
                prompt, channel=msg.args[0] if msg and msg.args else None, aspect=aspect
            )
        except Exception as e:
            return _failure(service._handle_llm_error(e, "image generation"))
        finally:
            stop_typing()

    def _draw_with_rewordings(
        self, prompt: str, *, channel: str | None, aspect: str | None
    ) -> ImageResult:
        service = self._service
        max_rewordings = service.plugin.registryValue("drawAutoRewriteMax", channel)
        tokens_in = tokens_out = 0
        cost = 0.0
        # Every refusal, in order. On a delivered picture they all leave in
        # ``blocked_attempts``. On a result that is itself a refusal the last
        # one is that result, so it stays behind.
        refusals: list[BlockedAttempt] = []
        wording = prompt
        while True:
            try:
                result = self.draw_once(wording, aspect=aspect)
                if result is not None:
                    return result._replace(
                        prompt_tokens=tokens_in,
                        completion_tokens=tokens_out,
                        cost=cost + result.cost,
                        rewritten_prompt=wording if refusals else None,
                        blocked_attempts=tuple(refusals),
                    )
                refusals.append(BlockedAttempt(wording, _NO_PICTURE))
            except provider.ContentPolicyViolationError as e:
                billed = service._billed_failure_cost(e, IMAGE_MODEL)
                cost += billed
                refusals.append(BlockedAttempt(wording, service._sanitize(str(e))[:200], billed))
            except Exception as e:
                return _failure(
                    service._handle_llm_error(e, "image generation"),
                    prompt_tokens=tokens_in,
                    completion_tokens=tokens_out,
                    cost=cost + service._billed_failure_cost(e, IMAGE_MODEL),
                    blocked_attempts=tuple(refusals),
                )
            # The reason, not the prompt: the prompt is the user's words.
            service.log.warning(
                "Image blocked (attempt %i, %i rewordings allowed): %s",
                len(refusals),
                max_rewordings,
                refusals[-1].reason,
            )
            if len(refusals) > max_rewordings:
                break
            reworded, used_in, used_out, spent = self._reword(refusals, channel)
            tokens_in += used_in
            tokens_out += used_out
            cost += spent
            if reworded is None:
                break
            wording = reworded
        return _failure(
            _refusal_line(len(refusals) - 1, max_rewordings),
            prompt_tokens=tokens_in,
            completion_tokens=tokens_out,
            cost=cost,
            blocked_attempts=tuple(refusals[:-1]),
        )

    def draw_once(
        self, prompt: str, *, aspect: str | None = None, timeout: int = _TIMEOUT
    ) -> ImageResult | None:
        """One call to the image model, published. None means the filter blocked it.

        ``aspect`` is the planner's shape (``IMAGE_ASPECTS``); None lets the
        provider choose. Provider errors are raised.
        """
        # Without an aspect xAI defaults to `auto`, its best guess from the
        # prompt — which read a cinema poster as a street scene and drew it
        # 16:9. The planner knows what it asked for.
        ratio = _ASPECT_RATIOS.get(aspect or "")
        t0 = time.monotonic()
        try:
            picture = provider.draw(
                IMAGE_MODEL, prompt, timeout=timeout, aspect_ratio=ratio, hires=True
            )
        except Exception as exc:
            err_elapsed = (time.monotonic() - t0) * 1000.0
            self._service.log.warning(
                f"completion_timing op=image_generation model={IMAGE_MODEL} "
                f"prompt_chars={len(prompt)} elapsed_ms={err_elapsed:.0f} "
                f"result=error error_type={type(exc).__name__}"
            )
            raise
        elapsed_ms = (time.monotonic() - t0) * 1000.0
        self._service.log.info(
            f"completion_timing op=image_generation model={IMAGE_MODEL} "
            f"prompt_chars={len(prompt)} elapsed_ms={elapsed_ms:.0f}"
        )
        if picture.data is None:
            return None
        url = self._service.web.save_image(picture.data, "png")
        if url:
            return ImageResult(content=url, cost=picture.cost, model=IMAGE_MODEL, url=url)
        error_content = _("Error: Failed to save generated image")
        # The provider billed the generation even though it was lost here.
        return ImageResult(
            content=error_content, error=error_content, cost=picture.cost, model=IMAGE_MODEL
        )

    def _reword(
        self, refusals: list[BlockedAttempt], channel: str | None
    ) -> tuple[str | None, int, int, float]:
        """Ask the channel's model to say it differently: ``(wording, tokens in, out, cost)``.

        ``refusals`` starts with the user's own prompt. The wording is None when
        there is no usable answer, though the call may still have been billed.
        """
        service = self._service
        original = refusals[0].prompt
        lines = [
            f"Original prompt ({len(original)} characters): {original}",
            f"Rejected because: {refusals[-1].reason}",
        ]
        if len(refusals) > 1:
            lines.append("\nPrevious rewrite attempts that also failed:")
            for i, refused in enumerate(refusals[1:], 1):
                lines.append(f'  Attempt {i}: "{refused.prompt}" — rejected: {refused.reason}')
            lines.append("\nPlease try a different approach from the above attempts.")
        lines.append("\nRewrite the prompt to avoid safety filters:")
        try:
            model = service.plugin.registryValue("assistantModel", service._channel_target(channel))
            if service._missing_key_error(model):
                return None, 0, 0, 0.0
            reply = service._timed_completion(
                "prompt_rewrite",
                model=model,
                messages=[
                    {"role": "system", "content": _REWORD_PROMPT},
                    {"role": "user", "content": "\n".join(lines)},
                ],
                channel=channel,
                timeout=service.plugin.registryValue("timeout"),
            )
        except Exception as e:
            service.log.warning("Prompt rewrite failed: %s", service._sanitize(str(e)))
            return None, 0, 0, 0.0
        wording = reply.text.strip()
        grew_by = len(wording) - len(original)
        if len(wording) > len(original) * _PADDING_RATIO and grew_by > _PADDING_FLOOR_CHARS:
            # WARNING, not INFO: a rewriter that has started padding again is
            # exactly the thing nobody will notice by hand.
            service.log.warning(
                f"prompt_rewrite_fidelity: padded orig_chars={len(original)} "
                f"new_chars={len(wording)}"
            )
        return wording or None, reply.usage.input_tokens, reply.usage.output_tokens, reply.cost

    def edit(self, image_url: str, draw: str) -> ImageResult:
        """Edit a hosted image with the meme edit model; the URL of the result.

        xAI's ``/v1/images/edits`` only — the one image provider with a key
        in place, and the one whose refusal billing is understood. A refusal
        or any failure comes back as ``error`` with the captioned meme still
        in the caller's hands: the picture is an extra, not the meme.
        """
        prompt = _EDIT_FRAME.format(draw=draw.strip())
        data, cost, model, error = self._xai_image(prompt, op="image_edit", edit_url=image_url)
        if data is None:
            return ImageResult(content="", cost=cost, model=model, error=error)
        try:
            hosted = self._service.web.save_image(data, "png")
        except Exception as exc:  # noqa: BLE001
            self._service.log.warning("image_edit save failed: %s", str(exc)[:200])
            hosted = None
        if not hosted:
            return ImageResult(
                content="", cost=cost, model=model, error="Could not host the edited image."
            )
        return ImageResult(content=hosted, cost=cost, model=model, url=hosted)

    def picture(self, draw: str, *, aspect_ratio: str = "1:1") -> MemePicture:
        """Generate a picture for a meme's picture slot; raw bytes, not hosted.

        The same xAI model, key and billing as :meth:`edit`, on
        ``/v1/images/generations``. The caller composites the bytes into
        the template, so nothing is hosted here.
        """
        prompt = _PICTURE_FRAME.format(draw=draw.strip().rstrip("."))
        data, cost, model, error = self._xai_image(
            prompt, op="image_generate", aspect_ratio=aspect_ratio
        )
        return MemePicture(data, cost, model, error)

    def _xai_image(
        self,
        prompt: str,
        *,
        op: str,
        aspect_ratio: str | None = None,
        edit_url: str | None = None,
    ) -> tuple[bytes | None, float, str, str | None]:
        """Draw, or edit the image at ``edit_url``, with ``MEME_EDIT_MODEL``.

        ``(png bytes, cost, model, error)``; bytes is None when there is an
        error. A billed refusal is still costed.
        """
        model = MEME_EDIT_MODEL
        t0 = time.monotonic()
        try:
            picture = provider.draw(
                model, prompt, timeout=_TIMEOUT, aspect_ratio=aspect_ratio, edit_url=edit_url
            )
        except provider.ProviderError as exc:
            # The body is the only thing that tells a moderation refusal from
            # a rejected parameter (an aspect ratio xAI does not take); a
            # WARNING reaches docker logs, INFO does not.
            self._service.log.warning(
                "completion_timing op=%s model=%s elapsed_ms=%.0f result=error body=%s",
                op,
                model,
                (time.monotonic() - t0) * 1000.0,
                self._service._sanitize(str(exc))[:200],
            )
            refused = isinstance(exc, provider.BadRequestError)
            return (
                None,
                self._service._billed_failure_cost(exc, model),
                model,
                "The image model refused that picture." if refused else "The image model failed.",
            )
        except Exception as exc:  # noqa: BLE001 — the meme is already made
            self._service.log.warning("%s failed: %s", op, self._service._sanitize(str(exc))[:200])
            return None, 0.0, model, "The image model failed."
        self._service.log.info(
            "completion_timing op=%s model=%s elapsed_ms=%.0f",
            op,
            model,
            (time.monotonic() - t0) * 1000.0,
        )
        if picture.data is None:
            return None, picture.cost, model, "The image model returned no picture."
        return picture.data, picture.cost, model, None
