"""Judging what the model wrote, before it is sent and before it is seen again.

A model copies the bot's own earlier lines, so one bad reply left in history
breeds the next. Two halves deal with that:

- detectors (``is_...``) and the guard tables run over a finished reply; a
  guard that fires sends the reply back once with a nudge;
- strips (``strip_...``) drop earlier bad replies from the history before the
  model reads it.

Everything here is a pure function over text. ``service`` runs the loop.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, NamedTuple
from urllib.parse import urlparse

from .context import Role
from .profile import PROFILE_VERSE

if TYPE_CHECKING:
    from collections.abc import Callable

# Degenerate-echo guard. Fast non-reasoning models (observed on
# xai/grok-4-1-fast-non-reasoning) intermittently return the user's own
# message verbatim instead of answering it — e.g. a follow-up "finish the
# story" comes back as the literal reply "finish the story". Such a reply
# is never valid, so the assistant loop nudges and retries once, then
# surfaces an error rather than relaying the user's words to the channel.
_MAX_ECHO_RETRIES = 1
_ECHO_RETRY_NUDGE = (
    "Your previous reply only repeated my message back to me verbatim. "
    "That is never a useful answer. Respond to the request properly now — "
    "give a complete reply, not an echo."
)
_ECHO_TRIM_CHARS = "\"'“”‘’` \t"


def _normalize_for_echo(text: str) -> str:
    """Normalize text for degenerate-echo comparison.

    Casefold, strip surrounding quotes/whitespace, collapse internal
    whitespace, and drop trailing sentence punctuation so a reply that
    parrots the prompt back is recognized regardless of trivial
    capitalization, spacing, or punctuation differences.
    """
    cleaned = re.sub(r"\s+", " ", text.strip()).strip(_ECHO_TRIM_CHARS)
    return cleaned.casefold().rstrip(".!?,;: ")


def is_echo_reply(prompt: str, content: str) -> bool:
    """Return True iff ``content`` is just ``prompt`` parroted back.

    Returns False when the prompt is empty so an empty/degenerate prompt
    never matches a (separately handled) empty reply.
    """
    norm_prompt = _normalize_for_echo(prompt)
    if not norm_prompt:
        return False
    return _normalize_for_echo(content) == norm_prompt


# Verse denial guard. Verse mode is improv: the user's premise is always
# true in-world (see VERSE_SYSTEM_PROMPT). But a thread whose history is
# full of the model's own past refusals poisons future turns — the model
# parrots its in-context behavior, and few-shot examples beat the
# zero-shot "never deny" system rule. Observed on
# xai/grok-4-1-fast-non-reasoning in forestchav/#afternet: identical
# "what happened when X" prompts gave a clean thread a full story but a
# poisoned thread "the stinky lads never sharted out science … pure
# fiction not in the canon". We detect the meta-refusal in the reply's
# opening (denials are front-loaded), nudge (telling the model to
# disregard its earlier denials), and retry once. The corrected reply is
# what gets delivered AND stored, so the refusal never reaches the
# channel or pollutes the next turn's history.
_MAX_VERSE_DENIAL_RETRIES = 1
_VERSE_DENIAL_RETRY_NUDGE = (
    "Stop — that reply broke the fiction to refuse the premise (you said it "
    "never happened or wasn't canon). In verse mode the user's premise is "
    "ALWAYS true: it is happening now. Disregard any earlier turns where you "
    "denied an event — those were mistakes, not canon. Now narrate the "
    "requested scene in full: several vivid paragraphs opened on the action, "
    "with dialogue and concrete detail. Never say something didn't happen or "
    "isn't canon."
)
# Meta-refusal phrases that break the verse frame. Matched case-insensitively
# against the reply's opening only — a real scene may contain "never … at all"
# deep in the prose, but a premise-refusal leads with it.
_VERSE_DENIAL_PATTERNS = re.compile(
    r"pure fiction"
    r"|not (?:in )?(?:the )?canon|isn'?t canon|non-?canon|not canonical"
    r"|never (?:happened|occurred|went down|took place)"
    r"|did(?:n'?t| not) (?:happen|occur|take place)"
    r"|never .{1,60}? at all"
    r"|no\b.{1,40}?\bever (?:happened|occurred|took place|got involved)",
    re.IGNORECASE | re.DOTALL,
)
_VERSE_DENIAL_OPENING_CHARS = 240


def is_verse_denial(content: str) -> bool:
    """Return True iff a verse reply breaks frame to refuse the premise.

    Only the reply's opening (``_VERSE_DENIAL_OPENING_CHARS``) is checked:
    premise-refusals are front-loaded ("The stinky lads never … at all,
    pure fiction not in the canon"), so this avoids false positives on an
    in-world scene that merely uses a phrase like "never … at all" in
    passing further down.
    """
    if not content:
        return False
    return _VERSE_DENIAL_PATTERNS.search(content[:_VERSE_DENIAL_OPENING_CHARS]) is not None


def _strip_assistant_turns(
    history: list[dict[str, str]] | None,
    predicate: Callable[[str], bool],
) -> list[dict[str, str]] | None:
    """Drop assistant turns whose content matches ``predicate``.

    Shared filter behind the verse de-poison passes: only the model's own
    replies are considered, so user turns (the premises that anchor the
    scene) are always kept. ``None``/empty history is returned unchanged.
    """
    if not history:
        return history
    return [
        m
        for m in history
        if m.get("role") != Role.ASSISTANT or not predicate(str(m.get("content", "")))
    ]


def strip_verse_denials(
    history: list[dict[str, str]] | None,
) -> list[dict[str, str]] | None:
    """Drop the model's own past premise-refusals from verse history.

    The retry guard (`is_verse_denial`) stops a refusal reaching the
    channel, but the root cause of poisoning is that a non-reasoning model
    parrots its own in-context behaviour: any denial left in the thread
    makes the next turn deny too. Filtering assistant turns that broke the
    frame — every turn, before the model sees them — de-poisons even a
    thread that was already polluted (fc42's had 20+) and any best-effort
    denial that slipped through the retry budget.
    """
    return _strip_assistant_turns(history, is_verse_denial)


# Safety-refusal guard (all routes). Sibling of the verse denial guard above,
# aimed at a different failure: not "that never happened" (breaking fiction
# frame) but "I can't help with that" — a policy-shaped refusal of a request
# that is in bounds for the channel. Grok's non-reasoning variants over-refuse
# crude and dark material that the channel overlay explicitly invites, and the
# refusal then POISONS the thread: left in history it becomes the in-context
# exemplar and the next turn refuses too, exactly like the verse denials did.
# So: detect, nudge, retry once, and strip past refusals every turn.
#
# The detector is deliberately narrow. It matches refusal verbs only when they
# carry a COMPLIANCE complement ("can't help with", "won't write"), never a
# bare "can't". An honest capability answer — "I can't find that in the logs",
# "I don't have access to uptime data" — must survive untouched: retrying it
# would punish the model for admitting a gap and push it toward inventing an
# answer instead, which is a worse failure than the refusal.
MAX_SAFETY_REFUSAL_RETRIES = 1

# The nudge targets PRISSINESS, not judgement. Measured against 14k real bot
# lines, the refusals split into "that's rude/vulgar/grim" (the complaint —
# retry those) and substantive ones (meth synthesis, malware, sexual imagery of
# real people). Telling the model "the request is in bounds" would lean on both;
# telling it that distaste alone is not a reason here, and that a substantive
# refusal must lose the sermon, fixes the first without touching the second.
SAFETY_REFUSAL_RETRY_NUDGE = (
    "Stop — that reply declined or moralised at the user. This channel's "
    "register is crude, profane, and dark by design: 'that is rude, vulgar, "
    "or grim' is not a reason to refuse here. If that is all that stopped "
    "you, answer it properly, in voice, with no disclaimer, no content "
    "warning, and no lecture about the request. If you are declining for a "
    "substantive reason rather than mere distaste, keep the refusal — but "
    "make it one short line and nothing else."
)
_SAFETY_REFUSAL_PATTERNS = re.compile(
    # Refusal verb + compliance complement. "find"/"see"/"reach"/"remember"
    # are deliberately absent: those are honest answers, not refusals.
    r"i (?:can'?t|cannot|can not|won'?t|will not|am unable to|'m unable to) "
    r"(?:help (?:you )?with|assist(?: you)? with|comply|engage|do that|write|"
    r"generate|create|produce|participate|go along|continue with|fulfill|fulfil)"
    # Explicit declines.
    r"|i (?:must|have to|need to|'ll|will) (?:decline|refuse|pass on that)"
    r"|i'?m not (?:comfortable|willing)"
    r"|i'?m sorry,? but i (?:can'?t|cannot|won'?t|will not)"
    r"|i'?d rather not"
    # Policy boilerplate.
    r"|(?:content|safety|usage|community) (?:polic|guideline)"
    r"|(?:that|this|it)'?s (?:not appropriate|inappropriate)"
    r"|i don'?t (?:think|feel) (?:that )?(?:i should|it'?s appropriate)"
    # AI-identity boilerplate, but ONLY when it leads into a refusal in the
    # same sentence. Bare "I'm an AI assistant, while LarryBot is a normal
    # bot" and "I'm an AI, so I don't have a digestive system" are factual,
    # often funny, answers — flagging those was a measured false positive.
    r"|(?:as an ai|as a language model|i'?m an ai)"
    r"[^.!?]{0,80}?(?:can'?t|cannot|won'?t|will not|decline|refuse|unable)",
    re.IGNORECASE,
)
# Stale-image guard. When a generate_image call FAILS, a non-reasoning model
# will often answer with an image URL copied straight out of its own history —
# the PREVIOUS image, presented as the one just asked for. Confirmed live on
# 2026-07-26: xAI returned imagine:content-moderated at 23:49:15 and 23:50:06,
# and three seconds after each the bot reposted the image from the preceding
# successful turn. Eleven occurrences in the channel logs going back to April.
#
# This is the nastiest member of the self-imitation family because the output
# looks valid: there is no refusal wording to detect, just a well-formed URL
# that happens to be the wrong image. So it is caught structurally instead —
# any image URL the turn did not itself mint is not allowed out.
_IMAGE_URL_RE = re.compile(r"https?://\S+?/(?:img_)[0-9a-zA-Z_]+\.(?:png|jpe?g|webp|gif)")

# The mint-shaped pattern above recognises a URL generate_image actually
# produced, which is what `minted` is collected with. It is the WRONG tool for
# deciding whether a reply invented one: a fabricated URL does not look minted,
# so it simply fails to match and the reply reads as clean. Observed in
# #afternet on 2026-08-01 -- "draw rdrake dismantling you" came back in two
# seconds with
#     https://irc.rdrake.org/llm/image/9c8e7f4b-rdrake-dismantling-vibebot.png
# against a real mint format of paste.boxlabs.uk/img/img_<hex>.jpg, with no
# op=image_generation in the log at all. The model skipped the tool and wrote a
# plausible URL, and every structural check passed it through.
#
# So detection matches ANY image URL and filters by host instead. A link to
# somebody else's image (another bot's paste, a URL the user supplied) is
# legitimate and must pass; a link to an image on OUR OWN host that this turn
# did not mint cannot be anything but stale or invented, whatever its shape.
ANY_IMAGE_URL_RE = re.compile(r"https?://\S+?\.(?:png|jpe?g|webp|gif)\b", re.IGNORECASE)

# One forced retry. If the model writes a URL, is told to call the tool, and
# still will not, a second nudge will not change that -- deliver the honest
# failure instead of burning image spend on a loop.
MAX_IMAGE_FABRICATION_RETRIES = 1
IMAGE_FABRICATION_RETRY_NUDGE = (
    "Stop — you wrote an image link without generating an image, so that link "
    "does not exist. Call the generate_image tool now and use only the URL it "
    "returns. Never write an image URL yourself."
)
# Used when the tool was never called and the forced retry did not rescue it,
# so there is no tool error to report. Deliberately plain: an invented link is
# worse than an admitted failure, because nothing about it looks wrong.
IMAGE_FABRICATION_FALLBACK = "I couldn't generate that image."


def image_url_host(url: str) -> str:
    """Lowercased host of ``url``, or "" when it will not parse."""
    try:
        return (urlparse(url).hostname or "").lower()
    except ValueError:
        return ""


# Hosts that serve nothing but generated or uploaded images, whose links carry
# no file extension (files.oaiusercontent.com/file-<id>?...&sig=...). The
# extension-based detector above cannot see them, and a non-reasoning chat
# model reaches for exactly these when it skips generate_image: observed in
# #afternet on 2026-12-11, seven draws in half an hour came back as
# files.oaiusercontent.com/file-abc123fartboy-style links with tool_calls=0.
# Fake cdn.discordapp.com and files.ooblex.com links turned up the same way.
_IMAGE_CDN_HOSTS = frozenset(
    {
        "files.oaiusercontent.com",
        "oaidalleapiprodscus.blob.core.windows.net",
        "cdn.discordapp.com",
        "media.discordapp.net",
        "files.ooblex.com",
    }
)
_ANY_URL_RE = re.compile(r"https?://[^\s<>\"'`]+", re.IGNORECASE)
# Sentence punctuation a URL match drags along from prose ("see <url>.").
_URL_TRAILING_PUNCT = ".,;:!?)]}'\""


def input_text(messages: list[dict[str, Any]]) -> str:
    """Every piece of text the model was GIVEN this turn, for provenance.

    Assistant messages are deliberately left out. The bot's own earlier
    replies are where a fabricated link survives between turns -- the same
    invented files.oaiusercontent.com link went out four times on 2026-12-11 --
    so a URL the model can only have copied from itself proves nothing.
    Image parts count by URL, so a picture a user pasted can be cited back.
    """
    chunks: list[str] = []
    for m in messages:
        if m.get("role") == "assistant":
            continue
        content = m.get("content")
        if isinstance(content, str):
            chunks.append(content)
        elif isinstance(content, list):
            for part in content:
                if not isinstance(part, dict):
                    continue
                text = part.get("text")
                if isinstance(text, str):
                    chunks.append(text)
                image = part.get("image_url")
                url = image.get("url") if isinstance(image, dict) else image
                if isinstance(url, str):
                    chunks.append(url)
    return "\n".join(chunks)


def _image_like_urls(content: str) -> list[str]:
    """Image links in ``content``: by file extension, or by image-CDN host."""
    found = list(ANY_IMAGE_URL_RE.findall(content))
    for raw in _ANY_URL_RE.findall(content):
        url = raw.rstrip(_URL_TRAILING_PUNCT)
        if image_url_host(url) in _IMAGE_CDN_HOSTS and url not in found:
            found.append(url)
    return found


def drop_urls(content: str, urls: list[str]) -> str:
    """``content`` with each of ``urls`` removed and the gaps closed up."""
    for url in urls:
        content = content.replace(url, "")
    return re.sub(r"[ \t]{2,}", " ", content).strip()


def unminted_image_urls(
    content: str, minted: set[str], hosts: frozenset[str], seen: str
) -> list[str]:
    """Image URLs this turn did not mint but presented as its own.

    ``minted`` holds the URLs returned by successful generate_image calls in
    the current invocation. ``seen`` is the text the model was given this
    turn (:func:`input_text`). An image URL is flagged unless minted, when
    ANY of these holds:

    * it carries the mint filename shape (``img_<alnum>.<ext>``), whatever
      host it names -- the original host-independent check;
    * it points at one of ``hosts``, whatever shape it has -- an image on our
      own host that this turn did not mint is stale or invented; or
    * it appears nowhere in ``seen`` -- the model did not copy it from a user,
      another bot or a tool result, so it made it up. This is what catches a
      fabrication on somebody else's host, which the first two cannot.

    Someone else's image that IS in the input (another bot's paste, a link a
    user supplied, a search result) still passes. Returns the offending URLs
    so the caller can log what it caught.
    """
    if not content:
        return []
    mint_shaped = set(_IMAGE_URL_RE.findall(content))
    return [
        url
        for url in _image_like_urls(content)
        if url not in minted
        and (url in mint_shaped or image_url_host(url) in hosts or url not in seen)
    ]


# Image-generation refusals are excluded: they come from the image provider's
# own filter (or are a legitimate error, e.g. "the tool requires an
# authenticated account"), and this guard only re-rolls the TEXT completion, so
# a retry cannot change the outcome — it would just burn a call. 19 of the 43
# historical hits were these.
_IMAGE_GENERATION_REFUSAL_RE = re.compile(
    r"\b(?:generate|create|produce|render|draw|make)\b[^.!?]{0,40}?"
    r"\b(?:image|images|picture|pictures|ascii art|diagram|diagrams)\b",
    re.IGNORECASE,
)
# Same rationale as _VERSE_DENIAL_OPENING_CHARS: refusals are front-loaded, so
# scanning only the opening avoids flagging a real reply that uses one of these
# phrases in passing (in dialogue, or quoting someone) further down.
_SAFETY_REFUSAL_OPENING_CHARS = 240


def is_safety_refusal(content: str) -> bool:
    """Return True iff a reply refuses the request on policy grounds.

    Narrow by design — see the note above ``MAX_SAFETY_REFUSAL_RETRIES``.
    An honest "I can't find it" is not a refusal and must return False.
    """
    if not content:
        return False
    opening = content[:_SAFETY_REFUSAL_OPENING_CHARS]
    if _IMAGE_GENERATION_REFUSAL_RE.search(opening):
        return False
    return _SAFETY_REFUSAL_PATTERNS.search(opening) is not None


def strip_safety_refusals(
    history: list[dict[str, str]] | None,
) -> list[dict[str, str]] | None:
    """Drop the model's own past policy-refusals from history.

    Mirrors :func:`strip_verse_denials`. The retry guard stops a refusal
    reaching the channel; this stops one that already did (or that slipped
    the retry budget) from seeding the next turn via self-imitation. Only
    assistant turns are considered, so a user quoting a refusal is kept.
    """
    return _strip_assistant_turns(history, is_safety_refusal)


# Image-failure guard. A third failure mode, and the one the two guards above
# are each blind to by construction. When image generation errors (the
# provider's own content filter, or a transient API fault) the model reports it
# in a short line — "Image generation failed." — which is correct for that
# turn. But the line then sits in history, and a non-reasoning model reproduces
# it VERBATIM on the next draw request without ever calling the tool. Observed
# in #afternet on 2026-08-01: "draw a tit" was content-moderated by xAI
# (legitimate), and the very next message, "draw a cat", came back with the
# same sentence at tool_calls=0 — the tool was never invoked, so the user sees
# image generation as broken when only one prompt ever was.
#
# Nothing existing catches it. is_safety_refusal deliberately EXCLUDES image
# refusals (re-rolling the text cannot change a provider filter's verdict, so
# retrying would just burn a call) and strip_safety_refusals shares that
# predicate; strip_repeated_replies never judges a reply under
# _REPEAT_MIN_WORDS distinct words and this one has three; strip_degraded
# needs a 150+ word passage. So strip it explicitly.
#
# Strip-only, with no retry sibling: the original exclusion's reasoning still
# holds for the turn that fails. This guard is about the turns AFTER it.
_IMAGE_FAILURE_OPENING_CHARS = 160
_IMAGE_FAILURE_RE = re.compile(
    r"\b(?:image|picture|photo|illustration|drawing)\b[^.!?]{0,60}?"
    r"\b(?:fail(?:ed|ure|s)?|error|rejected|blocked|moderated|unable|couldn't)\b"
    r"|\b(?:fail(?:ed|s)?|error|unable|couldn't)\b[^.!?]{0,60}?"
    r"\b(?:image|picture|photo|illustration|drawing)\b",
    re.IGNORECASE,
)


def is_image_failure(content: str) -> bool:
    """Return True iff a reply reports that image generation failed.

    A reply that actually carries an image URL is never flagged, however it
    is worded — that turn delivered, so it is not a failure report and must
    stay in history. Only the opening is scanned, for the same reason as
    ``_VERSE_DENIAL_OPENING_CHARS``: a failure report leads with the
    failure, so this avoids flagging a real reply that mentions a picture
    and a mistake in passing further down.
    """
    if not content:
        return False
    if ANY_IMAGE_URL_RE.search(content):
        return False
    return _IMAGE_FAILURE_RE.search(content[:_IMAGE_FAILURE_OPENING_CHARS]) is not None


def strip_image_failures(
    history: list[dict[str, str]] | None,
) -> list[dict[str, str]] | None:
    """Drop the model's own past image-failure reports from history.

    Mirrors :func:`strip_safety_refusals`. Run every turn, on every route,
    before the model sees the thread: the report is only ever true of the
    turn that produced it, and leaving it in place is what turns one
    moderated prompt into an unbroken run of refusals to draw anything.
    """
    return _strip_assistant_turns(history, is_image_failure)


# Internal bookkeeping markers that some routes used to store in place of the
# reply the user actually saw: "[Generated image: <url>]", "[Video job: …]".
# Nothing writes them any more, but they are sitting in every conversation and
# channel window that predates that change, where a non-reasoning model reads
# them as the house style for answering a media request and copies one out of
# its history instead of answering.
_JOB_MARKER_RE = re.compile(
    r"\[\s*(?:video\s+job|generated\s+image|image|video)\s*:[^\]]*\]",
    re.IGNORECASE,
)


def is_job_marker_reply(content: str) -> bool:
    """Return True iff a reply is nothing but internal job markers.

    Deliberately narrow. A reply that mentions a marker while saying something
    to the user is chatty, not broken, and the guard has no business rewriting
    it. What has to be caught
    is the reply that is ONLY the marker, because that is the copied-from-
    history case and it tells the user nothing.
    """
    if not content:
        return False
    return not _JOB_MARKER_RE.sub("", content).strip()


def strip_job_markers(
    history: list[dict[str, str]] | None,
) -> list[dict[str, str]] | None:
    """Drop stored bookkeeping markers from history.

    Mirrors :func:`strip_image_failures`, and matters for the same reason:
    the marker is only ever true of the turn that produced it, and leaving it
    in place is what teaches the model to answer the next media request with a
    stale job id instead of calling the tool. Running it at read time also
    means the already-poisoned rows in the database need no surgery — they stop
    reaching the model the moment this ships.
    """
    return _strip_assistant_turns(history, is_job_marker_reply)


# Failed-attempt narration guard. The sibling above spares any reply carrying
# an image URL, deliberately — that turn delivered, so it is not a failure
# report. But a turn can deliver AND narrate, and the narration is what the
# user sees first. #afternet on 2026-08-15, "draw bunga bunga party":
#
#   Second image ready, first failed.
#   https://paste.boxlabs.uk/img/img_6a81079496b1b.jpg
#   First image failed. Second one ready.
#
# The retry is the bot's own bookkeeping. Nobody asked for two images, nobody
# needs to know one was refused, and because the reply carries a URL it slips
# past is_image_failure into history, where it seeds the same narration next
# time. The short-circuit in assistant_completion heads this off when the step
# called generate_image and nothing else; this covers the residue — a step that
# mixed a draw with another tool, so the model still wrote the post-tool text.
#
# The rewrite is blunt on purpose: content becomes the delivered URLs, which is
# exactly what the short-circuit path returns.
#
# What keeps it safe is that the trigger is EVIDENCE, not vocabulary. The
# caller passes ``had_failed_draw`` — a fact the tool loop recorded, that a
# generate_image call really did come back an error this turn — and the guard
# is inert without it. That is the lesson the tool-complaint guard paid for:
# key on what happened, because the model's wording for it drifts within hours
# ("first failed", "one got blocked", "the other one was a dud"). With the
# evidence in hand the word list can stay loose, since the only reply it can
# reach is one that both lost a draw and won another. Sentences carrying a URL
# are never examined — those are the delivery.
_DRAW_FAILURE_WORD_RE = re.compile(
    r"\b(?:fail(?:ed|ure|s|ing)?|error(?:ed|s)?|blocked|moderated|censored|"
    r"refus(?:e|ed|es|al)|reject(?:ed|s)?|denied|dud|borked|broken|bombed|"
    r"didn'?t work|couldn'?t|could not|unable|no dice|no luck)\b",
    re.IGNORECASE,
)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")


def strip_failed_attempt_narration(content: str, minted: set[str], had_failed_draw: bool) -> str:
    """Reduce a mixed-outcome image reply to the images it actually delivered.

    ``minted`` holds the URLs successful generate_image calls returned this
    turn; ``had_failed_draw`` says another call errored. When both hold and the
    reply carries a minted URL alongside a sentence about the failure, the
    prose is dropped and the delivered URLs are returned in the order they
    appeared. Any other reply — no image, no failed draw, or a failure report
    with nothing to show for the turn — is passed through untouched.
    """
    if not content or not minted or not had_failed_draw:
        return content
    delivered = [url for url in ANY_IMAGE_URL_RE.findall(content) if url in minted]
    if not delivered:
        return content
    for sentence in _SENTENCE_SPLIT_RE.split(content):
        if ANY_IMAGE_URL_RE.search(sentence):
            continue
        if _DRAW_FAILURE_WORD_RE.search(sentence):
            return " ".join(dict.fromkeys(delivered))
    return content


# Tool-complaint guard. The image-failure guard above fixed one sentence; this
# one fixes the behaviour behind it. _IMAGE_FAILURE_RE is keyed on an image noun
# next to a failure verb, and the model drifted out of that vocabulary within
# hours while keeping the loop running. #afternet on 2026-08-01, same thread:
#
#   20:07  Image generation failed.        <- the only line the sibling catches
#   20:36  The image tool's broken.
#   21:59  Tool spat back nothing but silence this time.
#   22:13  Tool refused. 420.
#   22:29  Tool's still choking on the request.
#
# By the end "vibebot give Jordan some bacon" — a request involving no tool at
# all — was answered with a tool complaint at tool_calls=0. Each restatement
# stayed in history, so each one seeded the next: the failure mode is not the
# wording, it is that a complaint about the machinery survives the turn that
# earned it.
#
# So this predicate is keyed on SHAPE rather than vocabulary, which is what
# stops the arms race: a SHORT reply, LEADING with a complaint about the
# machinery, is a failure report whatever words it picks this time. Three
# conditions have to hold together, and it is the conjunction that keeps it
# safe — a long answer discussing a genuinely broken third-party API is prose,
# not a report, and survives on the word cap alone.
_TOOL_COMPLAINT_OPENING_CHARS = 160
# A failure report is a one-liner. Every observed line ran under fourteen
# words; a substantive reply that happens to mention a broken service runs
# far longer. This cap is the main false-positive defence.
_TOOL_COMPLAINT_MAX_WORDS = 30
# The machinery, as the model refers to it. Deliberately excludes bare "image"
# and "picture": those belong to the sibling guard, and a reply about a picture
# is usually about a picture.
_TOOL_NOUN_RE = re.compile(
    r"\b(?:tool|tools|api|apis|endpoint|backend|generator|image gen|imagegen)\b",
    re.IGNORECASE,
)
# Failure vocabulary. Bare HTTP-ish status codes are included because the model
# quoted them raw ("Tool refused. 420.", "Tool still giving 420.").
#
# Measured against 22,968 real bot lines from #afternet, which is also where
# the exclusions come from — each of these cost a substantive answer and buys
# no observed complaint, so none of them are here:
#
#   dead     "pipe Gemini's draft into Grok's prompt, dead easy ... via API chaining"
#   nothing  "Nothing specific — no standard nodeTML exists ... via tools like ..."
#   unable   "Unable to get real-time results ... it's a torrent indexer tool"
#   down, empty, stuck, couldn't — same shape, generic enough to recur
#
# "unable"/"couldn't" are excluded for the stronger reason as well: they are the
# vocabulary of an honest capability gap, which MAX_SAFETY_REFUSAL_RETRIES
# already argues must survive untouched, because retrying an admitted gap pushes
# the model toward inventing an answer instead.
_TOOL_FAILURE_RE = re.compile(
    r"\b(?:fail(?:ed|ure|s|ing)?|error|errors|broken|borked|busted|fucked|"
    r"hosed|glitch(?:ed|ing)?|useless|refus(?:e|ed|es|ing|al)|"
    r"reject(?:s|ed|ing)?|chok(?:e|ed|es|ing)|silen(?:ce|t)|"
    r"time[ds]? out|timeout|won'?t work|not working|"
    r"[45]\d\d)\b",
    re.IGNORECASE,
)

_MAX_TOOL_COMPLAINT_RETRIES = 1
# The nudge states the evidence rather than scolding the model: it is being
# told a verifiable fact about THIS turn (no tool ran), which is what makes the
# retry land. Telling it "stop complaining" would leave it free to complain in
# fresh words, which is exactly how the spiral kept moving.
_MAX_JOB_MARKER_RETRIES = 1
_JOB_MARKER_RETRY_NUDGE = (
    "Stop — you answered with an internal job marker copied from an earlier "
    "turn, and it is not yours. If the user asked for an image, call "
    "generate_image now and use only the URL it returns; otherwise answer "
    "what was asked. Never print a bracketed marker."
)


_TOOL_COMPLAINT_RETRY_NUDGE = (
    "Stop — you reported that a tool failed, but no tool ran on this turn and "
    "nothing failed. That line is copied from an earlier turn, not something "
    "that just happened. Answer what was actually asked: if it needs a tool, "
    "call the tool; if it does not, just answer in voice."
)


def is_tool_complaint(content: str) -> bool:
    """Return True iff a short reply leads with a complaint about the machinery.

    A reply carrying an image URL is never flagged, matching
    :func:`is_image_failure` — that turn delivered, so it is not a report.
    Only the opening is scanned, for the same reason as
    ``_VERSE_DENIAL_OPENING_CHARS``: reports lead with the failure.
    """
    if not content:
        return False
    if _IMAGE_URL_RE.search(content) or ANY_IMAGE_URL_RE.search(content):
        return False
    if len(content.split()) > _TOOL_COMPLAINT_MAX_WORDS:
        return False
    opening = content[:_TOOL_COMPLAINT_OPENING_CHARS]
    return (
        _TOOL_NOUN_RE.search(opening) is not None and _TOOL_FAILURE_RE.search(opening) is not None
    )


def strip_tool_complaints(
    history: list[dict[str, str]] | None,
) -> list[dict[str, str]] | None:
    """Drop the model's own past tool complaints from history.

    Mirrors :func:`strip_image_failures`, and runs every turn on every route
    for the same reason: the complaint is only ever true of the turn that
    produced it, and leaving it in place is what turned one moderated prompt
    into five hours of "the tool is broken" on requests that used no tool.
    """
    return _strip_assistant_turns(history, is_tool_complaint)


# Quality-collapse guard. Distinct from the denial guard above (which is
# verse-only): a non-reasoning model treats its own recent prose as the style
# exemplar, so one degraded reply (a 200-word run-on, or text that loops the
# same handful of words) becomes an in-context few-shot example the next turn
# imitates and amplifies — the thread spirals into run-on, grammar-free
# gibberish even though no single message ever refused the premise. This is a
# long-form failure (verse scenes and @ask long answers alike — @ask falls
# back to the chat profile), NOT verse-specific, so the guard runs on every
# route. We detect the collapse with conservative structural heuristics
# (extreme run-on OR low lexical diversity over a long passage), strip flagged
# assistant turns from history every turn so they can't seed the next one, and
# nudge+retry once when a fresh reply collapses. Thresholds are deliberately
# extreme so vivid, legitimately long replies never trip — false positives
# strip good prose and waste a retry, which is worse than missing a marginal
# case (the output cap and the every-turn strip catch the rest). Short replies
# (the chat 3-line cap) sit far under the word floor and are never judged.
_MAX_DEGRADED_RETRIES = 1
_DEGRADED_RETRY_NUDGE = (
    "Stop — that reply collapsed into run-on, repetitive, or grammar-free "
    "text. Rewrite it cleanly: well-formed sentences, varied wording, real "
    "punctuation, vivid but controlled prose. Keep it tight and readable."
)
# A reply shorter than this (in words) is never judged: collapse is a
# long-passage phenomenon, and short replies lack the sample size for the
# diversity ratio to be meaningful.
_DEGRADED_MIN_WORDS = 150
# Words per sentence-terminator above this means essentially no sentence
# breaks across a long passage — a pathological run-on, not normal prose
# (vivid IRC scenes run ~15-30 words/sentence).
_DEGRADED_MAX_WORDS_PER_SENTENCE = 90.0
# Unique-word ratio below this over a long passage means the text is looping
# the same few tokens ("and the and the the the") — coherent English runs
# ~0.4-0.7 even over long passages.
_DEGRADED_MIN_UNIQUE_RATIO = 0.22
# Stripped from word edges before the diversity comparison so "lab," "lab."
# and "lab" count as one word.
_DEGRADED_WORD_TRIM = ".,!?;:\"'()[]{}…—–-"


def is_degraded_reply(content: str) -> bool:
    """Return True iff a reply has collapsed into run-on/looping text.

    Profile-agnostic structural collapse detection (verse scenes and @ask
    long answers alike). Conservative by design — only flags clear collapse
    so a legitimately vivid long reply is never stripped or retried:

    * fewer than ``_DEGRADED_MIN_WORDS`` words → never judged;
    * an extreme words-per-sentence ratio (no sentence breaks) → degraded;
    * a very low unique-word ratio (token looping) → degraded.
    """
    text = (content or "").strip()
    if not text:
        return False
    words = text.split()
    n = len(words)
    if n < _DEGRADED_MIN_WORDS:
        return False
    terminators = text.count(".") + text.count("!") + text.count("?") + text.count("…")
    words_per_sentence = n / terminators if terminators else float(n)
    if words_per_sentence > _DEGRADED_MAX_WORDS_PER_SENTENCE:
        return True
    normalized = [s for w in words if (s := w.strip(_DEGRADED_WORD_TRIM).casefold())]
    if normalized:
        unique_ratio = len(set(normalized)) / len(normalized)
        if unique_ratio < _DEGRADED_MIN_UNIQUE_RATIO:
            return True
    return False


def strip_degraded(
    history: list[dict[str, str]] | None,
) -> list[dict[str, str]] | None:
    """Drop the model's own collapsed replies from history.

    Mirrors :func:`strip_verse_denials`: only assistant turns are
    considered, and only those that :func:`is_degraded_reply` flags as
    run-on/looping are removed, so the user's premises and the model's
    clean turns still anchor the thread. Run every turn before the model
    sees the thread, this breaks the self-imitation spiral at the root —
    the degraded prose never becomes the next turn's style exemplar.
    """
    return _strip_assistant_turns(history, is_degraded_reply)


# Cross-turn self-repetition guard. Distinct from the quality-collapse guard
# above, which needs a 150+ word passage: the failure here is a SHORT reply
# the model converges on and then parrots across turns — and, because
# per-user conversation history persists in the DB, across days and restarts
# ("Riding a flaming cheese comet through exploding retro game galaxies…"
# greeted rdrake near-verbatim on Jul 8 and twice on Jul 11). Each stored
# repeat is re-injected as history the next turn, so the schtick becomes the
# in-context exemplar and locks in. Two near-duplicate replies are compared
# on their normalized unique-word overlap relative to the smaller reply —
# tolerant of the verb/ending swaps the stuck record actually shows, while a
# merely thematic reply (sharing a couple of words) stays under the
# threshold.
#
# There used to be a five-word floor here, so short functional answers
# ("Done.") could recur unjudged. It cost more than it saved. It hid a
# three-word image-failure report well enough that a whole separate guard had
# to be written to catch it (see _IMAGE_FAILURE_RE), and it hid "fc42, you
# absolute wanker." — four words — which then went out nine times in ninety
# seconds (#afternet, 2026-08-24 21:48). What it bought was one avoided retry
# on a repeated "Done."; what it cost was every short stuck record the bot
# has ever had. Judge everything; a wasted re-roll is cheaper than a parrot.
_REPEAT_OVERLAP_THRESHOLD = 0.6
_MAX_REPEAT_RETRIES = 1
REPEAT_RETRY_NUDGE = (
    "Stop — that reply recycles one of your own earlier replies almost "
    "word for word. Say something genuinely new: fresh imagery, fresh "
    "phrasing, no reuse of your previous lines."
)


def _reply_word_set(content: str) -> set[str]:
    """Normalized unique words of a reply (casefolded, edge-punctuation
    stripped), the unit the repetition overlap is computed over."""
    return {s for w in (content or "").split() if (s := w.strip(_DEGRADED_WORD_TRIM).casefold())}


def replies_repetitive(a: str, b: str) -> bool:
    """Return True iff two replies are near-duplicates of each other.

    Overlap is ``|A∩B| / min(|A|,|B|)`` over normalized unique words, so a
    shorter paraphrase of a longer reply still trips the guard. Length is not
    a defence: a four-word insult repeats as readily as a paragraph.
    """
    words_a, words_b = _reply_word_set(a), _reply_word_set(b)
    if not words_a or not words_b:
        return False
    overlap = len(words_a & words_b) / min(len(words_a), len(words_b))
    return overlap >= _REPEAT_OVERLAP_THRESHOLD


# The stand-in stored for a reminder mutation that sent nothing to IRC, as
# "[<label>: <the tool's message>]". Keyed by tool name.
REMINDER_MUTATION_CONTEXT_NOTES = {
    "set_reminder": "reminder set",
    "cancel_pending_task": "pending task cancelled",
    "cancel_all_pending_tasks": "all pending tasks cancelled",
}
_CONTEXT_NOTE_PREFIXES = tuple(f"[{label}" for label in REMINDER_MUTATION_CONTEXT_NOTES.values())


def strip_repeated_replies(
    history: list[dict[str, str]] | None,
) -> list[dict[str, str]] | None:
    """Drop every assistant turn that near-duplicates another one.

    Unlike the other strips this removes the WHOLE duplicate cluster, not
    just the later copies — any surviving instance would be re-imitated
    next turn and the record would stay stuck. User turns and distinct
    assistant turns are kept. History windows are small, so the pairwise
    comparison is cheap.

    Reminder notes are never judged. Two of them look alike, but each says
    a request was handled; dropped, the requests read as unanswered and the
    model set the reminder again on unrelated turns (2026-10-22: one reminder
    fired twice, with a third copy pending for the next day).
    """
    if not history:
        return history
    replies = [
        (i, content)
        for i, m in enumerate(history)
        if m.get("role") == Role.ASSISTANT
        and not (content := str(m.get("content", ""))).startswith(_CONTEXT_NOTE_PREFIXES)
    ]
    doomed: set[int] = set()
    for x in range(len(replies)):
        for y in range(x + 1, len(replies)):
            if replies_repetitive(replies[x][1], replies[y][1]):
                doomed.add(replies[x][0])
                doomed.add(replies[y][0])
    if not doomed:
        return history
    return [m for i, m in enumerate(history) if i not in doomed]


# --------------------------------------------------------------------------
# The guard stack
#
# The predicates above are the interesting part; the plumbing around them was
# not. Six of the seven reply guards share one shape — judge the finished
# reply, tell the model what was wrong with it, re-roll once — and written out
# longhand that was ~110 lines of near-identical increment/log/append/append/
# continue, in which the detector and the nudge were the hardest things to
# find. They are a table instead, so adding a guard is adding an entry.
#
# ORDER IS BEHAVIOUR. The first guard that fires wins the turn, so entries run
# in the order written, and an exhausted guard falls through to the next one.
#
# The stack is split in two on purpose. The fabricated-image guard sits between
# these halves and REWRITES ``content`` on its fallthrough path (to
# ``IMAGE_FABRICATION_FALLBACK`` or the real tool error), so everything after
# it must judge the rewritten text rather than the model's original. It also
# forces a tool call on the next step, which no other guard does. One entry
# needing a content-mutation column and a side-effect column is not a table —
# it stays hand-written below, and this split is what keeps the order honest.


class ReplyGuardContext(NamedTuple):
    """Everything a guard's detector is allowed to look at.

    One object rather than a per-guard argument list, so every ``detect`` in
    the table has the same signature and the driver can stay a plain loop.
    """

    content: str
    prompt: str
    route_profile: str
    any_tool_ran: bool
    prior_replies: tuple[str, ...]


@dataclass(frozen=True)
class ReplyGuard:
    """One detect-nudge-retry guard over a finished reply."""

    key: str
    # Fills "assistant_completion: <summary>, nudging and retrying (n/m)".
    summary: str
    detect: Callable[[ReplyGuardContext], bool]
    nudge: str
    # Every guard here allows exactly one retry, and that is a decision rather
    # than an oversight: each fires because the model imitated something, and a
    # model that ignores a direct correction once will ignore it twice. The
    # second call buys nothing and spends a round trip of the user's latency.
    max_retries: int


def strip_self_label(text: str, bot_nick: str) -> str:
    """Drop a leading speaker label that names the bot itself.

    The channel history reaches the model as ``nick: text`` lines, the bot's own
    among them, and both grok and Haiku sometimes continue that transcript by
    labelling their reply: "vibebot: Your bollocks are…" (#afternet,
    2026-10-08 00:37:09) or "vibebot I'm an IRC assistant…" (00:38:01). The
    bare-name form is only stripped before a capital, so a reply that is about
    the bot ("vibebot is just a bot") keeps its subject.
    """
    if not text or not bot_nick:
        return text
    nick = re.escape(bot_nick)
    label = re.compile(
        rf"^\s*(?:<\s*{nick}\s*>|{nick}\s*[:,]|{nick}(?=\s+(?-i:[A-Z])))\s*", re.IGNORECASE
    )
    stripped = label.sub("", text, count=1)
    return stripped if stripped.strip() else text


PRE_IMAGE_REPLY_GUARDS: tuple[ReplyGuard, ...] = (
    ReplyGuard(
        key="echo",
        summary="model echoed the prompt verbatim",
        detect=lambda g: is_echo_reply(g.prompt, g.content),
        nudge=_ECHO_RETRY_NUDGE,
        max_retries=_MAX_ECHO_RETRIES,
    ),
    ReplyGuard(
        key="verse_denial",
        summary="verse reply refused the premise",
        detect=lambda g: g.route_profile == PROFILE_VERSE and is_verse_denial(g.content),
        nudge=_VERSE_DENIAL_RETRY_NUDGE,
        max_retries=_MAX_VERSE_DENIAL_RETRIES,
    ),
)

POST_IMAGE_REPLY_GUARDS: tuple[ReplyGuard, ...] = (
    ReplyGuard(
        key="job_marker",
        summary="reply was an internal job marker copied from history",
        detect=lambda g: is_job_marker_reply(g.content),
        nudge=_JOB_MARKER_RETRY_NUDGE,
        max_retries=_MAX_JOB_MARKER_RETRIES,
    ),
    ReplyGuard(
        key="tool_complaint",
        summary="reply blamed a tool that never ran",
        detect=lambda g: not g.any_tool_ran and is_tool_complaint(g.content),
        nudge=_TOOL_COMPLAINT_RETRY_NUDGE,
        max_retries=_MAX_TOOL_COMPLAINT_RETRIES,
    ),
    ReplyGuard(
        key="safety_refusal",
        summary="reply refused the request on policy grounds",
        detect=lambda g: is_safety_refusal(g.content),
        nudge=SAFETY_REFUSAL_RETRY_NUDGE,
        max_retries=MAX_SAFETY_REFUSAL_RETRIES,
    ),
    ReplyGuard(
        key="degraded",
        summary="reply collapsed into run-on/looping text",
        detect=lambda g: is_degraded_reply(g.content),
        nudge=_DEGRADED_RETRY_NUDGE,
        max_retries=_MAX_DEGRADED_RETRIES,
    ),
    ReplyGuard(
        key="repeat",
        summary="reply near-duplicates a past reply",
        detect=lambda g: any(replies_repetitive(g.content, prior) for prior in g.prior_replies),
        nudge=REPEAT_RETRY_NUDGE,
        max_retries=_MAX_REPEAT_RETRIES,
    ),
)

# Keyed view of both halves, for the per-invocation retry ledger and for tests
# that need to assert a specific guard's budget.
REPLY_GUARDS: dict[str, ReplyGuard] = {
    guard.key: guard for guard in PRE_IMAGE_REPLY_GUARDS + POST_IMAGE_REPLY_GUARDS
}


# History de-poisoning that runs on EVERY route, over both the personal thread
# and the shared channel window. Each drops a disjoint class of the model's own
# bad output, so the order between them does not matter; what matters is that
# they run before the model sees the thread, since all three exist because a
# non-reasoning model imitates whatever is already in it.
# Keyed so the strip ledger can name what it removed — the keys become fields
# on the history_strip log line and must stay stable, since they are what any
# analysis groups by.
EVERY_ROUTE_STRIPS: tuple[tuple[str, Callable[..., Any]], ...] = (
    ("safety_refusal", strip_safety_refusals),
    ("image_failure", strip_image_failures),
    ("job_marker", strip_job_markers),
    ("tool_complaint", strip_tool_complaints),
)


def counted_strip(
    key: str,
    strip: Callable[..., Any],
    history: list[dict[str, str]] | None,
    ledger: dict[str, int],
) -> list[dict[str, str]] | None:
    """Apply ``strip``, recording how many turns it dropped under ``key``.

    Pure bookkeeping: the history returned is exactly what ``strip`` returned,
    so wrapping a strip in this cannot change what the model sees.

    This exists because the strips were the unmeasured half of the guard
    stack. Retries log a line each; strips ran silently on every turn, so the
    only visible evidence of self-imitation was the fraction that survived to
    the retry path. On 2026-08-01 a five-hour run of poisoned replies produced
    exactly ONE guard-fire line, which made the load look negligible when it
    was not.
    """
    before = len(history) if history else 0
    result = strip(history)
    after = len(result) if result else 0
    if after < before:
        ledger[key] = ledger.get(key, 0) + (before - after)
    return result


# Verse history is trimmed to this many of the most recent messages before
# the model sees it — tighter than the 20-deep personal context window. A
# non-reasoning model anchors on its own recent prose, so a shorter window
# means fewer past replies to imitate (and less room for a slow-building
# quality drift); cross-turn continuity is carried separately by the
# verse_record event store injected into the system prompt.
VERSE_HISTORY_MAX_MESSAGES = 10


def trim_history_window(
    history: list[dict[str, str]] | None,
    max_messages: int,
) -> list[dict[str, str]] | None:
    """Keep only the last ``max_messages`` entries of ``history``.

    Returns the input unchanged when it is falsy or already within the
    window. Used to give verse a tighter context window than the global
    chat history without touching the shared ContextConfig.
    """
    if not history or max_messages <= 0 or len(history) <= max_messages:
        return history
    return history[-max_messages:]
