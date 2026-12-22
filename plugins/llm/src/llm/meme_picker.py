"""Asks a model which meme template fits a request, and what it should say."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any, NamedTuple

from .context import Role
from .prompts import MEME_PICK_PROMPT, MEME_SEARCH_NOTE

if TYPE_CHECKING:
    from collections.abc import Callable

    from .service import LLMService

# Picks a template and writes captions when @meme names none the catalog
# knows. Not the channel's chat model: grok-4-1-fast copies the template's
# example captions instead of writing its own (measured 2026-09-18).
MEME_MODEL = "anthropic/claude-haiku-5-5"
# Searches the picker may run before it must answer. Each is another
# round trip (~1-2 s on Haiku); two covers "character, then situation".
MAX_SEARCHES = 2

_SEARCH_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "search_templates",
        "description": (
            "Search all meme templates by name, alternative names, tags and "
            "example captions. Returns up to 15 rows in the catalog's format."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Two or three words: a character, show or situation.",
                }
            },
            "required": ["query"],
        },
    },
}


class MemePick(NamedTuple):
    """The picker's raw answer plus what it cost.

    ``content`` is the model's text for :func:`meme.parse_pick` to validate;
    ``error`` is set instead when the call itself failed. Usage rides back
    for the same reason as :class:`SubjectDossier`: it is a second
    completion the caller books under the user's @meme.
    """

    content: str | None
    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost: float = 0.0
    error: str | None = None


def pick_template(
    service: LLMService,
    request_text: str,
    *,
    catalog_brief: str,
    channel: str,
    context: str | None = None,
    search: Callable[[str], str] | None = None,
) -> MemePick:
    """Ask the meme model which template fits ``request_text`` and what it says.

    Catalog in the system prompt, request as the user turn —
    concatenated, never formatted in. ``context`` is the grounding the
    media commands share (canon block, subject dossier), appended under
    the request. With ``search`` the brief is a short opening list and
    the model may call ``search_templates`` up to
    ``MAX_SEARCHES`` times; the last step offers the tool with
    ``tool_choice="none"`` so it has to answer (Anthropic wants the tool
    defined while its calls are in the history). Usage is summed over
    every step. The answer is not trusted here; :func:`meme.parse_pick`
    checks it against the catalog.
    """
    if context:
        request_text = f"{request_text}\n\n{context}"
    model = MEME_MODEL
    if service._missing_key_error(model):
        return MemePick(None, model, error="The meme model has no API key.")
    system = MEME_PICK_PROMPT + (MEME_SEARCH_NOTE if search else "") + catalog_brief
    messages: list[dict[str, Any]] = [
        {"role": Role.SYSTEM, "content": system},
        {"role": Role.USER, "content": request_text},
    ]
    total_prompt, total_completion, total_cost = 0, 0, 0.0
    searches = 0
    while True:
        kwargs: dict[str, Any] = {}
        if search:
            kwargs["tools"] = [_SEARCH_TOOL]
            if searches >= MAX_SEARCHES:
                kwargs["tool_choice"] = "none"
        else:
            kwargs["json_reply"] = True
        try:
            reply = service._timed_completion(
                "meme_pick",
                model=model,
                messages=messages,
                channel=channel,
                timeout=service.plugin.registryValue("timeout"),
                **kwargs,
            )
        except Exception as exc:
            service.log.warning("meme_pick failed: %s", service._sanitize(str(exc)))
            return MemePick(
                None,
                model,
                total_prompt,
                total_completion,
                total_cost,
                error="The meme picker is not answering.",
            )
        total_prompt += reply.usage.input_tokens
        total_completion += reply.usage.output_tokens
        total_cost += reply.cost
        calls = reply.tool_calls
        if not (search and calls and searches < MAX_SEARCHES):
            return MemePick(reply.text or None, model, total_prompt, total_completion, total_cost)
        messages.append(reply.turn())
        for tc in calls:
            searches += 1
            try:
                args = json.loads(tc.arguments or "{}")
            except json.JSONDecodeError, TypeError:
                args = {}
            query = str(args.get("query") or "") if isinstance(args, dict) else ""
            if searches > MAX_SEARCHES:
                result = "No more searches. Answer with the JSON object now."
            else:
                result = search(query)
            service.log.info("meme_pick: search %s %r", searches, query[:80])
            messages.append({"role": "tool", "tool_call_id": tc.id, "content": result})
