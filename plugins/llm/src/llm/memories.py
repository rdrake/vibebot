"""What the bot remembers about people between conversations.

A fact the model notices is only a candidate at first. Seen a second time it
becomes a memory; not seen again for two weeks it is dropped. Every few new
memories, the model is asked to merge duplicates and drop stale ones.
"""

from __future__ import annotations

import json
import time
import uuid
from typing import TYPE_CHECKING, NamedTuple, Protocol

import supybot.log as log
import supybot.schedule as schedule

from .assistant import ToolCallbackResult
from .prompts import MEMORY_CLEANUP_PROMPT, MEMORY_EXTRACTION_PROMPT

if TYPE_CHECKING:
    from .executor import LLMExecutor
    from .persistence import LLMDatabase, MemoryCandidate, MemoryRow
    from .service import LLMService

MAX_PER_USER = 50
PROMOTION_THRESHOLD = 2
CANDIDATE_TTL_DAYS = 14
CLEANUP_INTERVAL = 3  # promotions between clean-ups

# JSON schema for structured output from memory extraction
_EXTRACTION_SCHEMA: dict = {
    "type": "object",
    "properties": {
        "add": {"type": "array", "items": {"type": "string"}},
        "reinforce": {"type": "array", "items": {"type": "integer"}},
    },
    "required": ["add", "reinforce"],
    "additionalProperties": False,
}


class ExtractionResult(NamedTuple):
    """Result of memory extraction.

    ``add`` lists brand-new candidate facts. ``reinforce`` lists indices into
    the candidate list passed to ``extract_memories`` whose mention counters
    should be bumped (and promoted, once they cross the threshold).
    """

    add: list[str] = []
    reinforce: list[int] = []
    error: str | None = None


class MergeOp(NamedTuple):
    """A single merge operation: consolidate multiple facts into one."""

    indices: list[int]
    text: str


class CleanupResult(NamedTuple):
    """Result of memory cleanup: index-based edit operations."""

    drop: list[int] = []
    merge: list[MergeOp] = []
    error: str | None = None


class MemoryHost(Protocol):
    """What this module uses from the plugin."""

    db: LLMDatabase
    llm_service: LLMService
    _llm_executor: LLMExecutor


class Memories:
    """Reads, learns and tidies one user's memories, by personal key."""

    def __init__(self, host: MemoryHost) -> None:
        self._host = host

    def facts(self, key: str) -> list[str]:
        return [row.fact for row in self._host.db.get_memories(key)]

    def learn(self, key: str, channel: str, said: str, answered: str) -> None:
        """Look for facts in an exchange, in the background."""
        try:
            known = self._host.db.get_memories(key)
            if len(known) >= MAX_PER_USER:
                return
            candidates = self._host.db.get_memory_candidates(key)
        except Exception:
            log.exception("Reading the memories of %s failed", key)
            return

        def work() -> None:
            # die() may have run since this was queued.
            if self._host._llm_executor.closing:
                return
            try:
                self._learn_now(key, channel, said, answered, known, candidates)
            except Exception:
                log.exception("Memory extraction failed for %s", key)

        def enqueue() -> None:
            if not self._host._llm_executor.closing:
                self._host._llm_executor.submit(f"memory_extract:{key}", work)

        # Through the scheduler, not submitted here: this runs in a turn that
        # already holds a worker, and the executor refuses nested submits.
        schedule.addEvent(enqueue, time.time() + 0.1, name=f"llm_memory_{uuid.uuid4().hex[:8]}")

    def _learn_now(
        self,
        key: str,
        channel: str,
        said: str,
        answered: str,
        known: list[MemoryRow],
        candidates: list[MemoryCandidate],
    ) -> None:
        db = self._host.db
        found = extract_memories(
            self._host.llm_service,
            key,
            channel,
            said,
            answered,
            [row.fact for row in known],
            [row.fact for row in candidates],
        )
        if not found.add and not found.reinforce:
            self._prune(key)
            return
        # ``reinforce`` holds positions in the lists read before the model was
        # asked. If either changed meanwhile, they would hit the wrong rows.
        if _ids(db.get_memories(key)) != _ids(known) or _ids(db.get_memory_candidates(key)) != _ids(
            candidates
        ):
            log.info("Memory extraction for %s aborted: rows changed", key)
            return

        promoted = 0
        for index in found.reinforce:
            if not 0 <= index < len(candidates):
                continue
            candidate = candidates[index]
            mentions = db.reinforce_memory_candidate(candidate.id, key)
            if mentions >= PROMOTION_THRESHOLD and len(known) + promoted < MAX_PER_USER:
                db.save_memory(key, candidate.fact, candidate.source_channel)
                db.delete_memory_candidate(candidate.id, key)
                promoted += 1
        for fact in found.add:
            db.add_memory_candidate(key, fact, channel)
        self._prune(key)

        if (
            promoted
            and db.increment_memory_saves(key) >= CLEANUP_INTERVAL
            and not self._host._llm_executor.closing
        ):
            db.reset_memory_saves(key)
            self.tidy(key, channel)

    def _prune(self, key: str) -> None:
        try:
            self._host.db.prune_memory_candidates(key, time.time() - CANDIDATE_TTL_DAYS * 86400)
        except Exception:
            log.exception("Memory candidate pruning failed for %s", key)

    def tidy(self, key: str, channel: str) -> ToolCallbackResult:
        """Merge and drop memories as the model advises, and say what was done.

        Takes no executor permit: as an assistant tool it runs inside a turn
        that already holds one.
        """
        db = self._host.db
        rows = db.get_memories(key)
        if len(rows) < 2:
            return ToolCallbackResult(True, "Not enough memories to clean up.")
        plan = plan_cleanup(self._host.llm_service, key, channel, rows)
        if plan.error:
            log.warning("Memory cleanup failed for %s: %s", key, plan.error)
            return ToolCallbackResult(
                False, f"Cleanup failed ({plan.error.split(':')[0]}). Try again later."
            )
        # By id, not by count: a delete and an insert would leave the count
        # the same and the positions wrong.
        if _ids(db.get_memories(key)) != _ids(rows):
            return ToolCallbackResult(True, "Cleanup skipped — memories changed while processing.")

        dropped = [rows[i] for i in plan.drop if 0 <= i < len(rows)]
        for row in dropped:
            db.delete_memory(key, row.id)
        merged = merged_from = 0
        for merge in plan.merge:
            sources = [rows[i] for i in merge.indices if 0 <= i < len(rows)]
            if not sources:
                continue
            for row in sources:
                db.delete_memory(key, row.id)
            oldest = min(sources, key=lambda row: row.created_at)
            db.save_memory(key, merge.text, oldest.source_channel)
            merged += 1
            merged_from += len(sources)

        parts = [f"Before: {len(rows)}"]
        if dropped:
            parts.append(f"dropped: {len(dropped)}")
        if merged:
            parts.append(f"merged: {merged_from} → {merged}")
        parts.append(f"after: {len(rows) - len(dropped) - merged_from + merged}")
        return ToolCallbackResult(True, " | ".join(parts))


def _ids(rows: list[MemoryRow] | list[MemoryCandidate]) -> list[int]:
    return [row.id for row in rows]


def extract_memories(
    service: LLMService,
    nick: str,
    channel: str,
    user_message: str,
    assistant_response: str,
    existing_memories: list[str],
    existing_candidates: list[str] | None = None,
) -> ExtractionResult:
    """Extract memorable facts from a conversation exchange.

    Two-stage flow: results land in ``memory_candidates`` first and are
    only promoted to durable memories after enough reinforcement. The
    LLM is shown both confirmed memories and pending candidates so it
    can choose between adding a new candidate and reinforcing an
    existing one.

    Args:
        nick: The user's IRC nick.
        channel: The channel where the conversation took place.
        user_message: What the user said.
        assistant_response: What the assistant replied.
        existing_memories: Already-known durable facts.
        existing_candidates: Pending candidate facts in the same order
            the LLM should index them by (i.e. the order returned from
            ``LLMDatabase.get_memory_candidates``). Each candidate's
            position becomes its index in the ``reinforce`` array.

    Returns:
        ExtractionResult with new candidate facts and reinforcement indices.
    """
    # Per-user state (known facts, pending candidates) lives in the user
    # message so the system prompt stays byte-identical across every call.
    # The xAI prefix cache keys off the leading bytes; previously the
    # appended existing/candidates sections varied per call and kept
    # ``cached_tokens`` pinned at the ~64-token provider baseline. With
    # the constant system prompt, follow-up extractions can actually hit
    # the cache.
    candidate_count = 0
    user_sections: list[str] = []
    if existing_memories:
        user_sections.append(
            "Already known facts (do not re-add):\n"
            + "\n".join(f"- {m}" for m in existing_memories)
        )
    if existing_candidates:
        candidate_count = len(existing_candidates)
        user_sections.append(
            "Pending candidate facts (index → fact):\n"
            + "\n".join(f"[{i}] {c}" for i, c in enumerate(existing_candidates))
        )
    user_sections.append(f"User ({nick}): {user_message}\nAssistant: {assistant_response}")

    messages = [
        {"role": "system", "content": MEMORY_EXTRACTION_PROMPT},
        {"role": "user", "content": "\n\n".join(user_sections)},
    ]

    try:
        target = service._channel_target(channel)
        model = service.plugin.registryValue("memoryModel", target) or service.plugin.registryValue(
            "assistantModel", target
        )
        reply = service._timed_completion(
            "extract_memories",
            model=model,
            messages=messages,
            channel=channel,
            timeout=15,
            json_reply=_EXTRACTION_SCHEMA,
        )
        content = reply.text.strip()
        parsed = json.loads(content)

        add = [f for f in parsed.get("add", []) if isinstance(f, str)]
        reinforce_raw = parsed.get("reinforce", [])
        reinforce: list[int] = []
        seen: set[int] = set()
        for idx in reinforce_raw:
            if (
                isinstance(idx, int)
                and not isinstance(idx, bool)
                and 0 <= idx < candidate_count
                and idx not in seen
            ):
                reinforce.append(idx)
                seen.add(idx)
        return ExtractionResult(add=add, reinforce=reinforce)
    except Exception as e:
        sanitized = service._sanitize(str(e))
        service.log.exception("extract_memories failed: %s", sanitized)
        return ExtractionResult(error=sanitized)


def plan_cleanup(
    service: LLMService,
    nick: str,
    channel: str,
    memory_rows: list[MemoryRow],
) -> CleanupResult:
    """Review a user's memories and return index-based edit operations.

    Uses the ask model (more capable) to identify duplicates,
    contradictions, stale entries, and low-quality facts.

    Args:
        nick: The user's IRC nick.
        channel: Channel for config lookups.
        memory_rows: Current memories (newest-first from get_memories).

    Returns:
        CleanupResult with validated edit operations, or error on failure.
    """
    memory_section = "\n".join(f"[{i}] {r.fact}" for i, r in enumerate(memory_rows))

    messages = [
        {"role": "system", "content": MEMORY_CLEANUP_PROMPT},
        {
            "role": "user",
            "content": f"Current memories for {nick}:\n{memory_section}",
        },
    ]

    try:
        target = service._channel_target(channel)
        model = service.plugin.registryValue("assistantModel", target)
        timeout = service.plugin.registryValue("timeout")
        reply = service._timed_completion(
            "cleanup_memories",
            model=model,
            messages=messages,
            channel=channel,
            timeout=timeout,
            json_reply=True,
        )
        content = reply.text.strip()
        parsed = json.loads(content)
    except Exception as e:
        return CleanupResult(error=f"LLM call failed: {e}")

    # Validate structure
    if not isinstance(parsed, dict):
        return CleanupResult(error="Response is not a JSON object")

    drop = parsed.get("drop", [])
    merge = parsed.get("merge", [])

    if not isinstance(drop, list) or not isinstance(merge, list):
        return CleanupResult(error="drop/merge must be arrays")

    num_memories = len(memory_rows)

    # Validate drop indices
    all_indices: list[int] = []
    for idx in drop:
        if not isinstance(idx, int) or isinstance(idx, bool) or not 0 <= idx < num_memories:
            return CleanupResult(error=f"Invalid drop index: {idx}")
        all_indices.append(idx)

    # Validate merge entries — each is {"indices": [...], "text": "..."}
    validated_merge: list[MergeOp] = []
    for entry in merge:
        if not isinstance(entry, dict):
            return CleanupResult(error=f"Invalid merge entry: {entry}")
        indices = entry.get("indices", [])
        text = entry.get("text", "")
        if not isinstance(indices, list) or len(indices) < 2:
            return CleanupResult(error=f"Merge needs at least 2 indices: {entry}")
        for idx in indices:
            if not isinstance(idx, int) or isinstance(idx, bool) or not 0 <= idx < num_memories:
                return CleanupResult(error=f"Merge index out of range: {entry}")
            all_indices.append(idx)
        if not isinstance(text, str) or not text.strip():
            return CleanupResult(error=f"Merge text must be non-empty: {entry}")
        validated_merge.append(MergeOp(indices=indices, text=text.strip()))

    # Check for duplicate indices across drop and merge
    if len(all_indices) != len(set(all_indices)):
        return CleanupResult(error="Duplicate index across drop/merge")

    # Ensure at least one memory survives
    surviving = (
        num_memories
        - len(drop)
        - sum(len(e.indices) for e in validated_merge)
        + len(validated_merge)
    )
    if surviving <= 0 and num_memories > 0:
        return CleanupResult(error="Cleanup would leave user with zero memories")

    return CleanupResult(drop=drop, merge=validated_merge)
