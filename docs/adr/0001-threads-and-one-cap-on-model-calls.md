# 0001: Threads, and one cap on model calls

Decided 2026-05-06.

## Context

Limnoria is synchronous and dispatches on threads. A model call takes seconds to minutes. Run on the IRC thread, it stops the bot reading the network; run on unbounded threads, a burst of questions trips the provider's rate limits.

## Decision

Stay with threads. Every blocking model call goes through `LLMExecutor`, which holds one semaphore for commands and background work alike. A thread that already exists takes a slot with `permit()`; the IRC thread hands work to a pool with `submit()`.

We did not move to `asyncio`. It would add an async boundary through a synchronous framework and allow nothing that bounded threads don't.

## Consequences

- Shared state needs explicit locks.
- One cap covers everything, so heavy background work can delay a person's question.
- Submitting from inside a slot would deadlock, so `submit()` refuses it.
