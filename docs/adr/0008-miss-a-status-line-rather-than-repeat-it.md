# 0008: Miss a status announcement rather than repeat it

Decided 2026-08-09.

## Context

The bot announces incidents from status pages and also answers "is it down?". If both used the same state, a question could use up an announcement. Status pages also list only open incidents, so a restart can't tell a new one from an old one.

## Decision

Only the poller moves the announcement state forward. Questions read from a separate cache. On the first poll after a start, every open incident is recorded as already announced.

## Consequences

- An incident that opens while the bot restarts is never announced. [The restart gap note](../plans/2026-08-14-status-announce-restart-gap.md) sketches a fix.
- A channel never hears the same incident twice.
