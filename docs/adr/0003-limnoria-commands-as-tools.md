# 0003: Limnoria's commands are tools, behind an allowlist

Decided 2026-05-02.

## Context

Limnoria's stock plugins already answer things like "when was alice last here?". Rebuilding them in this plugin would duplicate working code.

## Decision

The bridge (`limnoria_bridge.py`) offers commands from loaded plugins to the model. Four gates apply in order: a hard-coded deny list, the operator's plugin allowlist, a list of commands that change something and are never offered, and Limnoria's own capability check for the person asking.

Commands that fetch arbitrary URLs are always denied. "May this person run it?" is a different question from "is this URL safe for the bot's network?".

## Consequences

- Prefer a stock plugin over new code.
- A stock plugin that gains a command which changes something needs an entry in `MUTATING_COMMANDS`.
