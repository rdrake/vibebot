# 0004: An API key belongs to a provider and lives in the environment

Decided 2026-08-01.

## Context

Keys were registry settings per role and per channel. The same key was copied into many entries, the copies drifted apart, and some calls paired one provider's key with another provider's model.

## Decision

There is one environment variable per provider. `api_key_for(model)` picks it from the model being called, at the point where the request leaves the bot. Callers can't pass a key, so they can't pass the wrong one.

## Consequences

- Keys never appear in `bot.conf`, and `SecretFilter` removes their values from every log handler.
- Per-channel billing isn't possible.
