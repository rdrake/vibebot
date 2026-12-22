# 0005: Call model providers over plain HTTP

Decided 2026-10-21.

## Context

LiteLLM was compromised on PyPI twice in 2026. We weren't exposed either time, but it brought in 45 packages to reach two providers. Its price table lagged, and it silently dropped parameters.

## Decision

`provider.py` calls Anthropic and xAI with the standard library. It is the only module that knows wire formats, prices, caching rules and error shapes. Everything else uses one message format and gets one `Reply` back.

We did not adopt the vendors' SDKs or another aggregator. Each would put more third-party code in the same place for the sake of a few JSON requests.

## Consequences

- A third provider means writing its wire format and prices.
- Recorded request bodies in `tests/fixtures/provider_wire/` guard the format.
- Dependencies wait seven days before they can be locked.
