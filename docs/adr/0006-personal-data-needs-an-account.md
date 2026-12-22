# 0006: Personal data needs an account

Decided 2026-04-27.

## Context

Anyone can take an unused IRC nick. If memories were stored under a nick, whoever took it would inherit them.

## Decision

`Identity` resolves once per message, first from the `account` tag on the message and then from Limnoria's own record. It carries two keys. The storage key always exists and covers rate limits, history and usage. The personal key exists only for a logged-in account, and memories, persona, time zone and instructions are reachable only through it.

An unauthenticated storage key starts with `!`, which can't appear in a nick or an account name, so the two never collide. `GLOSSARY.md` defines the terms.

## Consequences

- People who aren't logged in get chat but no personal data.
- A hostmask match never counts as an account.
