# 0011: Stay on Python and Limnoria

Decided 2026-12-22.

## Context

A rewrite in Go began in May 2026 and reached about 2,400 lines: a router, a tool loop and storage. Feature work stopped that month, while the Python bot kept gaining features.

## Decision

Drop the rewrite and put the effort into the structure of the Python bot. Limnoria supplies the IRC connection, accounts, capabilities, configuration and dozens of plugins the bot relies on. A rewrite would have to replace all of them.

## Consequences

- One codebase to test and document.
- The Go code remains in git history, last present in commit `3fbd6854`.
