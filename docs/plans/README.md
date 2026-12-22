# Open notes

Known problems and follow-ups nobody has started. Delete a note when its work
ships. If the work settled a decision worth keeping, record it in
[`docs/adr/`](../adr/README.md).

- [Status-announce restart gap](2026-08-14-status-announce-restart-gap.md):
  `_status_state` is memory-only, so an incident that opens during a restart is
  seeded as already announced and never fires.

Older design and implementation plans are in git history, up to commit
`3fbd6854`.
