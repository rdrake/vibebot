# 0007: The database row is the reminder

Decided 2026-04-30.

## Context

Reminders once lived in the database, in memory and as one scheduler event each. After a restart or a cancel, the three could disagree.

## Decision

`agenda.py` treats the row as the only truth about whether a reminder or scheduled task is still wanted. Cancelling deletes the row, and a fire that finds its row gone doesn't reschedule. The plugin runs a single timer, set for the next due time. The module holds every timing rule and imports nothing from Limnoria.

## Consequences

- A restart needs no special recovery: overdue rows are simply due.
- A crash in the middle of a fire can repeat that one fire, but can't lose or revive an entry.
- Change cadence, limits or restart rules in `agenda.py` only.
