# 0012: Report a timed-out request, don't retry it

Decided 2026-12-22.

## Context

When `@ask` or `@draw` timed out, the bot promised the answer later, saved the request to a queue in the database and retried it for up to 60 seconds. That took about 1,500 lines: a claim with a lease, a second retry ladder for sending the reply, two timers, exactly-once billing and a formal model of the lease. It kept needing fixes: answers sent to the bot instead of the requester, a late poll overwriting a finished result, a retry's cost counted twice or not at all.

## Decision

Remove the queue. The bot says at once that the request timed out, and the person decides whether to ask again.

## Consequences

- A slow provider costs one request, not a series of retries the person may no longer want.
- Nobody gets a late answer to a question the channel has moved past.
- Reminders and scheduled tasks are unaffected. They have their own rows ([0007](0007-the-row-is-the-reminder.md)).
- The queue's table, `pending_tasks`, is dropped at the next start. An image from before this change can no longer open the database.
