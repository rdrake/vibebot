# Internals

The LLM plugin is VibeBot's main AI surface. It provides
natural-language chat, image generation, illustrated stories,
persistent memory, and reminders. It also runs scheduled agentic
tasks, hosts a persistent roleplay world (the verse), and carries a
curated bridge that lets the model call other Limnoria plugins as
tools.

## Command families

| Family | Commands | Notes |
|--------|----------|-------|
| Core AI | `@ask`, `@draw`, `@meme`, `@story` | Chat with vision, images, captioned memes, illustrated pages. |
| Memory | `@forget`, `@memories`, `@instruct` | Volatile context, durable facts, persistent instructions. |
| Reminders | `@remind`, `@tz` | Natural-language reminders with recurring support, read in your time zone. |
| Accounting | `@usage` | Per-account and per-channel API usage. |
| IRC lookups | `@channels`, `@names`, `@model` | Live channel list and member list, plus which model answered the last reply. |
| Verse (user) | `@verseopt`, `@rp`, `@verse`, `@look`, `@who`, `@avatar` | Opt in, roleplay, inspect the scene, set a persona. |
| Verse (editor) | `@canon`, `@versedit` | Curate durable canon. Requires `llm.verse.edit`. |
| Verse (GM) | `@versedump`, `@versepurge`, `@versecompact` | Inspect, wipe, and compact a channel's verse. Requires `llm.verse.gm`. |

See the [command reference](../reference/commands.md) for full syntax
and capability requirements, and the
[configuration guide](../operator/configuration.md) for every registry
key.

`@ask`, `@draw` and `@meme` also work through plain language: mention
the bot by name or send it a PM. `@story` does not — an illustrated page
comes from the command, or from an explicit illustrate cue in a verse
channel with `verseStorybookEnabled` on. Memory, Reminders and Accounting are
command-only, with two exceptions — the model can save a memory, and
where `pendingTasksEnabled` is on it can set, list and cancel reminders
and scheduled tasks. `@remind list`, `del` and `clear` cover both kinds
anywhere.
[Bridge tools](../reference/bridge-tools.md) lists the tool surface each
route sees.

## Capabilities

Limnoria capabilities gate the AI and verse commands: `llm.ask` (`@ask`,
`@forget`), `llm.draw` (`@draw`, `@meme`, `@story`), `llm.verse`
(`@rp`, `@verseopt`, `@verse`, `@look`, `@who`), `llm.verse.edit`
(`@canon`, `@versedit`), and `llm.verse.gm` (`@versedump`,
`@versepurge`, `@versecompact`).

`@remind` also needs `llm.ask`, since it manages persisted reminders and
scheduled tasks. `@memories`, `@instruct`, `@tz`, `@usage`, `@avatar`,
`@channels`, `@names`, and `@model` carry no capability of their own. The paths that reach past your own data check
inline instead: `owner` for `@memories <nick>`, `@memories cleanup <nick>` and `@remind admin`,
`admin` for a bare `@usage` by PM. Owner and admin accounts bypass rate limits.

## How a question becomes an answer

Follow one line, `vibebot, what's the weather in Oshawa?`, and you have read
the core of the bot:

1. **`plugin.py`** receives it (`doPrivmsg`). `addressing.py` decides whether
   it is meant for the bot, `bot_guard.py` whether another bot is looping, and
   `rate_limits.py` whether the sender has asked too often. The work then moves
   to a worker thread, so the IRC connection stays responsive.
2. **`answers.py`** decides what kind of turn it is (plain chat, chat in a
   story channel, or a scene) and gathers the prompt, history, memories, and
   tools for that kind.
3. **`turn.py`** asks the model, runs the tools it calls, and asks again until
   it has a reply. `reply_guards.py` catches bad ones: an echo, a refusal, an
   invented image link.
4. **`service.py`** makes each model call and cleans the text;
   **`provider.py`** is the only file that talks to Anthropic and xAI.
5. **`delivery.py`** turns the reply into IRC lines, or into a web page when it
   is too long, and sends it.
6. **`turn_log.py`** writes the usage row and the conversation history.

Imports point one way along that list. Features sit beside it: each has a
module that owns its prompt, its state, and its tool, and says what it needs
from the plugin in a small `Host` protocol at the top of the file.

## Internal layout

Everything is in `plugins/llm/src/llm/`.

| Part | Files |
| --- | --- |
| Commands and settings | `plugin.py`, `personal_commands.py`, `usage_report.py`, `verse/commands.py`, `config.py`, `identity.py` |
| Starting up | `startup.py`, `limnoria_patches.py` |
| Listening | `addressing.py`, `bot_guard.py`, `rate_limits.py`, `line_ids.py` |
| Answering | `answers.py`, `messages.py`, `prompts.py`, `profile.py`, `turn.py`, `reply_guards.py`, `turn_log.py` |
| Model calls | `service.py`, `provider.py`, `executor.py`, `apikeys.py`, `tracing.py` |
| Sending | `delivery.py`, `typing_holds.py`, `webroot.py`, `file_server.py`, `pages.py`, `file_host.py` |
| Tools the model can call | `assistant.py` (schemas and who sees them), `irc_lookup.py`, `message_tools.py`, `sign_on_watch.py`, `bot_avatar.py`, `limnoria_bridge.py`, `github.py`, `weather_tools.py`, `aurora.py`, `status_monitor.py` |
| Server replies | `server_replies.py`, `ircquery.py` |
| Later and repeated work | `agenda.py`, `agenda_runner.py`, `reminders.py`, `reminder_parser.py`, `scheduled_tasks.py`, `unattended.py`, `client_clock.py`, `usertz.py` |
| Memory | `persistence.py`, `context.py`, `memories.py` |
| Pictures and memes | `artist.py`, `pictures.py`, `subject_research.py`, `meme_maker.py`, `meme_picker.py`, `meme.py`, `meme_render.py`, `meme_topics.py` |
| Feeds | `weather.py`, `spaceweather.py`, `statuspage.py`, `polling.py` |
| Safe fetching | `safe_fetch.py`, `redirects.py` |
| Shared story | `verse/`; start at `verse/engine.py` |

## Concurrency model

Every blocking LLM call goes through `LLMExecutor` (in `executor.py`),
which combines a `BoundedSemaphore` and a `ThreadPoolExecutor`. This
design:

- caps total in-flight LLM I/O at 16 calls,
- keeps the IRC main thread responsive, because no provider call can
  block it directly, and
- shares one shutdown gate, so plugin reloads drain in-flight work
  cleanly.

The global `@usage` report — a bare `@usage` by PM, admin only —
appends an `executor: running/queued/max` field for tuning.

## Storage

Persistent state lives in a single SQLite database managed by
`persistence.py`. Writes run in a transaction (the `_write_txn` context manager), so a failure mid-update rolls back rather than leaving partial state. Tables cover memories, reminders, scheduled tasks, conversation
snapshots, and per-account usage. Each verse-enabled channel gets its
own SQLite store under `data/verse/`.

The tables are in `schema.sql` and `verse/schema.sql`, each with a version
number stored in the database. There is one deployment, so the code opens only
the current version and refuses an older one. A change to a table brings its own
upgrade step, which is deleted once that deployment has run it.

## See also

- [Memory and instructions](../user/memory.md)
- [Reminders](../user/reminders.md)
- [Scheduled tasks](../user/scheduled-tasks.md)
- [Bridge tools](../reference/bridge-tools.md)
- [Verse operations](../operator/verse.md)
- [Tuning and monitoring](../operator/tuning-monitoring.md)
