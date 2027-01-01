# AGENTS.md: instructions for coding agents

This file is the canonical repository guidance for coding agents. `CLAUDE.md` points here.

## Project summary

**VibeBot v8** is a Limnoria-based IRC bot workspace with AI features on Anthropic and xAI models.

Workspace members:

- `plugins/llm/`: the main LLM plugin (assistant, verse, scheduler, persistence)
- `plugins/rejoin/`: companion plugin that rejoins configured channels after kicks, bans and forced parts (X3 ChanServ's games), asking ChanServ for UNBANME/INVITEME, plus `@rejoin`

Core documentation and tools:

- `README.md`: project overview and operator quick start
- `docs/guide/`: MkDocs user and operator guide (published to GitHub Pages)
- `Makefile`: standard development entry points
- `pyproject.toml`: workspace, Ruff, pytest, coverage, and ty configuration

The bot's command prefix on AfterNet is `@` (for example `@ask`). The `%` prefix in a local development `bot.conf` (gitignored, not in the repo) is a development artifact; docs use `@`.

## Working in this repo

- Prefer `make` targets over raw tool commands when a matching target exists.
- After editing Python files, run `make lint` and `make typecheck`.
- Before considering work complete, run `make preflight`.
- If `make preflight` is too expensive for a narrow change, run the most specific checks that cover the edited area and state what you did not run.
- Use `make test` for the normal suite and `make test-all` when slow tests are relevant.
- Run `make docs` when changing MkDocs content or navigation, and `vale <files>` on changed prose.

Key targets:

```bash
make install
make run
make lint
make typecheck
make test
make preflight
make docs
```

## Architecture

For `plugins/llm/src/llm/`:

- `plugin.py`: the Limnoria plugin: its commands, who may use them, and which lines are meant for the bot
- `personal_commands.py`: `PersonalCommands` — `@forget`, `@memories`, `@instruct` and `@tz`, mixed into the plugin
- `usage_report.py`: `UsageReport` — what `@usage` answers
- `startup.py`: the notice to the owner on connecting, with the commit and what a deploy changed, loading Rejoin, and the build info
- `limnoria_patches.py`: the two changes made to Limnoria's `Irc` class: fewer queries on joining, more capabilities requested
- `file_server.py`: `FileServer` — serves the bot's pages through Limnoria's web server when `httpRoot` is unset
- `answers.py`: `Answers` — from a request to its reply: what kind of turn it is (chat, chat beside a story, a scene, a picture), the prompt and tools for it, sending the answer
- `turn_log.py`: `TurnLog` — what is kept of a turn: conversation history and the usage row
- `addressing.py`: pure text rules for whether a line is meant for the bot, plus the duplicate-line guard
- `delivery.py`: shapes replies into IRC lines, and `Delivery`, the only path a worker thread may send through
- `service.py`: `LLMService` — a model call as the features see it: which model, its key, the cache lane, timing and cost logs, error wording, and cleaning the text that comes back. The features own their prompts
- `messages.py`: the message list of a turn, ordered so providers can cache its start
- `memories.py`: `Memories` — learns facts from conversations, promotes, prunes and tidies them
- `reminder_parser.py`: turns a reminder request into a time and a task
- `subject_research.py`: looks up what the real people in a picture request look like
- `artist.py`: `Artist` — every picture: `@draw` with its rewording loop, meme edits and slots
- `webroot.py`: `WebRoot` — stores the pages and images the bot links to, locally or on the network's file host; `pages.py` renders the HTML and `pictures.py` handles image bytes
- `turn.py`: `AssistantTurn` — one assistant turn: the prompt, the tool loop, the reply checks and the ways a turn ends
- `turn_trace.py`: `TurnTraces` — in memory, what the last few replies in each place were made from
- `inspection.py`: `Inspector` — `@inspect`, which answers "why did you say that?" from those records
- `provider.py`: the only code that talks to model providers: stdlib HTTP to Anthropic (`anthropic/`) and xAI (`xai/`), wire formats, prices, error mapping
- `assistant.py`: tool-using chat profile, tool schemas, and tool wrappers
- `profile.py`: route profiles (`chat`, `verse`, `draw`, `remind_action`) that decide which tools an entry point advertises
- `prompts.py`: the four framework system prompts, the memory-pipeline prompts, and the shared `IRC_OUTPUT_FORMAT` block
- `executor.py`: `LLMExecutor` (`BoundedSemaphore` + `ThreadPoolExecutor`); every blocking LLM call goes through `permit()` or `submit()`
- `persistence.py`: SQLite store for memories, reminders, scheduled tasks, and usage; uses the `_write_txn` context manager for atomic writes
- `limnoria_bridge.py`: other Limnoria plugins' commands as two assistant tools (mutation gating plus a curated default allowlist)
- `config.py`: Limnoria registry configuration (models, prompt overlays, context, memory, rate limits, verse, bridge, status page). No API keys — those come from the environment; see `apikeys.py`
- `context.py`: conversation history and thread-safe state
- `identity.py`: `Identity` and `Caller` value types (storage key, personal key, reply target); resolved once per message by `LLM._resolve_caller`
- `apikeys.py`: provider-scoped key resolution (model → provider → environment variable) and the `SecretFilter` that scrubs key values out of every log handler
- `agenda.py`: the agenda — when reminders and scheduled LLM tasks fire: the one-minute cadence floor, next-fire anchoring, per-kind chain caps, the row-is-the-cancel-truth check, restart recovery, and the next due time the plugin's single wakeup timer is armed for; free of Limnoria imports, tested against real SQLite and a fake clock
- `statuspage.py`: Atlassian Statuspage v2 model — fetch, strict parse, incident classification, sanitisation, line rendering; deliberately free of Limnoria and `service` imports
- `status_monitor.py`: which status pages are read, their cached readings, the `check_service_status` answer (`StatusPages`) and the incident announcer (`StatusAnnouncer`)
- `meme_maker.py`: `MemeMaker` — picks, renders, illustrates and hosts a meme for `@meme` and the `make_meme` tool; `meme_picker.py` asks a model which template fits, `meme.py` resolves names and `meme_render.py` draws
- `irc_lookup.py`: `IrcLookup` — sends LIST/NAMES/WHOIS and friends, waits for the answer, and serves the `irc_lookup` tool; `ircquery.py` matches replies to queries
- `line_ids.py`: `LineIds` — the msgids of the bot's own lines and of each person's latest line, so replies, reactions and deletions can point at one
- `message_tools.py`: the `react` and `delete_last_reply` tools
- `sign_on_watch.py`: `SignOnWatches` — the `notify_when_online` tool and the MONITOR replies behind it
- `bot_avatar.py`: `BotAvatar` — the bot's own profile picture, for `@botavatar` and the `set_bot_avatar` tool
- `server_replies.py`: `ServerReplies` — the plugin's `doNNN` handlers, each passing a server reply to the feature waiting for it
- `file_host.py`: `FileHost` — where the network's file host is, and single-use tokens to upload to it
- `rate_limits.py`: `RateLimits` — who may use a command how often, by tier
- `bot_guard.py`: `BotGuard` — recognises other bots and stops answering one after a few replies in a row
- `reminders.py`: `Reminders` — sets, lists, amends and cancels reminders for `@remind` and the reminder tools
- `agenda_runner.py`: `AgendaRunner` — the one scheduler wakeup; fires what `agenda.py` says is due and settles it
- `scheduled_tasks.py`: `ScheduledTasks` — an `@ask` that runs later: sets, lists, cancels and fires them
- `whereabouts.py`: `Whereabouts` — whether the person a private reminder or task is for is online, and under which nick; until then it waits
- `unattended.py`: `UnattendedTurns` — a model turn with no command behind it (reminder actions, scheduled tasks): rate limit, context, usage row
- `reply_guards.py`: what counts as a bad reply (echo, refusal, invented image link, repeat), the nudge for each, and the strips that keep them out of history
- `safe_fetch.py`: fetches a supplied URL without reaching private addresses
- `client_clock.py`: `ClientClock` — a user's time zone, stored or asked of their client by CTCP TIME; `usertz.py` parses the reply
- `spaceweather.py` and `aurora.py`: the first parses NOAA feeds and does the astronomy, free of Limnoria; the second holds the cached feeds, the `aurora` tool and the storm announcer
- `weather.py` and `weather_tools.py`: the forecast and aviation model, and the two tools built on it
- `flights.py` and `flight_watch.py`: the first looks planes up in the ADS-B feeds, free of Limnoria; the second holds the `flight_status`, `watch_flight` and `company_aircraft` tools and the landing alerts
- `fleets.py`: `Fleets` — which planes a company has, from the public aircraft register; people are deliberately not searchable
- `polling.py`: `Poller`, the self-re-arming background poll that the status page, the storm announcer and the flight watches run on
- `redirects.py`: the one urllib opener that refuses redirects; every outbound fetch that carries a key or a checked URL uses it
- `tracing.py`: per-request trace ids (`request_id` ContextVar, `generate_request_id`, and `TraceFilter`, which prefixes log lines with the id)
- `verse/`: the shared-story subsystem. `engine.py` decides what a message means in a verse channel; `stores.py` opens each channel's `store.py` database; `avatar.py` writes the prompts and tools; `upkeep.py` runs `aging.py` and `compaction.py` daily; `operator.py` is `@versedit`, `@versedump` and `@versepurge`; `commands.py` has all the verse commands, mixed into the plugin

Keep those boundaries intact:

- IRC command parsing belongs in `plugin.py`, and the path from a request to its reply in `answers.py`; line formatting and thread-safe sending belong in `delivery.py`, and nothing below the plugin imports `plugin.py`. `test_architecture.py` fails on that and on any import cycle.
- Provider wire calls belong in `provider.py`; sanitization and output shaping belong in `service.py`.
- Registry options belong in `config.py`.
- Shared mutable state must remain thread-safe because `Plugin.threaded = True`.
- All blocking LLM calls must go through `LLMExecutor` (no direct `provider.*` call from the IRC main thread).
- Use `%i`, never `%d`, in log format strings. Supybot installs its own logger class process-wide, and its formatter has no `%d`: the literal stays in the line and the remaining arguments shift into the wrong slots, with no error. `test_log_format_specifiers.py` fails on any `%d` in a logging call.

## Security invariants

- Never log, echo, or persist API keys in plain text.
- API keys come from the environment, one variable per provider (`ANTHROPIC_API_KEY`, `XAI_API_KEY`), resolved in `apikeys.py`. Do not move key handling into the Limnoria registry — the `LLM.*ApiKey` settings were deliberately removed.
- Scrub secrets from user-visible error messages.
- Treat channel topics, stored memory, reminders, and other recovered content as untrusted input.
- Check image and external URLs; block unsafe schemes such as `javascript:`, `data:`, and `file:`.
- Prevent path traversal with resolved-path checks.
- Preserve IRC command-injection defences for generated output.
- Keep HTML sanitization in place for rendered output.

## Testing expectations

- Add or update tests for behaviour changes.
- Before writing or reviewing tests, read `.claude/skills/writing-tests/SKILL.md`. It covers where expected values come from, what to assert, which fakes to use, and the scoped mutation check that proves a new test kills something.
- Test what people see on IRC with the `bot` fixture (`plugins/llm/tests/integration/`): the real plugin in Limnoria, talking over a socket to a real IRC server (Ergo), with only the model and the clock faked. The first run builds Ergo, which needs Go, unless `ergo` is on the PATH. `make test-nefarious` runs them on Nefarious, the server AfterNET runs. Don't add tests to the `MagicMock` fixtures.
- LLM plugin tests live under `plugins/llm/tests/`; rejoin tests under `plugins/rejoin/tests/`.
- Keep the **93%** coverage floor (enforced by `pyproject.toml` and `make test`).
- Follow existing test style, including behaviour-driven docstrings where that pattern already exists.
- Property-based tests (Hypothesis) live as `test_*_properties.py` alongside example tests; prefer extending a property test over adding a new example when the invariant generalizes.
- Include security and concurrency coverage when touching those areas.

## Common tasks

### Adding or changing IRC commands

1. Update `config.py` if the command needs new settings.
2. Add or change the command wrapper in `plugin.py`, `personal_commands.py` or `verse/commands.py`.
3. Put its prompt and logic in the feature's own module, calling the model through `LLMService`.
4. Add or update tests.
5. Update `docs/guide/` if user-facing behaviour changes.

### Changing LLM behaviour

- Framework prompts live in `prompts.py` (see Architecture); verse prompt assembly is `build_verse_system_prompt` in `verse/avatar.py`. Only `assistantSystemPrompt` is a channel-overridable registry setting.
- Model selection is per-purpose. The registry holds `assistantModel`, `memoryModel`, and `verseModel`; image, meme, refusal-fallback and verse-compaction models are fixed constants, and search runs on `assistantModel` when it is `anthropic/` and on `SEARCH_MODEL` otherwise (`IMAGE_MODEL` and `MEME_EDIT_MODEL` in `artist.py`, `MEME_MODEL` in `meme_picker.py`, `SEARCH_MODEL` in `service.py`, `REFUSAL_FALLBACK_MODEL` in `turn.py`, `COMPACTION_MODEL` in `verse/upkeep.py`). Bumping the chat model does not move verse; update both when that is the intent.
- API keys are resolved from the environment at call time, keyed on the provider of the model being called (`apikeys.api_key_for`). A model with any prefix but `anthropic/` or `xai/` is rejected at `@config` time.

## Important files

- `plugins/llm/src/llm/answers.py`, `turn.py` and `service.py`: main LLM execution path
- `plugins/llm/src/llm/plugin.py`: commands and IRC integration
- `plugins/llm/src/llm/context.py`: volatile memory implementation
- `plugins/llm/src/llm/limnoria_bridge.py`: Limnoria-to-LLM tool bridge
- `plugins/llm/src/llm/agenda.py`: the single source of reminder and scheduled-task timing; change cadence, cap, or restart rules here, not in `plugin.py` or `service.py`
- `plugins/llm/src/llm/{service,plugin,assistant,persistence}.py`: native `schedule_llm_task` plus the unified `list_pending_tasks` / `cancel_pending_task` / `cancel_all_pending_tasks` tool surface
- `plugins/llm/src/llm/executor.py`: global LLM concurrency gate; the cap is `_MAX_CONCURRENT_LLM_CALLS` in `plugin.py`
- `plugins/rejoin/src/rejoin/`: rejoin-after-kick/ban/part plugin
- `mkdocs.yml` and `docs/guide/`: published guide source
- `docs/adr/`: decision records, one page each, on why the code is the way it is. Read the ones that touch your area before changing its design, and add one when you settle something a reader couldn't work out from the code
- `docs/plans/`: open notes on known problems; check [`docs/plans/README.md`](docs/plans/README.md) before starting work on a subsystem

## Agent skills

### Issue tracker

Issues live in GitHub Issues on `rdrake/vibebot`, managed with the `gh` CLI. See `docs/agents/issue-tracker.md`.

### Triage labels

The five default labels are used as-is: `needs-triage`, `needs-info`, `ready-for-agent`, `ready-for-human`, `wontfix`. See `docs/agents/triage-labels.md`.

### Domain docs

Single-context: `GLOSSARY.md` and `docs/adr/` at the repo root. See `docs/agents/domain.md`.
