# LLM plugin for Limnoria

The main AI plugin for VibeBot v8: chat and image generation on Anthropic and xAI models, memory, reminders, scheduled tasks, and the verse fiction layer.

This README covers plugin internals for developers. User and operator documentation lives in the [published guide](https://rdrake.github.io/vibebot/).

## Module layout

```
src/llm/
├── plugin.py           # IRC protocol layer: command wrappers, routing, doPrivmsg
├── addressing.py       # Is a line meant for the bot?
├── delivery.py         # Line shaping and thread-safe sending
├── service.py          # One model call: model, key, cache lane, logs, errors, clean text
├── messages.py         # The message list of a turn, ordered for caching
├── memories.py         # Learns, promotes, prunes and tidies facts about users
├── reminder_parser.py  # Turns a reminder request into a time and a task
├── subject_research.py # What the real people in a picture request look like
├── turn.py             # One assistant turn: ask, run tools, check the reply
├── provider.py         # Stdlib HTTP to Anthropic and xAI: wire formats, prices, errors
├── assistant.py        # Tool-using chat profile and tool specs
├── executor.py         # LLMExecutor: bounded concurrency for all blocking LLM calls
├── persistence.py      # SQLite store: memories, reminders, scheduled tasks, usage
├── limnoria_bridge.py  # Allowlisted Limnoria-as-tool surface
├── config.py           # Registry configuration (supybot.plugins.LLM.*)
├── context.py          # Volatile conversation history, thread-safe
├── identity.py         # Identity and Caller value types
├── apikeys.py          # Provider-scoped key resolution and the log SecretFilter
├── agenda.py           # When reminders and scheduled tasks fire
├── profile.py          # Route profiles: which tools each entry point advertises
├── prompts.py          # Framework system prompts and memory-pipeline prompts
├── statuspage.py       # Atlassian Statuspage fetch, parse, and line rendering
├── status_monitor.py   # The service-status tool and the incident announcer
├── meme.py             # @meme request parsing and the bundled template catalogue
├── meme_render.py      # Draws captions onto a template with Pillow
├── meme_topics.py      # Topic tags for meme templates
├── meme_picker.py      # Asks a model which meme template fits
├── meme_maker.py       # Picks, illustrates and hosts a meme; the make_meme tool
├── ircquery.py         # LIST / NAMES / WHOIS reply correlation
├── irc_lookup.py       # Sends those queries; the irc_lookup tool
├── reminders.py        # Sets, lists and cancels reminders; the reminder tools
├── agenda_runner.py    # The one scheduler wakeup: fires whatever is due
├── scheduled_tasks.py  # An @ask that runs later, once or on a repeat
├── unattended.py       # Model turns nobody is waiting on
├── reply_guards.py     # Spots bad replies: nudges a retry, keeps them out of history
├── safe_fetch.py       # Fetches a supplied URL, never a private address
├── client_clock.py     # A user's time zone, stored or asked of their client
├── artist.py           # Draws: @draw, storybook pictures, meme pictures
├── json_reply.py       # Finds the JSON object in a model's answer
├── webroot.py          # Stores the pages and images the bot links to
├── pages.py            # Renders Markdown as a web page
├── pictures.py         # Image formats, and fetching a linked image
├── github.py           # Reads GitHub links through GitHub's public API
├── spaceweather.py     # Space-weather feeds, parsing and astronomy
├── aurora.py           # The aurora tool and the storm announcer
├── weather_tools.py    # The weather and aviation_weather tools
├── polling.py          # Named timers and the background poller
├── typing_holds.py     # One shared +typing indicator per target
├── usertz.py           # Per-user time zones
├── tracing.py          # Request-id ContextVar and the log filter that prefixes it
└── verse/              # Shared-story subsystem; start at verse/engine.py
    ├── store.py        # SQLite world store (entities, events, relations, aliases)
    ├── avatar.py       # Verse prompt assembly, tool specs, verse_edit dispatch
    ├── aging.py        # Auto-created entity retirement sweep
    ├── compaction.py   # Daily retention job: old events become a lore digest
    ├── validation.py   # Payload validation for verse mutations
    └── schema.sql      # Verse store schema
```

Boundaries to respect:

- IRC parsing and reply flow stay in `plugin.py`; provider wire calls stay in `provider.py`; output shaping stays in `service.py`.
- Every blocking LLM call goes through `LLMExecutor` (`permit()` or `submit()`); never call `provider.*` from the IRC main thread.
- Shared state must stay thread-safe: `Plugin.threaded = True`.

## Commands, capabilities, and gates

| Command | Capability | Notes |
|---------|------------|-------|
| `@ask` | `llm.ask` | Context, vision, tool loop |
| `@draw` | `llm.draw` | Requires an authenticated account |
| `@story` | `llm.draw` | Illustrated story or explainer page; has its own `story` rate limits and a per-account cooldown (`verseStorybookCooldownSeconds`) |
| `@meme` | `llm.draw` | Requires an authenticated account; `meme` rate limits |
| `@forget`, `@remind` | `llm.ask` | Owner-only subcommands enforced in-body |
| `@memories`, `@instruct`, `@usage`, `@avatar` | none | Owner-only subcommands enforced in-body |
| `@tz`, `@model`, `@channels`, `@names` | none | |
| `@verseopt`, `@rp`, `@verse`, `@look`, `@who` | `llm.verse` | Verse participation |
| `@canon`, `@versedit` | `llm.verse.edit` | Canon editing |
| `@versedump`, `@versepurge`, `@versecompact` | `llm.verse.gm` | GM operations; see `verse/operator.py` |

Rate limiting covers four command families (`ask`, `draw`, `meme`, `story`), each with registered and trusted tiers; `ask` also has an unregistered tier, while `draw`, `meme` and `story` require an authenticated account. The [operator guide](https://rdrake.github.io/vibebot/operator/rate-limiting-security/) documents the matrix and defaults.

## Security patterns

1. **Thread-safe API keys**: `apikeys.api_key_for()` reads the key from the environment on each call and `provider.py` puts it in that request's headers; the plugin never mutates environment variables.
2. **API key sanitization**: `_sanitize()` strips keys from every error message before logging.
3. **URL validation**: `pictures.is_image_url()` blocks non-HTTP schemes (`javascript:`, `data:`, `file:`, `ftp:`), path traversal, and non-image extensions.
4. **Output defences**: generated output is sanitized against IRC command injection, and rendered HTML passes through nh3.

## Testing

```bash
make test      # from the repo root; skips slow tests, enforces 93% coverage
make test-all  # includes slow tests
```

Tests live in `plugins/llm/tests/`. Property-based tests (Hypothesis) sit alongside example tests as `test_*_properties.py`; extend a property test when the invariant generalizes.

## Adding a command

1. Add the command method to `plugin.py`:

```python
def mycommand(self, irc, msg, args, text):
    """<args>

    Help text here.
    """
    # Skip ZNC playback messages
    if self._is_old_message(msg):
        return

    # Your logic here
    irc.reply("Response")


mycommand = wrap(mycommand, ["text"])
```

2. Register any new settings in `config.py`.
3. Guard expensive commands with a capability (`checkCapability` in the `wrap` spec) and consider a rate-limit family.
4. Add tests in `tests/`, then run `make preflight`.

## Code style

- Ruff for linting and formatting; ty for type checking
- Type hints on all functions; docstrings on all public methods

## Licence

See the LICENSE file in the repository root.
