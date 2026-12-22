# LLM plugin for Limnoria

The main AI plugin for VibeBot v8: chat and image generation on Anthropic and xAI models, memory, reminders, scheduled tasks, and the verse fiction layer.

This README covers plugin internals for developers. User and operator documentation lives in the [published guide](https://rdrake.github.io/vibebot/).

## Module layout

Start with [Internals](../../docs/guide/reference/internals.md): it follows one question from IRC to its reply, then lists the modules by job. [AGENTS.md](../../AGENTS.md#architecture) says what each module is for.

Boundaries to respect:

- IRC parsing stays in `plugin.py` and the path to a reply in `answers.py`; provider wire calls stay in `provider.py`; output shaping stays in `service.py`.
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

1. Add the command method to `plugin.py`, or to `personal_commands.py` or `verse/commands.py` if it belongs there. `@help LLM` finds it by itself:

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
