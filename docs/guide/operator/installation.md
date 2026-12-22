# Installation and deployment

To ask a chat assistant about setup, give it [llms-full.txt](https://rdrake.github.io/vibebot/llms-full.txt): this whole guide as one Markdown file. [llms.txt](https://rdrake.github.io/vibebot/llms.txt) is the page index.

## Prerequisites

You need one of:

- **Docker with the Compose plugin** (recommended), on a host that runs systemd.
- **Python 3.14 or newer** with [uv](https://docs.astral.sh/uv/): for manual and development installs.

VibeBot is a [Limnoria](https://docs.limnoria.net/) plugin. If you have never used Limnoria before, follow the [Limnoria getting started guide](https://docs.limnoria.net/use/getting_started.html) to create your initial `bot.conf`. You need a working `bot.conf` before proceeding.

## Docker deployment (recommended)

The bot runs as one container from `/srv/vibebot`, and a systemd timer keeps it on the newest image. The three files it needs are in the repository's [`deploy/`](https://github.com/rdrake/vibebot/tree/main/deploy) directory:

| File | Goes to | Purpose |
|------|---------|---------|
| `compose.yaml` | `/srv/vibebot/` | The container: image, account, volumes, log limits |
| `vibebot-update.service` | `/etc/systemd/system/` | Pulls the image and recreates the container if anything changed |
| `vibebot-update.timer` | `/etc/systemd/system/` | Runs that service every 15 minutes |

<div class="vb-steps" markdown>

1. **Create an account and the directory.** The bot runs as this account, which owns `config/` and nothing else:

    ```bash
    sudo useradd --system --create-home vibebot
    sudo install -d /srv/vibebot
    sudo install -d -o vibebot -g vibebot -m 775 /srv/vibebot/config
    ```

2. **Install the Compose file** with that account's numbers in it:

    ```bash
    git clone https://github.com/rdrake/vibebot.git
    cd vibebot
    sed "s/UID:GID/$(id -u vibebot):$(id -g vibebot)/" deploy/compose.yaml \
      | sudo tee /srv/vibebot/compose.yaml
    ```

    It mounts `/var/www/llm` for hosts where another web server serves the bot's pictures and pages. If you use that, create the directory and give it to the `vibebot` account; otherwise delete the line. `httpRoot` is empty by default, which keeps pictures and pages in `config/data/web/llm/`. See [Configuration → Web and HTTP output](configuration.md#web-and-http-output).

3. **Add your `bot.conf` and API keys:**

    ```bash
    sudo install -o vibebot -g vibebot -m 644 bot.conf /srv/vibebot/config/bot.conf
    sudo install -o vibebot -g vibebot -m 600 .env.example /srv/vibebot/config/env
    sudoedit /srv/vibebot/config/env
    ```

    Enter the providers you use and delete the lines for the rest, since a leftover `your-xai-key-here` counts as a real key. Follow the format rules in the file: Compose won't start the container when a line is malformed. Provider keys have no `bot.conf` equivalent, so without this file no LLM command works. See [Configuration → API keys](configuration.md#api-keys).

4. **Start it:**

    ```bash
    cd /srv/vibebot
    sudo docker compose up -d
    ```

    The bot creates `conf/`, `data/`, `logs/` and `backup/` inside `config/` on first start.

5. **Turn on updates**, from your clone:

    ```bash
    sudo cp deploy/vibebot-update.service deploy/vibebot-update.timer /etc/systemd/system/
    sudo systemctl daemon-reload
    sudo systemctl enable --now vibebot-update.timer
    ```

    Leave this until the bot works. The timer starts the container if it is stopped. [Operations](operations.md) covers updates in full.

6. **Turn on the [nightly backup](operations.md#nightly-backup)** of the bot's databases.

</div>

The server needs the clone only for these steps.

### First start

Read the log as the bot comes up, and check each of these:

```bash
sudo docker logs -f vibebot
```

- Limnoria logs `Connecting to <server>:<port>.`
- The LLM plugin logs one line naming the key variables it found, never their values:

    ```
    secret redaction: 4 handler(s) filtered, 2 variable(s) covered: ANTHROPIC_API_KEY, XAI_API_KEY
    ```

    It confirms the filter that scrubs key values out of every log line is installed. A key you set but that is missing from the list did not reach the container (or is shorter than 16 characters), and `none` means no key did. The list proves a variable is present, not that its key works: a leftover placeholder is listed too. The line is logged at `INFO` while the plugin loads, so it appears only when `supybot.log.level` and `supybot.log.stdout.level` are both `INFO` or lower, as they are by default, and not again on a `@reload`. Credentials also sit in the container's environment; see [Operations → Credentials in the environment](operations.md#credentials-in-the-environment).
- `@list LLM` in a channel lists `ask`, `draw`, `meme` and the rest.
- `@ask hi` gets an answer. Chat runs on `anthropic/claude-haiku-5-5` by default, so this exercises `ANTHROPIC_API_KEY`.
- `@draw a lighthouse` returns a link. Images run on xAI, so this exercises `XAI_API_KEY`. `@draw` needs a logged-in network account, and changing settings later needs the owner login described in [Who can change what](limnoria.md#who-can-change-what).

If any of these fails, see [Troubleshooting](troubleshooting.md).

## Manual and development setup

Clone the repository and install dependencies:

```bash
git clone https://github.com/rdrake/vibebot.git
cd vibebot
make install
```

Start the bot:

```bash
make run
```

This runs `uv run limnoria bot.conf` from the repository root. You need a `bot.conf` in the working directory.

For development, also install the pre-commit hooks:

```bash
make install-hooks
```

Useful development targets:

| Target | What it does |
|--------|--------------|
| `make test` | Run the fast test suite with coverage (93% floor) |
| `make test-all` | Run every test, including slow ones |
| `make lint` | Run `ruff check` |
| `make typecheck` | Run `ty check` on both plugins |
| `make check` | Lint, format check, typecheck, and the fast test suite |
| `make preflight` | Format, then run the full `check` gate |
| `make docs-serve` | Preview this documentation site locally |

## Verifying the installation

Check that the container is running, then walk through [First start](#first-start):

```bash
sudo docker ps --filter name=vibebot
```

Once the bot connects to IRC, verify the plugin loaded:

```
@list LLM
```

This lists the available commands (`ask`, `draw`, `meme`, and so on). If the plugin is not loaded, load it from IRC:

```
@load LLM
```

Anything else that goes wrong is covered in [Troubleshooting](troubleshooting.md).
