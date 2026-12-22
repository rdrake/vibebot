# Operations and auto-updates

This page covers day-to-day operation of a deployed bot: updates, restarts, logs, configuration changes, backups, and housekeeping. When something is wrong, start at [Troubleshooting](troubleshooting.md).

## How updates reach production

Two independent paths keep the running bot current. Both start the same service, which pulls the newest image and recreates the container.

<div class="vb-flow" markdown>

<div class="vb-flow__row"><span class="vb-flow__node">git push to <code>main</code></span><span class="vb-flow__arrow">→</span><span class="vb-flow__node">CI<small>lint · tests on 3.14, 3.15</small></span><span class="vb-flow__arrow">→</span><span class="vb-flow__node">Docker build<small>pushed to GHCR as <code>:latest</code> and <code>sha-…</code></small></span></div>
<div class="vb-flow__down">↓</div>
<div class="vb-flow__lanes"><div class="vb-flow__lane"><span class="vb-flow__label">Path 1 · push deploy</span><span class="vb-flow__node">SSH forced command<small>immediately after the build</small></span></div><div class="vb-flow__lane"><span class="vb-flow__label">Path 2 · update timer</span><span class="vb-flow__node">systemd timer<small>every 15 minutes</small></span></div></div>
<div class="vb-flow__down">↓</div>
<div class="vb-flow__row"><span class="vb-flow__node vb-flow__node--end">vibebot-update.service<small>docker compose pull, then up</small></span></div>

</div>

**Path 1: push deploy.** A push to `main` runs CI. When CI passes, the `Build and Push Docker Image` workflow (`.github/workflows/docker.yml`) builds the image, pushes it to `ghcr.io/rdrake/vibebot`, and connects to the production host over SSH with a restricted deploy key. The key runs one forced command, which starts `vibebot-update.service`. Setting it up is described [below](#setting-up-push-deploy).

A push that touches only `docs/**`, `*.md`, or `mkdocs.yml` builds nothing. CI's `paths-ignore` skips those, and because `docker.yml` triggers on CI success, no image is built and the bot keeps running. Documentation still publishes: `pages.yml` has its own trigger on `docs/**` and `mkdocs.yml`. A push that changes only a root-level `*.md` fires nothing at all.

**Path 2: update timer.** `vibebot-update.timer` starts the same service every 15 minutes. This catches anything the push deploy missed, such as a host that was offline during the push, or a repository without the deploy secrets.

The service runs `docker compose pull` and `docker compose up -d` in `/srv/vibebot`, then removes the old image. The container is recreated only when the image, `compose.yaml` or `env` changed; otherwise the bot is left alone. It does not notice an edited `bot.conf`, and it starts a stopped container, so read [Stopping the bot](#stopping-the-bot) before any maintenance.

The source code never needs to live on the server. The Docker image has everything; the server holds only configuration and data.

### Setting up push deploy

The deploy step runs only when all three repository secrets are set. With any of them missing it is skipped, the workflow still succeeds and the image is still published, and the update timer deploys it within 15 minutes.

| Secret | Value |
|--------|-------|
| `DEPLOY_HOST` | The SSH destination, `user@host`. The account needs only the `sudo` rule below. The workflow passes no port option, so `sshd` must answer on port 22 |
| `DEPLOY_SSH_KEY` | The private half of a key pair made only for this |
| `DEPLOY_HOST_FINGERPRINT` | Despite the name, a full `known_hosts` line, not a bare fingerprint. The workflow writes it verbatim as its `known_hosts` file, so use the output of `ssh-keyscan -t ed25519 <host>` |

On the host, let that account start the update service, and nothing else, as root. Put this in `/etc/sudoers.d/vibebot` with `sudo visudo -f /etc/sudoers.d/vibebot`:

```
vibebot ALL=(root) NOPASSWD: /usr/bin/systemctl start vibebot-update.service
```

Then add the public key to the account's `~/.ssh/authorized_keys`, locked to that command:

```
command="sudo -n /usr/bin/systemctl start vibebot-update.service",restrict ssh-ed25519 AAAA... vibebot-deploy
```

The forced command ignores whatever the workflow sends, and `restrict` turns off port, agent and X11 forwarding and TTY allocation, so the key can do nothing but start an update. Keep the account out of the `docker` group, which is as good as root.

`make deploy` is the manual equivalent from a development checkout: it pushes, waits for CI and the image, starts the update service over SSH on `VIBEBOT_HOST`, and checks that the container is running. It uses your own SSH key rather than the locked one, and that last check needs one more `sudo` rule:

```
vibebot ALL=(root) NOPASSWD: /usr/bin/docker ps *
```

## Quick reference

| Task | Command |
|------|---------|
| Check status | `sudo docker compose ps` |
| Follow the log | `sudo docker logs -f vibebot` |
| Update now | `sudo systemctl start vibebot-update.service` |
| See the last updates | `sudo journalctl -u vibebot-update -n 50` |
| See when the timer runs next | `systemctl list-timers vibebot-update.timer` |
| Restart | `sudo docker compose restart` |
| Apply a changed `compose.yaml` or `env` | `sudo docker compose up -d` |

Run the `docker compose` commands in `/srv/vibebot`. Docker restarts a crashed bot by itself, and starts it again when the host boots.

## Stopping the bot

The update timer starts a stopped bot within 15 minutes. To keep it down, stop the timer first:

```bash
cd /srv/vibebot
sudo systemctl stop vibebot-update.timer
sudo docker compose stop
```

Start both again when you are done:

```bash
sudo docker compose start
sudo systemctl start vibebot-update.timer
```

A push deploy also starts the bot, so don't merge to `main` in between.

## Editing bot.conf safely

Limnoria writes its in-memory registry to `bot.conf` on shutdown. If you edit the file while the bot is running, the shutdown write replaces your changes, so restarting after an edit loses it.

[Stop the bot](#stopping-the-bot), timer included, edit `/srv/vibebot/config/bot.conf`, then start it again.

For single settings, prefer the `@config` command from IRC; it changes the live registry. Follow it with `@flush`, which writes the registry to `bot.conf` at once: on this deployment a restart has more than once come without a shutdown flush, and an unflushed `@config` change was lost. See the [Limnoria crash course](limnoria.md). Reserve direct file edits for bulk changes and values that are awkward to type in IRC.

## Log locations

| Log | Command |
|-----|---------|
| Container output | `sudo docker logs vibebot` (add `-f` to follow) |
| Update logs | `sudo journalctl -u vibebot-update` |
| Bot message logs | `/srv/vibebot/config/logs/messages.log` |

Docker keeps the last 30 MB of container output, and drops it whenever an update recreates the container. `messages.log` survives updates, so look there for anything older. What the bot's lines mean is covered under [Tuning and monitoring → Per-call log lines](tuning-monitoring.md#per-call-log-lines).

## Housekeeping

The repository ships two maintenance scripts:

| Script | Purpose |
|--------|---------|
| `scripts/prune_backups.py` | Keep the newest `--keep` of Limnoria's rolling `bot.conf.backup.*` files |
| `scripts/rotate_logs.py` | Size-based rotation of `messages.log`, keeping the last `--keep` copies |

Both default to paths relative to the current directory (`backup/` and `logs/messages.log`), so either run them from `/srv/vibebot/config` or give them the real paths:

```bash
python3 scripts/rotate_logs.py --log /srv/vibebot/config/logs/messages.log --keep 7
python3 scripts/prune_backups.py --dir /srv/vibebot/config/backup --keep 20
```

Add `--dry-run` to either one to see what it would touch. `rotate_logs.py` does nothing until the log passes 50 MB, so an hourly cron job or systemd timer is safe. Run both as the `vibebot` account. Unlike the bot itself, these two run on the host rather than in the container. Both are stdlib-only, so copying the single file across and running it with `python3` is enough: no clone, no dependency install.

## Rolling back a deploy

Rollback is manual. A revert push through CI takes 10-20 minutes end to end, and `docker.yml` only builds after `CI` succeeds on both Python versions (3.14, 3.15), so one flaky test blocks the image from ever publishing. When production needs to go back to a known-good build now, pin the previous image directly rather than waiting on a revert.

Every build is pushed with a `sha-<short-sha>` tag alongside `:latest` (`type=sha` in `docker.yml`), and those tags stay pullable from GHCR after `:latest` moves on. The host does not keep the old image: every update ends with `docker image prune -f`, so the rollback pulls it back from the registry.

Images built before 2026-12-22 cannot open the current database, so do not go back past that date.

<div class="vb-steps" markdown>

1. **Find the last good tag.** The tag is `sha-` plus the first seven characters of the commit. Take the commit from the last good `Build and Push Docker Image` run in the repository's Actions tab, or list the published tags:

    ```bash
    gh api /users/rdrake/packages/container/vibebot/versions \
      --jq '.[] | select(.metadata.container.tags | length > 0) | .metadata.container.tags'
    ```

    The newest entry carries `latest` and is the bad build; take the `sha-` tag of an entry below it. The [package page](https://github.com/rdrake/vibebot/pkgs/container/vibebot) lists the same tags. To confirm which commit is running now:

    ```bash
    sudo docker inspect vibebot --format '{{index .Config.Labels "org.opencontainers.image.revision"}}'
    ```

    Do not use `{{.Config.Image}}`: it prints the tag from `compose.yaml`, which is normally `:latest`.

2. **Pin the image.** In `/srv/vibebot/compose.yaml`, change the tag on the `image:` line to the one from step 1:

    ```yaml
    image: ghcr.io/rdrake/vibebot:sha-<PREV>
    ```

    Then apply it:

    ```bash
    sudo systemctl start vibebot-update.service
    ```

    The timer and push deploys can stay on: they use the pinned tag too.

3. **Roll forward once the fix ships.** Change the tag back to `latest` and start the service again.

</div>

## Credentials in the environment

API keys live in environment variables passed to the container from `config/env` (see [Configuration → API keys](configuration.md#api-keys)). That moves where the credential is visible on the host:

- `sudo docker inspect vibebot --format '{{.Config.Env}}'` prints every variable, values included, to anyone in the `docker` group.
- `/proc/<pid>/environ` for the container's process exposes the same values to anything with host-level access to that PID.
- Every child process the container spawns inherits the full environment, key values included, whether or not that process needs them.

Registry-stored keys were readable by anyone with owner-level `@config` access; the exposure surface has moved from "Limnoria owner capability" to "docker group and host process access." Scope access to the host and the `docker` group accordingly.

## Backup and restore

Nothing backs the bot up automatically. Everything it keeps lives under `/srv/vibebot/config/`:

| Path | Contents |
|------|----------|
| `env` | Provider API keys. Treat any copy as a secret: keep it mode `600` and out of shared backup storage |
| `bot.conf` | The Limnoria registry, including the LLM plugin's settings |
| `conf/` | Limnoria's users, channels, networks and ignores |
| `data/LLM.db` | Conversations, memories, custom instructions, reminders, scheduled tasks, usage |
| `data/verse/` | One `.db` file per verse-enabled channel |
| `data/web/llm/` | Pictures and long-answer pages, while `httpRoot` is empty |
| `data/` (the rest) | Other Limnoria plugins' data |

The SQLite databases run in WAL mode, so recent writes can sit in the `-wal` file beside each database. A plain `cp` of `LLM.db` from a running bot can miss them or catch a half-written page. Take the copy one of two ways:

<div class="vb-vs" markdown>

<div markdown>
**Stop, then copy**

[Stop the bot](#stopping-the-bot), copy the whole directory, start it again. The bot is off IRC for the copy, and every file is consistent.

```bash
cd /srv/vibebot
sudo systemctl stop vibebot-update.timer
sudo docker compose stop
sudo sh -c 'umask 077; tar -czf /root/vibebot-$(date +%F).tar.gz config'
sudo docker compose start
sudo systemctl start vibebot-update.timer
```
</div>

<div markdown>
**Copy while running**

Use SQLite's online backup for each database, and copy the other files as they are. The bot stays up.

```bash
sudo -u vibebot sqlite3 /srv/vibebot/config/data/LLM.db ".backup '/backup/LLM.db'"
```

Without the `sqlite3` tool on the host, Python's standard library does the same:

```bash
sudo -u vibebot python3 -c "import sqlite3,sys; d=sqlite3.connect(sys.argv[2]); sqlite3.connect(sys.argv[1]).backup(d); d.close()" \
  /srv/vibebot/config/data/LLM.db /backup/LLM.db
```

`/backup` must be writable by the `vibebot` account. Repeat for each file in `data/verse/`.
</div>

</div>

To restore, stop the bot, put the files back under `/srv/vibebot/config/` owned by the `vibebot` account, and delete any `-wal` and `-shm` files left beside a database you replaced. Then start the bot.

## Uninstalling

```bash
sudo systemctl disable --now vibebot-update.timer
sudo rm /etc/systemd/system/vibebot-update.service /etc/systemd/system/vibebot-update.timer
sudo systemctl daemon-reload
cd /srv/vibebot
sudo docker compose down
```

This leaves `/srv/vibebot/config/` alone, with `bot.conf`, the API keys and all of the bot's data. Delete it only when you are sure you no longer want any of it; [Backup and restore](#backup-and-restore) covers taking a copy first. Pictures and pages in `/var/www/llm`, if you used it, stay behind too, as do the `sudo` rule and the deploy key.
