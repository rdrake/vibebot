# Rejoin plugin

A small plugin that gets the bot back into its channels after it is
kicked, banned or parted against its will. It exists so the bot can play
X3 ChanServ's games (`roulette`, `shoot`, and the `spin` wheel of
misfortune) without an operator having to dig it out afterwards.

## What it recovers from

| ChanServ outcome | What the bot sees | What Rejoin does |
|------------------|-------------------|------------------|
| `kickall` | A KICK from every channel | Rejoins at once |
| `kickbanall` | A ban, then a KICK, in every channel | Rejoins, and when the join is refused as banned, asks ChanServ for `UNBANME` and `INVITEME`, then retries |
| `partall`, `randjoin` | PARTs it did not send | Rejoins each configured channel |
| `kill`, `peer`, `gline`, roulette's `BANG` | A disconnect | Nothing: Limnoria reconnects and joins its channels itself. A gline keeps it out for 2 to 12 minutes |
| `shun`, `svsignore`, `abusewhois` | Nothing it can act on | Nothing; each wears off on its own |
| `nickchange` | Its nick changed to `AbusedNNNN` | Nothing; load Limnoria's NickCapture plugin to take the nick back once ChanServ releases it after five minutes |

Only channels in the bot's join list (`supybot.networks.<network>.channels`)
are ever rejoined. `@part` takes a channel off that list before it leaves,
so a part an operator asked for is never undone, and the random channels
`randjoin` drags the bot into are never added to the list.

## Refused joins

When a join is refused (banned, invite-only, full, or a wrong key), Rejoin:

1. Asks ChanServ for `UNBANME <channel>` if the refusal was a ban.
2. Asks ChanServ for `INVITEME <channel>`. On Nefarious an invite gets
   past bans, keys, limits and invite-only, and Rejoin accepts an invite
   to any configured channel it is missing.
3. Tries the join again after 5, 15, 30, 60, 120 and then 300 seconds,
   then gives up until someone runs `@rejoin`.

`UNBANME` needs halfop-level access in the channel and `INVITEME` any
access at all, both on the account the bot is logged in to. Without
access ChanServ refuses, and the bot stays out until someone lifts the
ban. If the bot gets back in by invite but the ban is still set, it can
be seen but cannot speak until the ban is lifted or it is voiced.

When the stock Channel plugin's `alwaysRejoin` is on for a channel (its
default), Channel sends the rejoin after a kick and Rejoin only steps in
if that join is refused.

## The rejoin command

| Command | Arguments | Description |
|---------|-----------|-------------|
| `@rejoin` | none | Join every configured channel the bot is missing, and restart recovery for any that gave up. Anyone can use it, from a channel or by PM. |

## Loading and configuration

The LLM plugin loads Rejoin itself when the bot connects, unless it is
already loaded or `bot.conf` switches it off (`@unload Rejoin` does that).
To load it by hand:

```
@load Rejoin
```

| Setting | Scope | Default | Description |
|---------|-------|---------|-------------|
| `enabled` | channel | `True` | Whether the bot works its way back into this channel |
| `askChanServ` | channel | `True` | Whether a refused join asks ChanServ for `UNBANME` and `INVITEME` |
| `chanServ` | network | `ChanServ` | The nick those requests go to. Empty sends none |

```
@config channel #quiet plugins.Rejoin.enabled False
```
