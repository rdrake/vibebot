# Flights

Ask the bot where a flight is, or have it tell you when one lands. It works
with airline flight numbers and with tail numbers, private planes included, in
every channel and in private messages. There is nothing to set up.

## Asking

Ask in plain language. There is no command.

```irc
<you>     VibeBot, where is AC772?
<VibeBot> AC772 (Toronto to Newark, an A220) is at 31,000 ft over Lake
          Ontario, doing 430 kt. About 35 minutes out, by my estimate.
```

```irc
<you>     VibeBot, is C-FHBT flying right now?
<VibeBot> No receiver hears it at the moment, so I can't tell.
```

## Landing alerts

```irc
<you>     VibeBot, tell me when AC772 lands
<VibeBot> Will do.
<VibeBot> you: AC772 has landed at Newark/Liberty Intl (EWR).
```

If the plane is not in the air yet, the bot also says when it is. Ask for a
list of the flights you are watching, or tell it to stop watching one.

- You can watch 2 flights at a time, and the bot watches 10 in all.
- A watch ends at the landing or after 24 hours, and the bot says which. A
  plane still in the air by then is followed until it lands, for up to 48 hours.
- The bot looks every 5 minutes, and every minute once the plane is below
  10,000 ft, so an alert can be a few minutes late.
- A watch survives a restart of the bot.

## Owners and company fleets

When the register names an owner, the bot can tell you who it is. You can also
ask what a company, airline or agency has in the air:

```irc
<you>     VibeBot, what does SkyWest have in the air?
```

```irc
<you>     VibeBot, which Delta A350s are near Atlanta?
```

- The answer gives the total and up to 10 planes. Name a place to get only
  planes within 200 nautical miles of it, closest first, or a type to get only
  that one.
- Use the company's registered name. FedEx is "Federal Express".
- Leased planes, and planes held by a bank or a trust, are registered to
  someone else and do not count.
- The register also holds tail numbers that are reserved or no longer in use,
  so it is not a count of the fleet.
- The search is for companies and organizations with at least 3 planes. It
  does not take a person's name, so nobody can use it to follow someone.
- An owner is whoever is on the paperwork, not who is on board.

## What it can't tell you

- **Schedules, delays and gates.** The data is only what planes broadcast.
- **Where a plane is over an ocean.** Volunteers' receivers on the ground hear
  the planes, so one far from land is out of range. The bot does not take
  silence for a landing. If it loses a plane low, descending and near an
  airport, it says that the plane has probably landed.
- **An exact arrival time.** The estimate is distance divided by speed.
- **A route it can't confirm.** The route is the one the flight number usually
  flies. The bot leaves it out when the plane is nowhere near it.
- **Some airline flights by number.** A few airlines, mostly in Europe, fly
  under a callsign that differs from the flight number. Use the tail number.

Ask in person: a [reminder](reminders.md) or
[scheduled task](scheduled-tasks.md) that fires later can't look up a flight.

## Sources

Positions come from [adsb.fi](https://adsb.fi/), and from
[adsb.lol](https://www.adsb.lol/) when it has none. Flight numbers and routes come
from [adsbdb](https://www.adsbdb.com/), and airport names from
[aviationweather.gov](https://aviationweather.gov/). Company fleets come from
the [aircraft database](https://github.com/wiedehopf/tar1090-db) built on
[Mictronics'](https://www.mictronics.de/aircraft-database/).
