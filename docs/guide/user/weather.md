# Weather

Ask the bot about the weather at a place, or about flying conditions at
airports or along a route. It reads live forecast data instead of searching
the web. It works in every channel.

## Asking

Ask in plain language. There is no command.

```irc
<you>     VibeBot, will it rain in Toronto this afternoon?
<VibeBot> 📡 Yes, from about 3 pm: 49% at 3, 85% by 4, light drizzle turning to
          rain, about 5 mm by tonight. 8°C now, feels like 3, east wind 26
          gusting 47 km/h.
```

```irc
<you>     VibeBot, where's the freezing level between Boston and New York today?
<VibeBot> 📡 Around 11,500 ft MSL the whole way this afternoon, lowering toward
          9,000 ft by tonight. There's a G-AIRMET Zulu for moderate icing
          on the route, FZL to FL240 with the freezing level 9,000-14,000 ft.
          KBOS and KJFK are VFR now; both TAFs go IFR to LIFR after 06Z
          in rain and mist.
```

A 📡 at the start of the reply means the bot read the numbers from these
feeds itself, not from memory or a web page. A reply without it didn't use
them, for example because every source failed.

If you name no place, the bot uses one it knows about you. If it knows none,
it asks. For a town that shares its name with others, add the region or
country: "Portland, Maine", "Paris, FR".

Ask in person: a [reminder](reminders.md) or [scheduled task](scheduled-tasks.md)
that fires later can't check the weather.

## On the ground

- **Now:** conditions, temperature and feels-like, humidity, cloud and wind
  with gusts.
- **The next 24 hours**, hour by hour: temperature, chance and amount of rain
  or snow, and wind.
- **The days ahead**, up to 16: high and low, precipitation and its chance,
  snow, the strongest wind, UV, sunrise and sunset.
- **Alerts:** active watches, warnings and statements from the US National
  Weather Service or Environment Canada. Elsewhere the bot says it did not
  check for alerts.

The forecast comes from [Open-Meteo](https://open-meteo.com/), which uses the
best national weather model for the place. Times are local to the place.
The bot answers in °C and km/h unless you ask for °F and mph, or it knows you
prefer them.

## For pilots

Name airports by their ICAO code, or name a city and the bot picks its main
airport. For a route, list the airports in the order you fly them.

- **METAR and TAF**, raw and decoded, with the flight category for each
  forecast period: VFR, MVFR, IFR or LIFR, by the FAA ceiling and visibility
  limits.
- **Freezing level** every 3 hours for the next 12, and every height where
  the temperature crosses 0 °C. More than one height means a warm layer
  above cold air, the freezing-rain setup.
- **Winds and temperatures aloft** from 925 to 300 hPa (roughly 2,500 to
  30,000 ft), with relative humidity, at the airports and at points about
  75 NM apart along the route. Ask about a later departure and the bot reads
  them for that hour, up to 48 hours out.
- **Hazards** whose areas cover an airport or any part of the route:
  G-AIRMETs (icing with its freezing-level band, turbulence, IFR, mountain
  obscuration, low-level wind shear), AIRMETs, SIGMETs and Center Weather
  Advisories.
- **PIREPs** from the last two hours within 40 NM of the route.

METARs, TAFs, advisories and PIREPs come from
[aviationweather.gov](https://aviationweather.gov/). G-AIRMETs, AIRMETs and
CWAs cover the US only; SIGMETs cover the world, Canada included.

!!! warning "Not a briefing"
    The freezing level and winds aloft are model forecasts, not observed
    soundings, and the bot can misread them. Use it to decide whether a full
    briefing is worth the effort, then get the official one.

When a source can't be reached, the bot leaves that part out and says so.
Answers can lag a little: the bot reuses METARs and alerts for 5 minutes,
advisories, PIREPs and forecasts for 10 to 15, TAFs for 15 and the aloft data
for 30.
