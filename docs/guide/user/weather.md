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

- **The official forecast** in the US and Canada: the National Weather
  Service's or Environment Canada's own forecast for the place, period by
  period ("Tonight", "Saturday"), and their hourly forecast for the next 24
  hours, which the bot uses for when rain starts and stops. Forecasters write these and know the local
  effects a model misses, such as lake-effect snow, sea breezes and valley
  fog, so the bot leans on them for the outlook.
- **Measured conditions now:** the nearest NWS or Environment Canada
  station; elsewhere, the nearest airport's weather report (METAR) within
  about 50 km. Readings more than 3 hours old are left out.
- **Model detail:** conditions now, the next 24 hours hour by hour
  (temperature, chance and amount of rain or snow, wind) and up to 16 days
  ahead (high and low, precipitation and its chance, snow, the strongest
  wind, UV, sunrise and sunset).
- **Alerts:** active watches, warnings and statements from the US National
  Weather Service or Environment Canada. Elsewhere the bot says it did not
  check for alerts.

The model detail comes from [Open-Meteo](https://open-meteo.com/), asking
first for the country's own weather service model:

| Where | Model |
| --- | --- |
| United States | NOAA HRRR and GFS |
| Canada | Environment Canada HRDPS, RDPS and GDPS |
| United Kingdom | Met Office UKV |
| France | Météo-France AROME and ARPEGE |
| Germany, Austria | DWD ICON-D2 and ICON-EU |
| Netherlands | KNMI HARMONIE |
| Denmark | DMI HARMONIE |
| Norway, Sweden, Finland | MET Norway Nordic |
| Switzerland | MeteoSwiss ICON-CH |
| Japan | JMA MSM and GSM |

Anything that model lacks, and every other country, comes from Open-Meteo's
best match, which blends global models with any regional one that covers the
place. Model times are local to the place. The bot answers in °C and km/h
unless you ask for °F and mph, or it knows you prefer them; Environment
Canada writes its forecasts in metric only.

## For pilots

Name airports by their ICAO code, or name a city and the bot picks its main
airport. For a route, list the airports in the order you fly them.

- **METAR and TAF**, raw and decoded, with the flight category for each
  forecast period: VFR, MVFR, IFR or LIFR, by the FAA ceiling and visibility
  limits.
- **Freezing level** every 3 hours for the next 12, and every height where
  the temperature crosses 0 °C. More than one height means a warm layer
  above cold air, the freezing-rain setup.
- **Winds and temperatures aloft** from the country's own model where it
  has one (the table above) from 925 to 300 hPa (roughly 2,500 to
  30,000 ft), with relative humidity, at the airports and at points about
  75 NM apart along the route. Ask about a later departure and the bot reads
  them for that hour, up to 48 hours out.
- **Hazards** whose areas cover an airport or any part of the route:
  G-AIRMETs (icing with its freezing-level band, turbulence, IFR, mountain
  obscuration, low-level wind shear), AIRMETs, SIGMETs and Center Weather
  Advisories.
- **PIREPs** from the last two hours within 40 NM of the route.
- **Balloon soundings:** what the nearest weather balloons measured at their
  last launch (00Z or 12Z, within 200 NM of each end of the trip): every
  height where the temperature crosses 0 °C, and temperature and wind at
  850, 700 and 500 hPa. These are measured, not modelled, but can be up to
  14 hours old, so the bot gives them next to the model's current numbers.
  US sites come from the [Iowa State Mesonet](https://mesonet.agron.iastate.edu/)
  archive and the rest of the world from the
  [University of Wyoming](https://weather.uwyo.edu/upperair/sounding.shtml),
  which is sometimes too busy to answer.
- **The forecasters' aviation discussion** for US airports: the aviation
  section of the local NWS office's Area Forecast Discussion, which explains
  why the TAFs say what they say (timing of ceilings, wind shear, confidence).
  The bot reads it for the first and last airport.

METARs, TAFs, advisories and PIREPs come from
[aviationweather.gov](https://aviationweather.gov/). G-AIRMETs, AIRMETs and
CWAs cover the US only; SIGMETs cover the world, Canada included. The
forecast discussion comes from the [NWS](https://www.weather.gov/).

!!! warning "Not a briefing"
    The freezing level and winds aloft are model forecasts; the balloon
    soundings are measured but hours old; and the bot can misread either. Use it to decide whether a full
    briefing is worth the effort, then get the official one.

When a source can't be reached, the bot leaves that part out and says so.
Answers can lag a little: the bot reuses METARs and alerts for 5 minutes,
measured conditions, advisories, PIREPs and model forecasts for 10 to 15, TAFs
for 15, official forecasts, forecast discussions and the aloft data for
30, and a balloon sounding until the next launch.
