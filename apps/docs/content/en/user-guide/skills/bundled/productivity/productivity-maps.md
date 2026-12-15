---
title: "Maps — Geocode, POIs, routes, timezones via OpenStreetMap/OSRM"
sidebar_label: "Maps"
description: "Geocode, POIs, routes, timezones via OpenStreetMap/OSRM"
---

<!-- This page is auto-generated from the skill's SKILL.md by apps/docs/scripts/generate-skill-docs.py. Edit the source SKILL.md, not this page. -->

# Maps

Geocode, POIs, routes, timezones via OpenStreetMap/OSRM.

## Skill metadata

| | |
|---|---|
| Source | Bundled (installed by default) |
| Path | `skills/productivity/maps` |
| Version | `1.4.0` |
| Author | Mibayy |
| License | MIT |
| Platforms | linux, macos, windows |
| Tags | `maps`, `geocoding`, `places`, `routing`, `distance`, `directions`, `nearby`, `location`, `openstreetmap`, `nominatim`, `overpass`, `osrm` |

## Reference: full SKILL.md

:::info
The following is the complete skill definition that Hermes loads when this skill is triggered. This is what the agent sees as instructions when the skill is active.
:::

# Maps Skill

Location intelligence using free, open data sources. 8 commands, 44 POI
categories, zero dependencies (Python stdlib only), no API key required.

Data sources: OpenStreetMap/Nominatim, Overpass API, OSRM, TimeAPI.io.

This skill supersedes the old `find-nearby` skill — all of find-nearby's
functionality is covered by the `nearby` command below, with the same
`--near "<place>"` shortcut and multi-category support.

## When to Use

- User sends a Telegram location pin (latitude/longitude in the message) → `nearby`
- User wants coordinates for a place name → `search`
- User has coordinates and wants the address → `reverse`
- User asks for nearby restaurants, hospitals, pharmacies, hotels, etc. → `nearby`
- User wants driving/walking/cycling distance or travel time → `distance`
- User wants turn-by-turn directions between two places → `directions`
- User wants timezone information for a location → `timezone`
- User wants to search for POIs within a geographic area → `area` + `bbox`
- User has event search results and asks which showings fit an evening → `outing_plan.py`
- User asks whether a restaurant has a table for a party at a time → `table_availability.py`

## Prerequisites

The maps client uses Python 3.8+ and the standard library. The outing planner
requires Python 3.11+ with IANA timezone data. On Windows or another system
without a zone database, install `tzdata` in the interpreter running the planner.

Script path: `~/.hermes/skills/maps/scripts/maps_client.py`

## Commands

```bash
MAPS=~/.hermes/skills/maps/scripts/maps_client.py
```

### search — Geocode a place name

```bash
python $MAPS search "Eiffel Tower"
python $MAPS search "1600 Pennsylvania Ave, Washington DC"
```

Returns: lat, lon, display name, type, bounding box, importance score.

### reverse — Coordinates to address

```bash
python $MAPS reverse 48.8584 2.2945
```

Returns: full address breakdown (street, city, state, country, postcode).

### nearby — Find places by category

```bash
# By coordinates (from a Telegram location pin, for example)
python $MAPS nearby 48.8584 2.2945 restaurant --limit 10
python $MAPS nearby 40.7128 -74.0060 hospital --radius 2000

# By address / city / zip / landmark — --near auto-geocodes
python $MAPS nearby --near "Times Square, New York" --category cafe
python $MAPS nearby --near "90210" --category pharmacy

# Multiple categories merged into one query
python $MAPS nearby --near "downtown austin" --category restaurant --category bar --limit 10
```

46 categories: restaurant, cafe, bar, hospital, pharmacy, hotel, guest_house,
camp_site, supermarket, atm, gas_station, parking, museum, park, school,
university, bank, police, fire_station, library, airport, train_station,
bus_stop, church, mosque, synagogue, dentist, doctor, cinema, theatre, gym,
swimming_pool, post_office, convenience_store, bakery, bookshop, laundry,
car_wash, car_rental, bicycle_rental, taxi, veterinary, zoo, playground,
stadium, nightclub.

Each result includes: `name`, `address`, `lat`/`lon`, `distance_m`,
`maps_url` (clickable Google Maps link), `directions_url` (Google Maps
directions from the search point), and promoted tags when available —
`cuisine`, `hours` (opening_hours), `phone`, `website`.

### distance — Travel distance and time

```bash
python $MAPS distance "Paris" --to "Lyon"
python $MAPS distance "New York" --to "Boston" --mode driving
python $MAPS distance "Big Ben" --to "Tower Bridge" --mode walking
```

Modes: driving (default), walking, cycling. Returns road distance, duration,
and straight-line distance for comparison.

### directions — Turn-by-turn navigation

```bash
python $MAPS directions "Eiffel Tower" --to "Louvre Museum" --mode walking
python $MAPS directions "JFK Airport" --to "Times Square" --mode driving
```

Returns numbered steps with instruction, distance, duration, road name, and
maneuver type (turn, depart, arrive, etc.).

### timezone — Timezone for coordinates

```bash
python $MAPS timezone 48.8584 2.2945
python $MAPS timezone 35.6762 139.6503
```

Returns timezone name, UTC offset, and current local time.

### area — Bounding box and area for a place

```bash
python $MAPS area "Manhattan, New York"
python $MAPS area "London"
```

Returns bounding box coordinates, width/height in km, and approximate area.
Useful as input for the bbox command.

### bbox — Search within a bounding box

```bash
python $MAPS bbox 40.75 -74.00 40.77 -73.98 restaurant --limit 20
```

Finds POIs within a geographic rectangle. Use `area` first to get the
bounding box coordinates for a named place.

## Working With Telegram Location Pins

When a user sends a location pin, the message contains `latitude:` and
`longitude:` fields. Extract those and pass them straight to `nearby`:

```bash
# User sent a pin at 36.17, -115.14 and asked "find cafes nearby"
python $MAPS nearby 36.17 -115.14 cafe --radius 1500
```

Present results as a numbered list with names, distances, and the
`maps_url` field so the user gets a tap-to-open link in chat. For "open
now?" questions, check the `hours` field; if missing or unclear, verify
with `web_search` since OSM hours are community-maintained and not always
current.

## Workflow Examples

**"Find Italian restaurants near the Colosseum":**
1. `nearby --near "Colosseum Rome" --category restaurant --radius 500`
   — one command, auto-geocoded

**"What's near this location pin they sent?":**
1. Extract lat/lon from the Telegram message
2. `nearby LAT LON cafe --radius 1500`

**"How do I walk from hotel to conference center?":**
1. `directions "Hotel Name" --to "Conference Center" --mode walking`

**"What restaurants are in downtown Seattle?":**
1. `area "Downtown Seattle"` → get bounding box
2. `bbox S W N E restaurant --limit 30`

**"Which of these shows fits my evening?" (outing card):**
1. Find events with `web_search` / venue pages; keep each result's URL.
2. Verify the venue's IANA timezone (a UTC offset alone is insufficient). Use
   `distance A --to B` for travel minutes from each preceding eligible event in
   time order. If you drop a stop, set `travel_from` to the new preceding
   event ID alongside the recalculated `travel_min` (for example, on `film`,
   `"travel_from": "jazz", "travel_min": 130`). Without a matching estimate
   the new leg stays unknown. Supply HTTP(S) sources. A time skipped by a
   clock change stays off the schedule until you correct it.
3. Write a plan JSON (shape: `templates/outing-example.json`, a synthetic sample)
   and run `python "${HERMES_SKILL_DIR}/scripts/outing_plan.py" plan.json`
   (`--pick jazz,film` to try a combination, `--format json` for data).
4. Relay the card as-is: unknown runtimes, "availability not stated by source"
   (never "sold out"), DST/after-midnight dates and conflicts stay visible.
   The schedule is a draft: never send it, buy tickets or call an opened
   ticket link a reservation. Restaurant tables: use `table_availability.py`.

**"Can we get a table for 4 around 7:30?" (read-only availability card):**
1. Use only a location the user gave (pin, address, named place): `search` /
   `nearby` for venue lat/lon, `timezone LAT LON` for the venue zone. Never infer
   the user's location.
2. Venue facts come from OpenStreetMap (documented, public, keyless):
   `opening_hours`, `reservation`, `wheelchair`, `website`. `--osm-lookup` reads
   them live (Nominatim `extratags`, bounded to a box around each venue's lat/lon).
3. Slots: this helper does not query reservation APIs. Instead,
   record only what you read on a provider's public page as `inventory`
   (`source_url`, `observed_at` with offset, `party_size`, `date`, `slots`).
   No page read = no `inventory` key; page read but no slot list = omit `slots`
   (unknown); provider showed no tables = `"slots": []`. Shape:
   `templates/availability-example.json` (synthetic).
4. Use Python 3.11+ with IANA time zones (`tzdata` on Windows):
   `python "${HERMES_SKILL_DIR}/scripts/table_availability.py" req.json`
   (`--format json` for data). Relay the card's words: "availability unknown"
   (nothing checked, no slot list, another party size or date, an observation
   time in the future, or an unsafe source link; open hours are not tables),
   "unavailable" (provider listed no upcoming tables, or closed by hours),
   STALE (older than `freshness_min`, default 15). A requested time already
   past, or one a DST change skips or repeats, is refused: ask for another.
5. Before sharing a link, re-read the provider page, update `observed_at`, then
   `--handoff VENUE_ID`. It hands off only fresh upcoming slots for the same
   party and date (exit 3 otherwise). Links must be plain http(s); credentials,
   `#fragments` and every query parameter except matching party size, date and
   time are removed. Never book, sign in or send identity; opening the link is
   not a reservation.

## Pitfalls

- Nominatim ToS: max 1 req/s (handled automatically by the script)
- `nearby` requires lat/lon OR `--near "<address>"` — one of the two is needed
- OSRM routing coverage is best for Europe and North America
- Overpass API can be slow during peak hours; the script automatically
  falls back between mirrors (overpass-api.de → overpass.kumi.systems)
- `distance` and `directions` use `--to` flag for the destination (not positional)
- If a zip code alone gives ambiguous results globally, include country/state

## Verification

```bash
python ~/.hermes/skills/maps/scripts/maps_client.py search "Statue of Liberty"
# Should return lat ~40.689, lon ~-74.044

python ~/.hermes/skills/maps/scripts/maps_client.py nearby --near "Times Square" --category restaurant --limit 3
# Should return a list of restaurants within ~500m of Times Square
```
