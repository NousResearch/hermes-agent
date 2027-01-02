# Watchlist Brief (entities you monitor)

Produce a brief about a fixed list of companies, products or people the user monitors (competitors, vendors, portfolio companies), grouped by entity rather than by action. Load this reference when the user asks "what changed with the companies I watch", wants a recurring competitor or market brief, or keeps a list of names to track. `daily-brief.md` owns the Gmail + Calendar morning brief; this reference owns entity monitoring. Exporting to a Google Sheet is optional.

## Procedure

### 1. Agree the watchlist

Write the entities to a JSON file the user can edit, one object per entity with a canonical `name`, the `aliases` outlets use, and the `domains` the entity owns:

```json
{"entities": [{"name": "Acme Robotics", "aliases": ["Acme", "ACME Corp"], "domains": ["acme.example"]}]}
```

Done when every name the user gave has one canonical entry and no alias belongs to two entities.

### 2. Gather sources

Search and read sources for each entity (web search, the user's mail, feeds the user named). Record one JSON object per source:

| Field | Meaning |
|---|---|
| `entity` | The name as the source wrote it (matched against aliases; a source on an entity's own domain matches by domain). |
| `title`, `url` | The source's headline and link. |
| `event_date` | When the event happened, as `YYYY-MM-DD`, taken from the source itself. `null` when the source states no date: never substitute today. |
| `retrieved_at` | The day you read it. |
| `kind` | `launch`, `pricing`, `funding`, `hire`, `partnership`, `news`, ... Use the same word for the same kind of event across sources. |
| `promotional` | `true` or a short reason when the source is the entity's own marketing, sponsored, or an affiliate page. Leave it out when unsure; the script also flags tracking links and pricing/sponsored pages. |

Done when each source has an `event_date` read from the source or an explicit `null`.

### 3. Render the brief

```bash
WBRIEF="python ${HERMES_HOME:-$HOME/.hermes}/skills/productivity/google-workspace/scripts/watchlist_brief.py"
$WBRIEF --watchlist watchlist.json --findings findings.json --state watchlist-state.json
```

The output groups events under each entity:

- Sources reporting the same entity, kind and event date become **one event listing every citation**, so two outlets covering one launch are one launch.
- An undated source shows as `date unknown (retrieved <day>)` and is marked `undated`, never `new`: an undated pricing page is not a launch that happened today.
- With `--state`, events are marked `new`, `updated` (more sources since the last brief) or `unchanged`, and the state file is updated for the next run. Keep the state file next to the watchlist.
- `Possibly promotional:` lists why a source may be marketing. It is a flag for the reader, not a filter.
- Sources matching no entity are listed under **Not on the watchlist** instead of being forced into one.

Done when every event in the brief traces to at least one cited URL and every date shown is an event date or labelled unknown.

### 4. Optional: export to a Sheet

Only when the user asks. Add `--sheet-rows rows.json`, then append the rows (header first) with the main skill's Sheets command:

```bash
$GAPI sheets append SHEET_ID "Watchlist!A:H" --values "$(cat rows.json)"
```

Read the range back to confirm the rows landed.

## Pitfalls

- Dating an undated page with the retrieval date. The retrieval date is shown separately and never becomes the event date.
- Counting one event twice because two outlets used different headlines. Use the same `kind` and the event date the sources report.
- Treating a vendor's own announcement or a tracking-link article as independent confirmation.
- Mutating anything (Sheets, mail) when the user only asked for a brief.

## Verification

- [ ] Each entity section lists only sources that match its aliases or domains.
- [ ] Multi-source events show every citation; no event appears twice.
- [ ] No undated source is labelled `new` or shown with today's date as its event date.
- [ ] The state file was updated, or the brief says it was a first run.
