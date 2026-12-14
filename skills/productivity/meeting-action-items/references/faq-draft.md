# FAQ draft input

`scripts/faq_draft.py` reads a JSON list of calls:

```json
[
  {
    "id": "c1",
    "title": "Onboarding: Acme",
    "date": "2026-11-03",
    "recording_url": "https://recordings.example/c1",
    "segments": [
      {"speaker": "Dana", "start": "00:04:10", "text": "How long is the free trial?"},
      {"speaker": "Lee", "start": "00:04:15", "text": "The trial is 14 days."}
    ]
  },
  {
    "id": "c3",
    "title": "Notes from a call with no recording",
    "date": "2026-11-25",
    "segments": [
      {"speaker": "Mo", "text": "Can we export our data as a CSV file?"},
      {"speaker": "Lee", "text": "Yes, from Settings > Export."}
    ]
  }
]
```

| Field | Rule |
|---|---|
| `segments[]` | One speaker turn each, in order. |
| `start` | The transcript's own timestamp for that turn. Omit it when the source has none; never estimate one. |
| `recording_url` | Only a recording the user gave you. Omit it otherwise. |
| `date` | ISO date; orders answers so the newest of a conflicting set is marked `latest`. |

Options: `--min-calls N` (default 2) sets how many distinct calls a question needs; `--format json` prints the structured draft.

Answer labels:

| Label | Meaning |
|---|---|
| `answer` | A plain reply from someone other than the asker, within the next 3 turns. |
| `tentative` | The reply hedges ("I think", "probably", "not sure"). Never treated as the answer. |
| `latest` / `superseded?` | Plain replies disagree (different numbers, or yes vs no); newest is `latest`, the rest `superseded?`, and the entry carries `[REVIEW: conflict]`. |
