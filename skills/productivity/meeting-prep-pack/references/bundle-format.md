# Evidence bundle format

One JSON object per meeting. `meeting_prep_pack.py` reads it and prints the pack.

```json
{
  "event": {
    "id": "evt-123",
    "title": "Renewal check-in",
    "start": "2026-12-15T14:00:00-08:00",
    "description": "optional",
    "attendees": [
      {"name": "Alex Kim", "email": "alex.kim@acme.example"},
      {"name": "Alex Kim", "email": "akim@globex.example"},
      {"name": "Sam Ortiz"}
    ]
  },
  "sources": [
    {"name": "crm", "searched": true, "records": [
      {"person": {"email": "alex.kim@acme.example"}, "kind": "contact",
       "date": "2026-11-02", "text": "Renewal call; asked for SSO pricing.", "ref": "crm:act-17"},
      {"person": {"crm_id": "C-88"}, "kind": "open_item", "status": "open",
       "date": "2026-11-02", "text": "Send SSO pricing sheet", "ref": "crm:task-4"}
    ]},
    {"name": "mail", "searched": true, "records": [
      {"person": {"email": "akim@globex.example"}, "kind": "contact", "date": "2026-12-01",
       "text": "...", "private": true, "ref": "mail:m-88"}
    ]},
    {"name": "minutes", "searched": false, "records": []}
  ]
}
```

| Field | Meaning |
|---|---|
| `attendees[].email` / `crm_id` | Identity key. Email wins; a `crm_id` is used when there is no email. Neither = identity unresolved. |
| `sources[].searched` | `true` only if you actually queried the source. `false` prints "not checked". |
| `records[].person` | Who the record is about, by `email` or `crm_id`. A name alone attaches to nobody. |
| `records[].kind` | `contact` (a meeting, call or mail exchange), `minutes` (a past meeting the person attended), `open_item` (an unresolved task or question), `note`. |
| `records[].status` | For `open_item`: `done` / `closed` drop it from open items. |
| `records[].private` | `true` = counted as withheld, never printed. |
| `records[].ref` | Source reference printed beside each fact, e.g. `crm:act-17`, `notes:acme.md`. |

Last contact = the newest dated `contact` or `minutes` record for that identity.
