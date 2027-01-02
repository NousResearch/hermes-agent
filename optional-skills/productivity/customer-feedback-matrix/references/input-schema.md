# Input schema

## Records

One row per ticket, call note, survey answer or email. Extra columns are ignored.

| Field | Required | Meaning |
|---|---|---|
| `id` | yes | Record ID in the source system. Later duplicates of an ID are ignored. |
| `source` | no | `ticket`, `call`, `survey`, ... (shown in the matrix). |
| `account_id` | recommended | Stable account key. Falls back to `account_name`. Blank = unattributed. |
| `account_name` | no | Display name. |
| `confidential` | no | `yes`/`true`/`1` marks the account for aliasing in `--shareable`. |
| `contact` | no | Person who raised it. Removed from excerpts for confidential accounts. |
| `date` | recommended | ISO date; the earliest copy of a message becomes the original. |
| `url` | recommended | Link to the source record. |
| `text` | yes | Full message or note text; excerpts must quote it exactly. |
| `forwarded_from` | no | ID of the record this one forwards or re-sends. |

## How copies collapse

1. A `forwarded_from` chain resolves to its first record.
2. Records whose bodies match after removing forward headers (`Fwd:`, `From:`, `Subject:`, ...), `>` quote markers and whitespace collapse into the earliest one when they come from the same account or when one side is unattributed (a forward by staff).
3. Identical text from two different named accounts stays two voices (it may be a shared template; check it).

Collapsed IDs are listed next to the evidence they were merged into, so nothing is hidden.

## Clusters

```json
{
  "proposals": [
    {
      "id": "P1",
      "title": "Okta SSO",
      "route_hint": "identity team",
      "members": [
        {"record": "T-100", "excerpt": "exact quote", "stance": "supports", "urgency": "high", "why": "rollout gated"},
        {"record": "C-9", "excerpt": "exact quote", "stance": "contradicts", "urgency": "normal", "why": "contractor access"}
      ]
    }
  ]
}
```

Proposals are ranked by highest supporting urgency, then distinct supporting accounts, then the most recent evidence.
