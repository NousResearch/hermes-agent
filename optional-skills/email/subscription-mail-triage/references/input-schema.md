# Input schema

All inputs are local files the user approved. CSV, JSON (a list, or `{"rows": [...]}`) and JSON Lines are accepted. Unknown columns are ignored.

## Mail metadata (`--mail`, repeatable)

Headers only; message bodies are not needed. Use one mailbox per sender, such as
`news@shop.example` or `Shop <news@shop.example>`. Bare domains and ambiguous
sender lists stay unverified. The report derives source rows from the input
file, ignoring any `_source` field. With multiple mail files, `mail-1-`,
`mail-2-`, etc. identify the files in command-line order. IDs other than letters, digits, hyphens and
underscores use the row reference instead. Unmatched `--decide` targets stop
the preview so a misspelling cannot lose a choice.

| Field | Required | Notes |
|---|---|---|
| `id` | yes | Message ID from the export |
| `from` | yes | Sender address; matched on the exact approved domain, not sibling domains |
| `display_name` | no | Used only to warn when an unknown domain claims a known merchant |
| `subject` | yes | Used to tell receipts from promotions when `kind` is absent |
| `date` | no | |
| `link` | no | Mail client permalink for the message; shown as the source for known senders only |
| `list_unsubscribe` | no | `yes` when the List-Unsubscribe header is present. The URL itself is not needed |
| `kind` | no | `receipt` or `promotion` when the mail client already labels it; overrides the subject check |
| `bulk` | no | `yes` for bulk/precedence headers without other signals |
| `link_count` | no | Number of links in the message, reported for unknown senders and never opened |

## Subscription export (`--subscriptions`)

| Field | Required | Notes |
|---|---|---|
| `merchant` | yes | Merchant name as it should appear in the review |
| `domains` | no | Confirmed sending domains, separated by `;` (or use `--aliases`) |
| `amount`, `currency`, `cadence`, `next_charge` | no | Shown as-is |
| `status` | no | `active` (default), `cancelled`, `paused` |
| `flags` | no | Any of `price_increase`, `duplicate`, `overlap`, `unused`, `trial_ending`, separated by `;` |

A Ghost Subscriptions cancellation-pack CSV maps directly: copy its merchant, amount, currency, cadence and next charge columns, and add `flags` from its audit findings.

## Aliases (`--aliases`)

JSON object of `{"sender domain": "Merchant"}`. A sender listed here with no paid plan is a known newsletter sender, so its promotions can be recommended for `unsubscribe`.
