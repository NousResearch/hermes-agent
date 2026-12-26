---
title: "Shopping Shortlist — Keep a shopping shortlist that a new chat can reopen"
sidebar_label: "Shopping Shortlist"
description: "Keep a shopping shortlist that a new chat can reopen"
---

<!-- This page is auto-generated from the skill's SKILL.md by apps/docs/scripts/generate-skill-docs.py. Edit the source SKILL.md, not this page. -->

# Shopping Shortlist

Keep a shopping shortlist that a new chat can reopen.

## Skill metadata

| | |
|---|---|
| Source | Optional — install with `hermes skills install official/productivity/shopping-shortlist` |
| Path | `optional-skills/productivity/shopping-shortlist` |
| Version | `1.0.0` |
| Author | Hermes Agent |
| License | MIT |
| Platforms | linux, macos, windows |
| Tags | `shopping`, `shortlist`, `compare`, `products`, `prices`, `variants` |
| Related skills | [`shop`](../../optional/productivity/productivity-shop.md), [`product-price-monitor`](../../bundled/productivity/productivity-product-price-monitor.md) |

## Reference: full SKILL.md

:::info
The following is the complete skill definition that Hermes loads when this skill is triggered. This is what the agent sees as instructions when the skill is active.
:::

# Shopping Shortlist Skill

Saves the products a person is considering, one exact variant at one seller per record, with the
observed all-in price, when it was seen, their own reasons, trade-offs and notes. The records live in
the active profile's home, so a later chat can reopen selected items as a local comparison draft.
The helper is off until the user opts in, never merges two variants, never contacts a store, and never
creates a price watch, alert or purchase.

## When to Use

- The user is weighing products ("keep these two in mind", "add this to my shortlist", "what was I
  looking at last week?") and wants the reasons kept, not just links
- They come back in a new chat and want to compare what they saved
- Do NOT use it to track prices on a schedule: a watch (for example the PriceBell plugin's
  `pricebell_track_product`) is a separate step the user must ask for or approve

## Prerequisites

- Python 3 (stdlib only). No network access, no credentials.
- The user's explicit yes before the first `enable`: it creates
  `$HERMES_HOME/shopping-shortlist/shortlist.json` (owner-only permissions) in this profile only.

## How to Run

```
S="${HERMES_SKILL_DIR}/scripts/shortlist.py"
python "$S" status                                   # on or off, and where it stores
python "$S" enable                                   # only after the user opts in
python "$S" add --product "Trail Runner 4" --variant "Men's US 10, wide, black" --seller "Shop A" \
  --price 129.99 --shipping 0 --tax 10.40 --currency USD --observed-at 2027-03-01T15:00:00Z \
  --why "Wide toe box for long runs" --pro "free returns" --con "heavier than v3" --url https://shop-a.example/p/123
python "$S" list                                     # IDs, all-in prices, STALE flags
python "$S" reprice s1 --price 119.99 --shipping 0 --tax 9.60 --currency USD   # newer price; reasons kept
python "$S" note s2 "Sister says size runs small"
python "$S" compare s1 s2                            # Markdown draft on stdout
python "$S" compare s1 s2 --out ~/shortlist.html     # static HTML file, no scripts or remote assets
python "$S" remove s2 ;  python "$S" forget --yes    # delete one item ; delete everything
```

## Quick Reference

| Field | Meaning |
|---|---|
| `--product`, `--variant`, `--seller` | One record = one exact variant (size, colour, capacity) at one seller. The same triple again is refused (exit 5): use `reprice` or `note` |
| `--price`, `--shipping`, `--tax`, `--currency` | Required for every quote; enter zero only if confirmed. The all-in price adds price, shipping and tax |
| `--observed-at` | When the price was seen (default now). Older than `--stale-days` (default 3) is marked STALE |
| `--why` | The person's reason, in their words. Kept verbatim; nothing rewrites it |
| `--pro`, `--con` | Repeatable; cons are shown as trade-offs |
| `--url` | Query string and fragment are dropped before saving |

Exit codes: 0 ok, 2 bad input, 3 shortlist is off, 4 unknown ID, 5 duplicate exact variant at that seller.

## Procedure

1. Run `status`. If it is off, ask whether to keep a local shortlist in this profile; run `enable`
   only on a yes. Without one, answer in chat and save nothing.
2. For each item, confirm the exact variant and seller, read the price, shipping and tax from the page,
   and ask for the reason it is being considered. Save it with `add`, one variant per call. Two sizes or
   two sellers are two records.
3. In a later chat, run `list`, let the user pick IDs, and run `compare <ids>`. Report STALE rows first
   and offer to re-check those prices; record a new price with `reprice` (the original reason stays).
4. Choose IDs or `--all`, never both. `--as-of` uses the most recent quote at or before that time;
   earlier quotes appear in the draft and in `observations` in JSON. A missing eligible quote stops
   the comparison. Check the date or select different IDs. `--out` creates a new file only, with
   owner-only permissions on POSIX. Review notes before sharing. Nothing is sent.
5. If the user wants alerts, offer a price watch as a separate step through the tool that provides it,
   and create it only after they approve that tool's cost and scope.

## Pitfalls

- Never store card numbers, account passwords, order numbers, addresses or login links. Notes are for
  the person's reasoning.
- A STALE price is history, not a current offer. Do not call it the price without re-checking.
- "Lowest fresh all-in price" ignores STALE rows and is omitted when fresh prices use different
  currencies; do not convert currencies yourself and present the result as a quote.
- The store is per profile. A different profile (`hermes -p other`) has its own, possibly off, shortlist.

## Verification

- `python "$S" compare <ids> --json` and check `stale`, `all_in` and `rationale` match what you report.
- The draft ends with "Draft only: not sent to anyone. No price watch, alert or purchase was started".
