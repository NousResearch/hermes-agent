---
title: Local pricing overrides
description: Optional user-local JSON for display currency and per-model rate overrides; canonical accounting stays USD.
sidebar_position: 46
---

# Local pricing overrides

Hermes estimates per-turn token cost in **canonical USD** (`amount_usd` in ledgers and aggregates). You can optionally drop a **user-local** JSON file to:

- Show costs in your **display currency** (symbol and converted amounts at render time only).
- **Override** per-model rates (absolute list prices or a uniform discount on the normal lookup chain).

The file is **never shipped with the repo** — copy from [`pricing_local.example.json`](./pricing_local.example.json), place it at `~/.hermes/pricing_local.json` (or set `HERMES_PRICING_LOCAL_FILE` to another path), and keep private rates out of git.

## Schema

| Field | Meaning |
|-------|---------|
| `display_currency` | ISO 4217 code for labels (`CNY`, `EUR`, …). Omit or `USD` for default `$` labels. |
| `usd_to_local` | Decimal string FX: multiply canonical USD by this rate when rendering labels; divide non-USD override rates by this to store USD internally. |
| `overrides` | List of per-model entries (see below). |

Each override object requires `provider` and `model` (matched case-insensitively against the billing route). Use **either**:

1. **`discount`** — decimal-string multiplier (e.g. `"0.85"`) applied to every rate field the bundled/API lookup would return (including cache and context-tier fields). Source becomes `custom_contract`.
2. **Absolute rates** — `input_per_million`, `output_per_million`, `cache_read_per_million`, `cache_write_per_million`, optional `request_cost`, `source_url`, `pricing_version`, and optional `currency` (default `USD`). Non-USD values convert to canonical USD via `usd_to_local`. Source becomes `user_override`.

## Precedence

1. **Subscription-included** routes (`openai-codex`, etc.) stay at zero — overrides never apply there.
2. Otherwise the normal chain runs (official snapshot → endpoint `/models` → models.dev).
3. A matching user override **replaces or discounts** that result and wins over live API data.

## Display

`format_cost_label` converts `amount_usd` to `display_currency` when configured. Accounting and aggregation remain USD. Sub-cent honesty rules apply to the **converted** amount (4 dp when below one cent in display currency).

## Missing or bad files

- **Missing file** — identical behavior to stock Hermes (no overrides, USD labels).
- **Malformed file** — one warning in logs; file ignored for the process lifetime (gateway keeps running).

See also: [environment variables](../../reference/environment-variables.md) (`HERMES_PRICING_LOCAL_FILE`).