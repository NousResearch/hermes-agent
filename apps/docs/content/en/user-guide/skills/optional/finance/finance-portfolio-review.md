---
title: "Portfolio Review — Offline portfolio review: workbook and deck, one snapshot"
sidebar_label: "Portfolio Review"
description: "Offline portfolio review: workbook and deck, one snapshot"
---

<!-- This page is auto-generated from the skill's SKILL.md by apps/docs/scripts/generate-skill-docs.py. Edit the source SKILL.md, not this page. -->

# Portfolio Review

Offline portfolio review: workbook and deck, one snapshot.

## Skill metadata

| | |
|---|---|
| Source | Optional — install with `hermes skills install official/finance/portfolio-review` |
| Path | `optional-skills/finance/portfolio-review` |
| Version | `1.0.0` |
| Author | Hermes Agent |
| License | MIT |
| Platforms | linux, macos, windows |
| Tags | `finance`, `portfolio`, `allocation`, `excel`, `powerpoint`, `offline`, `privacy` |
| Related skills | [`microsoft-office`](../../bundled/productivity/productivity-microsoft-office.md), [`excel-author`](../../optional/finance/finance-excel-author.md), [`pptx-author`](../../optional/finance/finance-pptx-author.md), [`stocks`](../../optional/finance/finance-stocks.md) |

## Reference: full SKILL.md

:::info
The following is the complete skill definition that Hermes loads when this skill is triggered. This is what the agent sees as instructions when the skill is active.
:::

# Portfolio Review Packet

Check holdings against the user's own allocation policy using prices they
already downloaded, then produce a workbook and a deck that both come from one
private snapshot. Everything runs on this machine: the helper opens no network
connection, gives no recommendations and places no trades.

## When to Use

- "Check my holdings against my target allocation and update the review deck."
- A quarterly or monthly allocation review from a brokerage export.
- Holdings or prices that came from the Hermes Finance plugin
  (`finance_holdings`) or another export: save them as CSV first; this skill
  only reads local files.

Not for: fetching live prices (that would send tickers off the machine; the
`stocks` skill does it only when the user asks), trade or rebalance advice,
or valuation models (`dcf-model`, `comps-analysis`).

## Inputs (all user-supplied, all local)

| File | Columns / keys |
| --- | --- |
| holdings CSV | `account,symbol,quantity` |
| prices CSV | `symbol,price,as_of` (YYYY-MM-DD; the newest row per symbol wins) |
| policy JSON | `snapshot_date`, `max_price_age_days`, `band` (e.g. `"0.05"` = ±5 pp), `targets` (asset class → weight, sums to 1), `securities` (symbol → asset class), `approved_hosts` (hostnames allowed to hold the data) |

A synthetic example of all three is in `templates/`; replace
`REPLACE-WITH-YOUR-HOSTNAME` with the output of `hostname` before using it.

## Procedure

1. Ask for the three files and the snapshot date. Never fill a missing price or
   asset class from the web; a gap is reported, not guessed.
2. Get the documents interpreter (never `pip install` into Hermes):
   `PY="$(hermes pm environment documents --extra documents)"`.
3. Build:

   ```bash
   "$PY" -I scripts/portfolio_packet.py build \
     --holdings holdings.csv --prices prices.csv --policy policy.json \
     --out-dir ./portfolio-review-2026-12
   ```

   It writes `snapshot.json`, `review.xlsx` and `review.pptx`, then reopens
   both documents and reconciles them. JSON on stdout carries the totals, the
   allocation deviations and every excluded holding.
4. Report to the user: included value, **excluded value and the price date of
   each excluded holding** with its reason, and the asset classes outside the
   band. Quote the `snapshot_id` and date so both files can be traced to it.
5. After any manual edit to the workbook or deck, re-run
   `"$PY" -I scripts/portfolio_packet.py verify --out-dir <dir>`; a non-zero
   exit lists every number that no longer matches the snapshot.

## Rules the helper enforces

- **Stale prices** (older than `max_price_age_days` before the snapshot date),
  prices dated after the snapshot, **unidentified symbols** (no asset class in
  the policy) and unpriced holdings are excluded from the allocation. Each one
  is listed with its value at the last price, that price's date and the
  reason, on the deck's Excluded slide and the workbook's Excluded sheet.
- Weights use only included holdings; `gross = included + excluded` is checked.
- Every sheet and slide carries `Snapshot <id> as of <date>`; `verify` checks
  the deck table, the deck chart points, the workbook Allocation rows and both
  excluded totals against `snapshot.json`.
- Same inputs give byte-identical files (fixed document and zip timestamps).
- **Private data stays on the approved host:** exit 3 and nothing written when
  this hostname is not in `approved_hosts`, or the output folder is on a
  network filesystem or inside a cloud-synced folder (Dropbox, OneDrive,
  iCloud, Google Drive, Box, MEGA). Do not work around it by copying the
  inputs elsewhere or escalating to a cloud tool; tell the user why it stopped.

## Exit codes

`0` reconciled · `1` workbook/deck disagree with the snapshot · `2` bad input or
missing openpyxl/python-pptx · `3` stopped: host or output folder not approved.

## Verification

- `verify` exits 0 and prints `"reconciled": true`.
- Render the deck when LibreOffice exists
  (`soffice --headless --convert-to pdf review.pptx`) and look at the
  Allocation and Excluded slides.
