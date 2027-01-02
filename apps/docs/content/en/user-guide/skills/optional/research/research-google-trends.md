---
title: "Google Trends — Use when asked what's trending or to compare search terms"
sidebar_label: "Google Trends"
description: "Use when asked what's trending or to compare search terms"
---

<!-- This page is auto-generated from the skill's SKILL.md by apps/docs/scripts/generate-skill-docs.py. Edit the source SKILL.md, not this page. -->

# Google Trends

Use when asked what's trending or to compare search terms.

## Skill metadata

| | |
|---|---|
| Source | Optional — install with `hermes skills install official/research/google-trends` |
| Path | `optional-skills/research/google-trends` |
| Version | `1.0.0` |
| Author | Hermes Agent (wraps meka-im/google-trends-for-agent, MIT) |
| License | MIT |
| Platforms | linux, macos, windows |
| Tags | `google-trends`, `search-interest`, `trends`, `research`, `market-research`, `keywords`, `seo` |
| Related skills | [`blogwatcher`](../../optional/research/research-blogwatcher.md), [`domain-intel`](../../optional/research/research-domain-intel.md) |

## Reference: full SKILL.md

:::info
The following is the complete skill definition that Hermes loads when this skill is triggered. This is what the agent sees as instructions when the skill is active.
:::

# Google Trends search interest

Answer "is X trending?", "X vs Y over the last 3 months", "what is the US
searching right now" and "roughly how many searches/day does X get" from
Google Trends, with no API key, through the `gtfa` CLI from
[google-trends-for-agent](https://github.com/meka-im/google-trends-for-agent)
(MIT). `gtfa` returns a stable JSON envelope with a one-line `summary`,
explicit error codes, and an estimated daily search volume calibrated against
public Google Ads anchor terms.

## When to Use

- Momentum or interest check for a term, product, person or topic.
- Comparing 2-5 terms over a window ("electric bike vs e-scooter, US, 3 months").
- Today's trending searches in a country.
- Rough absolute demand (searches/day) for keyword or market sizing.

Not for exact traffic numbers (the volume is an estimate), bulk keyword
scraping, or SLA monitoring: it calls Google's unofficial public Trends web
endpoints, which can change or rate-limit without notice.

## Prerequisites

Node.js 20+ (`node --version`). No key, no account. Run it pinned through
`npx` so nothing is installed globally. Write the full `npx` command every time:
a shell variable or alias set in one `terminal` call is gone in the next.

```sh
npx -y -p google-trends-for-agent@0.2.44 gtfa doctor --json   # checks Node, Trends reachability, proxy
```

The first `npx` run downloads the package (~10 s); later runs are cached.

## Commands

Always pass `--json` and `--geo` (ISO country like `US`, `GB`, `JP`; omit
`--geo` only for worldwide), and ALWAYS pipe through the `jq` filter shown:
the raw envelope carries every hourly point (tens of KB) and floods the
context. No `jq`? Use `python3 -c` to print the same keys.

Start each call with `set -o pipefail;` so a failed query is not hidden by `jq`
(see the exit codes under Pitfalls).

```sh
# Compare 2-5 terms (relative 0-100 within the query)
npx -y -p google-trends-for-agent@0.2.44 gtfa compare "electric bike" "e-scooter" --geo US --time "today 3-m" --json | jq -r .summary
# Same, plus estimated searches/day per term
npx -y -p google-trends-for-agent@0.2.44 gtfa compare "electric bike" "e-scooter" --geo US --time "today 3-m" --calibrate --json \
  | jq -c '{summary}, (.batchVolume.series[] | {keyword, avg: .traffic.average, unit: .traffic.unit})'
# Estimated searches/day for one term (last 7 days)
npx -y -p google-trends-for-agent@0.2.44 gtfa snapshot "hermes agent" --geo US --json | jq -c '{summary, traffic, anchor}'
# Momentum + popular/rising related queries for one term
npx -y -p google-trends-for-agent@0.2.44 gtfa ask "nano banana 3" --geo US --json | jq -c '{summary, tables}'
# Trending searches right now
npx -y -p google-trends-for-agent@0.2.44 gtfa now --geo US --hours 24 --json | jq -c '.byGeo[0].items[:10] | map({rank, title, trafficLabel})'
```

`--hours` takes 4, 24, 48 or 168. Time ranges (`--time`, default `now 7-d`):
`now 1-d`, `now 7-d`, `today 1-m`, `today 3-m`, `today 12-m`, `today 5-y`, or
`--start YYYY-MM-DD --end YYYY-MM-DD`.

## Procedure

1. Pick the row from the table; quote multi-word terms. Independent asks
   (a comparison and a trending list) can run in one `terminal` call joined
   with `;`.
2. Read `summary` first; open other keys only when the answer needs them.
3. Report numbers with their meaning: `compare`/`ask` values are RELATIVE
   (100 = the peak within that query, not a count); `snapshot` and
   `compare --calibrate` give `searches/day` ESTIMATES (say "about", keep the
   anchor term and tolerance the envelope reports).
4. Name the geo and time window in the answer; Trends numbers mean nothing
   without them.

## Pitfalls

- Exit codes: `0` ok, `1` upstream failure, `2` partial, `3` blocked or rate
  limited (HTTP 429), `4` invalid input. On `3`, wait a minute and retry once;
  set `HTTPS_PROXY` if the user has their own proxy. Do not switch to the
  tool's `--egress actor-public` / `actor-own` modes unless the user asks:
  they run queries on the user's Apify account (paid beyond the free tier).
- A term too small to register gets `avg: null` / `latest 0` under
  `--calibrate`: report it as "below Trends' threshold", not zero searches.
- Ambiguous terms mix meanings ("python" is also a snake). Say so,
  or compare a more specific term ("python programming").
- `snapshot --svg` embeds the whole SVG chart in the JSON and writes a copy
  under `./.gtfa/charts/` in the current directory: use it only when the user
  wants a chart, and run from a scratch directory.
- `snapshot` / `ask --validate` fetch the public anchor baseline file from
  meka.im, and every run checks GitHub for a newer release; no query data is
  sent there, but an offline machine gets anchor-less (relative-only) output.
- Unofficial: not affiliated with Google, and heavy automated use may conflict
  with Google's terms. Keep it to interactive, a-few-queries use.

## Verification

`npx -y -p google-trends-for-agent@0.2.44 gtfa compare coffee tea --geo US --json | jq -r .summary` prints one line like
`coffee vs tea (US·...): coffee latest NN/peak NN, tea latest NN/peak NN` and
exits 0.
