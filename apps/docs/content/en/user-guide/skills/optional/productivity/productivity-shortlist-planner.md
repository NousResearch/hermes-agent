---
title: "Shortlist Planner — Shortlist listings or trips against hard constraints"
sidebar_label: "Shortlist Planner"
description: "Shortlist listings or trips against hard constraints"
---

<!-- This page is auto-generated from the skill's SKILL.md by apps/docs/scripts/generate-skill-docs.py. Edit the source SKILL.md, not this page. -->

# Shortlist Planner

Shortlist listings or trips against hard constraints.

## Skill metadata

| | |
|---|---|
| Source | Optional — install with `hermes skills install official/productivity/shortlist-planner` |
| Path | `optional-skills/productivity/shortlist-planner` |
| Version | `0.1.0` |
| Author | Teknium (teknium1), Hermes Agent |
| License | MIT |
| Platforms | linux, macos, windows |
| Tags | `shopping`, `listings`, `travel`, `itinerary`, `shortlist`, `decisions` |
| Related skills | [`product-price-monitor`](../../bundled/productivity/productivity-product-price-monitor.md), [`maps`](../../bundled/productivity/productivity-maps.md), [`property-listings`](../../optional/productivity/productivity-property-listings.md) |

## Reference: full SKILL.md

:::info
The following is the complete skill definition that Hermes loads when this skill is triggered. This is what the agent sees as instructions when the skill is active.
:::

# Shortlist Planner Skill

Turn a pile of listings or travel offers into a decision the user can check: which candidates meet every hard constraint, which are only missing information, which miss exactly one flexible limit (and by how much), and which are excluded and why. It also drafts questions for a chosen seller and lays selected travel offers out as a dated itinerary that keeps quoted, held and confirmed items apart.

It never contacts anyone, submits an offer or application, books, pays or creates a price watch. Those stay separate choices the user makes.

## When to Use

- "Find me a used e-bike within 25 km under $1,200 with a healthy battery."
- "Which of these apartments fit my budget and commute?" or "compare these listings."
- "Nothing fits our cabin budget: what are the closest options?"
- "Put the flight and hotel I picked into an itinerary / calendar."
- Before `product-price-monitor`: discover and narrow candidates first, then watch an exact item.

Not for: monitoring one known item over time (`product-price-monitor`), or presenting already-chosen properties as cards (`property-listings`).

## Prerequisites

- Python 3.11+ (standard library only; `zoneinfo` needs the `tzdata` package on Windows).
- Listing or offer data the user supplied or that you gathered with `web_search`, `web_extract` or `browser_exec`. The scripts do no network I/O.
- Optional: coordinates for the user's starting point (ask before geocoding a private address; an approximate area is enough).

## How to Run

Write a worksheet JSON with `write_file`, then run the helpers with `terminal` (paths relative to this skill's directory):

```text
python scripts/shortlist.py evaluate worksheet.json            # Markdown report
python scripts/shortlist.py evaluate worksheet.json --format json
python scripts/shortlist.py evaluate worksheet.json --relax budget   # one flexible limit only
python scripts/shortlist.py inquiry worksheet.json <candidate-id>    # draft questions, not sent
python scripts/itinerary.py itinerary.json --ics trip.ics            # dated plan + calendar file
```

Starter files: `templates/listing-worksheet.json`, `templates/travel-worksheet.json`, `templates/itinerary.json`.

## Quick Reference

| Worksheet field | Meaning |
|---|---|
| `constraints[].kind: required` | Non-negotiable. Never relaxed. |
| `constraints[].kind: flexible` | Must hold for an exact match; an alternative may miss exactly one. |
| `constraints[].op` | `<=` `>=` `<` `>` `==` `!=` `in` `not in` |
| `preferences[]` | Ranking only (`weight`); never excludes anything. |
| `origin {lat, lon, label}` | Enables the derived `distance_km` attribute (straight-line). |
| `candidates[].attributes` | Observed facts. Missing or `"unknown"` stays unknown. |
| `candidates[].evidence` | Where a fact came from (photo, report, seller message). |
| `candidates[].fingerprint` | Serial, VIN or image hash; used to spot reposts. Compared exactly apart from case and spacing, so `AB/12` and `AB+12` stay distinct. |

| Report section | Rule |
|---|---|
| Exact matches | Every constraint passes. |
| Needs information | Something is unknown; nothing else fails, or only one flexible limit (its gap is shown beside the missing fact). |
| Alternatives relaxing only X | Misses one flexible constraint X, everything else verified; the gap is quoted. |
| Excluded | A required constraint fails, two flexible ones fail, or it is a repost. |

| Itinerary status | Counted as |
|---|---|
| `confirmed` with `receipt.reference` and `receipt.source` | Confirmed, calendar `STATUS:CONFIRMED`. |
| `confirmed` without receipt evidence | `unverified`; tentative until a receipt is shown. Evidence is a code-shaped reference (one token, or one with a digit) plus its source; blank, placeholder or negative wording (`n/a`, `not received`, `awaiting email`) counts as none. |
| `quoted` / `held` | Tentative and labelled in the calendar title. |
| quote or hold past its expiry | Left out of totals and the calendar until refreshed. |

## Procedure

1. **Separate the constraints.** Ask which limits are non-negotiable (`required`) and which the user would trade (`flexible`); everything else is a preference. Record the user's own numbers. Done when each limit has a unit and a kind.
2. **State the distance assumption.** Straight-line distance from an approximate origin understates real travel. Say so, or record a quoted travel distance as an attribute instead.
3. **Gather candidates without guessing.** Copy only what a listing or seller states into `attributes` and note the source in `evidence`. If battery health, condition or refundability is not stated, leave it out: the report keeps it unknown.
4. **Evaluate.** Run `shortlist.py evaluate` and show the Markdown report. Present exact matches first, then needs-information, then alternatives with their quoted gap, then exclusions with reasons.
5. **Never move the goalposts.** Do not edit the user's budget or radius to make something fit. Use `--relax <id>` to show what relaxing a single flexible limit buys, and let the user decide. Leave any existing price watch file untouched.
6. **Prepare questions for a chosen item.** Run `shortlist.py inquiry`. Show the draft; the user sends it themselves. No offer, deposit, hold or application goes out from this skill.
7. **Itinerary for selected offers.** Record each item's local times with its IANA zone, all-in price and fees, quote or hold expiry, refund deadline, and verification link. Run `itinerary.py` (pass `--now` when re-checking a saved plan). Refresh any expired quote before quoting a total. Mark an item confirmed only when the user shows a receipt or confirmation number. Use `--confirmed-only` for a calendar that must hold bookings alone.
8. **Hand off.** If the user wants to watch a chosen exact item, that is a separate step with `product-price-monitor`.

## Pitfalls

- Treating a missing fact as a pass ("battery probably fine") or as a fail. Unknown is a third state.
- Counting a repost or cross-post twice; give stable sellers and titles, or a `fingerprint`.
- Quietly raising a budget or radius until something fits. Alternatives must name the one relaxed limit and its cost.
- Calling a quote, hold or opened checkout link "booked".
- Putting card numbers, passport numbers or dates of birth in a worksheet; `itinerary.py` refuses such fields.
- Comparing a base fare with an all-in budget; record fees.

## Verification

- [ ] A repost and an out-of-radius listing appear under Excluded with reasons.
- [ ] An unstated attribute shows as unknown, not as a pass or fail.
- [ ] With no exact match, the exact set is empty and each alternative names one relaxed limit and its gap.
- [ ] The inquiry draft asks questions and says it was not sent and makes no offer.
- [ ] An expired quote is left out of totals; an unreceipted "confirmed" item is not a confirmed calendar event.
- [ ] Overnight flights show the arrival day offset and local zones.
