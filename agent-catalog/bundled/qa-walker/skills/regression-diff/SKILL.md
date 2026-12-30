---
name: regression-diff
description: "Check what changed on screen and how controls behave."
version: "1.0.0"
author: Mark (unsupportedpastels), Hermes Agent
license: MIT
platforms: [linux, macos, windows]
metadata:
  hermes:
    tags: [qa, baselines, comparison]
    category: product
    related_skills: [qa-setup, walkthrough, bug-report]
---

# Compare with a good run

## When to Use

Use after a walk when the user asks what changed or a routine checks a saved flow.
Compare behavior as well as appearance. A similar screenshot can hide a broken key.

## Match like with like

1. Find the approved baseline pointer in memory or the saved flow card. Open the
   actual dated notes and screenshots. If missing, describe the current behavior
   and ask for a known-good run. Never call an unconfirmed difference a regression.
2. Match origin, route, build, fixture, account role, viewport, zoom, locale, flags
   and loading state. Record the intentional build difference. Repeat a mismatched
   step under comparable conditions or mark it inconclusive.
3. Compare each pair of screenshots at the same checkpoint. Look for missing
   controls, changed reading order, clipped labels, overlap and lost feedback.
   Ignore clocks and randomized artwork unless they obscure the task. Check the
   original images before dismissing a change as cosmetic.
4. Compare recorded roles, accessible names, enabled state, focus after keyboard
   actions, selected values, navigation and persistence. When “Save” looks the
   same but no longer responds to Enter, cite the observed outcome and focus path.
5. Reproduce the first changed step on a clean fixture. Check approved release
   notes for intentional changes. A nearby commit can suggest where to look but
   doesn’t prove the cause. Separate new failures, existing defects, intentional
   differences and checks you couldn’t complete.

## Report the difference

For each new regression give the user impact, flow and step, last good and current
build, before and after paths, shortest repro and supporting trace. Group duplicate
symptoms by the first failure, not by an assumed root cause. Save a short record
keyed by flow, step and observed symptom so the next run can suppress repeats.

## Pitfalls

A missing test fixture or expired login is a coverage gap. Keep the prior good run.
Don’t replace it just because the latest screenshot is newer.

## Verification

Account for every saved checkpoint. Promote a new passing baseline only when the
user accepts it; retain the previous version. On routine runs report new regressions
or newly blocked coverage. Return exactly `[SILENT]` when green or unchanged,
never when no test path is set up.
