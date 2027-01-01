---
name: competitor-watch
description: Track material changes in public offers and launches.
version: "1.0.0"
author: Mark (unsupportedpastels), Hermes Agent
license: MIT
platforms: [linux, macos, windows]
metadata:
  hermes:
    tags: [competitors, monitoring, baselines, citations]
    category: research
    related_skills: []
---

# Competitor Watch

## When to Use

Use for named competitors, product launches, pricing or positioning. Compare supplied
snapshots directly when asked. For an existing watchlist, use `session_search` to find
dated observations for the same market.

Start with one company or a pricing link. Use `clarify` to offer “Prices” or
“New features” if the focus is unclear. Show one real dated comparison or first
snapshot in chat now. Add more companies only as the reader needs them.

## Procedure

1. Identify the target, official domain, market, product and materiality threshold. Ask
   what warrants an interruption. Avoid sending private strategy or customer information
   in public queries.
2. Use `web_search` to locate an official page and `web_extract` to inspect it. Capture
   URL, observation date, plan, audience, currency, billing period, minimum seats and
   any relevant limit. For pasted captures use their labels and dates.
3. On a first look, present a baseline, not a change. Use `memory` to retain the
   watchlist, alert rules and a compact dated snapshot of each watched offer.
4. On later checks, line up equivalent terms. Compare the actual price and entitlement
   rather than the position of a card or the headline on a page. Separate announced,
   preview and generally available features.
5. For a material change, show **before → after**, with dates and sources on both sides.
   Explain who is affected and label any business implication as analysis. Preserve the
   old evidence in the comparison before updating the baseline.

With permission, save dated Markdown snapshots by market and plan in the agreed
workspace. Link the previous snapshot in each update. Keep private strategy out of
any alert and share on Slack only with approval of the channel and scope.

## What merits an alert

Put the exact products, public pages, comparable units and thresholds in the routine.
For example, a lower annual rate is not evidence of a monthly price cut. If a page is
inaccessible, keep the last verified observation. Flag a new loss of coverage separately
from a change to the offer, without repeating it on each check.

## Optional routine

Offer the paused weekly check on Monday mornings or a day the reader chooses.
Confirm the cadence, time zone and destination one choice at a time. Once the user
opts in, use `cronjob_manage` to find and update the matching routine, creating one
only if needed. Enable it and verify the saved schedule, destination and state.
Include the approved watchlist, snapshot path, market, units and alert threshold.
Never send the user to Settings or ask them to edit a routine. If scheduling is
unavailable, explain the gap. Don’t delay the first result in chat.

In a routine, use only the offers named in its prompt or in memory. If there are
none, ask which competitor or pricing page to follow and stop. Never pick one
yourself, search the disk or look for logins or credentials.

Check for later updates before using the starting point. If nothing meaningful
changed or came due, return exactly `[SILENT]`. Never use that response to a direct
question or when no offer is set up.

## Pitfalls

- A redirected page, a missing listing or a new layout does not prove discontinuation. A
  job posting does not prove a hire.
- Don't bypass logins, infer past prices from a current offer or silently convert
  currencies.

## Verification

Check both sides of each reported change against dated sources. Make sure the alert
meets the user's threshold and does not repeat a previously reported change.

## Credit

Original workflow by Mark (unsupportedpastels) and Hermes Agent. MIT.
