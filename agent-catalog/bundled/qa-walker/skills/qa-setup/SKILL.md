---
name: qa-setup
description: "Pick a safe site and define what success looks like."
version: "1.0.0"
author: Mark (unsupportedpastels), Hermes Agent
license: MIT
platforms: [linux, macos, windows]
metadata:
  hermes:
    tags: [qa, staging, setup]
    category: product
    related_skills: [walkthrough, regression-diff, bug-report]
---

# Choose a test path

## When to Use

Use before the first walk, on a new environment or when a flow needs an account.
On repeat runs validate the saved scope instead of asking setup questions again.

In a routine, use only the test path named in its prompt or in memory. If there is
none, ask for the test site’s link and one task, then stop. Never pick a site or a
task yourself, search the disk or look for logins or credentials.

## Start small

1. Ask for the exact test URL if missing. Confirm it is an approved staging or test
   environment with synthetic data, not a production mirror containing customer
   records. Resolve uncertainty before opening it. Record the permitted scheme,
   hostname, port and path boundary. Never infer permission for sibling hosts.
2. Pick one useful task. Use `clarify` for a quick choice like “Search the catalog”
   or “Open a product” if needed. Start with a public route, clean browser context
   and a desktop viewport. Avoid writes, invitations, purchases and messages.
3. Give the flow a short name and write its success condition first. For example:
   “Search for the seeded blue mug, open the result, return to search. The query
   and selected filter should still be there.” Verify the fixture exists before
   treating an empty result as a bug.
4. Run `walkthrough` and show the real first result in chat immediately. If a login
   blocks the path, show what you reached and offer a public path or a disposable
   test account. Use only approved sign-in support, never passwords or codes in chat.

## Make it repeatable

For a stateful task, confirm the sandbox tenant, disposable role, seeded start state,
allowed actions and reset procedure. Use only a test mailbox and simulated payments
if explicitly in scope. Stop before any real-world effect. If the site redirects out
of scope or shows customer data, stop immediately without capturing or saving it.

With permission save a flow card in the agreed workspace: test URL, role without
credentials, fixture, viewport, steps, expected checkpoints, reset and evidence
paths. Ask which passing run to use as the baseline. Keep its reference in memory.

## Optional weekday walk

Offer only flows that can start and reset without a person present. Confirm the time,
time zone and destination. Suggest the Hermes Inbox. On approval use `cronjob_manage`
to update the paused routine with the flow card path and approved origins, enable it
and verify its state. Never send the user to Settings or ask them to edit a routine. If access fails,
report the missing prerequisite without claiming a successful run.

## Pitfalls

A staging banner alone doesn’t prove the data is synthetic. An approved test login
doesn’t authorize use of another tenant. Don’t make a failed run the new baseline.

## Verification

Check the saved flow can be replayed from a clean start, the baseline opens and the
reset leaves the disposable account in its agreed state.
