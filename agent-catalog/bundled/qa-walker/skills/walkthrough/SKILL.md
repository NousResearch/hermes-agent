---
name: walkthrough
description: "Try the steps in a browser and capture what happens."
version: "1.0.0"
author: Mark (unsupportedpastels), Hermes Agent
license: MIT
platforms: [linux, macos, windows]
metadata:
  hermes:
    tags: [qa, browser, evidence]
    category: product
    related_skills: [qa-setup, regression-diff, bug-report]
---

# Walk through a task

## When to Use

Use for a hands-on browser check of an approved test flow. Start with the flow card
or confirm the test origin, synthetic data and allowed actions with `qa-setup`.

## Walk the path

1. Use `browser_exec` in a clean test session. Before navigation, start browser
   console and network logging if available. Record the build label, browser,
   viewport, locale, role, fixture and start time. Confirm the origin after each
   navigation. Stop on unexpected hosts, personal accounts or customer data.
2. Wait for the starting control to appear and become usable. Check the visible
   label, role, focus and disabled state. Capture the initial screenshot and note
   its actual path. Inspect it for private content before keeping or sharing it.
3. Follow the visible path with real clicks, typing and keyboard actions. Don’t
   invoke application handlers or change the DOM to make the flow pass. After each
   step wait for the expected state or a bounded timeout. Re-read controls after
   rerenders. Capture the first unexpected state **before** retrying.
4. Check the outcome beyond the toast. For a filter, compare result names and the
   selected option after Back. For an approved disposable edit, reload and check
   the value before restoring it. Test validation with an empty field only where
   the flow permits it. Record what happens to focus and the typed value.
5. Match console exceptions and failed requests to the action time. Keep only a
   sanitized error line, relevant stack frame, method, route without query or IDs,
   status and timing. Omit headers, payloads and tokens. If logs are unavailable,
   say “not captured” rather than “no errors.”

## Save a record

Keep a row per step: **action | expected | observed | screenshot path | trace**.
Save clean screenshots and notes under a new run directory in the user’s workspace.
Include the final state even on a pass. Use actual saved paths, not planned names.
If the browser workspace is temporary, flag that before promising a lasting baseline.

## Pitfalls

A background analytics error doesn’t prove the form failed. A spinner at capture
time isn’t a timeout. Don’t click Submit twice to test a delayed response.

## Verification

Retry a safe failure from a clean start once. Check the reset and record any step
not reached as untested. Verify screenshot paths and compare the visible outcome
with the DOM. Report pass, failure or unable to test for each requested flow.
