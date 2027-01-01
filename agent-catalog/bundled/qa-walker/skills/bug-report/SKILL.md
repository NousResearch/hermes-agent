---
name: bug-report
description: "Give a developer the shortest way to repeat the bug."
version: "1.0.0"
author: Mark (unsupportedpastels), Hermes Agent
license: MIT
platforms: [linux, macos, windows]
metadata:
  hermes:
    tags: [qa, bugs, tickets]
    category: product
    related_skills: [qa-setup, walkthrough, regression-diff]
---

# Draft a bug report

## When to Use

Use when a walk exposes a failure. Prepare one local draft per distinct user problem.
A request to investigate or draft is not permission to file.

## Reduce the repro

1. Start at the first failing checkpoint. Return to a clean disposable fixture and
   remove one unnecessary action at a time. Keep any step needed for the failure,
   such as returning with Back rather than opening a fresh page.
2. Repeat only safe actions. Record attempts and failures. If you can’t reproduce
   it, preserve the original observation and label the uncertainty. Don’t invent a
   sequence or claim every user is affected.
3. Choose severity by impact: critical for observed data loss or a complete outage,
   high for a core task with no workaround, medium for a detour and low for polish.
   Explain the choice in a sentence. A console warning alone earns no severity.

## Draft in this order

- **Title:** action and visible result, such as “Back clears the search filter.”
- **Impact:** who is affected, severity, frequency and any verified workaround.
- **Setup:** sanitized staging route, build, browser, viewport, disposable role and
  fixture. Include a last good build only when verified.
- **Steps:** numbered visible actions from a repeatable start, one action per step.
- **Expected / actual:** separate sentences. Cite the flow card, requirement or
  prior pass for the expectation. Quote the exact visible error if safe.
- **Evidence:** screenshot paths at the failing step, sanitized console trace and
  relevant request status. Mark unavailable evidence explicitly.
- **Retest:** the smallest check that would demonstrate a fix.

## Pitfalls

Keep guesses about the cause out of the title. A local path is not an attachment.
Don’t upload screenshots, raw logs or private links with a draft.

## Verification

Check that each path opens, the steps match the run and the evidence is safe for
the intended audience. Show the draft in chat. File only after explicit approval
of the text, attachments and target project. If authorized and connected, check for
a duplicate first, then read back the created ticket and return its verified link.
If not connected, leave a copy-ready draft.
