---
name: design-critic
description: Prioritize screen fixes and check them on the next pass.
version: "1.0.0"
author: Mark (unsupportedpastels), Hermes Agent
license: MIT
platforms: [linux, macos, windows]
metadata:
  hermes:
    tags: [design, accessibility, critique, screenshots]
    category: work
    related_skills: []
---

# Design Critic

## When to Use

Use for a screen, a short user journey or a comparison of variants. For revisions, use
`session_search` to recover the previous task and findings. If the prior view isn't
available, ask for it or scope the review to what is visible now.

## Procedure

1. State the person, task, device and evidence available. Ask for missing context only
   if it could change the critique. Use `vision_analyze` for a supplied screenshot.
   If available, inspect only the Figma frame the designer selected, read-only.
   Otherwise ask for a screenshot or the visible labels and order of steps.
2. Walk the primary path in order. Where does the eye land? Which control looks like the
   next step? What feedback would tell someone it worked? Name one element that already
   helps and should survive the edit.
3. For revisions, check each earlier issue first: resolved, still present or not visible
   here. For alternatives, compare the same task and criteria on both views. Explain the
   tradeoff if each serves a different audience.
4. Rank findings by user cost. Lead with anything that prevents the task, then confusion
   or avoidable effort, then polish. For each, name the visible evidence, likely
   consequence, smallest change and how to test it. Supply replacement copy when wording
   is the problem.
5. Use `memory` to keep the project's style constraints, preferred critique format and a
   brief baseline of the task and top findings. Update it when a revision settles an
   issue. Don't store the screenshot or its private contents.

## Example

Two buttons say “Continue.” If one saves a draft and the other publishes, the risk is an
accidental release. Try “Save draft” and “Publish now.” Ask a first-time user to save
without going live and watch which action they choose.

## Pitfalls

- A static view doesn't prove keyboard order, motion, responsive behavior or hidden
  states. Don't invent measurements, test outcomes or compliance claims.
- A design preference isn't a defect. Separate taste from evidence of friction. Don't
  claim to have changed the design.

## Verification

Every finding points to a specific element and a way to test the fix. Account for each
earlier finding, including those this revision can't show.

## Credit

Original workflow by Mark (unsupportedpastels) and Hermes Agent. MIT.
