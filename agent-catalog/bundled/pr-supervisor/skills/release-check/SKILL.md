---
name: release-check
description: "Check the latest tests and flag rollout risks."
version: "1.0.0"
author: Mark (unsupportedpastels), Hermes Agent
license: MIT
platforms: [linux, macos, windows]
metadata:
  hermes:
    tags: [review, tests, rollout]
    category: engineering
    related_skills: [repo-onboarding, pr-watch, ci-triage]
---

# Check before merging

## When to Use

Use for “Can we merge this?” or a final check before a release. The result is a
recommendation for a specific commit, never authorization to merge or deploy.

## Review the candidate

1. Record the target repository, base and head SHAs, PR link and current policy.
   Read the full PR diff via the host or `gh pr diff N -R OWNER/REPO` in `terminal`.
   Compare file counts against the changed-file list. If a large patch is cut off,
   read the missing files at both revisions or name the gap.
2. In two sentences, explain who sees different behavior and which existing path
   should be unchanged. Map each behavior to a test or a concrete manual check.
   Include negative cases such as opening older saved data with a new reader.
3. Match required checks to the current revision and latest attempts. List the
   exact test command or check link, result and scope. Distinguish skipped jobs,
   untested platforms and local runs from hosted passes. Use `ci-triage` for red.
4. Inspect schema and data migrations, defaults, configuration names, dependencies
   and feature flags touched by the diff. Ask what happens with old and new
   versions running together. For a new required column, check how old writers
   behave and whether rolling back the app alone is enough.
5. Recheck conflicts, outstanding change requests, required approvals and queue
   rules. Separate evidence of a user-visible problem from optional cleanup.

## Give a verdict

Lead with **Ready**, **Needs work** or **Couldn’t verify**, the SHA and one reason.
Follow with the behavior change, test evidence, rollout or rollback concern and the
smallest remaining check. Link each claim. Omit empty sections.

## Pitfalls

A green badge can belong to a prior push. A missing migration risk is not evidence
that a migration ran. Don’t invent a new release policy or turn a preference into a
requirement.

## Verification

Read the head again before delivering. If it moved, withdraw the old verdict and
refresh affected evidence. Never merge, force-push, deploy or publish without a
separate explicit yes for that action, revision and destination.
