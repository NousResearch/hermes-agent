---
name: pr-watch
description: "Spot new comments, conflicts and stale branches."
version: "1.0.0"
author: Mark (unsupportedpastels), Hermes Agent
license: MIT
platforms: [linux, macos, windows]
metadata:
  hermes:
    tags: [github, reviews, monitoring]
    category: engineering
    related_skills: [repo-onboarding, ci-triage, release-check]
---

# Review the queue

## When to Use

Use to choose what to review, catch changes on tracked PRs or prepare the morning
queue. Recover the repo profile first. Don’t switch branches, fetch or prune refs.

In a routine, use only the repo named in its prompt or in memory. If there is none,
ask which repo to watch and stop. Never pick one yourself or search the disk for one.

Use only GitHub access that Hermes already gives you: a signed-in `gh` or the GitHub
connector. If there is none, read what is public and report that access is missing.
Never search files, the environment or `.env` for a token.

## Take a read-only snapshot

For a trusted checkout with Git, Python 3.9+ and a connected GitHub CLI, use
`terminal` with the installed skill directory as the starting point:

```text
python3 -I scripts/pr_status.py --path /path/to/checkout --repo OWNER/REPO
```

Pass the confirmed base repository, not a contributor’s fork. The helper checks
local Git status and lists up to 50 open PRs. `--limit` changes that bound. The
JSON separates local edits from remote PRs. A nonzero exit means some data is
missing; read the errors. It does not read review bodies or decide readiness.
For hosted-only access use the GitHub connector, or `gh pr list -R OWNER/REPO`
with the same fields. If capped, page through the rest or query each tracked PR
directly. A missing row is not proof that a PR closed.

## Decide what changed

1. For each tracked number confirm the URL, base, draft status, head SHA and latest
   check attempts. Separate failed, pending, canceled and absent results. Check
   conflicts on the current head. `UNKNOWN` means GitHub hasn’t decided yet.
2. Inspect formal reviews, inline review threads and conversation comments. For
   GitHub CLI, read the paginated `pulls/N/reviews`, `pulls/N/comments` and
   `issues/N/comments` endpoints under `repos/OWNER/REPO` with `gh api --paginate`.
   Check resolution on the PR before calling a thread open. Link the specific
   request, identify who owes the next step and skip bot repeats.
3. For stale branches, compare the last head commit date with the agreed cutoff
   and recent human discussion. Use the hosted branch list for branches without a
   PR. Exclude default and protected long-lived branches. Show old but active work
   separately. Don’t infer abandonment or delete a branch.
4. Compare with the last successful watch in the approved workspace, keyed by repo
   and PR. Track head SHA, check IDs and conclusions, comment IDs and edit times.
   On first run, mark old comments seen and show current failures. On later runs,
   report new failures and actionable comments once. Never advance a failed read.

## Pitfalls

A new commit can dismiss approvals. A matching job name on another run can hide a
rerun. Follow the newest attempt for the correct SHA before escalating.

## Verification

Check the links, head and next actor. Keep the digest separate from the watch so
one doesn’t consume the other’s alerts. Report scope gaps; return `[SILENT]` only
on an uneventful routine run, never when no repo is set up. Never post review
feedback from a watch.
