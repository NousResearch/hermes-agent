---
name: repo-onboarding
description: "Find the default branch, test commands and merge rules."
version: "1.0.0"
author: Mark (unsupportedpastels), Hermes Agent
license: MIT
platforms: [linux, macos, windows]
metadata:
  hermes:
    tags: [git, github, setup]
    category: engineering
    related_skills: [pr-watch, ci-triage, release-check]
---

# Get to know a repo

## When to Use

Use for a first repo check, a changed remote or a new checkout. Start with a path,
a PR URL or the current working directory. Don’t clone or switch branches to orient.

Use this only in chat. A routine never looks for a repo. With none saved, it asks
which repo to watch and stops.

## Establish the target

1. In a trusted local checkout, use `terminal` with `git rev-parse --show-toplevel`
   and `git --no-optional-locks status --short --branch`. Note detached HEAD or local
   edits without touching them. Check remote names with `git remote`. Resolve the
   intended owner and repo without printing credential-bearing remote URLs.
2. Compare the source fork with the PR’s base repository. Use the hosted connector
   or `gh repo view OWNER/REPO --json nameWithOwner,defaultBranchRef,url` to confirm
   the canonical target and default branch. If offline, inspect the local remote
   HEAD and label it cached. Ask which upstream only if there’s a real choice.
3. Read the default branch’s contribution guide, test scripts and CI workflow files
   as text. Identify the smallest supported test command, its working directory,
   runtime and relevant broader CI job. Note path filters, triggers and matrix legs.
   A command listed in a guide has not necessarily run.
4. Inspect the target branch’s visible rules, required checks, review policy, code
   owners, merge queue and allowed merge methods. Distinguish enforced rules from
   team conventions. Inaccessible settings are unknown, not permission to bypass.
5. Show a first result: the PR most in need of a decision, or the test command and
   what it covers if no PR is open. Include the remote or local evidence used.

## Remember the minimum

With permission, keep a compact profile in `memory`: checkout alias or approved
path, canonical owner/repo, base, test command and directory, workflow paths,
merge rules, date checked and watch scope. Refresh it when the remote or policy
changes. Never copy environment values, tokens or private discussion.

Give the first result in chat now. Use `clarify` to offer the user’s PRs or a named
list. Offer a morning digest or an hourly watch during working hours. Agree
on a stale-age threshold and a workspace outside the repo for a small status file.
Put the target, scope, status path and threshold in the chosen paused routine.
Confirm cadence, time zone and destination. Use `cronjob_manage` to update and enable
the existing routine only on approval, then verify it. Never ask the user to edit routines or go to
Settings. If scheduling fails, say so and keep the first result available.

## Pitfalls

The current branch need not be the default. A successful check on a fork need not
satisfy the upstream rules. Don’t run setup scripts while discovering the project.

## Verification

Match the canonical repo and base to the requested PR. Cite the guide or workflow
for the test command. Mark local-only and remote-only gaps explicitly.
