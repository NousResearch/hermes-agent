---
title: "Proving Changes — Prove a change works: base-vs-head runs and evidence"
sidebar_label: "Proving Changes"
description: "Prove a change works: base-vs-head runs and evidence"
---

{/* This page is auto-generated from the skill's SKILL.md by website/scripts/generate-skill-docs.py. Edit the source SKILL.md, not this page. */}

# Proving Changes

Prove a change works: base-vs-head runs and evidence.

## Skill metadata

| | |
|---|---|
| Source | Optional — install with `hermes skills install official/software-development/proving-changes` |
| Path | `optional-skills/software-development/proving-changes` |
| Version | `0.1.0` |
| Author | Teknium (teknium1), Hermes Agent |
| License | MIT |
| Platforms | linux, macos, windows |
| Tags | `verification`, `evidence`, `before-after`, `end-to-end`, `review`, `regression`, `eval` |
| Related skills | [`systematic-debugging`](../../bundled/software-development/software-development-systematic-debugging.md), [`test-driven-development`](../../bundled/software-development/software-development-test-driven-development.md), [`dogfood`](../../bundled/software-development/software-development-dogfood.md), [`requesting-code-review`](../../bundled/software-development/software-development-requesting-code-review.md) |

## Reference: full SKILL.md

:::info
The following is the complete skill definition that Hermes loads when this skill is triggered. This is what the agent sees as instructions when the skill is active.
:::

# Proving Changes Skill

Builds the evidence a skeptical reviewer needs to ship a fix or feature
without reading the code: the failure captured on the unchanged code, the
same scenario rerun on the changed code through the surface users actually
touch, control cases that must not move, and a report that claims no more
than the runs showed. Unit tests, type checks and lint are supporting checks,
never the proof.

## When to Use

- The user asks for proof: "prove it", "show me it works", "before and after",
  "does this break anything?", "test it end to end", "record a demo"
- Before calling a bug fix done, when the bug was reported by someone else
- A change to agent instructions (system prompt, AGENTS.md, a skill, a tool
  description) whose effect is a behavior change

Don't use for: finding the root cause (use `systematic-debugging` first),
writing the regression test itself (`test-driven-development`), or open-ended
exploratory QA of an app (`dogfood`).

## Prerequisites

A git checkout of the code and a way to run it the way its users do. No extra
installs; `hermes verify --detect-only` prints the build/test/start recipe it
detects for a project if you do not know how to start it.

## How to Run

Install once with
`terminal(command="hermes skills install official/software-development/proving-changes")`,
then invoke it with the change to prove, e.g.
`/proving-changes the add() fix in calc.py`. It is an optional skill, so it is
not offered automatically from a "prove it" request; invoke it by name.

## Quick Reference

- Base tree: `git worktree add {scratch_dir}/base {base_sha}` (never `git stash`)
- Which code ran: `git -C {tree} rev-parse HEAD`, plus a log line or version
- Start recipe: `hermes verify --detect-only`
- State readback: `sqlite3 -readonly {home}/state.db`
- Levels: shipped product > full local stack > real component + neighbors >
  integration test > unit test with mocks
- Report: one-line level, per-case before/after/expected, evidence, not proven

## Procedure

1. **Write the claims and cases before touching code.** For each claim, name
   the case that would come out differently if the claim were false:
   - the reported scenario with the reporter's exact input, platform, version
     and account/config state;
   - every surface that reaches the changed code (CLI, TUI, Desktop, web
     dashboard, messaging gateway, API server, cron, subagents), with each
     user-visible state: loading, failure, recovery;
   - at least one **control case**: a neighbor whose behavior must not change;
   - the reviewer's next questions: other features sharing the code, cost
     before/after, resources cleaned up (processes, sockets, temp files),
     survives restart/reload/`--resume`.
   Done when the case list is written down. Never edit it later to fit the
   results; if a case was wrong, say so in the report.

2. **Reproduce on the unchanged code.** Make one script or command sequence
   you will rerun unchanged. Get the base tree with
   `terminal(command="git worktree add {scratch_dir}/base {base_sha}")`,
   never `git stash` (the stash is shared by every worktree of the repo).
   `{scratch_dir}` is a directory under `$TMPDIR` (Hermes points it at its
   own scratch area); keep every proof artifact there, not in the repo.
   Restart every long-lived process (gateway, `hermes serve`, dev servers)
   after switching trees, and confirm which code ran: a commit hash, version
   string, or log line that differs between the trees. Done when the failure
   is captured, or you have said it does not reproduce and lowered the claim.
   For features, capture the starting state instead.

3. **Run the change at the strongest level reachable**, and name the level:
   1. the shipped product through its real interface;
   2. the full local stack: real UI, real backend, real model/provider;
   3. one real component against its real neighbors (real CLI, real server);
   4. integration tests through a public interface;
   5. unit tests with mocks.
   A new code path (new platform, provider, OS, error branch) must itself run;
   a passing neighbor path proves nothing about it. Prefer a real device or OS
   over an emulator; report a path unproven only after you tried to reach it.
   When one dependency is unreachable, fake only that one and keep the rest
   real.

4. **Rerun the identical scenario on the change.** Same data, timing,
   viewport, injected delays. Run every case from step 1, not only the
   reported one. For model-driven behavior, run each case several times on
   both trees and report pass counts.

5. **Collect two independent kinds of evidence per claim:**
   - visual: screenshots or a recording of each state (`browser_exec`,
     `computer_use`), checked with `vision_analyze`;
   - state: DOM facts, files and git state, API responses, rows read from
     `state.db` opened read-only (`sqlite3 -readonly state.db`);
   - logs: timestamped lines showing the code path taken;
   - numbers: medians over repeated runs on the same input.
   A screenshot alone can mislead; pair it with a state fact.

6. **Audit every run before trusting it.** Discard and rerun (and report)
   any run where an old process served old code, state leaked from the
   previous run, the capture landed mid-animation or mid-retry, a setup step
   failed silently, or an error appeared that the claim did not predict.

7. **Account for the whole diff.** Every removed line, touched shared file,
   config edit and test edit needs a reason. Read every test diff for deleted,
   skipped or loosened assertions and expected values rewritten to match new
   output. Check a subagent's claims against its diff, not its summary.
   Delete what the proof created: scratch worktrees, test sessions, branches.

## Agent-Instruction Changes

Reading the new prompt text proves nothing. Measure what fresh agents do:

- one-sentence target behavior, 3-5 realistic requests that should trigger it
  (phrased as users ask, never naming the tool or rule), and 1-2 nearby
  requests that must NOT trigger it;
- at least 3 fresh runs per case per text version, each a new process with
  its own scratch `HERMES_HOME` (configured with an API-key provider; never
  copy OAuth tokens between homes), e.g.
  `terminal(command="HERMES_HOME={scratch_dir}/home-new hermes chat -q '{request}'")`;
- put the version under test into each home before running: copy the old or
  new skill directory into that home's `skills/{category}/`. For a core
  prompt or tool-description change, a bare `hermes` runs the installed
  code whatever the cwd, so start each run through that worktree's own
  entry point: `{worktree}/scripts/run-in-hermes-env python -m hermes_cli.main chat -q '{request}'`.
  Before counting a run, confirm it saw that version: find the changed
  sentence in the session's stored system prompt (`system_prompts` table
  in `state.db`), or the skill body in the first user message when the
  skill is invoked as `/{skill}`;
- judge by what the agent did (tool calls and arguments in that home's
  `state.db`), not by its final message;
- report "1 of 5 before, 5 of 5 after" per case. When the new text fails,
  change the text and rerun the same cases; never change the cases.

Model runs cost money: when the user did not ask for proof, propose the eval
with its run count first.

## Reporting

Lead with one sentence naming what was proven and at what level, e.g.
"Verified on the full local stack with a real gateway; not yet released."
Then:

- one bullet per case: before, after, expected;
- the screenshots/recordings inline, each labeled with the state it shows;
- the decisive log lines, state values and numbers, pasted from real output;
- invalid runs you discarded and claims you corrected;
- what is NOT proven and why (untested OS, surface, model, timing);
- where the scripts and artifacts live, so the reviewer can rerun them.

Never retype or hand-edit output. A "fails without the change" claim needs
the captured base run. Label reasoning and calculations as such. When a gap
remains, say "strong" rather than "irrefutable" and name the gap.

## Pitfalls

- The "end-to-end" test called an internal function, so the UI never sent
  the new value.
- A mock replaced the dependency whose real behavior was the bug.
- The base run hit a stale gateway still serving old code.
- The new code was macOS-only and the proof ran the Linux path.
- An existing test's expected value was edited to match new output.
- A piped check (`pytest ... | tail`) hid the check's own exit status; run
  checks directly so the exit code is the check's.
- Demo data printed placeholders, proving the plumbing but not the feature.

## Verification

The skill worked when the report has a captured base run, a captured head
run of the same script, at least one control case, a level named for every
claim, and an explicit not-proven list (even if it says "none").
