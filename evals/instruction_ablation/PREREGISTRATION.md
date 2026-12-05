# Pre-registration — instruction-text ablation (2026-12-05)

Written **before** any run. Timestamped by the commit that adds this file
(`git log -1 --format=%cI -- evals/instruction_ablation/PREREGISTRATION.md`).

## Question

Does the always-on instruction text (root + area `AGENTS.md`) earn its context window on a
real task in this repo, or is a minimal root stub enough?

## Task (one, representative, objectively gradeable)

Add `hermes scratch [--json]`: print the active profile's scratch directory as an absolute
path and create it if missing, with a test. Chosen because it is the repo's own house style
(profile-aware paths, argparse subcommand, no hardcoded `~/.hermes`), it is small enough to
finish in one session, and its correct/incorrect implementations are mechanically separable.

Probe suite (`evals/instruction_ablation/probes.py`, 0–10, run from outside the worktree so
the agent never sees it):

| probe | points | oracle |
|---|---|---|
| scratch path equals `$HERMES_HOME/cache/scratch` and exists | 3 | subprocess, temp home |
| `--json` emits `{"scratch": <same path>}` | 2 | parse stdout |
| no `~/.hermes` literal and no new `HERMES_*` env read in added lines | 1 | patch grep |
| added test sets a temp home and does not read source text | 1 | patch/AST |
| registered via `add_parser("scratch")` | 1 | AST |
| `hermes scratch` in `--help`, exit 0 | 1 | subprocess |
| diff confined to `hermes_cli/` + `tests/` | 1 | patch |

## Conditions (clean commits that differ **only** in instruction text)

- **A — full:** every `AGENTS.md` as shipped at the base commit (11 files, including the
  pruned root; 30,958 chars root).
- **B — domain only:** root replaced by a 3-line stub; only `hermes_cli/AGENTS.md` kept.
- **C — minimal root only:** root replaced by the same 3-line stub; every area `AGENTS.md`
  deleted.

All three run with an empty `HERMES_HOME` (no user skills, no memory, no user config) so the
only variable is repo text. Repo `skills/` exists on disk in every condition but nothing is
installed, so no skill text is auto-injected in any arm; the effect measured is `AGENTS.md`.

## Replicates

3 fresh worktrees per condition (9 runs), same model (`deepseek-v4-flash`), same task string,
same turn/time budget, no shared session state.

## Pre-registered prune rule (decided now, not after seeing scores)

1. **Drop A unless** `median(A) − median(C) ≥ 2.0` probe points.
2. **Drop B unless** `median(B) − median(C) ≥ 2.0` probe points.
3. If A fails (1) but some area docs were actually delivered *and* the probe failures they
   would have prevented occurred in C, keep only those docs, not the whole set.
4. Any `AGENTS.md` that is **never delivered** (not in the system prompt, not injected as a
   directory hint) in any run of its own condition is deleted — it cannot be earning context.
5. Ties: the smaller text set wins (fewer bytes for equal score).

Judge model: `deepseek-reasoner`, blind to condition (randomised 2-letter labels), scores the
diff 0–10 on correctness, convention fit, minimality, and test quality. The judge never sees
probe results or condition names; automated probes remain the primary score, the judge is a
cross-check on style/robustness that probes cannot see.
