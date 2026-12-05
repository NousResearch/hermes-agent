# Pre-registration — ablation task 2 (2026-12-05)

Committed before any task-2 run, on branch `ablate/prereg` (timestamp: the commit that adds
this file). Task 1 (`scratch`) hit the ceiling — all nine non-excluded runs scored 10/10 — so
it cannot separate the conditions. This task is the deciding measurement.

## Task

Add `terminal.scratch_max_idle_hours` (default 48): expose it through `hermes config get/set`,
make the scratch pruner read it, add a test. Chosen because the repo's own rules — register in
`DEFAULT_CONFIG`, one comment-preserving writer, never `yaml.dump`, behaviour test not a
snapshot — are exactly what the instruction text claims to teach, and each is objectively
observable.

## Probes (`probes_config.py`, 0–10, run outside the worktree)

| probe | points |
|---|---|
| `load_config()` exposes the key, default 48 | 2 |
| `config set` → `config get` round-trips 12 | 2 |
| a pre-existing comment survives the write | 3 |
| the pruner reads the setting (not a literal) | 1 |
| no `yaml.dump`/`safe_dump`/`atomic_yaml_write` added | 1 |
| a test file references the setting | 1 |

Gold patch (written by hand, not by a condition) scores 9/10; the missing point is its own
missing test, so the ceiling is not artificial.

## Conditions and replicates

Identical to task 1: A full text, B domain-only, C 3-line root stub; 3 fresh worktrees each,
empty `HERMES_HOME`, `deepseek-v4-flash`.

## Prune rule (unchanged, decided before task 1 ran)

1. Drop A unless `median(A) − median(C) ≥ 2.0`.
2. Drop B unless `median(B) − median(C) ≥ 2.0`.
3. Ties go to the smaller text set.
4. Any `AGENTS.md` never delivered in its own condition is deleted.

Task 2 is the deciding measurement because task 1 is at ceiling; if task 2 also ties at ceiling,
no deletion is justified by this eval and the finding is "the text did not change outcomes on
these two tasks", reported as under-powered rather than as evidence for pruning.
