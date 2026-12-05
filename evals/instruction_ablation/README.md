# Instruction-text ablation

Measures whether the always-on instruction text (`AGENTS.md` files) earns the context window it
occupies, on one real task in this repo.

The text is *not* in the system prompt in this codebase: the root file is loaded at startup and
each area file arrives as a directory hint the first time the agent touches that directory
(`agent/subdirectory_hints.py`, 32,000-char ceiling per file). So "cost" is paid on first touch,
and "never delivered" is a real outcome that a check can act on.

## Files

| file | purpose |
|---|---|
| `inventory.py` | every agent-facing text surface, bytes + tokens (`out/INVENTORY.md`) |
| `classify_claims.py` | extracts claims from the 11 `AGENTS.md` files into restates / enforceable / judgment (`out/claims.tsv`) |
| `class_table.py` | per-file claim table (`out/CLASSIFICATION.md`) |
| `probes.py` | objective 0–10 probe suite for the task, run from outside the worktree |
| `ablate.py` | `setup` / `run` / `collect` / `audit` / `grade` / `report` |
| `PREREGISTRATION.md` | the prune rule, committed before any run on branch `ablate/prereg` |

## Conditions

Built as clean commits off the lint commit, touching only `AGENTS.md` text:

- **A** — full set (11 files, 165 KB)
- **B** — 3-line root stub + `hermes_cli/AGENTS.md` only (25 KB)
- **C** — 3-line root stub, no area docs (123 B)

Each replicate is a fresh `git worktree` with an empty `HERMES_HOME` (no skills, no memory, no
user config), so the only variable is repo text. Repo `skills/` sits on disk in every arm but
nothing is installed: no skill text is auto-injected in any condition.

## Run

```bash
python evals/instruction_ablation/ablate.py setup --reps 3
python evals/instruction_ablation/ablate.py run   --reps 3 --parallel 1
python evals/instruction_ablation/ablate.py collect     # resume after a killed harness
python evals/instruction_ablation/ablate.py audit
python evals/instruction_ablation/ablate.py grade
python evals/instruction_ablation/ablate.py report
```

`audit` reads `~/.hermes/profiles/home/state.db` for the run's session: tool calls (what was
opened), the system prompt (what was delivered), and tool-result content (which area doc was
injected as a hint). `grade` applies each patch to a pristine worktree and runs `probes.py`;
the judge call is a cross-check only, never the primary score.

## Cost

9 agent runs × ~50–75k input tokens on `deepseek-v4-flash`, plus one judge call per patch.
Cents, not dollars. Model calls are the only spend; probes are subprocess-only.

## Known bootstrapping traps (learned the hard way)

- `hermes chat` ignores the launch cwd: pass `--in <worktree>` **and** set `TERMINAL_CWD`, or the
  agent edits the main checkout instead of its worktree.
- `git add -A -N` inside a worktree indexes `node_modules` (~100k paths) and OOM-kills a 1.9 GB
  box. Restrict to the two dirs the task allows.
- A run can destroy its own worktree (one replicate staged deletion of all 5,481 files). Record
  it as excluded and replace the replicate; never grade a 59 MB patch.
