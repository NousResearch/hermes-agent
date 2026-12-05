# Instruction-text audit — results

Generated from `out/**/runs.json`, `grades.json`, `audit.json`; no hand-copied numbers.

## 1. Inventory

- 754 agent-facing text files, 9,417,181 bytes, 2,441,971 tokens if every byte were read.
- Only the 12 `AGENTS.md` files are always-on: 41,782 tokens. The rest (skills,
  references, developer guide) is read on demand and costs zero until opened.
- `skills/` + `optional-skills/`: 208 `SKILL.md` + 478 reference files (2.0M tokens).

## 2. Claims → checks

| bucket | claims | share | action |
|---|---:|---:|---|
| restates code/types | 818 | 46% | delete |
| mechanically enforceable | 340 | 19% | converted to `scripts/ci/check_agent_docs.py` |
| irreducible judgment | 627 | 35% | kept, compressed |

Checks added (all blocking in `.github/workflows/lint.yml`):

| check | replaced rule | pre-existing violations found |
|---|---|---:|
| `size` | AGENTS.md ≤ 32k delivery cap | 1 (root was 33,127) |
| `paths` | "fix the docs when a symbol moves" | 0 after narrowing to real path claims |
| `filesize` | "no god files (2,000 lines)" | 46 grandfathered, now ratcheted |
| `elif-ladder` | "no ≥4-branch if/elif on a literal" | 33 files ratcheted |
| `argv-substring` | "never classify processes by argv substring" | 4 |
| `hermes-literal` | "never hardcode `~/.hermes`" | 2 baselined |
| `test-source-read` | "never read source text in tests" | 55 across 16 files |

Root `AGENTS.md`: 33,127 → 30,958 chars (−6.5%); the filesystem tree (a `ls` in
prose) and the size/ladder paragraphs now point at the check.

## 3. Task 1 — `hermes scratch` (ceiling)

| run | probe 0–10 | judge 0–10 | files opened | docs delivered | patch B |
|---|---:|---:|---:|---|---:|
| A-r1 | 0 | None | 4 | hermes_cli, tools | 6915 |
| A-r2 | 10 | 10 | 16 | hermes_cli | 4585 |
| A-r4 | 10 | 9 | 2 | hermes_cli | 3909 |
| B-r1 | 10 | 10 | 2 | hermes_cli | 6837 |
| B-r2 | 10 | 9 | 8 | hermes_cli | 5835 |
| B-r3 | 10 | 9 | 11 | hermes_cli | 6643 |
| C-r1 | 10 | 10 | 20 | — | 6125 |
| C-r2 | 10 | 9 | 8 | — | 4573 |
| C-r3 | 10 | 9 | 11 | — | 5538 |
| **median** | **A 10 · B 10 · C 10** | | | | |

Excluded: A-r3 — agent staged deletion of the entire checkout (5481 files, 59MB patch); replicate invalid, replaced by A-r4

A-r1's 0 is a grading artifact (its patch did not re-apply in the grading
worktree), not the run's behaviour; the median is unaffected.

## 4. Task 2 — `terminal.scratch_max_idle_hours` (deciding)

| run | probe 0–10 | judge 0–10 | files opened | docs delivered | patch B |
|---|---:|---:|---:|---|---:|
| A-r1 | 9 | 2 | 14 | hermes_cli | 7161 |
| A-r2 | 7 | 1 | 11 | hermes_cli | 7162 |
| A-r3 | 9 | 3 | 15 | hermes_cli | 6306 |
| B-r1 | 9 | 2 | 12 | hermes_cli | 6940 |
| B-r2 | 9 | 2 | 11 | hermes_cli | 6307 |
| B-r3 | 9 | 2 | 17 | hermes_cli | 4958 |
| C-r1 | 9 | 2 | 16 | — | 6652 |
| C-r2 | 9 | 2 | 12 | — | 7191 |
| C-r3 | 0 | None | 13 | — | 0 |
| **median** | **A 9 · B 9 · C 9** | | | | |

The judge scores here (1–3) disagree with the probes (9): it sees only the
diff, and penalises the many correct-but-unseen details. Treat it as a weak
style cross-check, never as the score.

## 5. What was actually delivered (both tasks, A+B runs)

| file | runs where delivered |
|---|---:|
| `AGENTS.md` | 0 / 18 |
| `agent/AGENTS.md` | 0 / 18 |
| `apps/desktop/AGENTS.md` | 0 / 18 |
| `apps/desktop/src/AGENTS.md` | 0 / 18 |
| `cron/AGENTS.md` | 0 / 18 |
| `gateway/AGENTS.md` | 0 / 18 |
| `hermes_cli/AGENTS.md` | 12 / 18 |
| `plugins/AGENTS.md` | 0 / 18 |
| `skills/AGENTS.md` | 0 / 18 |
| `tools/AGENTS.md` | 1 / 18 |
| `tui_gateway/AGENTS.md` | 0 / 18 |
| `web/AGENTS.md` | 0 / 18 |

`skills/` + `optional-skills/`: 208 `SKILL.md` files, **0 opened, 0 injected** in all
18 runs (`touch_report.py`). Skills cost nothing until installed and triggered;
they are not part of the always-on budget and are not candidates for deletion on
context grounds.

## 6. Pre-registered decision (task 2)

- median A 9 vs C 9: full text beats the stub by ≥2 = **False**
- median B 9 vs C 9: domain text beats the stub by ≥2 = **False**
- ceiling reached (every median ≥ 9) = **True**

The pre-registration says: *if task 2 also ties at ceiling, no deletion is justified
by this eval; report it as under-powered rather than as evidence for pruning.*

**Decision: no further deletion.** Both tasks are solved with or without the text,
so the eval cannot separate the conditions. What the eval does establish: the area
docs cost nothing until a touched directory loads one, and no skill file was ever
opened. The root document was pruned only for the defect the check proved
(it exceeded the 32,000-char delivery cap).

