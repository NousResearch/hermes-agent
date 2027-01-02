# Memory snapshot promotion check

Does a candidate `MEMORY.md` actually help compared with the current one? This harness
replays the same authorized fixture with each snapshot and only recommends promotion
when the candidate is no worse on correctness.

```bash
python -m evals.memory_promotion.harness          # human report, exit 0 only on "promote"
python -m evals.memory_promotion.harness --json   # machine-readable report
```

How an arm runs:

- its own fresh `HERMES_HOME`, seeded with only that arm's `MEMORY.md`;
- the same fixture files, model name, toolsets (`file`) and iteration budget for both arms
  (a config mismatch makes the comparison `invalid`);
- one fresh `AIAgent` session per task, so the memory block reaches the model through real
  prompt assembly and the tool loop is real;
- the model is a localhost scripted server: if the memory block names the asked fact it
  answers from memory, otherwise it reads the fixture file first (one extra turn).
  No credentials, no network beyond `127.0.0.1`, no inference.

What is scored per arm (`score.py`): correct answers, **corrected errors repeated** (a value
the user already corrected), **unsupported recall** (a claim the fixture does not back),
turns (model calls) and cost.

Verdict:

- `blocked` if the candidate repeats any corrected error, adds unsupported recall, or answers
  fewer tasks correctly, even when it is shorter or cheaper; the gains are still listed;
- `promote` only when nothing blocks and turns or measured cost go down;
- `hold` when nothing blocks but nothing improves.

Cost is reported only when both arms measured it. Otherwise it reads `unavailable`; savings
are never inferred from turn counts.

The bundled snapshots show the case this guards against: the candidate halves the replay
(4 -> 2 turns) but brings back a corrected deploy branch and an unbacked database name, so it
is blocked.
