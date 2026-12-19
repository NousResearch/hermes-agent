# evo_skills — skill lookup / catalog rescan benchmark

Measures `skill_view` (through `registry.dispatch`, i.e. `_skill_view_with_bump`, the
model-facing caller) and `skills_list` catalog rescans (drop catalog rows only to simulate TTL expiry;
explicit `clear_skills_cache()` also purges the parse memo) on public fixtures only:

- `bundled`: the repo's `skills/` as the profile dir; `optional-skills/` and an
  **overlapping** root (`<profile>/skills/research`) as `skills.external_dirs`.
- `stress`: the same plus 1500 synthetic skills (3 references + 10 assets each) under a
  third external root, declared names differing from directory names.

```
python3 evals/evo_skills/bench_skill_view.py build OUT/bundled --repo <tree>
python3 evals/evo_skills/bench_skill_view.py build OUT/stress  --repo <tree> --stress 1500
python3 evals/evo_skills/bench_skill_view.py ab --base <baseline tree> --cand <candidate tree> \
    --home OUT/bundled --home OUT/stress --out bench.json --core 7 --reps 5 --repeat 3
```

Each case runs both arms in fresh subprocesses, randomized AB/BA, pinned with `taskset`;
the worker asserts it imported the tree under test. Raw per-call ns and sha256 digests of
every tool output (parity) are recorded. Knobs: `--stress N`, `--reps`, `--repeat`,
`--names`, `--core`, `--seed`; code knob `tools.skills_tool._PARSE_MEMO_MAX`
(`1` approximates the baseline parse-every-file behaviour; default 4096).

Scope limits: single-process warm path; the system-prompt skill index
(`agent/prompt_builder.py`) and the legacy flat-`<name>.md` `rglob` walk inside
`_collect_skill_candidates` are unchanged (the rglob is now the largest remaining cost on
the stress tree).
