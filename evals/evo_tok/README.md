# evo_tok: rough token-estimator walk benchmark

Times `estimate_request_tokens_rough` (the per-iteration preflight walk over the whole history) on a
deterministic public fixture (`fixture.py`, no user data): 200 turns → 793 messages with tool calls,
reasoning, persistence fields, ASCII + non-ASCII text, and a 40-tool schema list.

```
# base and candidate checkouts side by side
python evals/evo_tok/run_bench.py <base_repo> <cand_repo> out.json 8     # 4 shapes x 8 paired cases
python evals/evo_tok/prof_tok.py 200 warm|cold                            # cProfile one arm
```

Each case runs both arms in fresh processes, order randomized (AB/BA), pinned with
`taskset -c $EVO_TOK_CORE` (default 5). Parity = request total, per-message estimate sum and hash
are identical across arms.

Knobs for sweeps: `SHAPES` in `run_bench.py` (mode warm/cold/small, n_turns, reps per process),
cases per shape (argv 4), `EVO_TOK_CORE`.

Scope limits: measures the estimator only (not the surrounding loop or provider call); synthetic
message shapes; the cold shape clears the memo every rep, which is the first-walk / post-eviction
case, not steady state.
