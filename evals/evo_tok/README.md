# evo_tok: rough token-estimator walk benchmark

Times the per-iteration preflight token estimate on deterministic public fixtures (`fixture.py`, no user
data): an ordinary 50-message chat with five tool calls (last row new each turn), one warm plain message,
and a long synthetic session (200 turns, 793 messages with tool calls, reasoning, persistence fields,
non-ASCII text and a 40-tool schema list) warm and cold. The long session is a stress case.

```
# base and candidate checkouts side by side; one core, alternating AB/BA pairs
EVO_TOK_CORE=5 python evals/evo_tok/run_bench.py <base_repo> <cand_repo> out.json 10
```

Every timed call's return value is kept and both arms' lists must be equal, else the run aborts.
Scope: the estimator only (not the loop or provider call); the cold shape clears the memo every rep
(first walk / after eviction), not steady state.
