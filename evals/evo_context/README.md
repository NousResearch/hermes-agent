# evo_context: compaction CPU profile + paired A/B

Public synthetic tool-rich transcripts only (`gen.py`); there is no user data and no network calls, because the summary LLM is stubbed.

- `profile_run.py N [compress|prune]`: cProfile of `ContextCompressor.compress` or `prune_tool_results_only` on an N-round transcript. Set `SORT=tottime` to sort by self time.
- `ab_bench.py --base-src BASE_results.py --cases 35 --cpu 7 --out bench.json`: a paired, randomized AB/BA comparison with one subprocess per arm. Each arm gets a fresh `HERMES_HOME` at the same path and a frozen archive timestamp. Output rows, archive bytes and filenames are hashed for parity. The base arm execs the pre-change `tools/results.py` into the live module, which works because the compressor imports it lazily at call time.

Run in an isolated test environment with a scratch HOME and HERMES_HOME. Use only a trusted base source (the harness executes it). Make the base source with `git show <base>:tools/results.py > base_results.py`.

Findings at 5bbe43864e0:
- `compress()` time scales linearly with transcript length; the measured sizes showed no evidence of quadratic growth.
- Redaction takes about 40% of the time, archive write plus verify about 20%, and memoized token estimation about 15%.
- Resolving the archive scope once per batch gives about 4–5% on 800–2000-round transcripts, with full parity.