# Verification reuse benchmark

When may a passing check be reused instead of re-run? `bench.py` answers that for the
verify-on-stop ledger of any checkout, so two policies can be compared on the same fixtures:
accuracy first, then the usage a policy saves or spends.

Each scenario builds a tiny workspace whose check really runs (`scripts/run_tests.sh` →
`check.py`), records a passing run through the real ledger, applies changes (file-tool writes,
or out-of-band writes the file tools never see), asks for the real turn-end nudge, re-runs the
check if nudged, and finally scores the ledger against an independent oracle: a hash of every
file the check can read, git-ignored files included.

```bash
# from a checkout root, inside its own environment (scripts/run-in-hermes-env)
python evals/verification_reuse/bench.py --tree . --scratch <empty dir> --out head.json
# another checkout (e.g. an extracted origin/main tree) for the A/B
python evals/verification_reuse/bench.py --tree <main tree> --scratch <empty dir> --out main.json
```

Usage is reported separately: `tool_calls` (check re-runs), `nudge_input_tokens` (the follow-up
appended after the cached prefix, all uncached), `check_output_tokens` (the re-run's result).
Neither policy touches the cached prefix. The model's reply to a nudge needs a live model and is
not measured here.
