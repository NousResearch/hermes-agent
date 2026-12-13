# Session listing: in-process HTTP route A/B

`--route` mounts the production FastAPI list router using TestClient. Measures one GET including JSON serialization, not network, middleware, or UI rendering. Without `--route` this is a different benchmark: two listings plus two counts. Use synthetic fixtures only, **not** your profile. Requires the project test environment. Run from the candidate checkout with `BASE` set to the absolute baseline checkout and `OUT` to a new scratch directory.

```bash
mkdir -p "$OUT/home/.hermes"
export HOME="$OUT/home" HERMES_HOME="$OUT/home/.hermes"
python -m evals.evo_sessions.build_fixture "$OUT/large"
python -m evals.evo_sessions.build_fixture "$OUT/small" --sessions 300 --receipts 0
python evals/evo_sessions/run_ab.py --base "$BASE" --cand "$PWD" --home "$HOME" --db large="$OUT/large/state.db" --db small="$OUT/small/state.db" --cases 20 --requests 5 --route recent --cpu 5 --out "$OUT/recent.json"
python evals/evo_sessions/run_ab.py --base "$BASE" --cand "$PWD" --home "$HOME" --db small="$OUT/small/state.db" --db large="$OUT/large/state.db" --cases 20 --requests 5 --route created --seed 51 --cpu 12 --out "$OUT/created.json"
```

Reference: `cb1298072fc` vs `2031165fd1f` production code, Linux ARM64. Orders run concurrently on separate cores. URL: `/api/sessions?limit=40&order={recent,created}&exclude_sources=cron`. One warm-up per process. 80 randomized process pairs × 5 timed requests per arm; all paired digests matched. `route_pairs.csv` contains timings only and the per-pair digest of all five canonical JSON responses (repeated on each row).

| fixture / order | median base → candidate ms | median paired reduction (95% bootstrap interval) | faster pairs |
|---|---:|---:|---:|
| 30,000 / recent | 178.21 → 159.89 | 10.65% (10.23–10.91) | 20/20 |
| 30,000 / created | 146.07 → 108.20 | 26.10% (25.60–27.23) | 20/20 |
| 300 / recent | 11.01 → 10.91 | 0.62% (−0.16–1.28) | 13/20 |
| 300 / created | 18.91 → 18.52 | 0.24% (−1.02–2.82) | 10/20 |

Take medians within each process, then 100 × (1 − candidate/base) per pair. Percentile intervals resample 20 pairs with replacement 10,000 times (Python Random seed 4 per cell, sorted indices 249 and 9749). Two-sided exact sign test with Bonferroni correction for four comparisons: adjusted p=0.00000763 for each large cell, 1 for each small cell. These quantify timing variation on this host, not variation across users or databases. The large fixture has 90 bulky reset receipts; the small one has none. Do not attribute differences between fixtures to session count alone.
