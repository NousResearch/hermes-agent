# Replaying responsiveness outside a model turn

These are local comparisons between two trusted, dependency-compatible checkouts.
The scripts run code from both checkouts. Use a provisioned Hermes developer Python
with the gateway and dashboard dependencies, and a Desktop workspace install with
esbuild. Run on an idle POSIX host with loopback available. The Python probes use
fresh temporary profiles. No provider, API key, user history or browser is needed.

Run from the candidate checkout. Point BASE to a clean baseline, ideally on the
same filesystem. Prime both checkouts once if their bytecode caches differ.
Keep CPU mode, runtime versions and dependencies fixed and run these serially.

```sh
export BASE=/absolute/path/to/baseline
export DESKTOP_DEPS="$PWD/apps/desktop"
suite=evals/system_latency
out=$(mktemp -d)
node "$suite/sidebar.mjs" "$BASE" "$PWD" > "$out/sidebar.json"
python "$suite/search.py" "$BASE" "$PWD" > "$out/search.jsonl"
python "$suite/startup.py" "$BASE" "$PWD" > "$out/startup.jsonl"
python "$suite/attach.py" "$BASE" "$PWD" > "$out/attach.jsonl"
python "$suite/report.py" "$out" --fail-above 10
```

Use absolute paths and the same order for each command. Seven fresh process pairs
alternate which checkout runs first. Change PAIRS for Node and --pairs for all
Python drivers together. The report shows medians and counts head wins within
pairs. The optional example threshold flags a slowdown only when every pair is
slower, there are at least five pairs and the median rose over 10%. It is a
review trigger on a controlled host. Inspect the raw samples and rerun to check
outliers, absolute impact and host interference. Timing alone cannot establish
correctness. The drivers fail on functional mismatches they can observe.

## What each probe covers

- **Sidebar** bundles real Desktop TypeScript against deterministic sessions,
  hashes the complete flattened and grouped output, and measures branch placement,
  date grouping and the combined pass separately. Each process reports the median
  of 13 batches after five warmups. Date construction counts are separate from
  timing. The 50-row case is an initial page. The 5,000-row case stresses accumulated
  history. Also check burst and collapsed lineage cases. This excludes IPC, layout
  and painting.
- **Search** creates a synthetic SQLite store via the baseline schema, then uses
  a private copy per worker and the public persistence handle. With 5,000 roots
  and 100 continuations across two session keys it checks ordered rows, scope,
  previews and digest equality. Wall and thread CPU medians cover five warm reads
  per case. First reads, tracemalloc peaks and process peak RSS are separate
  diagnostics. RSS units follow getrusage on the host. Additional standalone runs
  can use `--size 25000 --step 250` or `--size 1000 --step 2`. Step specifies how
  often to insert a compression tip. Keep the same inputs across both arms.
- **Startup** launches the Python CLI entry point twice per home in separate
  processes. It includes process creation, normal first-boot work and exit,
  and checks output digests, stderr and status. Lazy installation and network
  access are disabled on both sides to keep the fixture offline. A fresh home
  has no state database. Repeat help measures an already bootstrapped home.
  Use `--case plugins` separately to measure plugin listing.
- **Attach** measures an authenticated loopback dashboard WebSocket and three
  reconnects, with one and three simultaneous clients. Each process checks the
  cold dispatcher, ready frame, shared epoch and skin, and a JSON-RPC ping.
  The longest interval between 5 ms heartbeat samples during attach measures
  owner-loop responsiveness. Cold ready, launch through ready, and the median of
  three warm ready times measure different costs. Use `--profile` separately
  for import diagnostics. A preloaded native client can mask the cold import.

Review output equality first. Verify profile separation, authenticated dispatch,
compression chains, locale and time boundaries, and existing database integrity
checks through the relevant behavior tests before accepting a change. Keep raw
JSON and record the two Git revisions, OS, CPU and interpreter versions. These
measurements do not predict inference speed or end-to-end chat latency.
