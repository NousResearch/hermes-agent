# Measuring chat latency

Run from the candidate checkout with a provisioned Hermes developer Python and a separate
checkout at the comparison revision. Both trees must use compatible dependencies. The drivers
use fresh Python processes, temporary homes and synthetic data. No API credentials are needed.
Use trusted checkouts only. Run on an otherwise idle machine with the same Python for both trees.

```bash
base=$(mktemp -d)
git worktree add --detach "$base" 6878da2eb7b52edf6c23ad7a0a99579c2501a15f
for probe in discovery finish unique rebuilt trim capabilities cache; do
    python evals/chat_latency.py "$probe" "$base" . --pairs 7
done
for case in first history gateway clean short; do
    python evals/chat_replay.py "$case" "$base" . --pairs 5
done
git worktree remove "$base"
```

## What the two drivers measure

[The focused probes](chat_latency.py) isolate a single operation. They prime bytecode and
filesystem caches once, alternate process order, and print all samples, the mean and sample
standard deviation in milliseconds. Use these to localize a regression. Run each probe with
the same script on both revisions, including when the older revision lacks the driver.

[The replay](chat_replay.py) exercises real agent construction, persistence, tools, SDK streaming,
and delivery. A loopback HTTP/1.1 server returns deterministic Chat Completions SSE for the
model ID `gpt-4.1`. There is no remote inference. The gateway case uses the GUI WebSocket API
with a warmed runner. This measures local work through the first text callback or WebSocket
delta, excluding screen paint and external messaging services. Launch starts just before
spawning Python. A warm turn reuses the same session. A new process can still use OS file caches.

| Case | Workload | Readout in each JSON line |
| --- | --- | --- |
| first | Two turns with no tools requested | `launch_visible` from spawn, `warm_visible` from second submit |
| history | 1,000 alternating rows with trailing spaces, eight sequential file reads per turn | `warm_next_gap` and `warm_complete` |
| clean | Same text trimmed before submission | Control for request normalization |
| short | No seeded history, twelve sequential file reads per turn | Control for ordinary tool dispatch |
| gateway | Six turns, twelve chunks per reply spaced 10 ms apart | `warm_visible`, `warm_tail` from final server write to message completion, `warm_complete` |

Each row reports the median over the warm turns or gaps within one process. The continuation
gap starts at the end of a streamed tool request and ends when the next model request arrives.
It includes tool work and excludes the first tool of each turn. Take the median of each metric
across processes per revision. Pair by case and pair index. Keep every run, including slower
controls. Inspect `auxiliary` separately for background work. Replays fail on missing callbacks,
wrong results, changed prompt or tools within a turn, failed server requests, wrong streamed
text, or attempts to connect outside the fixture. Run the prompt surface tests separately for
cross-revision prompt parity.

For regression checks, compare with the merge base on the same host. Repeat a suspected shift
in a second batch and inspect paired samples and control cases before attributing it to a
change. Compare absolute milliseconds too. CI runners differ in load and filesystem caching.
Overlapping stage timings cannot be added together. Real provider, queue, network, tool and
rendering time must be measured on the deployment of interest.

## Why the probes are separate

| Probe | Work it isolates | Behavior to verify |
| --- | --- | --- |
| discovery | Import connector tools after loading the registry | Both tools register. OAuth and dashboard dependencies can load at first use. Test login, configuration locking and install, disable and remove flows. |
| finish | Finish a buffered response while the preview timer is idle | One delivery, FIFO commentary and flush ordering, cancellation, redaction, flood waits and retry behavior. |
| unique | Price 1,000 new rows per pass | Each estimate sees one set of provider-declared replay fields. A profile change must reprice affected rows on the next estimate. |
| rebuilt | Recreate equal strings after trimming on every pass | Same estimate, bounded retention and release on close. Check large unique payloads separately. |
| trim | Fit 502 advisory messages into a 12,000-token reference window | Keep the system frame and the exact same last 97 frames. Include the no-trim path in regression tests. |
| capabilities | Resolve an unknown model on a custom provider without network access | A single catalog identity per lookup. Later lookups see profile changes. Explicit overrides, built-in fallback, unknowns and Claude vision routing still apply. |
| cache | Replan 60 nested tool schemas for a native cache destination | Stale markers are removed. Mutating the request must leave registered schemas untouched. Test cache-off and provider failover too. |
