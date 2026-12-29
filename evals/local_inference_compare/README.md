# Local inference comparison (opt-in)

Compare two or more local OpenAI-compatible servers, for example Hermes'
managed llama-server and an MLX server you started yourself, on the **same
machine with the same model, quantization and sampling settings**. The harness
answers one question: on this hardware and this case set, does the other
server give a useful improvement without losing quality? It never installs
anything and never changes Hermes defaults.

## What it measures

Per request, per backend, for cold and warm runs:

- **First token** (`ttft_s`): time from sending the already-built request to
  the first streamed text or tool-call delta.
- **Total time** (`total_s`).
- **Peak memory** (`peak_rss_mb`): the server process's peak resident memory,
  sampled in-process with `psutil` every 50 ms, if you give its `server_pid`
  (or a `server_pid_file` the harness re-reads, required with `restart_argv`).
  A PID is only a claim: before each request the harness proves that process
  itself owns the loopback listener behind `base_url` (from that process's own
  socket table via `psutil`: a TCP listener on the URL's port at a loopback or
  wildcard address, plus the accepted end of a fresh probe connection), and
  records no peak when it cannot (wrong or unrelated PID, a wrapper or worker
  process holding the socket, access denied). Any failed sample, or a PID file
  that changed mid-request, also voids that request's peak. On Apple silicon,
  Metal buffers may not all show up in RSS, so read this as a lower bound and
  compare it with Activity Monitor's memory footprint when the gap matters.
- **Correctness**: vision and text cases pass when the answer contains one of
  `expect_any`; tool cases pass only on exactly one call to `expect_tool` whose
  arguments are a serialized JSON object containing every `expect_args` key
  with its value (an expected `null` must be present, not absent).

Every failed request stays in the results file with its reason, including
malformed replies (tool arguments that are not an object, non-string content
or tool-call fields, odd stream chunks)
and streams that close before `finish_reason` or `[DONE]`: those are failed
rows, never a pass and never a lost run. The one exception is a statistics
trailer after the answer has finished: a `{"choices": [], "usage": {...}}` (or
`timings`) chunk is skipped, not counted as malformed.

## Guard rails

- **Opt-in.** `run` sends nothing unless you pass `--run`; `plan` only validates.
- **Matched or refused.** Backends must agree on `hardware`, `model`
  (family + quantization) and `settings`. A backend may override any of them,
  but a differing value makes the spec invalid. Only `temperature`,
  `max_tokens`, `seed`, `top_p`, `top_k`, `min_p` (all sent with every request)
  and `context_tokens` are accepted; any other setting is refused rather than
  silently ignored. Cases are parsed strictly: `expect_any` must be a non-empty
  list of non-empty keywords and `expect_args` an object, `baseline` must name a
  backend, and every backend or none sets `restart_argv`. Vision images are read
  once, must be PNG, JPEG, GIF or WebP, and are sent with their real MIME type;
  the same bytes are fingerprinted. At least one cold and two warm repetitions
  are required; warm rounds rotate which backend goes first.
- **Loopback only.** Every `base_url` must be `127.0.0.1`, `::1` or `localhost`,
  so the harness cannot reach a paid or remote API. Requests ignore environment
  proxies and refuse every HTTP redirect.
- Truncated (`length`) and filtered (`content_filter`) responses are failures,
  even when the partial output contains the expected keyword.
- Use distinct server endpoints, not aliases for the same listener. Without PID
  evidence aliases may go undetected, but no winner can be declared.
  First-request comparisons also require distinct
  processes when PID evidence is supplied. Each run has a unique ID; passing a
  result file twice, including under another name, is rejected.
- **Results are validated, then merged only when matched.** `report` checks
  every file, even a single one: the schema version, required metadata, and that
  each backend has exactly the (phase, case, repetition) samples its run
  manifest promises. It refuses to combine files from different hosts (a
  `host_id` built from the hostname, OS, architecture, CPU and RAM via
  `hermes_platform`), models, settings, run manifests, case sets (including each
  vision image's bytes), baselines or backend definitions. A backend definition
  is a hash of its URL, model id, restart command and PID settings; the raw
  command is never written to the results.
- **Defaults stay.** The verdict always has `keep_defaults: true`. A candidate is
  listed in `candidate_cleared_bar` only when the host is Apple silicon, every
  request on both it and the baseline succeeded with positive first-token and
  total times, its warm first-token median is at least 10% faster, peak memory
  was measured for every request and is not higher, and every server reported a
  context window equal to `context_tokens` for the selected model on every
  server instance (each restarted process is probed after its cold request).
  Context is
  read only from direct fields: llama.cpp `/props` `default_generation_settings.n_ctx`
  when its `model_alias` or `model_path` file name equals `model_id`, or the
  matching `/models` entry's `context_length` / `max_model_len`. Conflicting
  reports count as unknown. Missing evidence is reported as insufficient, never
  as a pass.

## Cold runs

Without `restart_argv`, only each server's first request is labelled `cold`
(`cold_kind: first_request`); the rest of that pass is `warmup` and counts
toward neither median, and `runs.cold` must be 1. Restart the servers yourself
first for a true cold start. If you supply a PID or PID file, the initial process
identity must remain unchanged across all requests and context checks.
With `restart_argv`, the harness runs it before
every cold request and waits until `server_pid_file` names a new live process,
the previous process is gone, `/models` answers, and that new process itself
owns the loopback listener serving `base_url`, proven as for peak memory
(`cold_kind: restarted`). A PID file naming any other live process (a shell,
a launcher, an unrelated sleeper) never certifies a restart: the wait times out
and the cold request is a failed row. Write the server's own PID, not its
wrapper's. The process must have started after the restart began. Cold requests,
context probes and subsequent warm measurements check the certified PID and
creation time before and after each operation. Restart errors record the failure
type and exit status, not the command arguments.

After the last restart the harness runs one `warmup` pass over every case, so warm rounds
start from the same state as without restarts.
`restart_argv` is a **short-lived restart command** (an argv list): it must
relaunch the server in the background, write the new PID to
`server_pid_file` (required with `restart_argv`), and exit. It must not run
the server in the foreground. The
command and the readiness wait share one `--timeout` budget. A blocking OS or HTTP
operation can return late, but readiness after the deadline never counts.

## Usage

```bash
python -m evals.local_inference_compare.harness plan evals/local_inference_compare/example_spec.json
python -m evals.local_inference_compare.harness run my_spec.json --run --out results.json
python -m evals.local_inference_compare.harness report results.json [results-2.json ...]
```

Copy `example_spec.json`, set the ports, model ids and PIDs of the servers you
are running, fill in your hardware, and point the vision case at an image you
have (paths are relative to the spec file).

## Interpreting a result

The speed threshold compares warm time to the first nonempty content or tool
fragment. It does not rank cold-start time, decoding speed, or time to the
complete answer. Separate reasoning fields do not start the clock; reasoning
sent as ordinary content does. Compare servers with the same reasoning mode
and output conventions.

## Offline compute-fit preview

This separate example compares supplied estimates before deciding whether to
consider remote compute. It does not call the benchmark harness or measure the
machine. Run it from the repository root:

```bash
python -m evals.local_inference_compare.fit_preview \
  --required-gib 16 --local-free-gib 16 --local-queue-s 600 --local-run-s 1200 \
  --remote-setup-s 60 --remote-run-s 300 --remote-usd-per-hour 2.50 \
  --budget-usd 0.25 --privacy public
```

Only explicitly public workloads are eligible for a remote recommendation.
For private or unknown workloads (the default), the preview chooses local if
the memory fits and otherwise defers. For public workloads, remote must fit
within the supplied budget and either beat local time or be the only viable
option. A tie goes to local. Times are whole seconds. The estimate applies the
supplied hourly rate to setup plus runtime, rounded up to whole cents. It
assumes the remote machine is already sized to fit and does not account for
fees outside the supplied rate.

The preview accepts no task content or endpoints, collects no telemetry, and
makes no requests, provisions no workers, and spends nothing. A recommendation
is not approval to run anything.

## Status

The harness is tested only against synthetic loopback servers. No measurements
on Apple hardware have been made yet, so no claim about MLX versus llama.cpp
performance follows from this directory.
