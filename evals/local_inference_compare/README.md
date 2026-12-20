# Local inference comparison (opt-in)

Compare two or more local OpenAI-compatible servers, for example Hermes'
managed llama-server and an MLX server you started yourself, on the **same
machine with the same model, quantization and sampling settings**. The harness
answers one question: on this hardware and this case set, does the other
server give a useful improvement without losing quality? It never installs
anything and never changes Hermes defaults.

## What it measures

Per request, per backend, for cold and warm runs:

- **First token** (`ttft_s`): time to the first streamed text or tool-call delta.
- **Total time** (`total_s`).
- **Peak memory** (`peak_rss_mb`): the server process's peak resident memory,
  sampled with `ps` every 50 ms, if you give its `server_pid` (or a
  `server_pid_file` the harness re-reads, required with `restart_argv`). On Apple silicon,
  Metal buffers may not all show up in RSS, so read this as a lower bound and
  compare it with Activity Monitor's memory footprint when the gap matters.
- **Correctness**: vision and text cases pass when the answer contains one of
  `expect_any`; tool cases pass only on exactly one call to `expect_tool` with
  the listed `expect_args`.

Every failed request stays in the results file with its reason, including
malformed replies (tool arguments that are not an object, odd stream chunks)
and streams that close before `finish_reason` or `[DONE]`: those are failed
rows, never a pass and never a lost run.

## Guard rails

- **Opt-in.** `run` sends nothing unless you pass `--run`; `plan` only validates.
- **Matched or refused.** Backends must agree on `hardware`, `model`
  (family + quantization) and `settings`. A backend may override any of them,
  but a differing value makes the spec invalid. Only `temperature`,
  `max_tokens`, `seed`, `top_p`, `top_k`, `min_p` (all sent with every request)
  and `context_tokens` are accepted; any other setting is refused rather than
  silently ignored. Cases are parsed strictly: `expect_any` must be a non-empty
  list of non-empty keywords and `expect_args` an object. At least one cold and
  two warm repetitions are required.
- **Loopback only.** Every `base_url` must be `127.0.0.1`, `::1` or `localhost`,
  so the harness cannot reach a paid or remote API. Requests ignore environment
  proxies and refuse every HTTP redirect.
- **Results merge only when matched.** `report` refuses to combine result files
  from different hosts (a `host_id` built from the hostname, OS, architecture,
  CPU and RAM via `hermes_platform`), models, settings, backend definitions,
  case sets (including each vision image's bytes) or baselines.
- **Defaults stay.** The verdict always has `keep_defaults: true`. A candidate is
  listed in `candidate_cleared_bar` only when the host is Apple silicon, it
  matched the request count and passed at least as many requests as a baseline
  with at least one success, its warm first-token median
  is at least 10% faster, cold first-token times exist on both sides, peak
  memory was measured for every request and is not higher, and every server
  reported a context window equal to `context_tokens` (via llama.cpp `/props`
  or `/models` metadata). Missing evidence is reported as insufficient, never as
  a pass.

## Cold runs

Without `restart_argv`, only each server's first request is labelled `cold`
(`cold_kind: first_request`); the rest of that pass is `warmup` and counts
toward neither median, and `runs.cold` must be 1. Restart the servers yourself
first for a true cold start. With `restart_argv` (an argv list, for example a
script that restarts your server), the harness runs it before every cold
request and waits for `/models` to answer (`cold_kind: restarted`).

## Usage

```bash
python -m evals.local_inference_compare.harness plan evals/local_inference_compare/example_spec.json
python -m evals.local_inference_compare.harness run my_spec.json --run --out results.json
python -m evals.local_inference_compare.harness report results.json [results-2.json ...]
```

Copy `example_spec.json`, set the ports, model ids and PIDs of the servers you
are running, fill in your hardware, and point the vision case at an image you
have (paths are relative to the spec file).

## Status

The harness is tested only against synthetic loopback servers. No measurements
on Apple hardware have been made yet, so no claim about MLX versus llama.cpp
performance follows from this directory.
