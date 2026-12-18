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
  sampled with `ps` every 50 ms, if you give its `server_pid`. On Apple silicon,
  Metal buffers may not all show up in RSS, so read this as a lower bound and
  compare it with Activity Monitor's memory footprint when the gap matters.
- **Correctness**: vision and text cases pass when the answer contains one of
  `expect_any`; tool cases pass only on exactly one call to `expect_tool` with
  the listed `expect_args`.

Every failed request stays in the results file with its reason.

## Guard rails

- **Opt-in.** `run` sends nothing unless you pass `--run`; `plan` only validates.
- **Matched or refused.** Backends must agree on `hardware`, `model`
  (family + quantization) and `settings` (temperature, max tokens, context,
  seed). A backend may override any of them, but a differing value makes the
  spec invalid. At least one cold and two warm repetitions are required.
- **Loopback only.** Every `base_url` must be `127.0.0.1`, `::1` or `localhost`,
  so the harness cannot reach a paid or remote API.
- **Results merge only when matched.** `report` refuses to combine result files
  from different hosts, models, settings, case sets or baselines.
- **Defaults stay.** The verdict always has `keep_defaults: true`. A candidate is
  listed in `candidate_cleared_bar` only when the host is Apple silicon, it
  passed at least as many requests as the baseline, its warm first-token median
  is at least 10% faster, and its peak memory is not higher.

## Cold runs

Without `restart_argv`, a "cold" run is the first request after the harness
starts (`cold_kind: first_request`); restart the servers yourself first for a
true cold start. With `restart_argv` (an argv list, for example a script that
restarts your server), the harness runs it before each cold repetition and
waits for `/models` to answer (`cold_kind: restarted`).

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
