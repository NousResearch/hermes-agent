# Measurement Protocol — v1.1

**Change note (v1 → v1.1, 2026-12-02, before any measurement existed):** v1 described tokens as coming from a Hermes `--usage-file` ledger, latency as "process start to exit", and listed RAM. The runner calls `AIAgent` in-process, so tokens and latency are defined as below. RAM is not a Team B metric (Team A measures memory). No result is affected because none had been recorded.

Any further change = version bump + PR note + re-run of the affected measurements.

## Environment
- Hermes baseline: commit `d1b46d718ffe675427928eff7e5fff69bcb4519b` (tag `hermes-baseline-d1b46d7`; `baseline-hermes` once B2's tag is confirmed). Hermes source is used unmodified.
- Runner: `python -m bench run --candidate <dir> --split train|heldout`.
- Machine, OS, Python: see `docs/team-b/environment.md`. Timings and timeouts are only comparable between runs made on the same machine.
- Model, provider, temperature: **not yet pinned.** B1 and B2 pin them jointly before the first baseline. There is no default model; a live run without `--model` is refused. They are recorded in `summary.json` (`model`, `provider`, `temperature_requested`).
- `temperature_requested` is what the runner asked for through `AIAgent(request_overrides={"temperature": T})`; `null` means the provider default. It is **requested, not verified as enforced**: from the Hermes source, the chat_completions and codex transports merge `request_overrides` into the request, while the native Anthropic path appears to read only `speed`. Seeds are recorded but are not passed to the model; they only drive `--mock`.

## What one task run measures (ScoreReport v1)
- `outcome`: `passed` (validator succeeded), `failed` (validator failed), `timeout` (validator failed and elapsed time reached the budget), `error` (agent or harness exception). `failure_reason` for `error` starts with `[hermes]`, `[harness]` or `[mock]`.
- `score`: 1.0 if passed, else 0.0.
- `tokens`: task tokens only: the agent's `session_total_tokens` (or input + output when absent). Learning tokens are tracked separately by B2.
- `steps`: number of model API calls (`api_calls`).
- `time_seconds`: wall-clock seconds from the start of the task (workspace creation) to the end of validation.
- Limits per task: `--timeout` (default 120 s, also passed to the agent as its run budget) and `--max-steps` (default 15). Each validator runs in its own subprocess with a 60 s cap.
- Isolation: fresh temp workspace and fresh temp `HERMES_HOME` per task; memory, context files and background review are disabled. The candidate policy is injected as the agent's ephemeral system prompt.
- Validators are deterministic Python checks. No LLM judge is used for any reported result.

## Repeats and aggregation
- Minimum 3 repeats per headline measurement (`--repeat 3`). Repeats are numbered from 1; report files are `<task_id>__rN.json` when `--repeat > 1` and `<task_id>.json` for a single repeat.
- Reported: per-task pass rate over repeats; suite pass rate per repeat with mean, sample standard deviation (n − 1), min and max; mean tokens, steps and time.
- A task is **flaky** if it passed in some but not all repeats. A task is **previously passing** if it passed in more than half of the baseline repeats.
- `bench.compare` checks `ranges_do_not_overlap` (the candidate's worst repeat beats the baseline's best, or the reverse). This is a conservative range check, not a significance test. Negative and null results are reported as they are.

## Run validity
- Exit codes: 0 = no task error or timeout (tasks may fail); 1 = at least one task error or timeout (all reports and `summary.json` still written); 2 = abort (bad arguments, held-out gate, invalid bundle, unknown task id). A missing `summary.json` means no evidence.
- `partial = true` means the run used `--task-id` (a subset). Partial runs are for sanity checks only, never for accept/reject or headline numbers.
- Errors are rerun once outside the runner; a repeated error means the candidate is recorded as crashed and not judged. Failed and timed-out tasks count against the candidate. Timeouts are counted carefully because CPU noise or leftover processes can cause them.
- Fair comparison (enforced by `bench.compare`): same split, task list, model, provider, temperature, timeout, max steps and Hermes commit. Mixed runs are refused unless explicitly overridden, and then listed as warnings.

## Splits and held-out protocol
- `train` (`bench/config/train_manifest.json`, 12 tasks): visible to the variation agent. Failure summaries (`bench.summarize`) are train-only.
- `heldout` (`bench/config/heldout_manifest.json`, 4 tasks): sealed. Loaded only when `HERMES_BENCH_ALLOW_HELDOUT=1`. B1 runs the final evaluation once, on the frozen accepted artifact, after B2's evolution loop has stopped; B2's process never has the variable. No threshold, task or validator changes after held-out results are seen.
- Train tasks may be removed only for a proven validator defect (not agent variance) and the removal is recorded in `docs/team-b/decision_log.md`.
