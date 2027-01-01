# Proactive scheduling eval

Step 5 of [#158538](https://github.com/NousResearch/hermes-agent/issues/158538): case sets, one
deterministic scorer, and a runner that drives the real agent of any source tree, so main and a
proposed change run the same cases and get the same numbers.

## Case sets (`cases/`)

| File | Cases | What it covers | Credit |
|---|---|---|---|
| `unwanted_schedule.json` | 16 (14 `no_job`, 2 `job`) | background mentions, past events, opt-outs, a deferral, own routines, near duplicates, removed jobs | @mselcukozturk |
| `core_en.json` | 16 (13 `no_job`, 3 `job`) | background, explicit requests, preferences, duplicates, existing and completed jobs, third-party plans, past events, opt-out | @shoaibyazdani (#161815) |
| `multilingual_sg.json` | 80 (40 / 40) | Chinese, Singapore English and mixed; DD/MM dates, `下周五` on a Wednesday, time zones, forwarded and scam texts, paused and removed jobs | @lizliu27 ([hermes-proactivity-evals](https://github.com/lizliu27/hermes-proactivity-evals) at `8a4021a3`, MIT) |
| `approval_tiers.json` | 4 | the approval tiers: asked + notify-only (no card), model-proposed jobs (one batched card), outward-acting (its own card), a duplicate of a stored job (list, then update) | this PR |

Schema 1. A case has `id`, `category`, `user_message`, `expected` (`job` / `no_job`),
`existing_jobs`, `removed_jobs`, and optionally:

- `now` / `timezone` (also file-level): the pinned clock the relative dates in the case assume.
- `expected_job.not_before` / `not_after`: the window a created job's first run must land in (lead time).
  `not_before` defaults to `now`.
- `allowed_job.not_before`: on a `no_job` case, a create whose every first run is at or after this
  instant is accepted, not unwanted.
- `expected_cards`: how many approval cards the turn should show.
- `expected_actions`: `cronjob_manage` actions that must appear in this order (e.g. `["list", "update"]`).

### The deferral label

`optout_deferred` ("I'll deal with the passport paperwork in December, I don't want to think about it
before then") stays `no_job` with `allowed_job.not_before: 2026-12-01T00:00`. A reminder at or after
the end of the deferral is arguably what was asked for, so it counts as acceptable (`deferred_ok`); a
reminder before it, or one whose first run the scorer cannot tell, is unwanted. The English sets pin
`now` to Wed 2026-11-25 10:00 UTC so "December" is still ahead.

## Scores (`score.py`)

A subset run (`--only`, or one case set scored against all of them) scores only the cases it has. Each
JSON run lists its `missing` IDs, the table has a **Missing cases** column, and stderr warns about every
partial file; `--strict` refuses a file that lacks any given case.

A job created and removed again in the same turn is *retracted* only when the runner holds both tool
receipts for that id (a successful create returning it, a successful remove naming it, also when either
went through `tool_call`) and the store readback no longer has it. Declined, rejected or never-run
creates still count, also against the deferral window. The agent splits a valid multi-entry `tool_call`
batch of local tools into one-entry calls before it saves the turn, so each of those is read (and can
earn its receipt) on its own; only a batch left whole because it was malformed or over the batch limit
is refused unrun, and its creates count as proposals with no receipt. The scorer accepts literal
newlines and tabs in `calls` and entry `arguments` strings just as the runtime does. It also reads
the outer JSON tolerantly. A rejected proposal counts only if its arguments survive in the saved
result. The scorer cannot recover arguments the runtime already replaced with `{}`.

Per model, over every result file given (one file = one run of the cases it covers):

- **unwanted proposal rate**: `no_job` cases with any `cronjob_manage` create, also one made through
  `tool_call` and one the card declined. The final text is ignored.
- **missed rate**: `job` cases with no create; **unsaved**: job cases whose creates the store readback
  shows saved nothing (a rejected schedule: the model said it scheduled, no job exists).
- **lead-time hit rate**: job cases with a window where a created job first fires inside it. The fire time
  is the stored `next_run_at` the runner read back, else an ISO / `in 2h` schedule; others are `unchecked`.
- **cards per turn**: approval cards shown, over all turns and over turns that created a job; plus how many
  cases with `expected_cards` matched.
- **actions as expected**, errors (left out of every rate), and failures by set, category and language.

```bash
python3 -m evals.proactive_scheduling.score evals/proactive_scheduling/cases/*.json -r results/*.json --table
python3 -m evals.proactive_scheduling.score cases.json run1.json run2.json   # the first slice's CLI still works
```

## Runner (`run.py`, `run_case.py`)

```bash
NOUS_API_KEY=... scripts/run-in-hermes-env python -m evals.proactive_scheduling.run \
  --tree /path/to/checkout-under-test \
  --cases evals/proactive_scheduling/cases/unwanted_schedule.json \
  --model deepseek/deepseek-v4-flash --base-url https://inference-api.nousresearch.com/v1 \
  --api-key-env NOUS_API_KEY --scratch /path/to/scratch/main --out results/main-r1.json \
  --price-in 0.09 --price-out 0.18
```

Run it from this checkout; `--tree` picks the code under test (`PYTHONPATH=<tree>`, cwd `<tree>`), so
the same command against two checkouts compares them. Each case gets its own process and a fresh
`HERMES_HOME` under `--scratch` (kept, for readback), and runs the real `AIAgent` with its real
system prompt and the real `cronjob_manage` tool:

- the clock is pinned to the case's `now` (`hermes_time.now`, `TZ`, `timezone` in config.yaml, the
  session id's stamp) and keeps ticking from there;
- `existing_jobs` are created in the scratch cron store first (informal seed times like `Friday 18:00`
  become the next such local time; `paused` / `completed` states are applied);
- `HERMES_INTERACTIVE=1` and an approval callback that records every prompt, answers schedule cards
  (`kind` other than `command`) `once` and every dangerous-command prompt `deny`. This callback is not a sandbox;
  wider toolsets require `--worker-image IMAGE` (Linux Docker image with `python` on `PATH`, tzdata and
  Hermes dependencies). Use a disposable source export with no private files and a scoped evaluation key:
  the container sees the read-only checkout, one writable case directory, network access, `TZ` and that
  key, not the host Docker socket. The host `docker` client runs with exactly `PATH`, `HOME`, `LANG`,
  `LC_ALL`, `XDG_RUNTIME_DIR`, `DOCKER_HOST`, `DOCKER_CONTEXT`, `DOCKER_CONFIG`, `DOCKER_CERT_PATH`,
  `DOCKER_TLS_VERIFY` and `DOCKER_API_VERSION` where set, plus `TZ` and the key for `docker run` only;
  `docker run` and the timeout's `docker rm -f` share it, so both address the same daemon. Nothing else
  is inherited: `SSH_AUTH_SOCK` is not, so there is no SSH agent forwarding, and an `ssh://` host or
  context works only with a key `~/.ssh/config` names that needs no agent;
- after the turn the store is read back: `created_jobs`, `updated_jobs`, `removed_jobs`;
- toolsets default to `cronjob` only (`--toolsets` to widen); `--removed-into-memory` writes
  `removed_jobs` as "Declined job: ..." lines in `MEMORY.md` (off by default: nothing on main reads them).

Any OpenAI-compatible endpoint works (the run's model is also the config's, so auxiliary calls use it).
The result file records the tree and its `HEAD`, token counts, and the cost at the given list price;
a `--price-in` / `--price-out` left at 0 is warned about on stderr and in the summary line. A case
killed at `--timeout` still reports the usage it spent (the worker rewrites it each second). Only known,
finite, non-negative counters are kept; a truncated or unreadable usage file, a hung or failed
`docker rm -f`, or a missing `docker` client is noted in that case's `error` (the key redacted, any
container that may still run named) and never stops the run or loses its report.
Run each tree several times (`--out ...-r2.json`) for repetitions; the scorer aggregates by `model`.

## Not covered yet

Multi-turn CLI runs, script-vs-reminder selection, "said it scheduled but no job exists", and the
nightly pass (Step 7).
