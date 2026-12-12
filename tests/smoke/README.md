# Staging smoke track

Automated browser smoke tests for Hermes staging VMs. The runner is pure
Playwright — **no LLM is ever called while testing**. These tests check that a
deployed dashboard renders and enforces its auth wall; the judgement-based
cases (does a reply make sense) stay in the human plan
(`docs/smoke-test-plan.md`).

## What runs

Nine specs in `specs/`: login page + auth-wall enforcement (4), sidebar
navigation and uncaught page-error watch (2), core page renders (3). Zero
retries — a flake is a finding.

## Layout contract (both staging VMs)

| Path | Purpose |
| --- | --- |
| `~/.config/direwolf/push.env` | mode 600; `DIREWOLF_URL` + `DIREWOLF_INGEST_TOKEN` only (never the read token, never argv) |
| `~/TESTING-CREDENTIALS.txt` | mode 600; dashboard test-user line (`... password: ...`) |
| `~/staging-smoke/` | runner working copy; used automatically when `tests/smoke/node_modules` is absent |
| `~/bin/run-<track>-smoke.sh` | sets env (`DIREWOLF_TRACK=main\|nmm`, node PATH, chromium libs), gates on port ownership, runs suite, pushes result |
| `~/bin/deploy-<track>.sh` | ff-only pull → restart dashboard user unit → **ownership gate** → health poll → smoke → re-gate |

## Port-ownership gate (`port-owner-gate.sh`)

A `curl 200` does not prove the supervised deploy is healthy. On
staging-nmm a foreign system-scope unit served a fully green dashboard on
`:9119` while the monitored user unit crash-looped on
`BACKEND_PORT_IN_USE` — a browser suite that asserts only on page behavior
certifies the squatter. So deploys and smoke runs are gated on ownership,
not HTTP: the user unit's `MainPID` must be the **sole** pid listening on
the smoke port (`ss -ltnp`), before the suite starts and again after it.
A failed gate skips Playwright (stale results are never trusted), pushes a
red report whose `port-ownership` test carries the diagnosis, and flips the
verdict. The nightly timer runs the same gate: an unattended squatter makes
the track red instead of silently green.

Once this directory is deployed on a VM (`tests/smoke/` with `npm ci` done),
the runner scripts prefer it over `~/staging-smoke/`. `package-lock.json` is
tracked, so `npm ci` is the pinned provisioning command: every checkout
resolves the identical tree (`@playwright/test` 1.65.2, exact pin). Never run
`npm install` in a deployed checkout — rewriting the lock dirties the tree
and the deploy scripts' dirty-guard refuses it; if deps change, update the
lock in a PR and let the deploy land it.

## Track isolation

Reports go to direwolf (`elight/direwolf`) as
`{track, sha, timestamp, client_run_id, tests[]}` with
`client_run_id=<track>-<sha>-<utcepoch>`. A green `nmm` run is stored under
`track=nmm` and never appears in `track=main` queries — the poller gate for
merging into `main` only ever sees the `main` track.

## Running locally

```bash
npm ci
npx playwright install chromium
SMOKE_BASE_URL=http://127.0.0.1:9119 \
SMOKE_USER=test SMOKE_PASSWORD=*** \
npx playwright test
```

`push-report.mjs` additionally needs `DIREWOLF_URL`,
`DIREWOLF_INGEST_TOKEN`, `DIREWOLF_TRACK`, `SMOKE_SHA` (see the VM runner
scripts for sourcing them without leaking tokens into argv or process env
dumps).
