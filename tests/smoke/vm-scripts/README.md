# vm-scripts/ — VM-side deploy + smoke runner entry points

These are the two scripts that live on each staging VM and drive the smoke
track end-to-end. They were proven live on staging-nmm (VM 121) in
t_2a74b08b and are kept here so the deployed bytes are durable and reviewable
(not scratch-workspace copies). The SAME bytes run on every staging VM:

* `deploy-staging.sh` — fast-forward the tracked branch onto the VM, restart
  the dashboard unit, gate on PORT OWNERSHIP (never HTTP), write
  `~/.hermes/DEPLOYED.json`, then exec the runner and re-check the gate.
* `run-staging-smoke.sh` — the smoke entry point: source the port-ownership
  gate, pre-gate, run `npx playwright test` against the repo suite in
  `tests/smoke/` (auto-selected once its `node_modules` exists; otherwise the
  working copy in `$SMOKE_DIR`), post-gate, push the report to direwolf even
  when RED.
* `track.env.example` — the per-VM wiring file. Each VM keeps its own copy at
  `~/.config/staging-smoke/track.env` (see below). Lines use `${VAR:-default}`
  so the process environment always wins — that is what makes an ad-hoc
  forced-red proof run (`SMOKE_UNIT=nonexistent.service ...`) possible.

## Track identity is never hardcoded

Per-VM identity comes from `~/.config/staging-smoke/track.env`:

| key | VM 121 staging-nmm | VM 120 staging-main |
| --- | --- | --- |
| `DIREWOLF_TRACK` | `nmm` | `main` |
| `SMOKE_UNIT` | `hermes-dashboard.service` | `staging-dashboard.service` |
| `SMOKE_BRANCH` | `nmm` | `main` |

The scripts REFUSE to run when a required identity value is empty (fail
closed): a runner that guesses its track launders a green across tracks, and
`?track=<other>` must never be satisfiable by this VM's runs.

## Per-VM wiring (deployed layout)

* Resident copies live in `~/bin/` (`deploy-staging.sh`,
  `run-staging-smoke.sh`) — `~/.hermes/bin`-style resident-copy doctrine: a
  ref reset on the repo checkout must never leave the timer with no runner.
  They are byte-identical to this directory; the repo copy is the source of
  truth, refresh after landing changes here.
* `run-nmm-smoke.service` (VM 121) `ExecStart=%h/bin/run-staging-smoke.sh`,
  nightly 03:30 UTC. VM 120's nightly (`staging-smoke.timer`, 03:17 UTC)
  still drives the pytest lane in `deploy/staging/` (t_0f0c3c1c); wiring the
  JS twin into that timer is a separate decision — until then VM 120 runs
  this runner manually/for proofs.
* The direwolf ingest token stays where it always was:
  `~/.config/direwolf/push.env` (mode 600, `DIREWOLF_URL` +
  `DIREWOLF_INGEST_TOKEN`), sourced by the runner, never argv.

## One-time provisioning per VM (userland, no root)

1. Node 22 tarball → `~/.local/lib/nodejs/node-current` (scripts export
   their own PATH; `~/.bashrc` is never touched).
2. `npm ci` once in `~/.hermes/hermes-agent/tests/smoke` with the
   step-1 node (the tracked `package-lock.json` pins the tree; generated
   and verified with node 22.23.5 / npm 10.9.9) — the runner then
   auto-switches `SMOKE_DIR` to the repo copy (falls back to `$SMOKE_DIR`
   working copy if `node_modules` is missing). VMs provisioned earlier
   with `npm install --no-package-lock` resolve the same versions;
   re-provision with `npm ci` at convenience, not urgency.
3. `npx playwright install chromium` (shared `~/.cache/ms-playwright`).
4. Browser system libs extracted userland under `~/.local/pw-libs/extract`
   (or `~/.hermes/tools/browser-libs` — both are probed).
5. `~/.config/staging-smoke/track.env` from `track.env.example` (see table).

## Proof runs (the acceptance contract)

Forced-red skip path (must NOT run Playwright, must still report):

```
SMOKE_UNIT=nonexistent-proof.service ~/bin/run-staging-smoke.sh
# expect: PRE-GATE FAIL + "Playwright skipped", direwolf row tests=1 failed=1
# (named port-ownership failure), artifact HTTP 404, runner exit 1
```

Green full run:

```
~/bin/run-staging-smoke.sh
# expect: gate OK, 9 specs green, post-gate OK, direwolf row passed with
# both port-ownership gate rows, artifact 201, exit 0
```

## History this repo copy must not lose

`run-staging-smoke.sh` carries the PRE_RC dead-code fix (2026-12-09): the
pre-gate loop must set the success flag ONLY in the success branch —
`PRE_RC=$?` after a false `if` with no else exits 0, which made nightly
direwolf id=20 push a fake gate pass plus 9 fake greens while the supervised
unit was dead. The regression comment sits at the loop. Never "simplify" it
back.
