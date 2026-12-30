---
title: "Chronos Managed-Cron Contract"
description: "Agent ↔ NAS wire contract for the Chronos cron provider"
---

# Chronos managed-cron — agent ↔ NAS wire contract

**Status:** authoritative wire spec for the Chronos cron provider.
**Audience:** the NAS-side implementer of the `agent-cron` endpoints
(`nous-account-service`) and anyone debugging the managed-cron path.

Chronos lets an idle hosted gateway **scale to zero**. On single-profile
hosts NAS arms one trigger per job and calls the agent to run the job.
When multiple profiles share the registry, NAS can instead
[wake the host](#host-wake-for-the-built-in-ticker) before the next deadline.
The built-in ticker runs those jobs.

The external scheduler NAS uses to implement the one-shots is an **internal NAS
implementation detail**. The agent never talks to it, never holds its
credentials, and never names it. The agent only knows the three NAS endpoints
below.

```
create/update/pause/resume/remove a cron job (agent side)
  │
  ▼
ChronosCronScheduler.reconcile()        ── agent computes next_run_at
  │  POST {portal}/api/agent-cron/provision   (auth: agent's Nous access token)
  ▼
NAS arms a one-shot for fire_at         ── NAS owns the scheduler + its creds
  │
  ⏰ at fire_at
  ▼
scheduler → POST {portal}/api/agent-cron/relay   (auth: scheduler signature, NAS-verified)
  │
  ▼
NAS mints a short-lived agent-audience JWT (purpose=cron_fire)
  │  POST {agent_callback_url}/api/cron/fire        (auth: that JWT)
  ▼
agent verifies the NAS JWT → store CAS claim → run_one_job → re-arm next one-shot
```

## Trust model (read this first)

| Hop | Who calls whom | Auth mechanism | Verified by |
|---|---|---|---|
| 1 | agent → NAS (`provision`/`cancel`/`list`) | the agent's existing **Nous Portal access token** (Bearer) — for a hosted agent this is the **bootstrap-session token** NAS planted in `auth.json` (client `hermes-cli-vps`), NOT an `agent:*` client token | NAS (its normal agent-token path) |
| 2 | scheduler → NAS (`relay`) | the scheduler's request **signature** | NAS (the signature path it already has) |
| 3 | NAS → agent (`/api/cron/fire`) | a **short-lived NAS-minted JWT** (`aud=agent:{instance_id}`, `purpose=cron_fire`) | agent (PyJWT against NAS JWKS) |

> **Which token, exactly (hop 1).** A hosted agent never holds an `agent:{instance_id}`
> OAuth client credential — that shape is minted only by the interactive dashboard
> auth-code grant (a browser user). For all of its own outbound portal calls the
> agent uses the **bootstrap-session access token** (`resolve_nous_access_token`),
> minted under the bootstrap-only client `hermes-cli-vps` and seeded into the
> container on first boot. NAS therefore must resolve the calling agent's instance
> id from EITHER an `agent:{id}` client (self-hosted/dashboard callers) OR — for the
> bootstrap token — from `AgentInstance.bootstrapSessionId` matching the token's
> session id (`sid`), org-scoped. The fire JWT minted at hop 3 still carries
> `aud=agent:{instance_id}` regardless. (Gating hop 1 on an `agent:*` client alone
> 403s every real hosted-agent provision — see `src/server/agent-cron/instance-auth.ts`.)

Why NAS-mediated rather than scheduler→agent direct: the scheduler signs with
**NAS's** keys, which the agent does not (and should not) hold. The agent can
only verify a **NAS-minted** token — a trust path it already has. This keeps
all scheduler credentials inside NAS. (Full rationale: the plan's DQ-4.)

No new secret is introduced on the agent: hop 1 reuses the token the agent
already uses for the portal, and hop 3 reuses the NAS-JWT verification the agent
already performs.

---

## Endpoint 1 — `POST /api/agent-cron/provision`  (agent → NAS)

Arm (or re-arm, idempotently) exactly one one-shot for a job.

- **Auth:** `Authorization: Bearer <agent Nous access token>`. NAS validates via
  its normal agent-token path and scopes the row to the calling agent/org.
- **Request body:**
  ```json
  {
    "job_id": "ab12cd34",
    "fire_at": "2026-06-18T12:34:56+00:00",
    "agent_callback_url": "https://agent-xyz.fly.dev",
    "dedup_key": "ab12cd34:2026-06-18T12:34:56+00:00"
  }
  ```
  - `fire_at` — ISO 8601, **agent-computed**. May be sub-minute in the future;
    NAS must honor second-granularity (the agent owns the time, so there is no
    1-minute scheduler floor).
  - `agent_callback_url` — the agent's own publicly-reachable base URL. NAS
    POSTs `{agent_callback_url}/api/cron/fire` at fire time.
  - `dedup_key` — `"{job_id}:{fire_at}"` for ordinary jobs. The reserved
    [host alarm](#host-wake-for-the-built-in-ticker) uses a replacement token.
    NAS **upserts by `(agent_id, job_id)`**
    so re-arming the same fire is idempotent (no duplicate one-shots). A new
    `fire_at` for the same `job_id` replaces the prior arm.
- **Action:** arm one one-shot to fire at `fire_at`, destined for the NAS
  **relay** route (Endpoint 3) — NOT the agent directly, so NAS stays in the
  loop to mint the agent JWT. Persist `(agent_id, job_id, schedule_id,
  agent_callback_url)`.
- **Response:** `200 {"schedule_id": "<opaque>"}`.

## Endpoint 2 — `POST /api/agent-cron/cancel`  (agent → NAS)

- **Auth:** same as Endpoint 1.
- **Body:** `{"job_id": "ab12cd34"}`.
- **Action:** cancel the armed one-shot for `(agent_id, job_id)` and delete the
  row. Idempotent — cancelling an unknown job is a 200 no-op.
- **Response:** `200 {"ok": true}`.

## Endpoint 3 — `POST /api/agent-cron/relay`  (scheduler → NAS, the fire relay)

- **Auth:** the scheduler's request **signature**, verified by NAS with the
  signature path it already has. This is the trust boundary for the fire — a
  forged relay call must be rejected here.
- **Action:**
  1. Look up `(agent_id, job_id) → agent_callback_url` from the persisted row.
  2. Mint a **short-lived** JWT: `aud = "agent:{instance_id}"`,
     `iss = {portal_url}`, `purpose = "cron_fire"`, small `exp` (≈60–120s),
     signed with NAS's normal asymmetric signing key (published via JWKS).
  3. `POST {agent_callback_url}/api/cron/fire` with
     `Authorization: Bearer <that JWT>` and body `{"job_id": "...", "fire_at": "..."}`.
  4. Treat a non-2xx agent response as a **retryable** failure (let the
     scheduler retry the relay). The agent's store CAS de-dupes a double fire,
     so retries are safe.
- **Response to the scheduler:** return 2xx for an accepted job (202). The
  [host wake](#host-wake-for-the-built-in-ticker) contract also requires NAS to
  treat HTTP 200 with `status: awake` as final. Verify this in hosted staging.

---

## Inbound `POST /api/cron/fire`  (NAS → agent) — agent side, already implemented

NAS calls this endpoint in Endpoint 3 step 3. Ordinary job fires take two hops on
hosted deployments. A verified wake-only request ends at the first hop.

1. **Dashboard app** (`hermes_cli/web_server.py`) — the agent's only public
   HTTP surface (the Fly proxy exposes exactly one port, the dashboard's). It
   is in `PUBLIC_API_PATHS` so the dashboard cookie gate lets the bearer-JWT
   callback through to the verifier. The dashboard verifies the JWT, resolves
   the job's agent, then **hands** the fire to hop 2 with the NAS bearer
   preserved — it does NOT execute the job itself.
2. **Gateway `cron-fire` control-socket verb** (`gateway/cron_fire.py`) — the
   gateway's owner-only local control socket, which every running gateway
   binds, so the hop does not depend on the API server channel (it may be off
   or have no key). The active cron provider re-verifies the JWT
   (`CronScheduler.verify_fire`, defense in depth) and the job runs with the
   gateway's **live platform adapters**, which is what makes delivery work for
   relay-fronted logical platforms and E2EE rooms (the standalone send path can
   serve neither). Self-host API-server deployments that point the callback at
   the api_server directly reach its `POST /api/cron/fire` route instead
   (`gateway/platforms/api_server.py`), with the same admission rules.

Gateway unreachable from hop 1 (scale-to-zero wake still booting, restart
window, gateway stopped) → the dashboard returns **503** and NAS retries
(non-2xx = retryable, below); the store CAS de-dupes the eventual double fire.
There is deliberately no in-dashboard execution fallback. The verifier is
`plugins/cron_providers/chronos/verify.py`.

- **Auth:** `Authorization: Bearer <NAS-minted JWT>`. The agent verifies:
  - signature against the NAS JWKS (`cron.chronos.nas_jwks_url`),
  - `aud` == `cron.chronos.expected_audience` (this agent's
    `agent:{instance_id}`),
  - `iss` == `cron.chronos.portal_url`,
  - `exp` / `nbf` (30s leeway),
  - `purpose == "cron_fire"` — a general agent JWT (no/other purpose) is
    rejected so it can't be replayed against this endpoint.
- **Body:** `{"job_id": "ab12cd34", "fire_at": "..."}`. `fire_at` names the
  slot the fire was armed for; the dashboard forwards it to the gateway.
- **Behavior:**
  - invalid/missing/forged/expired/wrong-aud/wrong-purpose token → **401**, no
    execution.
  - missing `job_id` → **400**.
  - reserved [host wake](#host-wake-for-the-built-in-ticker) ID → **200**
    with `status: awake` after verification. No profile lookup, job claim or
    gateway forwarding. This acknowledges the HTTP request only.
  - the `cron-fire` verb on a gateway running the built-in ticker (more than
    one profile, below) → **200 `{"status": "gone"}`**, nothing claimed: that
    ticker runs the job.
  - gateway still starting (a scale-to-zero wake) → the fire waits up to 7 s,
    counted from receipt, for the gateway to finish starting. If it doesn't, or
    a drain begins meanwhile → **503** `{"error": "gateway unreachable; retry"}`
    with `Retry-After: 60`, nothing claimed (NAS retries).
  - valid → **202 `{"status": "accepted", "job_id": "..."}`** immediately, and
    the job runs in the background. 202-before-run means a long agent turn never
    trips the relay's HTTP timeout.
- **At-most-once:** the agent claims the job with a store-level compare-and-set
  (`claim_job_for_fire`) before running. A relay/scheduler retry that arrives
  while the first fire is in flight (or after it completed) loses the claim and
  does not double-run: after completion the claim is gone, so the retry's
  `fire_at` is what identifies it. A slot whose run is still in flight or
  completed answers **200 `{"status": "duplicate"}`**. That covers a hand-off
  the dashboard timed out on (503) while the gateway was still waiting on a
  busy ledger and then ran the fire anyway. A fire without `fire_at` keeps the
  claim-only check.

---

## At-most-once & re-arm semantics

- **Recurring (cron/interval):** on fire, the agent advances `next_run_at`
  (under its store lock) as part of the claim, runs the job, then re-provisions
  a one-shot for the new `next_run_at`. A duplicate relay for the old `fire_at`
  finds the claim taken / time advanced and is dropped.
- **One-shot (`30m`, `+90s`, etc.):** fires once; `mark_job_run` marks it
  completed. No re-arm.
- **`repeat.times = N`:** `mark_job_run` deletes the job at the limit, so
  `get_job` returns `None` after the final fire → the agent does **not** re-arm
  → the schedule stops cleanly with no orphaned one-shot.
- **Multi-replica agents:** the store CAS makes the fire at-most-once across N
  gateway replicas sharing one `HERMES_HOME` — exactly one replica runs each
  fire.

## Reconcile (self-healing)

The agent reconciles desired (`jobs.json`) vs armed on:
- `start()` (gateway boot / wake),
- every successful job mutation (`on_jobs_changed`),
- piggybacked after each fire (re-arm).

Reconcile arms missing/changed-time jobs and cancels orphans. A missed
provision (transient NAS error) self-heals on the next reconcile. There is **no
periodic wake** of a sleeping agent — that would negate scale-to-zero.

The agent keeps no record of what NAS holds. It asks for the full armed list only
from a cold provider, before that reconcile arms anything, and the provider's own
map is per process. `GET /api/cron/jobs` therefore only marks jobs configured to use
an external scheduler (`external_scheduler: true`), and only on a single-profile host
where the built-in ticker has not run lately. It loads no provider and makes no NAS
call.

## Host wake for the built-in ticker

The multi-profile fallback retains an external provider as a wake source only
when its `supports_ticker_wake` property returns `True`. Chronos implements
[`register_ticker_wake` and `unregister_ticker_wake`](./cron-internals.md#wake-the-fallback-ticker)
with the existing provision and cancel endpoints. Plain local
tickers, unavailable-provider fallbacks and existing third-party plugins keep
their prior suspend policy. Single-profile Chronos continues to arm jobs directly.

Before requesting scale-to-zero, the fallback ticker can use the same provision
endpoint for one **wake-only** alarm across the instance. Reserve
`__hermes_ticker_wake_v1__` as the job ID. This requires NAS to accept the ID,
upsert by instance and ID, and reach a callback URL that resumes the gateway.

For this reserved ID, `dedup_key` is `"{job_id}:{replacement_token}"`. The
provider creates a random token for a new alarm, reuses it for consecutive
requests for the same instant and callback URL, and discards it on cancellation.
A new callback URL requires a fresh receipt even at the same instant. Without
a callback URL the gateway stays awake while work is pending. Moving from T1
to T2 and back to T1 must replace T2, even if NAS retains the first T1 receipt.
After a process restart a fresh token still targets the same instance and ID.
Hosted rollout requires verifying that NAS accepts these keys and maintains
one alarm per instance and ID.

A successful provision must confirm the currently armed time and callback.
An older provision or cancellation that timed out must never move or delete
a newer confirmed alarm. The replacement token identifies retries but does
not order them. Before rollout, delay each operation past the client timeout,
confirm a replacement, then let the older request finish. Verify that the
replacement remains active and wakes the full gateway. A cached receipt
alone cannot establish this.

The gateway checks the homes its ticker serves, new shared profiles awaiting
rescan, and standalone profiles with a separate running local ticker. Emergency
pauses and profiles run elsewhere by plugins suppress the affected deadlines.
The guard checks the execution ledger read-only for completed one-shots. It skips
stale claims only when the due scan would abandon the occurrence. Live claims,
catch-up work and recovery after a store outage remain protected. Unclaimed
misses still need a tick to record their outcome.

The gateway requests a wake 60 seconds
before the earliest runnable deadline. It stays awake if the deadline is within 105
seconds, including a 45-second margin for the suspend request and freeze.
A missing or invalid `schedule_id` also keeps the ticker awake. The gateway checks
the deadline again after the relay acknowledges dormancy. Failed registration
uses the suspend refusal backoff while keeping the machine awake. A deterministic
`403 invalid_client` stops further provisioning on that provider instance.
The fallback ticker is already running, so no second ticker is started.
An unreadable schedule or a broken recurring job with no usable deadline can
keep the gateway awake until repaired. A persistent hold logs a warning after
five minutes. Test service compatibility before enabling this behavior across
a fleet. A rejected alarm can otherwise keep every affected instance running.

Both HTTP handlers verify the normal NAS token and acknowledge this ID with
HTTP 200 and status `awake` before looking up a profile or job. The request
itself wakes the host. Retries and stale alarms cannot execute work. Ordinary
job reconciliation ignores the reserved ID. The next idle attempt replaces
the alarm or cancels a known stale one when no work remains.

## Config (agent side)

All non-secret (`cron.chronos.*` in `config.yaml`); the agent holds no scheduler
credentials. For hosted agents NAS sets these at provision time:

| key | meaning |
|---|---|
| `cron.provider` | `"chronos"` to activate (empty = built-in ticker) |
| `cron.chronos.portal_url` | NAS base URL (also the expected JWT `iss`) |
| `cron.chronos.callback_url` | the agent's own public base URL for NAS→agent fires |
| `cron.chronos.expected_audience` | this agent's JWT `aud` (`agent:{instance_id}`) |
| `cron.chronos.nas_jwks_url` | NAS JWKS for verifying the fire JWT |

NAS writes these into the **root** Hermes home's `config.yaml` only
(`HERMES_HOME=/opt/data` on hosted agents) and checks them there. They describe
the machine, not an agent, so arming and both fire verifiers read every
`cron.chronos.*` key from the root config for every agent, whether a request
runs in a multiplexed `/p/<profile>/` scope or the process was launched as an
agent (`plugins/cron_providers/chronos/settings.py`). A named agent's own
copy, taken when it was cloned or imported (possibly from another agent, or
before a host move), is ignored. `cron.provider` is still read from the active
agent.

If `callback_url` / `portal_url` is blank or the agent has no Nous login,
`is_available()` returns False and the resolver falls back to the built-in
in-process ticker — cron never loses its trigger.

**Identity rejection at runtime (`403 invalid_client`).** `is_available()` is
config-only, so it cannot tell whether the stored Nous token is the identity NAS
maps to a provisioned instance (hop 1 above). When `provision` answers 403
`invalid_client` — the token in `auth.json` is a plain `hermes-cli` user login
rather than the `hermes-cli-vps` bootstrap session or an `agent:*` client — the
rejection is deterministic for the life of that credential: every arm, re-arm
and `list` would fail the same way, and a `hermes auth` re-login makes it
permanent (it *replaces* the bootstrap session; only NAS can re-mint one). The
provider therefore logs ONE warning naming that remedy, stops calling NAS, and
starts the built-in ticker for the rest of the process so jobs keep firing on
time instead of only through the late misfire sweep
(`cron.misfire_grace_minutes`). Transient failures (5xx, transport) do not
degrade; the next reconcile retries them.

**More than one profile.** NAS has one registry per instance. Every installed
profile counts, including standalone and parked profiles. Once two profiles
share the registry, `effective_cron_scheduler()` selects the built-in ticker.
The gateway cancels per-job triggers on a best-effort basis at startup or on
the first rescan that sees a second profile. It stays on the ticker until
restart. The only alarm it may register for this fallback is the
[host wake](#host-wake-for-the-built-in-ticker).

## Escape hatch (not default)

The inbound `/api/cron/fire` verifier is pluggable (`get_fire_verifier()`). If
relay volume through NAS ever saturates, a direct scheduler→agent mode with a
per-job NAS-minted cron-key can replace the NAS-JWT verifier with **no change to
the webhook handler**. NAS-mediated (this contract) is the default.
