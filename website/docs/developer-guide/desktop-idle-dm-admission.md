---
title: "Idle Desktop DM Admission: persistent lease, offline queue, error split"
sidebar_label: "Idle DM admission fix"
---

# Idle Desktop DM Admission

> **Audience:** Gateway, tooling, and persistence maintainers
> **Source files:** `hermes_cli/active_sessions.py`, `tui_gateway/session_lifecycle.py`, `tools/bot_mode_dm.py`, `tools/bot_live_delivery.py`, `tools/bot_failure_reasons.py`, `gateway/session_bot.py`, `gateway/session_bot_mailbox.py`, `persistence/sqlite/authority/_admission_store.py`, `persistence/authority/vocabulary.py`, `persistence/core/errors.py`
> **Fixes:** [#152459](https://github.com/NousResearch/hermes-agent/issues/152459)
> **Last updated:** 2026-11-29

## Problem

A Bot Chat DM addressed to a **desktop local-DM seat** is undeliverable while that
seat is idle — the chat is open in the desktop app and the profile is loaded, but no
turn is in flight. The sender observes a terminal, misleading failure and the message
is not held anywhere:

- The sending seat reports `admission_conflict`, a refusal that means "a receipt for
  this delivery id already exists with different fields" — a receipt-rewrite / sender-retry
  guard, not "your target is idle."
- `runtime/active_sessions.json` carries a lease entry only in a narrow window around
  input admission; when the seat is idle the file is empty.
- `session_admissions` in the profile store contains **zero bot principals** — the DM
  was never admitted, so nothing is queued.
- The gateway mailbox for the seat shows no inbound delivery for the failed send.

The same defect is invisible when the seat is busy: a live turn holds a lease and
admits the DM normally. The failure is specific to the **idle-but-open** window.

## Root cause (three independent defects)

1. **Transient lease.** `hermes_cli/active_sessions.py` implements a file-backed lease
   registry whose entries record `pid` + `process_start_time` and are reaped by
   `_prune_dead`. The primitive is persistent in shape, but the desktop local-DM seat
   only *holds* the lease while a turn is in flight; it is released when the turn ends,
   so an open-but-idle seat shows no entry. Gateway-managed Bot Chat sessions hold their
   lease for the session's lifetime. **That asymmetry is the core defect** (§1).
2. **No offline fallback.** The admission path pins intent, resolves the canonical live
   owner, and delivers over the gateway RPC. When there is no live owner — or the seat is
   idle and not accepting input — the send fails and **nothing is queued**. The existing
   in-session queue (`admit_session_input`, `intent='queue'`, cap `ADMISSION_QUEUE_MAX`)
   only drains against a live session; there is no queue for a session that currently
   holds no lease (§2).
3. **Conflated error name.** `admission_conflict` is the receipt-rewrite / sender-retry
   guard — a *terminal* refusal. The genuine "no live target right now, but deliverable
   when the seat returns" condition is a *retryable* owner state. Today the two are not
   distinguished, so dashboards cannot tell a real receipt collision from an idle target
   (§3).

The three fixes compose: §1 makes an open seat *visible* as a live owner; §2 gives the
admission path a *durable, capped, exactly-once* offline queue for the window when it is
not; §3 gives operators a *name* for that window that is distinct from a receipt
collision. Any one of them is an improvement; all three together close the issue.

## Module mapping note

The fix references `admit_session_input`, which the upstream issue attributes to a
`hermes_state_runtime` module. In the current tree that function lives in
`persistence/sqlite/authority/_admission_store.py` (with its repository wrapper in
`persistence/authority/admissions.py`); the queue cap is the constant
`ADMISSION_QUEUE_MAX` in `persistence/authority/vocabulary.py`. Line numbers below are
pinned to the `fix/admission-conflict-idle-dm` branch of this repository and will drift
as the branch moves — treat the function name as the anchor, the line number as the
pointer.

---

## §1 Persistent lease

**Goal.** When a desktop local-DM seat is *open* (profile loaded, not explicitly
closed), it acquires and **holds** a persistent lease — `pid` + `process_start_time` —
for the life of the open seat, matching the gateway-managed Bot Chat lifetime. Release
happens only on explicit close or process death, never on turn end.

### Mechanism (what already exists)

`hermes_cli/active_sessions.py` already provides a persistent, pid-validated lease:

- `try_acquire_active_session(..., track_liveness=...)` — `active_sessions.py:571`.
  When `track_liveness` is set, the registry entry records `process_start_time`
  (`active_sessions.py:560`) and is probed on every read.
- `ActiveSessionLease` + `release()` — `active_sessions.py:487`, `:501`.
- `_prune_dead(...)` — `active_sessions.py:451`. Reaps entries whose `pid` is gone or
  whose `process_start_time` no longer matches the live process (`_pid_liveness`,
  `active_sessions.py:424`). This is the **process-death** reaper; it already gives
  death-driven release without any TTL.
- `release_active_session(...)` — `active_sessions.py:666`;
  `release_orphaned_leases(...)` — `active_sessions.py:777`;
  `active_session_liveness_guard(...)` — `active_sessions.py:836`.

The desktop surface already requests a liveness-tracked lease:
`tui_gateway/session_lifecycle.py:74-77` sets `track_liveness = (surface == "desktop")`
inside `_claim_active_session_slot` (`session_lifecycle.py:69`).

So the *primitive* is correct. The defect is **when** the desktop local-DM seat acquires
and releases it.

### What changes

The session lifecycle that drives the desktop local-DM seat must decouple the lease from
the turn:

- **Acquire on open, not on first turn.** Today the cap slot is claimed on the session's
  first real turn (`_ensure_active_session_slot`, `session_lifecycle.py:121`), and
  `session.create`/`resume` deliberately do not claim. For the desktop local-DM seat the
  lease must attach the moment the seat is open (profile loaded), independent of whether
  a turn is in flight, so an idle seat is a visible live owner.
- **Release on close or death, not on turn end.** The turn-end release path
  (`_release_hosted_room_turn_slot`, `session_lifecycle.py:349`) is gated to hosted-room
  sessions; the desktop local-DM seat must not route its lease through any turn-end
  release. Release is driven by:
  - **Explicit close** — the session finalize path already releases the slot
    (`_release_active_session_slot`, `session_lifecycle.py:334`) unless the desktop
    automatic-cleanup defers it (`session_lifecycle.py:495-498`).
  - **Process death** — `_prune_dead` (`active_sessions.py:451`) reaps the entry when
    the owning pid exits; no code change needed beyond not re-acquiring a dead pid.
- **Keep the pid + process_start_time identity check.** Retain `_is_same_writer`
  (`active_sessions.py:145`) and `_pid_liveness` (`active_sessions.py:424`) so a lease
  from a prior incarnation of the same session id is not mistaken for the current one.

Net effect: `active_sessions.json` shows an entry for the open desktop local-DM seat
**while it is idle**, and the entry disappears only when the seat is closed or its
process dies.

### Change sites

| File:line | Site | Action |
|---|---|---|
| `tui_gateway/session_lifecycle.py:121` | `_ensure_active_session_slot` | Acquire the desktop local-DM lease on seat open, not only on first turn. |
| `tui_gateway/session_lifecycle.py:74-77` | `_claim_active_session_slot` | Confirm `track_liveness=True` for the desktop local-DM seat (already set). |
| `tui_gateway/session_lifecycle.py:349` | `_release_hosted_room_turn_slot` | Ensure the desktop local-DM seat is **not** released on turn end (gated to `bot_room`). |
| `tui_gateway/session_lifecycle.py:334`, `495-498` | `_release_active_session_slot` / finalize | Release only on explicit close (and death via prune). |
| `hermes_cli/active_sessions.py:571` | `try_acquire_active_session` | API entry; no signature change expected. |
| `hermes_cli/active_sessions.py:451` | `_prune_dead` | Verify death reaping covers the idle desktop seat (already pid-validated). |
| `hermes_cli/active_sessions.py:145`, `424` | `_is_same_writer`, `_pid_liveness` | Preserve identity/liveness checks. |

### Acceptance criteria

- `active_sessions.json` contains an entry for the desktop local-DM seat **while the seat
  is idle** (open, no turn in flight), recording the owning `pid` and
  `process_start_time`.
- The entry is removed **only** on explicit close of the seat or on death of the owning
  process; it is **not** removed when a turn completes.
- A second seat in the same profile is not fenced out while the first seat is idle
  (the lease is per session, not per turn).

### Test plan

1. **Idle lease present.** Start a desktop local-DM seat; leave it open with no traffic.
   Assert `active_sessions.json` has an entry for that session with a valid `pid` and
   `process_start_time`. Repeat after a turn completes — the entry must persist.
2. **Death reaping.** With the seat idle and its entry present, kill the owning process
   (no clean close). Re-read the registry; assert `_prune_dead` removed the entry (the
   dead pid no longer resolves to a matching `process_start_time`).
3. **Explicit close.** Close the seat cleanly. Assert the entry is released and the
   session cap slot is returned to the pool.
4. **No turn-end release.** Run a turn to completion on the seat and assert the lease is
   still held afterwards (contrasts with the hosted-room per-turn release).

---

## §2 Offline queue

**Goal.** When `_admit_live_dm` finds no live owner — or the target is open but not
accepting input — **enqueue** the DM against the target session with receipt
`status=queued` (cap `ADMISSION_QUEUE_MAX`, matching the existing in-session queue). On
the next lease acquire / turn start for that session, **drain the queue exactly once**,
idempotent by delivery hash.

### Mechanism (what already exists)

The admission ledger already models a capped, FIFO, exactly-once queue:

- `admit_session_input(holder, *, epoch, principal_id, session_id, request_id, payload,
  intent='queue', ...)` — `persistence/sqlite/authority/_admission_store.py:61`.
  Returns `(row, created)`. Re-admitting the same `(principal, session, request_id)`
  with the same payload returns the existing row (`created=False`) — **this is the
  idempotency primitive** the drain relies on.
- Queue cap — `persistence/sqlite/authority/_admission_store.py:94`
  (`if queued >= ADMISSION_QUEUE_MAX: raise AuthorityRefusal('queue_full')`); the
  constant is `ADMISSION_QUEUE_MAX` in `persistence/authority/vocabulary.py`
  (currently **32**).
- Collision guard — same file, `admission_conflict` raised when an existing row for the
  key carries a different `payload_digest`. This is the *receipt-rewrite* semantic that
  §3 keeps.
- Receipt / pin lifecycle — `gateway/session_bot_mailbox.py`:
  `_write_receipt` (`:60`), `write_receipt` (`:79`), `read_receipt` (`:53`),
  `withdraw_pin` (`:99`), `requeue_pin` (`:122`), `refuse_pin` (`:140`),
  `wake_bot_receipts` (`:176`).
- The delivery path that must fall back to the queue — `tools/bot_mode_dm.py:566`
  `_admit_live_dm`: pins intent, resolves `find_canonical_live_owner`
  (`tools/bot_live_delivery.py:42`), then delivers over the gateway RPC
  (`gateway/session_bot.py:deliver` → `_deliver` → `_admit`,
  `gateway/session_bot.py:954`). Today a missing live owner raises
  `LiveTargetUnavailableError` (`tools/bot_mode_dm.py:516`, raised at `:583`/`:585`/`:622`)
  and nothing is queued.

### What changes

Route the no-live-owner / idle case into the existing admission queue instead of
failing open:

- **Enqueue on no live owner.** In `_admit_live_dm`
  (`tools/bot_mode_dm.py:566`), when `find_canonical_live_owner` returns no usable live
  owner for the target, admit the DM to the target session with `intent='queue'`
  (`admit_session_input`, `_admission_store.py:61`) so a `session_admissions` row exists
  with `status='queued'`, and write a receipt of `status=queued`. This is the offline
  fallback the path currently lacks.
- **Cap at `ADMISSION_QUEUE_MAX`.** The enqueue reuses the existing cap check
  (`_admission_store.py:94`). A full queue raises `queue_full` — a distinct, retryable
  refusal (in the owner-state set, see §3) — not `admission_conflict`.
- **Drain exactly once on the next lease acquire.** When the target session next
  acquires its lease / starts a turn (the §1 path in
  `tui_gateway/session_lifecycle.py`), the session reader claims queued admissions in
  FIFO order (existing claim path in `_admission_store.py`). Idempotency is guaranteed
  by the `(principal, session, request_id)` key plus `payload_digest`:
  a re-drain that re-admits the same delivery returns the existing row
  (`created=False`) rather than a duplicate, and a changed payload for the same key
  raises `admission_conflict` rather than silently double-delivering.
- **Receipt reflects the queue state.** The mailbox receipt for a queued-then-drained
  DM transitions `queued` → delivered as the owner settles it; `wake_bot_receipts`
  (`session_bot_mailbox.py:176`) already wakes the owner on new receipts.

Net effect: an idle DM is **held** in the ledger with a `queued` receipt and delivered
exactly once when the seat returns; a genuine collision (same delivery id, different
content) still fails with `admission_conflict`.

### Change sites

| File:line | Site | Action |
|---|---|---|
| `tools/bot_mode_dm.py:566` | `_admit_live_dm` | On no live owner, admit with `intent='queue'` and write a `queued` receipt instead of raising. |
| `tools/bot_mode_dm.py:583`, `:585`, `:622` | `LiveTargetUnavailableError` raise sites | Preserve for the *no store at all* case; add the enqueue fallback for the *idle* case. |
| `tools/bot_live_delivery.py:42` | `find_canonical_live_owner` | Distinguish "no store" (definite no-send) from "open but idle" (enqueue). |
| `persistence/sqlite/authority/_admission_store.py:61` | `admit_session_input` | Enqueue path (`intent='queue'`); existing idempotency + cap reused. |
| `persistence/sqlite/authority/_admission_store.py:94` | cap check | Enforce `ADMISSION_QUEUE_MAX` (32); `queue_full` refusal when full. |
| `persistence/authority/vocabulary.py` | `ADMISSION_QUEUE_MAX` | Single source of the cap value (do not hard-code 32 elsewhere). |
| `gateway/session_bot_mailbox.py:60,79` | `_write_receipt` / `write_receipt` | Write/transition the `queued` receipt. |
| `gateway/session_bot_mailbox.py:99,122,140` | `withdraw_pin` / `requeue_pin` / `refuse_pin` | Pin lifecycle for queued → delivered / refused transitions. |
| `gateway/session_bot_mailbox.py:176` | `wake_bot_receipts` | Wake the owner when the queued DM is admitted for drain. |
| `gateway/session_bot.py:954` | `_admit` | Admission entry that the drained delivery re-enters. |

### Acceptance criteria

- A DM sent to an idle desktop seat produces a `session_admissions` row for that seat
  with `status='queued'` and a mailbox receipt of `status=queued`. The message is not
  lost.
- When the seat next acquires its lease / starts a turn, the queued DM is delivered to
  the mailbox **exactly once**; no duplicate row and no duplicate receipt.
- Re-draining the same delivery (same `(principal, session, request_id)`, same payload)
  is a no-op (idempotent by the delivery hash).
- Enqueuing beyond `ADMISSION_QUEUE_MAX` (32) raises `queue_full` — not
  `admission_conflict`.
- A same-delivery-id message with **different** content still fails with
  `admission_conflict` (receipt-rewrite guard intact).

### Test plan

1. **Idle DM → queued.** Send a Bot Chat DM to an idle desktop seat. Assert a
   `session_admissions` row exists for the seat with `status='queued'` and the mailbox
   receipt reads `status=queued`.
2. **Drain exactly once.** Bring the seat live (start a turn / acquire its lease). Assert
   the DM appears in the mailbox **exactly once** — one delivery, one receipt, no
   duplicate admission row for the same `(principal, session, request_id)`.
3. **Idempotent re-drain.** Trigger the drain path a second time for the same delivery
   (same payload). Assert `created=False` is returned and no second delivery is written.
4. **Cap enforcement.** Enqueue `ADMISSION_QUEUE_MAX` (32) DMs to an idle seat, then one
   more. Assert the 33rd raises `queue_full` and is not admitted.
5. **Collision preserved.** Admit a delivery id with payload A, then attempt the same id
   with payload B. Assert `admission_conflict` (not a silent overwrite, not a duplicate).

---

## §3 Error-name split

**Goal.** Keep `admission_conflict` for the receipt-rewrite / sender-retry bug (existing
terminal semantics) and introduce **`no_live_target`** for the deliverable-when-returns
case (retryable owner state). Dashboards and senders must be able to distinguish a real
receipt collision from an idle target.

### Mechanism (what already exists)

Two refusal families already exist and must stay separate:

- **Terminal refusals** — the owner refuses and the sender must **not** resend the same
  id; the pin is refused (`refuse_pin`, `session_bot_mailbox.py:140`). `admission_conflict`
  belongs here. The receipt-rewrite guard raises it at
  `session_bot_mailbox.py:72` (`_write_receipt`) and at
  `persistence/sqlite/authority/_admission_store.py` (same key, different
  `payload_digest`). The `AuthorityRefusal` type is defined in
  `persistence/core/errors.py` (imported by the mailbox) — the class is not defined in
  the mailbox file.
- **Retryable owner-state refusals** — the owner is transiently unavailable; the pin is
  withdrawn so the same id may be resubmitted (`withdraw_pin`,
  `session_bot_mailbox.py:99`). The set is `_OWNER_STATE_REFUSALS` in
  `gateway/session_bot.py:36` and already includes `queue_full`, `runtime_draining`,
  `stale_epoch`, `not_found`, and others.

The sender-visible reason vocabulary lives in `tools/bot_failure_reasons.py`
(`RUNTIME_OFFLINE` `:17`, `HELD_NOT_SENT` `:45`, `AUTO_RETRYABLE` `:48`,
`delivery_failure_reason` `:133`). The "no live owner" error type is
`LiveTargetUnavailableError` (`tools/bot_mode_dm.py:516`).

### What changes

- **Introduce `no_live_target`** as a **retryable owner-state refusal** — add it to
  `_OWNER_STATE_REFUSALS` (`gateway/session_bot.py:36`) so the pin is withdrawn
  (resendable) rather than refused (final). This is the name for "the target has no
  live session right now, but the message is deliverable when it returns."
- **Route the idle case to `no_live_target`.** In `_admit_live_dm`
  (`tools/bot_mode_dm.py:566`), the "open but idle / no live owner, enqueueable" path
  must surface `no_live_target` (and, per §2, enqueue) rather than
  `LiveTargetUnavailableError` or `admission_conflict`. The "no store at all" path — a
  definite no-send — may keep `LiveTargetUnavailableError`.
- **Keep `admission_conflict` where it already means receipt-rewrite.** Do **not**
  change the guard at `session_bot_mailbox.py:72` or the same-key/different-digest guard
  in `_admission_store.py`; both stay `admission_conflict` (terminal). No new code path
  raises bare `admission_conflict` for the idle case.
- **Expose `no_live_target` to senders.** Add it to the
  `tools/bot_failure_reasons.py` reason vocabulary and to `AUTO_RETRYABLE`
  (`tools/bot_failure_reasons.py:48`), and map it through `delivery_failure_reason`
  (`:133`) so the sender sees a retryable, distinguishable reason.

Net effect: "target is idle, retry when it's back" reports `no_live_target` (retryable,
enqueueable); "a receipt for this id already exists with different fields" still reports
`admission_conflict` (terminal). Observability can split the two.

### Change sites

| File:line | Site | Action |
|---|---|---|
| `gateway/session_bot.py:36` | `_OWNER_STATE_REFUSALS` | Add `no_live_target` to the retryable set. |
| `tools/bot_mode_dm.py:566` | `_admit_live_dm` | Surface `no_live_target` (and enqueue per §2) for the idle case. |
| `tools/bot_mode_dm.py:516` | `LiveTargetUnavailableError` | Keep for the definite "no store" no-send; stop using it for the idle/enqueueable case. |
| `gateway/session_bot_mailbox.py:72` | `_write_receipt` guard | Preserve `admission_conflict` (terminal) — do not repurpose. |
| `persistence/sqlite/authority/_admission_store.py` | same-key/different-digest guard | Preserve `admission_conflict` (terminal). |
| `persistence/core/errors.py` | `AuthorityRefusal` | Type for both reasons; no change. |
| `tools/bot_failure_reasons.py:36,48,133` | reason vocabulary / `AUTO_RETRYABLE` / `delivery_failure_reason` | Add `no_live_target`; mark retryable; map for senders. |
| `gateway/session_bot_mailbox.py:99` | `withdraw_pin` | Withdraw (resendable) on `no_live_target`. |
| `gateway/session_bot_mailbox.py:140` | `refuse_pin` | Refuse (final) on `admission_conflict`. |

### Acceptance criteria

- A grep of the idle-DM path shows **no new code path raising bare
  `admission_conflict`** for the idle case.
- The idle case surfaces `no_live_target` (receipt/error) and is classified retryable
  (pin withdrawn, same id resendable).
- A genuine receipt collision (same delivery id, different content) still surfaces
  `admission_conflict` and is classified terminal (pin refused).
- Dashboards / logs can distinguish `no_live_target` from `admission_conflict`.

### Test plan

1. **Idle → new name.** Trigger a DM to an idle seat. Assert the error/receipt uses
   `no_live_target`, is in the retryable owner-state set, and the pin is withdrawn
   (resendable).
2. **Conflict → old name.** Trigger a same-delivery-id/different-content collision.
   Assert the error/receipt uses `admission_conflict` and the pin is refused (final).
3. **No cross-contamination.** Grep the idle path; assert it does not raise
   `admission_conflict`; grep the receipt-rewrite guard; assert it does not raise
   `no_live_target`.

---

## Cross-cutting

- **Idempotency.** The single idempotency primitive is the
  `(principal, session, request_id)` key plus `payload_digest` in
  `persistence/sqlite/authority/_admission_store.py`. §2's drain and §3's collision
  guard both rely on it; do not add a parallel dedupe.
- **Cap.** The queue cap is the single constant `ADMISSION_QUEUE_MAX` in
  `persistence/authority/vocabulary.py` (32). Reference it; do not hard-code.
- **Lease identity.** `pid` + `process_start_time` (`active_sessions.py`) is the
  liveness identity. Death-driven release is already `_prune_dead`; the §1 change is
  only about *when the desktop local-DM seat holds the lease*, not about re-implementing
  reaping.
- **Ordering of work.** §1 and §2 are independent; §3 depends on §2 (it names the case
  §2 enqueues). Ship §1 + §2 together (they close the delivery hole) and §3 alongside
  (it closes the observability hole).

## References

- Upstream issue: NousResearch/hermes-agent#152459 — "Bot Chat DM to the desktop
  local-DM session is undeliverable while the seat is idle."
- Local evidence: lease asymmetry, dropped delivery hash, and the delivery/refusal code
  paths traced during diagnosis (task `t_b89615dc`).
