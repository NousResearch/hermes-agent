# Read Gate — implementation report

## What changed

- Added `hermes_cli/read_gate.py`, a dependency-free fail-closed read gate:
  - `GateRecord` carries the stored value, a system-of-record pointer, and the
    time of its last check.
  - `verify(fetch_source)` returns `Verified` only after a fresh matching read.
  - Missing provenance, source-read failure, or drift returns `Unverified` with
    the only decision `stop` and recovery guidance to re-fetch from the system
    of record or ask its owner.
  - `require_verified` and `run_verified` prevent an action callback from being
    reached on an unverified claim. Existing callers remain unchanged unless
    they opt into the gate.
- Integrated the gate into `hermes_cli/kanban_pr_acceptance.py`.
- Added unit and integration coverage in
  `tests/hermes_cli/test_read_gate.py` and
  `tests/hermes_cli/test_kanban_status_provenance.py`.

## Integration point and rationale

The selected boundary is the final read in `collect_acceptance`, after GitHub
check/status evidence has been collected and immediately before that evidence
can authorize terminal completion of a kanban task.

This is the cleanest real read-to-action boundary in the candidates:

- the stored claim is explicit: `(PR head SHA, base branch, usable state)`;
- the system of record is explicit: `GitHub API repos/{repo}/pulls/{number}`;
- the next action is consequential: an `ok` receipt permits the task's terminal
  database update;
- the code already performed a race-closing re-read, so the gate formalizes the
  intended invariant without adding a network call or changing successful
  behavior.

Successful receipts now include the source pointer, check timestamp, and
`verified` decision. Drift or an unreadable/malformed authoritative response
can only return a non-ok receipt; the existing completion boundary then leaves
the task non-terminal. There is no `unverified, continue` path.

## Verification

- Targeted test command:
  `scripts/run_tests.sh tests/hermes_cli/test_read_gate.py tests/hermes_cli/test_kanban_status_provenance.py tests/hermes_cli/test_kanban_pr_acceptance.py`
- Exact result: **3 files, 23 tests passed, 0 failed (100% complete)**.
- Ruff on all changed Python files: **All checks passed**.
- `git diff --check`: passed.
- Full `python scripts/check`: not green because the checkout already has four
  out-of-scope health/ruff findings not introduced by this change:
  `agent/chat_completion_helpers.py` (file-size ratchet),
  `gateway/session_recovery.py` (two BLE001 findings), and
  `tests/gateway/test_buzz_adapter.py` (file-size ratchet). A focused health run
  lists the new `GateRecord.verify` catch-all as allowed by its reviewed inline
  reason: an injected source reader may fail with arbitrary exception types and
  every such failure must stop the action.

## Phase 2

- Apply the opt-in primitive at additional high-value boundaries, especially
  locally cached API/adapter state that is not already protected by a database
  transaction or compare-and-swap update.
- Add structured observability for stop reasons (missing provenance, source
  unavailable, or drift) once there is a concrete consumer; no unused config or
  telemetry surface was added in this phase.
- Consider typed/serializable provenance adapters for SQLite rows and files if
  repeated call sites demonstrate a common shape. The current small API avoids
  prematurely expanding the core surface.
