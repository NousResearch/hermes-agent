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

## Round 2 corrections

- An `Unverified` final PR read is now a pure stop before every database
  mutation. PR URL binding was moved from `prepare_acceptance()` into the
  terminal write transaction, after the stop check. The unverified path does
  not bind `completion_contract`, append a `pr_acceptance` event, change
  `last_failure_error`, complete the task, or alter any other SQLite record.
- Source authorization failures have a typed pass-through
  (`ReadGateAuthError`). The GitHub integration's `_GateAuthError` retains its
  existing `auth` classification and recovery diagnostics even when the error
  occurs during the final re-fetch; other read failures remain fail-closed
  `source_unavailable` results.
- The integration test compares the complete SQLite dump before and after a
  stale/unverified completion attempt, in addition to asserting each named
  invariant. A separate test covers an authorization failure on the final PR
  re-fetch.

## Verification

- Targeted test command:
  `scripts/run_tests.sh tests/hermes_cli/test_read_gate.py tests/hermes_cli/test_kanban_status_provenance.py tests/hermes_cli/test_kanban_pr_acceptance.py tests/hermes_cli/test_kanban_completion_evidence_gate.py`
- Exact Round 2 result: **4 files, 34 tests passed, 0 failed (100% complete) in 13.1s (4 workers)**.
- The pinned Ruff 0.15.22 pre-commit check on all changed Python files:
  **All checks passed**.
- `git diff --check`: passed.
- The staged-file `scripts/check` pre-commit lane passed its selected check.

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
