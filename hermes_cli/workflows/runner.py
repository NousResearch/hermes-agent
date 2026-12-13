"""Advance saved workflow runs without replaying an interrupted side effect."""

import hashlib
import logging
from pathlib import Path
import threading
import time

from agent.memory_provider import spawn_context_thread
from gateway.status import _try_acquire_file_lock
from hermes_constants import get_hermes_home
from . import blocks, steps
from .graph import TRIGGERS, json_text, matches, parse
from .loops import ancestor_outputs, begin_loop, settle_loops
from .store import Store

log = logging.getLogger(__name__)
_guard = threading.Lock()
_workers: set[tuple[Path, str]] = set()
_MAX_WORKERS = 4


def _control(state):
    """Apply a pending pause or cancel at a safe boundary and report whether execution must stop."""
    if request := state["control"]:
        state.update(
            status="cancelled" if request == "cancel" else "paused",
            wake=None,
            control=None,
        )
    return state["status"] in ("cancelled", "paused")


def _choose(state: dict, graph, now: float) -> tuple[str | None, dict]:
    """A join waits for every predecessor to settle and considers only live edges."""
    nodes = state["nodes"]
    for key in graph.order:
        row = nodes.get(key)
        if row:
            if row["status"] == "delay" and row["wake"] <= now:
                row.update(status="done", port="out", output=None, finished=now)
            continue
        incoming = graph.incoming[key]
        if any(
            not _settled_input(
                nodes.get(source, {}), graph.loop_owner.get(key) == source
            )
            for source, _ in incoming
        ):
            continue
        live = {
            source: nodes[source].get("output")
            for source, port in incoming
            if nodes[source].get("port") == port
        }
        if incoming and not live:
            nodes[key] = {"status": "skipped", "finished": now}
            continue
        return key, live
    return None, {}


def _settled_input(row, inside_loop):
    """Allow the current item to feed its branch while the done output stays parked."""
    status = row.get("status")
    return status in ("done", "skipped") or (inside_loop and status == "looping")


def _plan(state, graph):
    """Prepare the next transition inside the run's write transaction.

    Record an active step before returning its work to the worker. Approval
    and wait nodes park themselves in this transaction and free the worker
    to advance any independent branch.
    """
    if _control(state):
        return
    now = time.time()
    while True:
        settle_loops(state, graph, now)
        if state["status"] == "failed":
            return
        key, inputs = _choose(state, graph, now)
        if key is not None or not settle_loops(state, graph, now):
            break
    if key is None:
        nodes = state["nodes"].values()
        due = [row["wake"] for row in nodes if row["status"] == "delay"]
        parked = due or any(row["status"] == "approval" for row in nodes)
        state.update(
            status="waiting" if parked else "completed", wake=min(due, default=None)
        )
        return
    step = graph.steps[key]
    config = step.get("config", {})
    row = {"status": "running", "started": now, "parents": list(inputs)}
    if loop := graph.loop_owner.get(key):
        owner = state["nodes"][loop]
        row.update(loop=loop, iteration=owner["output"]["index"])
        if "iteration" in owner:
            row["iteration_path"] = [
                *owner.get("iteration_path", [owner["iteration"]]),
                row["iteration"],
            ]
    data = {
        "payload": state["payload"],
        "inputs": inputs,
        "outputs": ancestor_outputs(state["nodes"], inputs),
    }
    state["nodes"][key] = row
    state["status"] = "running"
    pin = state.get("test", {}).get("pins", {}).get(key)
    if step["kind"] == "loop":
        begin_loop(state, key, row, config, data, now, graph.loop_bodies[key])
    elif pin is not None:
        row.update(
            status="done",
            port=pin["port"],
            output=pin["output"],
            pinned=True,
            finished=now,
        )
    elif step["kind"] == "approval":
        row.update(status="approval")
    elif step["kind"] == "wait":
        row.update(status="delay", wake=now + config["seconds"])
    return key, data


def _execute(home, state, step, data, cancelled, checkpoint):
    """Return the selected output handle and JSON value for a runnable step.

    Agent identity is stable for this run and node so the gateway can associate
    the session and submission with the same step.
    """
    kind, config = step["kind"], step.get("config", {})
    if kind in ("plugin_action", "plugin_condition"):
        return blocks.execute(home, state, step, data)
    if kind in TRIGGERS:
        return "out", data["payload"]
    if kind == "if":
        return ("true" if matches(config, data) else "false"), None
    if kind == "switch":
        return next(
            (case["id"] for case in config["cases"] if matches(case, data)), "default"
        ), None
    if kind == "script":
        return "out", steps.script(home, config, data, cancelled)
    if kind == "agent":
        key = [state["id"], step["id"]]
        row = state["nodes"].get(step["id"], {})
        if "iteration" in row:
            key.extend((row["loop"], row.get("iteration_path", row["iteration"])))
        identity = hashlib.sha256(json_text(key).encode()).hexdigest()
        return "out", steps.agent(home, config, data, identity, cancelled, checkpoint)
    raise ValueError(f"Unexpected executing step kind {kind}")


def _claim(state):
    """Reconcile a running checkpoint after taking the exclusive run lock.

    An active node at this point belonged to a worker that released the lock
    without settling it. Preserve the uncertainty instead of replaying its work.
    """
    if state["status"] != "running":
        return
    running = [row for row in state["nodes"].values() if row["status"] == "running"]
    if running:
        error = "The worker stopped during a step. Check its side effects before starting a new run."
        running[0].update(status="interrupted", error=error, finished=time.time())
        state.update(status="interrupted", wake=None, control=None)
    elif not _control(state):
        # The previous checkpoint may have settled a step just before worker exit.
        state["status"] = "queued"


def advance(home: Path, run_id: str) -> bool:
    """Advance a persisted run while holding its cross-process lock.

    Return False when another worker owns the lock. Return True after acquiring
    it, including when there is no runnable work.
    """
    store = Store(home)
    with (store.root / (run_id + ".lock")).open("ab+") as lock:
        if not _try_acquire_file_lock(lock):
            return False
        state = store.change(run_id, _claim)
        if state["status"] in ("queued", "waiting"):
            graph = parse(state["definition"])
            _advance_claimed(home, store, state, graph)
        return True


def _advance_claimed(home, store, state, graph):
    """Persist one transition at a time and run external work outside the database transaction."""
    run_id = state["id"]

    def cancelled():
        """Read the current cancel request, including writes from another process."""
        return store.read(run_id)["control"] == "cancel"

    while state["status"] in ("queued", "waiting", "running"):
        planned = None

        def plan(current):
            """Check the latest state before planning so a concurrent control decision takes effect."""
            nonlocal planned
            if current["status"] in ("queued", "waiting", "running"):
                planned = _plan(current, graph)

        state = store.change(run_id, plan)
        if planned is None:
            return
        key, data = planned
        if state["nodes"][key]["status"] != "running":
            continue
        state = _run_one(home, store, state, graph.steps[key], data, cancelled)


def _run_one(home, store, state, step, data, cancelled):
    """Execute a prepared node and settle its checkpoint.

    The completion transaction rereads operator controls before it commits the
    result. Cancellation stops the graph even after an external step returns.
    The checkpoint records any known completion. Unknown outcomes remain interrupted.
    """
    run_id, key = state["id"], step["id"]

    def checkpoint(**fields):
        """Expose session metadata while the agent step is still running."""
        store.change(run_id, lambda current: current["nodes"][key].update(fields))

    completed_execution = False
    try:
        port, output = _execute(home, state, step, data, cancelled, checkpoint)
        completed_execution = step["kind"] in ("agent", "script", "plugin_action")
        json_text(output)
        result = {"status": "done", "port": port, "output": output}
    except (ValueError, OSError, RuntimeError) as exc:
        from agent.redact import redact_sensitive_text

        status = "interrupted" if isinstance(exc, steps.StepInterrupted) else "failed"
        result = {
            "status": status,
            "error": redact_sensitive_text(str(exc), force=True)[:1000],
        }
    except Exception:
        log.exception("Error in workflow %s step %s", run_id, key)
        result = {
            "status": "failed",
            "error": "Unexpected workflow step failure. See the Hermes logs.",
        }

    def finish(current):
        """Settle the node against the latest control state under the store's write lock."""
        row = current["nodes"][key]
        if current["control"] == "cancel" and result["status"] != "interrupted":
            row.update(status="cancelled", finished=time.time(), awaiting=False)
            if completed_execution:
                row["execution_outcome"] = "completed_before_settlement"
            _control(current)
            return
        row.update(result, finished=time.time(), awaiting=False)
        if result["status"] != "done":
            current.update(status=result["status"], wake=None, control=None)

    return store.change(run_id, finish)


def _launch(home, run_id):
    """Request a bounded in-process worker for a durable run. Recovery picks up any deferred work."""
    key = (home, run_id)
    with _guard:
        if key in _workers or len(_workers) >= _MAX_WORKERS:
            return
        _workers.add(key)

    def work():
        """Advance the run and offer freed worker capacity to other ready runs in this profile."""
        acquired = False
        try:
            acquired = advance(home, run_id)
        except Exception:
            log.exception("Could not advance workflow run %s", run_id)
        finally:
            with _guard:
                _workers.remove(key)
        if acquired:
            # A resume may have landed while the worker was returning.
            for pending in Store(home).pending(recover_running=False):
                _launch(home, pending)

    worker = spawn_context_thread(work, name="workflow-run")
    try:
        worker.start()
    except RuntimeError:
        with _guard:
            _workers.remove(key)
        log.exception("Could not start worker for workflow run %s", run_id)


def dispatch(home: Path, run_id: str) -> None:
    """Wake a worker for a run that is already in the profile's store."""
    _launch(home.resolve(), run_id)


def recover() -> None:
    """Run from the gateway's per-profile housekeeping, including after an owner restart."""
    home = get_hermes_home().resolve()
    for run_id in Store(home).pending():
        _launch(home, run_id)


def start(
    home: Path,
    workflow: str,
    payload,
    source: str,
    delivery: str | None = None,
    *,
    trigger: str | None = None,
):
    """Admit a run and offer queued work to the local worker pool.

    Return the durable run and whether this call created it. A delivery retry
    returns the existing run, including when it has already finished.
    """
    run, created = Store(home).admit(
        workflow, payload, source, delivery, trigger=trigger
    )
    if created or run["status"] == "queued":
        dispatch(home, run["id"])
    return run, created
