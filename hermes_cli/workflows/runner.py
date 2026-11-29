"""Advance saved workflow runs without replaying an interrupted side effect."""

import hashlib
import logging
from pathlib import Path
import threading
import time

from agent.memory_provider import spawn_context_thread
from gateway.status import _try_acquire_file_lock
from hermes_constants import get_hermes_home
from . import steps
from .graph import json_text, matches, parse
from .store import Store

log = logging.getLogger(__name__)
_guard = threading.Lock()
_workers: set[tuple[Path, str]] = set()
_MAX_WORKERS = 4


def _control(state):
    if request := state["control"]:
        state.update(status="cancelled" if request == "cancel" else "paused", wake=None, control=None)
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
        if any(nodes.get(source, {}).get("status") not in ("done", "skipped") for source, _ in incoming):
            continue
        live = {source: nodes[source].get("output") for source, port in incoming
                if nodes[source].get("port") == port}
        if incoming and not live:
            nodes[key] = {"status": "skipped", "finished": now}
            continue
        return key, live
    return None, {}


def _ancestors(nodes, inputs):
    found = {}
    frontier = list(inputs)
    while frontier:
        key = frontier.pop()
        if key not in found:
            found[key] = nodes[key].get("output")
            frontier.extend(nodes[key].get("parents", ()))
    return found


def _plan(state, graph):
    if _control(state):
        return
    now = time.time()
    key, inputs = _choose(state, graph, now)
    if key is None:
        nodes = state["nodes"].values()
        due = [row["wake"] for row in nodes if row["status"] == "delay"]
        parked = due or any(row["status"] == "approval" for row in nodes)
        state.update(status="waiting" if parked else "completed", wake=min(due, default=None))
        return
    step = graph.steps[key]
    config = step.get("config", {})
    row = {"status": "running", "started": now}
    if step["kind"] == "approval":
        row.update(status="approval")
    elif step["kind"] == "wait":
        row.update(status="delay", wake=now + config["seconds"])
    row["parents"] = list(inputs)
    state["nodes"][key] = row
    state["status"] = "running"
    return key, {"payload": state["payload"], "inputs": inputs,
                 "outputs": _ancestors(state["nodes"], inputs)}


def _execute(home, state, step, data, cancelled, checkpoint):
    kind, config = step["kind"], step.get("config", {})
    if kind == "trigger":
        return "out", data["payload"]
    if kind == "if":
        return ("true" if matches(config, data) else "false"), None
    if kind == "switch":
        return next((case["id"] for case in config["cases"] if matches(case, data)), "default"), None
    if kind == "script":
        return "out", steps.script(home, config, data, cancelled)
    if kind == "agent":
        identity = hashlib.sha256(json_text([state["id"], step["id"]]).encode()).hexdigest()
        return "out", steps.agent(home, config, data, identity, cancelled, checkpoint)
    raise ValueError(f"Unexpected executing step kind {kind}")


def _claim(state):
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
    run_id = state["id"]

    def cancelled():
        return store.read(run_id)["control"] == "cancel"

    while state["status"] in ("queued", "waiting", "running"):
        planned = None

        def plan(current):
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
    run_id, key = state["id"], step["id"]

    def checkpoint(**fields):
        store.change(run_id, lambda current: current["nodes"][key].update(fields))

    try:
        port, output = _execute(home, state, step, data, cancelled, checkpoint)
        json_text(output)
        result = {"status": "done", "port": port, "output": output}
    except (ValueError, OSError, RuntimeError) as exc:
        from agent.redact import redact_sensitive_text

        status = "interrupted" if isinstance(exc, steps.StepInterrupted) else "failed"
        result = {"status": status, "error": redact_sensitive_text(str(exc), force=True)[:1000]}
    except Exception:
        log.exception("Error in workflow %s step %s", run_id, key)
        result = {"status": "failed", "error": "Unexpected workflow step failure. See the Hermes logs."}

    def finish(current):
        # A cross-process cancel must win even if the worker returned successfully in the same tick.
        if current["control"] == "cancel" and result["status"] != "interrupted":
            current["nodes"][key].update(status="cancelled", finished=time.time(), awaiting=False)
            _control(current)
            return
        current["nodes"][key].update(result, finished=time.time(), awaiting=False)
        if result["status"] != "done":
            current.update(status=result["status"], wake=None, control=None)

    return store.change(run_id, finish)


def _launch(home, run_id):
    key = (home, run_id)
    with _guard:
        if key in _workers or len(_workers) >= _MAX_WORKERS:
            return
        _workers.add(key)

    def work():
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
    _launch(home.resolve(), run_id)


def recover() -> None:
    """Run from the gateway's per-profile housekeeping, including after an owner restart."""
    home = get_hermes_home().resolve()
    for run_id in Store(home).pending():
        _launch(home, run_id)


def start(home: Path, workflow: str, payload, source: str, delivery: str | None = None):
    run, created = Store(home).admit(workflow, payload, source, delivery)
    if created or run["status"] == "queued":
        dispatch(home, run["id"])
    return run, created
