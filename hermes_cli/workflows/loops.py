"""Checkpoint serial iterations without creating back edges or rerunning side effects."""

import hashlib

from .graph import MAX_LOOP_ITEMS, MAX_PAYLOAD_BYTES, json_text, matches, path_value

MAX_LOOP_HISTORY_BYTES = 8 * MAX_PAYLOAD_BYTES


def occurrence_id(run_id: str, step_id: str, row: dict) -> str:
    """Derive the agent or plugin invocation ID from a live or archived checkpoint."""
    key = [run_id, step_id]
    if "iteration" in row:
        key.extend((row["loop"], row.get("iteration_path", row["iteration"])))
    return hashlib.sha256(json_text(key).encode()).hexdigest()


def begin_loop(state, key, row, config, data, now, body):
    """Check the entry condition, then open the first validated item or attempt."""
    mode = config.get("mode", "list")
    if mode == "while" and not _starts_while(config["condition"], data, body):
        row.update(
            status="done",
            port="success",
            output={"count": 0, "results": [], "last": None},
            finished=now,
        )
        return
    if mode == "list":
        values = path_value(config["path"], data)
        limit = config.get("max_items", MAX_LOOP_ITEMS)
        if not isinstance(values, list):
            fail_loop(state, row, now, "Loop array path must resolve to a JSON array.")
            return
        if len(values) > limit:
            fail_loop(state, row, now, f"Loop input has more than {limit} items.")
            return
    else:
        values = list(range(1, config["max_attempts"] + 1))
    if not values:
        row.update(
            status="done", port="done", output={"count": 0, "results": []}, finished=now
        )
    else:
        state.setdefault("loops", {})[key] = {
            "items": values,
            "iterations": [],
            "history_bytes": 0,
        }
        open_item(row, values, 0)


def _starts_while(condition, data, body):
    """A condition reading a body step needs one iteration to produce that output."""
    root, source, *_ = condition["path"].split(".")
    return (root == "outputs" and source in body) or matches(condition, data)


def open_item(row, values, index, previous=None):
    """Expose the current input and, for attempts, the previous body outputs."""
    output = {"item": values[index], "index": index, "count": len(values)}
    if previous is not None:
        output["previous"] = previous
    row.update(status="looping", port="item", output=output)


def fail_loop(state, row, now, message):
    """Stop the run on invalid loop data while preserving completed checkpoints."""
    row.update(status="failed", error=message, finished=now)
    state.update(status="failed", wake=None, control=None)


def _iteration_result(frame):
    """Collect the outputs of the iteration's executed leaves, including pinned outputs."""
    finished = {
        key: row for key, row in frame["nodes"].items() if row["status"] == "done"
    }
    parents = {parent for row in finished.values() for parent in row.get("parents", ())}
    return {
        "index": frame["input"]["index"],
        "outputs": {
            key: row.get("output")
            for key, row in finished.items()
            if key not in parents
        },
    }


def ancestor_outputs(nodes, parents):
    """Follow actual live parents from a checkpoint, including enclosing loop inputs."""
    found, pending = {}, list(parents)
    while pending:
        key = pending.pop()
        if key not in found:
            found[key] = nodes[key].get("output")
            pending.extend(nodes[key].get("parents", ()))
    return found


def settle_loops(state, graph, now):
    """Settle nested loops before moving or finishing any enclosing iteration."""
    loops, nodes = state.get("loops", {}), state["nodes"]
    changed = False
    for key in reversed(graph.order):
        if key not in loops:
            continue
        row = nodes[key]
        if row["status"] != "looping":
            continue
        body = {node: nodes[node] for node in graph.loop_bodies[key] if node in nodes}
        if len(body) != len(graph.loop_bodies[key]) or any(
            item["status"] not in ("done", "skipped", "excluded")
            for item in body.values()
        ):
            continue
        changed = True
        _settle_item(state, graph, key, row, body, now)
        if state["status"] == "failed":
            break
    return changed


def _settle_item(state, graph, key, row, body, now):
    """Store one frame and reset its subtree only when the next item is admitted."""
    loops, nodes = state["loops"], state["nodes"]
    loop, config = loops[key], graph.steps[key]["config"]
    snapshot = {
        node: item for node, item in body.items() if item["status"] != "excluded"
    }
    direct = {
        node: item for node, item in snapshot.items() if graph.loop_owner[node] == key
    }
    nested = {node: loops.pop(node) for node in direct if node in loops}
    frame = {"input": row["output"], "nodes": direct}
    if nested:
        frame["loops"] = nested
    if not _archive(state, loop, frame):
        loops.update(nested)
        fail_loop(state, row, now, "Loop history exceeds the run's storage limit.")
        return

    index = len(loop["iterations"])
    outputs = {
        node: item.get("output")
        for node, item in direct.items()
        if item["status"] == "done"
    }
    condition_outputs = {
        node: item.get("output")
        for node, item in snapshot.items()
        if item["status"] == "done"
    }
    port = _completion_port(
        state, row, config, condition_outputs, index == len(loop["items"])
    )
    if port:
        _finish_loop(state, row, loop, port, now)
        return
    for node in snapshot:
        del nodes[node]
    previous = (
        {"index": index - 1, "outputs": outputs}
        if config.get("mode", "list") != "list"
        else None
    )
    open_item(row, loop["items"], index, previous)


def _completion_port(state, row, config, outputs, at_limit):
    """Check the current body's results before deciding which completion edge to take."""
    if "condition" not in config:
        return "done" if at_limit else None
    nodes = state["nodes"]
    parents = row["parents"]
    data = {
        "payload": state["payload"],
        "inputs": {key: nodes[key].get("output") for key in parents},
        "outputs": ancestor_outputs(nodes, parents) | outputs,
    }
    if matches(config["condition"], data) != (config["mode"] == "while"):
        return "success"
    return "exhausted" if at_limit else None


def _archive(state, loop, frame):
    """Bound total iteration checkpoints across the run before adding a new one."""
    used = sum(item["history_bytes"] for item in state["loops"].values())
    try:
        size = len(json_text(frame, MAX_LOOP_HISTORY_BYTES - used))
    except ValueError:
        return False
    loop["history_bytes"] += size
    loop["iterations"].append(frame)
    return True


def _finish_loop(state, row, loop, port, now):
    """Publish an ordered aggregate smaller than the normal workflow output limit."""
    results = [_iteration_result(frame) for frame in loop["iterations"]]
    output = {"count": len(results), "results": results}
    if port != "done":
        output["last"] = results[-1]
    try:
        json_text(output)
    except ValueError:
        fail_loop(state, row, now, "Loop results exceed the workflow output limit.")
        return
    del loop["items"]
    row.update(
        status="done", port=port, last_item=row["output"], output=output, finished=now
    )
