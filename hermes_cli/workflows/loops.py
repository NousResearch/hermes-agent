"""Checkpoint serial iterations without creating back edges or rerunning side effects."""

from .graph import MAX_LOOP_ITEMS, MAX_PAYLOAD_BYTES, json_text, path_value

MAX_LOOP_HISTORY_BYTES = 8 * MAX_PAYLOAD_BYTES


def begin_loop(state, key, row, config, data, now):
    """Validate the entire array before opening its first iteration."""
    values = path_value(config["path"], data)
    limit = config.get("max_items", MAX_LOOP_ITEMS)
    if not isinstance(values, list):
        fail_loop(state, row, now, "Loop array path must resolve to a JSON array.")
    elif len(values) > limit:
        fail_loop(state, row, now, f"Loop input has more than {limit} items.")
    elif not values:
        row.update(status="done", port="done", output={"count": 0, "results": []}, finished=now)
    else:
        state.setdefault("loops", {})[key] = {"items": values, "iterations": [], "history_bytes": 0}
        open_item(row, values, 0)


def open_item(row, values, index):
    """Expose one item through the Loop node's item output."""
    row.update(status="looping", port="item", output={"item": values[index], "index": index, "count": len(values)})


def fail_loop(state, row, now, message):
    """Stop the run on invalid loop data while preserving completed checkpoints."""
    row.update(status="failed", error=message, finished=now)
    state.update(status="failed", wake=None, control=None)


def _iteration_result(frame):
    """Collect the outputs of the iteration's executed leaves, including pinned outputs."""
    finished = {key: row for key, row in frame["nodes"].items() if row["status"] == "done"}
    parents = {parent for row in finished.values() for parent in row.get("parents", ())}
    return {"index": frame["input"]["index"],
            "outputs": {key: row.get("output") for key, row in finished.items() if key not in parents}}


def settle_loops(state, graph, now):
    """Archive completed item branches and either open the next item or emit done."""
    loops, nodes = state.get("loops", {}), state["nodes"]
    changed = False
    for key, loop in loops.items():
        row = nodes[key]
        if row["status"] != "looping":
            continue
        body = {node: nodes[node] for node in graph.loop_bodies[key] if node in nodes}
        if len(body) != len(graph.loop_bodies[key]) or any(
            item["status"] not in ("done", "skipped", "excluded") for item in body.values()
        ):
            continue
        snapshot = {node: item for node, item in body.items() if item["status"] != "excluded"}
        frame = {"input": row["output"], "nodes": snapshot}
        changed = True
        if not _archive(state, loop, frame):
            fail_loop(state, row, now, "Loop history exceeds the run's storage limit.")
            break
        index = len(loop["iterations"])
        if index < len(loop["items"]):
            for node in snapshot:
                del nodes[node]
            open_item(row, loop["items"], index)
        else:
            _finish_loop(state, row, loop, now)
            if state["status"] == "failed":
                break
    return changed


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


def _finish_loop(state, row, loop, now):
    """Publish an ordered aggregate smaller than the normal workflow output limit."""
    output = {"count": len(loop.pop("items")), "results": [_iteration_result(frame) for frame in loop["iterations"]]}
    try:
        json_text(output)
    except ValueError:
        fail_loop(state, row, now, "Loop results exceed the workflow output limit.")
        return
    row.update(status="done", port="done", output=output, finished=now)
