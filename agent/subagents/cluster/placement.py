"""Choose a host once per new child. Never move a running conversation."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from dataclasses import replace
from pathlib import Path

import httpx

from agent.subagents.cluster.client import Link, Placement
from agent.subagents.cluster.policy import Cluster, capabilities, effective_tools, membership, project_revision
from agent.subagents.cluster.surface import offered_devices
from agent.subagents.config import _get_max_spawn_depth, _get_orchestrator_enabled
from agent.subagents.progress import _resolve_workspace_hint
from agent.subagents.registry import local_child_count
from hermes_constants import get_hermes_home
from tools.terminal_tool import resolve_task_overrides, tool_session_cwd


def _probe(link: Link, requirements: dict) -> tuple[int, int] | None:
    try:
        with httpx.Client(timeout=2, trust_env=False) as client:
            record = link.request(client, "capacity", requirements)
        busy, slots = record.get("busy"), record.get("slots")
        if type(busy) is int and type(slots) is int and 0 <= busy < slots <= 64:
            return busy, slots
    except (httpx.HTTPError, ValueError):
        return None
    return None


def _requirements(cluster: Cluster, parent) -> dict | None:
    task_id = getattr(parent, "_current_task_id", None)
    overrides = resolve_task_overrides(task_id)
    if overrides.get("env_type") or overrides.get("host_workspace") or not cluster.tools.issubset(effective_tools(parent)):
        return None
    cwd = tool_session_cwd(task_id) or _resolve_workspace_hint(parent)
    if not cwd:
        return None
    for project, root in cluster.projects.items():
        if Path(cwd) == root and (revision := project_revision(root)):
            return capabilities(cluster, project, revision)
    return None


def _eligible(route, schema, images) -> bool:
    return (not route.error and route.request == {} and route.backend == "default" and not route.label
            and not route.profile_home and schema is None and not images and not route.creds.get("command"))


def _pick(use: dict[Link, tuple[int, int]], target: str | None, score: float) -> Link | None:
    best = None
    for link, (busy, slots) in use.items():
        if busy >= slots or (link.peer.mode == "idle" and busy):
            continue
        if target is not None:
            if link.peer.name == target:
                return link
            continue
        cost = busy / slots - (1 if link.peer.mode == "preferred" else 0)
        if cost < score:
            best, score = link, cost
    return best


def _assign(cluster: Cluster, parent, offered, pins, automatic, local: int) -> dict[int, Placement]:
    # Probes disclose project metadata. Never ask other peers just to satisfy one explicit pin.
    targets = set(offered if automatic else pins.values())
    links = [Link(cluster.name, p) for name, p in cluster.outgoing.items() if name in targets and name in offered]
    if not links or not (requirements := _requirements(cluster, parent)):
        return {}
    with ThreadPoolExecutor(max_workers=len(links)) as pool:
        # Saved connections resolve credentials from the initiating profile, including in a probe thread.
        checks = [pool.submit(copy_context().run, _probe, link, requirements) for link in links]
        capacities = [check.result() for check in checks]
    use = {link: cap for link, cap in zip(links, capacities) if cap}
    chosen = {}
    # Reserve explicit choices first, even when they appear at the end of the batch.
    for index in [*pins, *automatic]:
        best = _pick(use, pins.get(index), local / cluster.slots)
        if best is None:
            if index not in pins:
                local += 1
            continue
        busy, slots = use[best]
        use[best] = busy + 1, slots
        chosen[index] = Placement(best, requirements, cluster.projects[requirements["project"]])
    return chosen


def _remote_tasks(cluster: Cluster, parent, tasks, routes, schemas, images, offered, balance: bool):
    if getattr(parent, "_delegate_depth", 0) or (_get_orchestrator_enabled() and _get_max_spawn_depth() > 1):
        return {}
    pins, automatic = {}, []
    local = local_child_count()
    for i, task in enumerate(tasks):
        if routes[i].error:
            continue
        if "device" not in task:
            if balance and _eligible(routes[i], schemas[i], images[i]):
                automatic.append(i)
            else:
                local += 1
        elif task["device"] == cluster.name:
            local += 1
        elif task["device"] in offered and _eligible(routes[i], schemas[i], images[i]):
            pins[i] = task["device"]
    return _assign(cluster, parent, offered, pins, automatic, local)


def _pin_error(index: int, device, names: tuple[str, ...], schema, images) -> str:
    if device not in names:
        return (f"Task {index}: device not offered in this session. Task not started. "
                "Check the link and start a new chat.")
    if schema is not None or images:
        return (f"Task {index}: device {device} cannot accept output_schema or images. "
                "Task not started. Omit those fields for a text-only remote task.")
    return (f"Task {index}: device {device} unavailable or incompatible. Task not started. "
            "Check the link, clean Git revision, model route and capacity.")


def placements(parent, home, tasks, routes, schemas, images, *, enabled: bool, balance: bool):
    """Resolve the session's choices against live grants. Refuse missed pins before building any child."""
    cluster = membership() if enabled and (not home or home == get_hermes_home()) else None
    remote, local = {}, None
    if cluster:
        local = cluster.name
        names, opted_in = offered_devices(parent)
        if names and names[0] == local:
            remote = _remote_tasks(cluster, parent, tasks, routes, schemas, images, names[1:], balance and opted_in)
        else:
            names = ()
    else:
        names = ()
    resolved = list(routes)
    for i, task in enumerate(tasks):
        if "device" not in task or routes[i].error or i in remote:
            continue
        if names and task["device"] == local:
            continue
        error = _pin_error(i, task["device"], names, schemas[i], images[i])
        resolved[i] = replace(routes[i], error=error)
    return resolved, remote, local
