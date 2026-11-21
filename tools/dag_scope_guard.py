"""Write-scope guard for DAG-bound subagent sessions.

Port of oh-my-hermes ``src/plugin_bundle/omh/dag_scope_guard.py`` (MIT, pin
1a7c861182e8e377a1ce1b8a6e18afd08914682e, 2026-11-21), adapted to Hermes core:
instead of OMH's delegation ledger, a child session bound by
``tools/dag_store.bind_child`` (delegate_task sets it when the task carries
``"dag": "<run>/<node>"``) is judged against its node's ``write_scope``.

Rules (same as upstream): a bound session may only ``write_file``/``patch``
targets inside the run's ``workspace_root`` that its node's ``write_scope``
covers; a ``read_only`` node may write nothing but its handoff report
(``$HERMES_HOME/dag/handoffs/<owner>/<run>/<node>.md``). A session with no
binding is never judged; a settled node or a cancelled run lifts the guard;
shell commands are NOT judged in this v1 (same as upstream). An entry covers
a target when it names that file or a directory the target is under; entries
with ``*``/``?`` are also tried as fnmatch globs over the workspace-relative
path; brackets are always literal.
"""

from __future__ import annotations

import fnmatch
import logging
import os
import re
from collections.abc import Iterable, Mapping
from typing import Any, Final

from tools import dag_store

_GLOB_CHARACTERS: Final = frozenset("*?")
_LOG = logging.getLogger("hermes.dag_scope_guard")
_warned = False

FILE_MUTATING_TOOLS: Final = frozenset({"write_file", "patch"})
_V4A_TARGET = re.compile(r"^\*\*\* (?:Update|Add|Delete) File: (.+)$|^\*\*\* Move to: (.+)$", re.M)


def edit_targets(tool_name: str, tool_input: Mapping[str, Any]) -> list[str]:
    """Every filesystem path a write_file/patch call would touch."""
    if tool_name == "write_file":
        p = tool_input.get("path")
        return [str(p)] if isinstance(p, str) and p else []
    if tool_name == "patch":
        out: list[str] = []
        p = tool_input.get("path")
        if isinstance(p, str) and p:
            out.append(p)
        patch = tool_input.get("patch")
        if isinstance(patch, str):
            for m in _V4A_TARGET.finditer(patch):
                t = (m.group(1) or m.group(2) or "").strip()
                if t:
                    out.append(t)
        return out
    return []


def dag_scope_message(requested: str, run: str, node: Mapping[str, Any], scope: Iterable[str]) -> str:
    listed = ", ".join(scope)
    return (
        f"Hermes blocked this write: {requested!r} is outside the write scope of dag node "
        f"{node.get('id')} in run {run} ({listed}). Other nodes of the run own the files outside it, and two "
        "children writing the same file overwrite each other. Do not retry this write or route it through the "
        "shell; finish what your scope covers and name the file you could not change in your handoff report, "
        "so the parent can settle the node as failed and repair the run."
    )


def dag_read_only_message(requested: str, run: str, node: Mapping[str, Any]) -> str:
    return (
        f"Hermes blocked this write: dag node {node.get('id')} in run {run} is read-only, so its child changes "
        f"no file in the workspace ({requested!r}). Do not retry this write or route it through the shell; "
        "write your findings into your handoff report instead."
    )


def scope_block(
    tool_name: object,
    tool_input: object,
    session_id: object = None,
    task_id: object = None,
) -> dict[str, str] | None:
    """A ``{"action": "block", "message": ...}`` when a bound session writes outside its node's scope; else None."""
    if str(tool_name or "") not in FILE_MUTATING_TOOLS or not isinstance(tool_input, dict):
        return None
    session = str(session_id or "").strip() or str(task_id or "").strip()
    if not session:
        return None
    try:
        binding = dag_store.child_binding(session) or dag_store.child_binding(task_id)
        if binding is None:
            return None
        record = dag_store.read_run(str(binding.get("owner_session") or ""), str(binding.get("run") or ""))
        if record is None or record.get("cancelled_at"):
            return None
        node = next(
            (n for n in record.get("nodes", []) if str(n.get("id")) == str(binding.get("node"))),
            None,
        )
        if node is None:
            return None
        attempts = node.get("attempts") or []
        if attempts and attempts[-1].get("outcome") in ("done", "failed"):
            return None  # node already settled: late calls are not this run's work
        scope = [str(e) for e in node.get("write_scope") or []]
        read_only = node.get("read_only") is True
        if not scope and not read_only:
            return None  # node declared nothing to hold it to
        base = _comparable(str(record.get("workspace_root") or binding.get("workspace_root") or os.getcwd()))
        cwd = _comparable(os.getcwd())
        handoff = _comparable(str(dag_store.handoff_path(
            str(binding.get("owner_session") or ""), str(binding.get("run") or ""), str(binding.get("node") or ""))))
        for requested in edit_targets(str(tool_name), tool_input):
            target = _comparable(os.path.join(cwd, os.path.expanduser(requested)))
            if target == handoff or not _inside(target, base):
                continue  # handoff report always passes; outside the workspace is not judged
            if read_only:
                return {"action": "block", "message": dag_read_only_message(requested, str(record.get("run")), node)}
            if _covered(target, scope, base):
                continue
            return {"action": "block", "message": dag_scope_message(requested, str(record.get("run")), node, scope)}
    except (OSError, ValueError, TypeError, KeyError) as exc:
        _warn_once(exc)
    return None


def _covered(target: str, scope: Iterable[str], base: str) -> bool:
    relative = os.path.relpath(target, base).replace(os.sep, "/")
    for entry in scope:
        if _inside(target, _comparable(os.path.join(base, os.path.expanduser(entry)))):
            return True
        if _GLOB_CHARACTERS & set(entry):
            pattern = (entry[2:] if entry.startswith("./") else entry).replace(os.sep, "/").casefold().replace("[", "[[]")
            if fnmatch.fnmatchcase(relative, pattern):
                return True
    return False


def _inside(path: str, root: str) -> bool:
    return path == root or path.startswith(root.rstrip(os.sep) + os.sep)


def _comparable(path: str) -> str:
    return os.path.normcase(os.path.realpath(path)).casefold()


def _warn_once(exc: BaseException) -> None:
    global _warned
    if not _warned:
        _warned = True
        _LOG.warning("dag scope guard could not resolve a node or a write target (%s); the write was allowed",
                     type(exc).__name__)


def check_write_scope(
    tool_name: str,
    paths: list[str],
    task_id: str = "default",
    session_id: str | None = None,
) -> str | None:
    """Guard entrypoint for the file tools: the refusal message when a bound session writes out of scope."""
    if not paths:
        return None
    sid = session_id or task_id
    for p in paths:
        block = scope_block(tool_name, {"path": p}, session_id=sid, task_id=task_id)
        if block is not None:
            return block["message"]
    return None
