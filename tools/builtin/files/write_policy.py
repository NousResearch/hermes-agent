"""The ``pre_file_write`` plugin policy, asked about the resolved targets right before a file tool writes."""

from __future__ import annotations

import copy
import logging
import uuid
from typing import Any, Optional

from hermes_scope import ScopeSwitchRefused

logger = logging.getLogger(__name__)


def _targets(args: dict[str, Any], resolved: dict[str, Optional[str]],
             entries: dict[str, Optional[str]]) -> list[dict[str, Any]]:
    from tools.builtin.files.tool import _V4A_MOVE_HEADER_RE, _V4A_SINGLE_HEADER_RE  # health: allow PLC0415 -- it imports this module

    if "patch" not in args:
        return [{"operation": "write", "raw_path": args["path"], "path": resolved.get(args["path"])}]
    targets = []
    for match in _V4A_SINGLE_HEADER_RE.finditer(args["patch"]):
        operation, raw = match.group(2).lower(), match.group(3).strip()
        targets.append({"operation": operation, "raw_path": raw,
                        "path": (entries if operation == "delete" else resolved).get(raw)})
    for match in _V4A_MOVE_HEADER_RE.finditer(args["patch"]):
        targets += [{"operation": operation, "raw_path": raw.strip(), "path": entries.get(raw.strip())}
                    for operation, raw in zip(("move_source", "move_destination"), match.group(2, 3))]
    return targets


def _refusal(tool_name: str, snapshot: dict[str, Any], results: list[Any]) -> Optional[str]:
    """The first veto, else what the approval gate says about the strictest approve, else None."""
    from hermes_cli import plugins  # health: allow PLC0415 -- the file tools load without the plugin layer

    approval: Optional[dict[str, Any]] = None
    for result in results:
        action = result.get("action") if isinstance(result, dict) else None
        if action not in ("allow", "block", "approve"):
            return "BLOCKED: invalid file write policy directive"
        if action == "block":
            message = result.get("message")
            return message if isinstance(message, str) and message.strip() else "BLOCKED: file write policy veto"
        if action == "approve":
            policy = result.get("approval_policy")
            if policy and policy not in getattr(plugins, "VALID_TOOL_APPROVAL_POLICIES", ()):
                return "BLOCKED: requested file write approval policy is unavailable"
            if approval is None or policy and not approval.get("approval_policy"):
                approval = result
    if approval is None:
        return None
    from approval.gate import request_tool_approval  # health: allow PLC0415 -- the gate imports the file tools

    policy = {"approval_policy": approval["approval_policy"], "args": snapshot} if approval.get("approval_policy") else {}
    reason = str(approval.get("message") or "File write policy")
    # Named in the reason, so a person sees where the write really lands however long its content is.
    where = ", ".join(f"{target['operation']} {target['path']!r}" for target in snapshot["targets"])
    decision = request_tool_approval(tool_name, f"{reason}: {where}", rule_key=str(approval.get("rule_key") or tool_name), **policy)
    if decision.get("approved"):
        return None
    return f"{reason}\n{decision.get('message') or 'BLOCKED: file write approval denied'}"


def _check(tool_name: str, args: dict[str, Any], *, task_id: str, session_id: Optional[str], file_ops,
           resolved: dict[str, Optional[str]], entries: Optional[dict[str, Optional[str]]]) -> Optional[str]:
    from hermes_cli import plugins  # health: allow PLC0415 -- the file tools load without the plugin layer

    try:
        registered = plugins.has_hook("pre_file_write")
    except ScopeSwitchRefused:  # a hosted scope loads no plugins, so only one already loaded can hold a policy
        registered = plugins.get_plugin_manager().has_hook("pre_file_write")
    if not registered:
        return None
    from approval import context  # health: allow PLC0415 -- only a registered policy needs it
    from tools.builtin.files.tool import _file_ops_uses_host_paths  # health: allow PLC0415 -- it imports this module

    if not _file_ops_uses_host_paths(file_ops):
        return "BLOCKED: file write policy requires a supported host filesystem namespace"
    targets = _targets(args, resolved, entries or {})
    if not targets or any(not target["path"] for target in targets):
        return "BLOCKED: file write policy requires resolved targets"
    snapshot = {"tool_name": tool_name, "args": args, "targets": targets, "namespace": "host", "task_id": task_id,
                "session_id": context._approval_session_id.get() or session_id or "",
                "turn_id": context._approval_turn_id.get(), "tool_call_id": context._approval_tool_call_id.get(),
                "write_id": uuid.uuid4().hex}
    return _refusal(tool_name, snapshot, plugins.invoke_hook("pre_file_write", **copy.deepcopy(snapshot)))


def require_write_allowed(tool_name: str, args: dict[str, Any], *, task_id: str, session_id: Optional[str], file_ops,
                          resolved: dict[str, Optional[str]], entries: Optional[dict[str, Optional[str]]] = None,
                          ) -> None:
    """Raise ``PermissionError`` when a plugin's ``pre_file_write`` policy refuses this write.

    The caller keeps the paths, content and ``file_ops`` it passed and writes with exactly those, so nothing a
    callback does redirects the write. Without a registered policy nothing changes; with one, a filesystem
    the host cannot name paths on, an unresolved target or any fault refuses the write.
    """
    try:
        refusal = _check(tool_name, args, task_id=task_id, session_id=session_id, file_ops=file_ops,
                         resolved=resolved, entries=entries)
    except Exception:  # health: allow BLE001 -- a failed policy cannot authorize a write
        logger.warning("pre_file_write policy failed; %s blocked", tool_name, exc_info=True)
        refusal = "BLOCKED: file write policy failed"
    if refusal:
        raise PermissionError(refusal)
