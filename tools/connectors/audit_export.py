"""Export one workspace's connector coverage records from this profile's ``connector-events.log``.

The workspace comes from the signed-in Nous credential's ``org_id`` claim, never from the caller:
an export for a login that names no organisation is refused instead of guessed. A record is
exported only when its own ``workspace`` (the organisation of the bearer that authorised that
request) equals it. Records from another workspace, or with none (written before records carried
one, refused locally before any request, or a token without an organisation), are counted and left
out, so an export never crosses a boundary.

Each exported call keeps only an allow-listed set of fields: no argument, response data or
credential can pass through even if one reached the log. Each call is joined to the last policy
revision the Portal reported for the same workspace before it (``policy_last_reported``, with that
read's own request id). The gateway does not say which revision it applied to a call, so
``policy_revision`` stays ``null``; ``service_confirmation`` stays ``"unknown"``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator, Optional

from tools.connectors.coverage import LOG_NAME

__all__ = ["UnknownWorkspace", "WorkspaceExport", "current_workspace", "export_workspace"]

_BACKUPS = 3  # ``append_audit_line`` rotation: ``.1`` newest backup … ``.3`` oldest
_CALL_FIELDS = ("ts", "request_id", "dispatch", "turn", "session", "connector", "tool", "account", "action",
                "decision", "decided_by", "outcome")
_POLICY_FIELDS = ("ts", "route", "policy_revision", "mode", "request_id")


class UnknownWorkspace(Exception):
    """The signed-in credential names no workspace, so no export scope can be trusted."""


@dataclass
class WorkspaceExport:
    workspace: str
    calls: list[dict[str, Any]] = field(default_factory=list)
    policies: list[dict[str, Any]] = field(default_factory=list)
    other_workspace: int = 0
    no_workspace: int = 0


def current_workspace() -> str:
    """The organisation of this profile's Nous credential, read from disk with no refresh or network."""
    from tools.connectors.coverage import workspace_of
    from tools.managed_tool_gateway import peek_nous_access_token

    token = peek_nous_access_token()
    workspace = workspace_of(f"Bearer {token}") if token else None
    if workspace is None:
        raise UnknownWorkspace("The signed-in account names no workspace.")
    return workspace


def _lines(log: Path) -> Iterator[dict[str, Any]]:
    for path in [log.with_name(f"{log.name}.{i}") for i in range(_BACKUPS, 0, -1)] + [log]:
        if not path.is_file():
            continue
        for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                entry = json.loads(raw)
            except ValueError:
                continue
            if isinstance(entry, dict) and entry.get("event") in ("connector_call", "connector_policy"):
                yield entry


def export_workspace(home: Path, workspace: Optional[str]) -> WorkspaceExport:
    """Every call and policy record of ``workspace`` in ``home``'s log, oldest first."""
    if not workspace:
        raise UnknownWorkspace("No workspace to export.")
    out = WorkspaceExport(workspace=workspace)
    last_policy: Optional[dict[str, Any]] = None
    for entry in _lines(home / "logs" / LOG_NAME):
        owner = entry.get("workspace")
        if not owner:
            out.no_workspace += 1
            continue
        if owner != workspace:
            out.other_workspace += 1
            continue
        if entry["event"] == "connector_policy":
            last_policy = {k: entry.get(k) for k in _POLICY_FIELDS}
            out.policies.append(last_policy)
            continue
        out.calls.append({
            **{k: entry.get(k) for k in _CALL_FIELDS},
            "policy_last_reported": last_policy,
            "policy_revision": None,
            "service_confirmation": "unknown",
        })
    return out
