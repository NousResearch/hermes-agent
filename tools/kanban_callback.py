"""Apply Kanban decisions captured by agent Telegram buttons.

Kept outside ``hermes_cli`` so the long-lived gateway imports no CLI command
module. Board mutations use the same public CLI surface as the watchdog.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

_VALID_DECISIONS = frozenset({"approve", "reject"})
_WORKER_ENV_KEYS = (
    "HERMES_KANBAN_TASK",
    "HERMES_KANBAN_RUN_ID",
    "HERMES_KANBAN_WORKSPACE",
    "HERMES_KANBAN_BRANCH",
    # Fence markers inherited from worker/gateway contexts: the gateway env
    # does not set these, but cron workers and delegate children do, and any
    # one of them makes the CLI refuse board mutations.
    "HERMES_DELEGATED_CHILD_CONTEXT",
    "HERMES_SUPERVISED_CHILD",
    "_HERMES_GATEWAY",
    "HERMES_GATEWAY_SESSION",
)


def _hermes_executable() -> str:
    """Resolve a usable ``hermes`` CLI; repo venv shim is the fallback."""
    executable = shutil.which("hermes")
    if executable:
        return executable
    fallback = Path(__file__).resolve().parents[1] / ".venv" / "bin" / "hermes"
    if fallback.is_file() and os.access(fallback, os.X_OK):
        return str(fallback)
    raise RuntimeError("Hermes CLI is not available")


def _run_kanban_cli(profile: str, *args: str) -> tuple[int, str, str]:
    """Run a profile's default-board Kanban CLI without worker fencing."""
    executable = _hermes_executable()
    env = os.environ.copy()
    for key in _WORKER_ENV_KEYS:
        env.pop(key, None)
    proc = subprocess.run(
        [executable, "--profile", profile, "kanban", "--board", "default", *args],
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
        env=env,
    )
    return proc.returncode, proc.stdout, proc.stderr


def _detail(stdout: str, stderr: str, fallback: str) -> str:
    text = (stderr or stdout or fallback).strip()
    return text.splitlines()[-1][:240] if text else fallback


def apply_argus_decision(
    task_id: str,
    decision: str,
    *,
    actor: str | None = None,
) -> dict[str, Any]:
    """Record an Argus decision; only approval unblocks the task.

    Rejection is durable evidence only: it leaves the task blocked for its owner
    to revise, re-route, or close. The returned mapping is intentionally small so
    platform adapters can render success/failure without parsing CLI output.
    """
    if not isinstance(task_id, str) or not task_id.strip():
        raise ValueError("task_id must be a non-empty string")
    if decision not in _VALID_DECISIONS:
        raise ValueError("decision must be 'approve' or 'reject'")

    task_id = task_id.strip()
    actor_display = (actor or "").strip() or "unknown"
    author = f"telegram:argus:{actor_display}"
    if decision == "approve":
        comment = f"✅ Approved via Telegram by {actor_display}."
    else:
        comment = (
            f"❌ Declined via Telegram by {actor_display}; "
            "task remains blocked pending owner action."
        )

    rc, stdout, stderr = _run_kanban_cli(
        "argus", "comment", task_id, comment, "--author", author)
    if rc != 0:
        return {
            "task_id": task_id,
            "decision": decision,
            "commented": False,
            "unblocked": False,
            "reason": _detail(stdout, stderr, "could not record decision"),
        }

    if decision == "reject":
        return {
            "task_id": task_id,
            "decision": decision,
            "commented": True,
            "unblocked": False,
            "reason": "declined; task remains blocked pending owner action",
        }

    rc, stdout, stderr = _run_kanban_cli("argus", "unblock", task_id)
    return {
        "task_id": task_id,
        "decision": decision,
        "commented": True,
        "unblocked": rc == 0,
        "reason": None if rc == 0 else _detail(stdout, stderr, "could not unblock task"),
    }


def apply_prometheus_decision(
    task_id: str,
    decision: str,
    *,
    actor: str | None = None,
) -> dict[str, Any]:
    """Record a Prometheus decision; approval unblocks the task.

    The Prometheus watchdog sends inline buttons with callback data
    ``pk:<task_id>:<verdict>:<DavidID>``. This helper is the backend for
    ``_handle_pk_callback`` in the Telegram adapter.

    Rejection is durable evidence only: it leaves the task blocked for its owner
    to revise, re-route, or close. The returned mapping is intentionally small so
    platform adapters can render success/failure without parsing CLI output.
    """
    if not isinstance(task_id, str) or not task_id.strip():
        raise ValueError("task_id must be a non-empty string")
    if decision not in _VALID_DECISIONS:
        raise ValueError("decision must be 'approve' or 'reject'")

    task_id = task_id.strip()
    actor_display = (actor or "").strip() or "unknown"
    author = f"telegram:prometheus:{actor_display}"
    if decision == "approve":
        comment = f"✅ Approved via Telegram by {actor_display}."
    else:
        comment = (
            f"❌ Declined via Telegram by {actor_display}; "
            "task remains blocked pending owner action."
        )

    rc, stdout, stderr = _run_kanban_cli(
        "prometheus", "comment", task_id, comment, "--author", author)
    if rc != 0:
        return {
            "task_id": task_id,
            "decision": decision,
            "commented": False,
            "unblocked": False,
            "reason": _detail(stdout, stderr, "could not record decision"),
        }

    if decision == "reject":
        return {
            "task_id": task_id,
            "decision": decision,
            "commented": True,
            "unblocked": False,
            "reason": "declined; task remains blocked pending owner action",
        }

    rc, stdout, stderr = _run_kanban_cli("prometheus", "unblock", task_id)
    return {
        "task_id": task_id,
        "decision": decision,
        "commented": True,
        "unblocked": rc == 0,
        "reason": None if rc == 0 else _detail(stdout, stderr, "could not unblock task"),
    }
