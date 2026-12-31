#!/usr/bin/env python3
"""
Git Branch Tool - Git branch operations

Provides Git branch management: list, create, delete, and switch branches.
"""

import json
import os
import re
import shlex
from typing import Optional


# Branch/ref names are validated before they become part of the shell command sent
# through the configured terminal backend (defense in depth on top of shlex quoting).
_REF_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/@-]*$")


def _validate_ref(value: Optional[str], label: str) -> Optional[str]:
    """Return an error string for an unsafe ref/branch name, else None."""
    if value is None:
        return None
    if (
        not isinstance(value, str)
        or not value
        or value.startswith("-")
        or ".." in value
        or not _REF_RE.match(value)
    ):
        return (
            f"Invalid {label}: {value!r}. Use a branch/ref name with letters, digits, "
            "and . _ / @ - only (no leading '-', no spaces or shell metacharacters)."
        )
    return None


def _run_git(args: list[str], cwd: Optional[str] = None, task_id: Optional[str] = None) -> dict[str, any]:
    """Run a git command through the configured terminal backend.

    Delegates to ``tools.terminal_tool.terminal_tool`` so backend selection (local,
    Docker, SSH, Modal, ...), workdir mapping, timeouts and the terminal approval
    guards all apply. Never spawns a host ``subprocess`` directly.
    """
    try:
        from tools.terminal_tool import terminal_tool
    except Exception as e:
        return {"success": False, "error": f"Terminal backend unavailable: {e}", "returncode": None}
    try:
        command = shlex.join(["git", *args])
        # Leave an omitted cwd as None so terminal_tool can apply the session/task
        # directory selection instead of being overridden by the Hermes host cwd.
        raw = terminal_tool(command, workdir=cwd, timeout=30, task_id=task_id)
        data = json.loads(raw) if isinstance(raw, str) else raw
    except Exception as e:
        return {"success": False, "error": str(e), "returncode": None}
    exit_code = data.get("exit_code")
    output = (data.get("output") or "").strip()
    error = data.get("error")
    success = exit_code == 0 and not error
    return {
        "success": success,
        "stdout": output if success else "",
        "stderr": "" if success else (str(error or output or "git command failed")),
        "returncode": exit_code,
    }


def git_branch(
    operation: str,
    branch_name: Optional[str] = None,
    start_point: Optional[str] = None,
    cwd: Optional[str] = None,
    force: bool = False,
    task_id: Optional[str] = None,
) -> str:
    """
    Perform Git branch operations.

    Args:
        operation: Operation to perform (list, create, delete, switch)
        branch_name: Name of branch for create/delete/switch
        start_point: Starting commit/branch for create (default: current HEAD)
        cwd: Working directory for git command
        force: Force delete unmerged branch (use with delete operation)

    Returns:
        JSON string with operation results
    """
    repo_root = cwd  # None means "use the configured backend's session working directory"

    if operation == "list":
        result = _run_git(["branch", "-a"], repo_root, task_id=task_id)
        if result["success"]:
            branches = [b.strip() for b in result["stdout"].split("\n") if b.strip()]
            current = None
            for b in branches:
                if b.startswith("*"):
                    current = b[1:].strip()
                    break
            return json.dumps({
                "success": True,
                "operation": "list",
                "current_branch": current,
                "branches": branches,
            })
        return json.dumps({
            "success": False,
            "error": result.get("stderr") or result.get("error") or "Failed to list branches",
        })

    elif operation == "create":
        if not branch_name:
            return json.dumps({
                "success": False,
                "error": "branch_name required for create operation",
            })
        ref_error = _validate_ref(branch_name, "branch_name") or _validate_ref(start_point, "start_point")
        if ref_error:
            return json.dumps({"success": False, "error": ref_error})
        args = ["checkout", "-b", branch_name]
        if start_point:
            args.append(start_point)
        result = _run_git(args, repo_root, task_id=task_id)
        if result["success"]:
            return json.dumps({
                "success": True,
                "operation": "create",
                "branch": branch_name,
                "message": f"Created and switched to branch '{branch_name}'",
            })
        return json.dumps({
            "success": False,
            "error": result.get("stderr") or result.get("error") or "Failed to create branch",
        })

    elif operation == "delete":
        if not branch_name:
            return json.dumps({
                "success": False,
                "error": "branch_name required for delete operation",
            })
        ref_error = _validate_ref(branch_name, "branch_name")
        if ref_error:
            return json.dumps({"success": False, "error": ref_error})

        # Forced deletion (`git branch -D`) is classified as dangerous by the
        # terminal approval guards, so routing through terminal_tool makes the
        # shared approval gate decide (approve/deny) instead of a host subprocess
        # or a hard-coded block.
        flag = "-D" if force else "-d"
        result = _run_git(["branch", flag, branch_name], repo_root, task_id=task_id)
        if result["success"]:
            return json.dumps({
                "success": True,
                "operation": "delete",
                "branch": branch_name,
                "force": force,
                "message": f"Deleted branch '{branch_name}' (forced: {force})",
            })
        error_text = result.get("stderr") or result.get("error") or "Failed to delete branch"
        return json.dumps({
            "success": False,
            "error": error_text,
            "force": force,
            "approval_required": bool(force) and "approval" in error_text.lower(),
        })

    elif operation == "switch":
        if not branch_name:
            return json.dumps({
                "success": False,
                "error": "branch_name required for switch operation",
            })
        ref_error = _validate_ref(branch_name, "branch_name")
        if ref_error:
            return json.dumps({"success": False, "error": ref_error})
        # `git switch` is unambiguous: `git checkout <name>` would restore a tracked
        # file matching a missing branch name (and discard unstaged edits) while
        # reporting a successful switch.
        result = _run_git(["switch", branch_name], repo_root, task_id=task_id)
        if result["success"]:
            return json.dumps({
                "success": True,
                "operation": "switch",
                "branch": branch_name,
                "message": f"Switched to branch '{branch_name}'",
            })
        return json.dumps({
            "success": False,
            "error": result.get("stderr") or result.get("error") or "Failed to switch branch",
        })

    else:
        return json.dumps({
            "success": False,
            "error": f"Unknown operation: {operation}",
        })


def check_git_branch_requirements() -> bool:
    """Availability check against the configured execution backend, not the Hermes host."""
    try:
        from tools.terminal_tool import terminal_tool

        raw = terminal_tool("git --version", timeout=10)
        data = json.loads(raw) if isinstance(raw, str) else raw
        return data.get("exit_code") == 0 and not data.get("error")
    except Exception:
        return False


GIT_BRANCH_SCHEMA = {
    "name": "git_branch",
    "description": (
        "Perform Git branch operations: list, create, delete, and switch branches.\n\n"
        "Operations:\n"
        "- list: List all local and remote branches\n"
        "- create: Create a new branch and switch to it\n"
        "- delete: Delete a local branch\n"
        "- switch: Switch to an existing branch"
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "operation": {
                "type": "string",
                "description": "Operation to perform",
                "enum": ["list", "create", "delete", "switch"],
            },
            "branch_name": {
                "type": "string",
                "description": "Name of branch for create/delete/switch",
            },
            "start_point": {
                "type": "string",
                "description": "Starting commit/branch for create (default: current HEAD)",
            },
            "cwd": {
                "type": "string",
                "description": "Working directory for git operation",
            },
            "force": {
                "type": "boolean",
                "description": "Force delete unmerged branch (use with delete operation)",
                "default": False,
            },
            "task_id": {
                "type": "string",
                "description": "Optional task ID for tracking",
            },
        },
        "required": ["operation"],
    },
}


from tools.registry import registry

registry.register(
    name="git_branch",
    toolset="git",
    schema=GIT_BRANCH_SCHEMA,
    handler=lambda args, **kw: git_branch(
        operation=args.get("operation", "list"),
        branch_name=args.get("branch_name"),
        start_point=args.get("start_point"),
        cwd=args.get("cwd"),
        force=args.get("force", False),
        task_id=kw.get("task_id"),
    ),
    check_fn=check_git_branch_requirements,
    emoji="🌿",
)
