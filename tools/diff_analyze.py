#!/usr/bin/env python3
"""
Diff Analyze Tool - Analyze Git diffs

Provides Git diff analysis: generate diffs, summarize changes, and identify file types.
"""

import json
import os
import subprocess
import re
from typing import Dict, List, Optional


def _run_git(args: list[str], cwd: Optional[str] = None) -> dict[str, any]:
    """Run a git command and return the result."""
    try:
        result = subprocess.run(
            ["git"] + args,
            cwd=cwd or os.getcwd(),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=30,
            check=False,
        )
        return {
            "success": result.returncode == 0,
            "stdout": result.stdout.strip(),
            "stderr": result.stderr.strip(),
            "returncode": result.returncode,
        }
    except Exception as e:
        return {
            "success": False,
            "error": str(e),
        }


def _host_backend_error(tool_name: str, task_id: Optional[str]) -> Optional[str]:
    """Refuse host-only file access when the task runs on a non-local terminal backend."""
    task = task_id or "default"
    hosted = False
    backend = "local"
    try:
        from terminal_backends.hosted_scope import hosted_scope
        from terminal_backends.workspace_paths import _terminal_env_type_for_task

        hosted = hosted_scope() is not None
        backend = str(_terminal_env_type_for_task(task) or "local").lower()
    except Exception:
        backend = (os.environ.get("TERMINAL_ENV") or "local").lower()
    env_backend = (os.environ.get("TERMINAL_ENV") or "").strip().lower()
    if backend == "local" and env_backend and env_backend != "local":
        backend = env_backend
    if not hosted and backend == "local":
        return None
    label = "hosted sandbox" if hosted and backend == "local" else backend
    return (
        f"{tool_name} reads files on the local host filesystem, but this task uses "
        f"terminal backend '{label}'. Run it in a local-backend session instead."
    )


def _resolve_diff_comparison(base: Optional[str], target: Optional[str]) -> tuple[str, str, str]:
    """Return one (revision_spec, resolved_base, resolved_target) shared by diff and numstat."""
    if base and target:
        return f"{base}..{target}", base, target
    if base:
        return f"{base}..HEAD", base, "HEAD"
    if target:
        return f"HEAD..{target}", "HEAD", target
    return "HEAD", "HEAD", "working tree"


def _git_pathspecs(file_filter: Optional[str]) -> list[str]:
    """Translate the simple comma-separated file_filter into git pathspecs for both git commands."""
    specs: list[str] = []
    for raw in (file_filter or "").split(","):
        pattern = raw.strip()
        if not pattern:
            continue
        if pattern.startswith(":"):
            specs.append(pattern)
        elif any(ch in pattern for ch in "*?["):
            if "/" in pattern:
                specs.append(f":(glob){pattern}")
            else:
                specs.append(f":(glob){pattern}")
                specs.append(f":(glob)**/{pattern}")
        else:
            specs.append(pattern)
            if "/" not in pattern:
                specs.append(f":(glob)**/{pattern}")
    return list(dict.fromkeys(specs))


def _parse_numstat(numstat_output: str) -> dict[str, int]:
    """Parse git diff --numstat output for accurate per-file line counts.

    Each line: ``insertions\\tdeletions\\tpath``
    Binary files show ``-\\t-\\tpath``.
    """
    stats = {"files_changed": 0, "insertions": 0, "deletions": 0}
    for line in numstat_output.split("\n"):
        if not line.strip():
            continue
        parts = line.split("\t")
        if len(parts) < 3:
            continue
        ins_str, dels_str = parts[0], parts[1]
        if ins_str == "-" or dels_str == "-":
            # binary file — count as 1 changed file, 0 lines
            stats["files_changed"] += 1
            continue
        try:
            stats["insertions"] += int(ins_str)
            stats["deletions"] += int(dels_str)
            stats["files_changed"] += 1
        except ValueError:
            continue
    return stats


def _analyze_diff_details(diff_output: str) -> list[dict[str, str]]:
    """Analyze individual file changes in diff."""
    files = []
    current_file = None
    current_changes = {"additions": 0, "deletions": 0}
    
    for line in diff_output.split("\n"):
        if line.startswith("diff --git"):
            if current_file:
                files.append({
                    "file": current_file,
                    "additions": current_changes["additions"],
                    "deletions": current_changes["deletions"],
                })
            match = re.search(r"diff --git a/(.+) b/(.+)", line)
            if match:
                current_file = match.group(2) if match.group(2) != "/dev/null" else match.group(1)
            current_changes = {"additions": 0, "deletions": 0}
        elif line.startswith("+") and not line.startswith("+++"):
            current_changes["additions"] += 1
        elif line.startswith("-") and not line.startswith("---"):
            current_changes["deletions"] += 1
    
    if current_file:
        files.append({
            "file": current_file,
            "additions": current_changes["additions"],
            "deletions": current_changes["deletions"],
        })
    
    return files


def diff_analyze(
    base: Optional[str] = None,
    target: Optional[str] = None,
    file_filter: Optional[str] = None,
    summary: bool = True,
    cwd: Optional[str] = None,
    task_id: Optional[str] = None,
) -> str:
    """
    Analyze Git diffs between commits, branches, or working tree.

    Args:
        base: Base commit/branch (default: working tree vs HEAD)
        target: Target commit/branch (default: HEAD)
        file_filter: Filter by file pattern (e.g., *.py)
        summary: Return summary only instead of full diff
        cwd: Working directory for git operation
        task_id: Optional task ID for tracking

    Returns:
        JSON string with diff analysis results
    """
    backend_error = _host_backend_error("diff_analyze", task_id)
    if backend_error:
        return json.dumps({"success": False, "error": backend_error}, ensure_ascii=False)

    if cwd:
        if not os.path.isdir(cwd):
            return json.dumps({
                "success": False,
                "error": f"Working directory not found: {cwd}",
            })
        if not os.access(cwd, os.R_OK):
            return json.dumps({
                "success": False,
                "error": f"Working directory not readable: {cwd}",
            })
    
    repo_root = cwd or os.getcwd()
    revision_spec, resolved_base, resolved_target = _resolve_diff_comparison(base, target)
    pathspec_args = ["--", *_git_pathspecs(file_filter)]
    if len(pathspec_args) == 1:
        pathspec_args = []

    # Fetch unified diff for context / file_changes. UTF-8 decoding with replacement keeps
    # non-cp1252 content from failing on Windows; a real git failure is returned as an error
    # instead of masquerading as a successful empty diff. Both commands share the same
    # resolved revision range and pathspec so patch, file_changes and stats always agree.
    result = _run_git(["diff", "--no-color", revision_spec, *pathspec_args], repo_root)
    if not result["success"]:
        return json.dumps({
            "success": False,
            "error": f"git diff failed: {result.get('error') or result.get('stderr') or 'unknown error'}",
            "stderr": result.get("stderr", ""),
            "returncode": result.get("returncode"),
        }, ensure_ascii=False)
    diff_output = result.get("stdout", "")

    # Fetch --numstat for accurate line-count stats using the identical range and pathspec.
    numstat_result = _run_git(["diff", "--numstat", revision_spec, *pathspec_args], repo_root)
    if not numstat_result["success"]:
        return json.dumps({
            "success": False,
            "error": (
                "git diff --numstat failed: "
                f"{numstat_result.get('error') or numstat_result.get('stderr') or 'unknown error'}"
            ),
            "stderr": numstat_result.get("stderr", ""),
            "returncode": numstat_result.get("returncode"),
        }, ensure_ascii=False)
    numstat_output = numstat_result.get("stdout", "")

    stats = _parse_numstat(numstat_output) if numstat_output else {"files_changed": 0, "insertions": 0, "deletions": 0}
    
    file_changes_all = _analyze_diff_details(diff_output) if diff_output else []
    
    file_types: dict[str, int] = {}
    for fc in file_changes_all:
        ext = os.path.splitext(fc["file"])[1] if "." in fc["file"] else "no_ext"
        file_types[ext] = file_types.get(ext, 0) + 1
    
    response = {
        "success": True,
        "base": resolved_base,
        "target": resolved_target,
        "stats": stats,
        "file_types": file_types,
    }
    
    if summary:
        response["summary"] = f"{stats['files_changed']} files changed, {stats['insertions']} insertions, {stats['deletions']} deletions"
    else:
        response["diff"] = diff_output[:50000] if len(diff_output) > 50000 else diff_output
        response["file_changes"] = file_changes_all[:100]
    
    return json.dumps(response, ensure_ascii=False)


def check_diff_analyze_requirements() -> bool:
    """Diff analyze tool requires git to be installed."""
    try:
        result = subprocess.run(
            ["git", "--version"],
            capture_output=True,
            timeout=5,
            check=False,
        )
        return result.returncode == 0
    except Exception:
        return False


DIFF_ANALYZE_SCHEMA = {
    "name": "diff_analyze",
    "description": (
        "Analyze Git diffs between commits, branches, or working tree. Summarize changes by file, additions, and deletions.\n\n"
        "Parameters:\n"
        "- base: Base commit/branch (default: HEAD)\n"
        "- target: Target commit/branch (default: working tree)\n"
        "- file_filter: Filter by file pattern (e.g., *.py)\n"
        "- summary: Return summary only instead of full diff"
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "base": {
                "type": "string",
                "description": "Base commit/branch (default: HEAD)",
            },
            "target": {
                "type": "string",
                "description": "Target commit/branch (default: working tree)",
            },
            "file_filter": {
                "type": "string",
                "description": "Filter by file pattern (e.g., *.py, *.js)",
            },
            "summary": {
                "type": "boolean",
                "description": "Return summary only instead of full diff",
                "default": True,
            },
            "cwd": {
                "type": "string",
                "description": "Working directory for git operation",
            },
            "task_id": {
                "type": "string",
                "description": "Optional task ID for tracking",
            },
        },
    },
}


from tools.registry import registry

registry.register(
    name="diff_analyze",
    toolset="git",
    schema=DIFF_ANALYZE_SCHEMA,
    handler=lambda args, **kw: diff_analyze(
        base=args.get("base"),
        target=args.get("target"),
        file_filter=args.get("file_filter"),
        summary=args.get("summary", True),
        cwd=args.get("cwd"),
        task_id=kw.get("task_id"),
    ),
    check_fn=check_diff_analyze_requirements,
    emoji="📊",
)