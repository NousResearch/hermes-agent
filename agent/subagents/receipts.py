"""Check receipts: what a child actually ran and how it ended, read from its tool results, never from its summary.

A parent that only gets prose ("all tests pass") has to choose between trusting it and running the suite again; in a
32-run panel the re-run took 35% of every delegated task's wall time. The runtime already holds the facts (each
terminal call's command, exit code and output), so the result carries them and the parent can skip a check that
passed on the code as the child left it.
"""
from __future__ import annotations

import json
import os
import re
from typing import Any

from agent.subagents.redaction import redact_child_text

_EDIT_TOOLS = {"patch", "write_file"}
_MAX_RUNS, _MAX_FILES = 6, 12
# Commands whose exit code is a verdict on the tree (tests, linters, type checkers, builds).
_CHECK = re.compile(
    r"(?<![\w/.-])(pytest|py\.test|tox|nox|vitest|jest|mocha|mypy|pyright|eslint|ctest|tsc)(?![\w-])"
    r"|-m\s+(pytest|unittest)\b|run_tests\.sh|scripts/check\b|playwright\s+test"
    r"|\b(npm|pnpm|yarn|bun)\s+(run\s+)?(test|lint|typecheck|check|build)\b"
    r"|\bcargo\s+(test|check|clippy|build)\b|\bgo\s+(test|vet|build)\b|\bruff\s+(check|format)\b"
    r"|\bmake\s+(test|check|lint)\b|\b(mvn|gradle\w*|dotnet)\s+test\b")
_VERDICT = re.compile(r"\d+ (passed|failed|errors?|skipped|deselected)\b|^OK\b|^Ran \d+ tests?|FAILED|All checks passed"
                      r"|Found \d+ errors?|test result:|\d+ problems?\b", re.MULTILINE)
_BAD = re.compile(r"\b[1-9]\d* (failed|errors?)\b|\bFAILED\b|Traceback \(most recent call last\)")
NOTE = ("Recorded by Hermes from the subagent's own tool results (not from its summary). A check marked passed and "
        "current already ran on the files as the subagent left them: rely on it instead of running it again. Run a "
        "check yourself only when it is missing, failed or stale, or after you change files.")


def _json(text: Any) -> dict[str, Any]:
    try:
        value = json.loads(text) if isinstance(text, str) else text
    except (TypeError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


def _verdict_line(output: str) -> str:
    lines = [ln.strip() for ln in output.splitlines() if ln.strip()]
    hit = next((ln for ln in reversed(lines) if _VERDICT.search(ln)), lines[-1] if lines else "")
    return hit.strip("= ")[:140]


_SETUP = re.compile(r"^(?:cd\s+\S+\s*(?:&&|;)\s*|[A-Za-z_][A-Za-z0-9_]*=\S*\s+)+")


def _short_command(command: str) -> str:
    """Drop the `cd … &&` / `VAR=…` preamble and keep both ends: the runner and the targets at the tail name the check."""
    command = redact_child_text(_SETUP.sub("", command) or command, force=False)
    return command if len(command) <= 180 else command[:70] + " … " + command[-105:]


def build_receipts(messages: Any) -> dict[str, Any] | None:
    """``{"runs": [...], "files_changed": [...], "note": ...}`` or None when the child ran no check and changed no file.

    A run is ``current`` when no patch/write_file came after it: the tree it judged is the tree the child returned.
    Background and still-running commands have no exit code and are left out rather than guessed.
    """
    if not isinstance(messages, list):
        return None
    calls: dict[str, tuple[int, str, dict[str, Any]]] = {}
    runs: dict[str, dict[str, Any]] = {}
    files: list[str] = []
    last_edit = -1
    for index, msg in enumerate(messages):
        if not isinstance(msg, dict):
            continue
        if msg.get("role") == "assistant":
            for call in msg.get("tool_calls") or []:
                fn = call.get("function") or {}
                if call.get("id"):
                    calls[call["id"]] = (index, fn.get("name") or "", _json(fn.get("arguments")))
        elif msg.get("role") == "tool" and msg.get("tool_call_id") in calls:
            _at, name, args = calls[msg["tool_call_id"]]
            result = _json(msg.get("content"))
            if name in _EDIT_TOOLS and not result.get("error") and result.get("success", True):
                last_edit = index
                for path in result.get("files_modified") or [args.get("path")]:
                    if isinstance(path, str) and path and path not in files:
                        files.append(path)
            elif name == "terminal" and type(result.get("exit_code")) is int and not args.get("background"):
                command = " ".join(str(args.get("command") or "").split())
                if not _CHECK.search(command):
                    continue
                line = _verdict_line(str(result.get("output") or ""))
                # A pipeline reports its LAST command's status, so `pytest | tail` exits 0 on a red suite: the
                # verdict line has to agree before the run counts as passed.
                passed = result["exit_code"] == 0 and not _BAD.search(line)
                runs.pop(command, None)  # keep the latest run of a repeated command, in order
                runs[command] = {"command": _short_command(command), "exit_code": result["exit_code"],
                                 "passed": passed, "result": redact_child_text(line, force=False), "_at": index}
    if not runs and not files:
        return None
    every = list(runs.values())
    for run in every:
        run["current"] = run.pop("_at") > last_edit
    # Runs from before the last edit judged a tree that no longer exists: only the newest one is kept, and only when
    # nothing ran afterwards, so the parent sees that the final tree is unchecked.
    kept = [run for run in every if run["current"]][-_MAX_RUNS:] or every[-1:]
    out: dict[str, Any] = {"runs": kept, "files_changed": files[:_MAX_FILES]}
    if len(files) > 1 and all(os.path.isabs(f) for f in files):
        root = os.path.commonpath(files)
        if root not in ("", os.sep):
            out.update(root=root, files_changed=[os.path.relpath(f, root) for f in files[:_MAX_FILES]])
    if len(files) > _MAX_FILES:
        out["files_changed_total"] = len(files)
    if kept:
        out["note"] = NOTE
    return out


def receipt_lines(entry: dict[str, Any]) -> list[str]:
    """Notice lines for one child's receipts (the async path renders text; the joined path returns the dict)."""
    receipts = entry.get("checks")
    if not isinstance(receipts, dict):
        return []
    lines: list[str] = []
    runs = [r for r in receipts.get("runs") or [] if isinstance(r, dict)]
    if runs:
        lines.append("Checks it ran — " + NOTE)
        for run in runs:
            state = ("passed" if run.get("passed") else "FAILED") + (", current" if run.get("current") else ", STALE (files changed after it)")
            lines.append(f"  [{state}] exit {run.get('exit_code')}: `{run.get('command')}`" + (f" -> {run['result']}" if run.get("result") else ""))
    files = receipts.get("files_changed") or []
    if files:
        total = receipts.get("files_changed_total") or len(files)
        where = f" under {receipts['root']}" if receipts.get("root") else ""
        lines.append(f"Files it changed ({total}){where}: " + ", ".join(files) + (" …" if total > len(files) else ""))
    return lines