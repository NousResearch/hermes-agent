"""Check receipts: what a child actually ran and how it ended, read from its tool results, never from its summary.

A parent that only gets prose ("all tests pass") has to choose between trusting it and running the suite again; in a
32-run panel the re-run took 35% of every delegated task's wall time. The runtime already holds the facts (each
terminal call's command, exit code and output), so the result carries them and the parent can skip a check that
passed on the code as the child left it.

One rule decides ``passed``: the shell must prove the check's OWN exit status. ``pytest | tail``, ``pytest || true``
and ``pytest a; pytest b`` exit 0 whatever the suite did, so those runs are reported as unverified, never as passed.
The shell reading is the one the verification ledger already uses (``agent.verification_evidence``), applied to the
command exactly as the child sent it. Whatever cannot be read or proven is reported as unverified or stale.
"""
from __future__ import annotations

import json
import os
import re
from collections import deque
from itertools import pairwise
from typing import Any

from agent.subagents.redaction import redact_child_text
from agent.verification_evidence import _segment_status, _split_shell_segments, _strip_command_prefix

_EDIT_TOOLS = {"patch", "write_file"}
_MAX_RUNS, _MAX_FILES, _MAX_PATH = 6, 12, 200
_RUNNERS = {"pytest", "py.test", "tox", "nox", "vitest", "jest", "mocha", "mypy", "pyright", "eslint", "ctest", "tsc"}
_SUBCOMMANDS = {  # runner -> the subcommands whose exit code is a verdict on the tree
    "cargo": {"test", "check", "clippy", "build"}, "go": {"test", "vet", "build"}, "ruff": {"check", "format"},
    "make": {"test", "check", "lint"}, "mvn": {"test", "verify"}, "gradle": {"test", "check"}, "gradlew": {"test", "check"},
    "dotnet": {"test", "build"}, "playwright": {"test"},
    **{pm: frozenset({"test", "lint", "typecheck", "check", "build"}) for pm in ("npm", "pnpm", "yarn", "bun")},
}
_LAUNCHERS = {"npx", "uvx", "bunx"}  # `npx vitest` runs vitest
_PACKAGE_MANAGERS = ("npm", "pnpm", "yarn", "bun")
_UV_RUN_FLAGS = {"--frozen", "--locked", "--no-sync", "--no-project", "--isolated", "--offline", "--active", "-q", "--quiet"}
_INFO_ONLY = {"--version", "--help", "--collect-only", "--co", "--list", "--fixtures"}
_PYTHON = re.compile(r"^python[\d.]*$")
_VERDICT = re.compile(r"\d+ (passed|failed|errors?|skipped|deselected)\b|^OK\b|^Ran \d+ tests?|FAILED|All checks passed"
                      r"|Found \d+ errors?|test result:|\d+ problems?\b", re.MULTILINE)
# Downgrade only: a verdict line that reports failures overrides a clean exit status, never the other way round.
_BAD = re.compile(r"\b[1-9]\d* (failed|errors?|failing)\b|\bFAIL(ED)?\b|\b[Ee]rror\b|\bERROR\b|would be reformatted"
                  r"|Traceback \(most recent call last\)")
NOTE = ("Recorded by Hermes from the subagent's own tool results (not from its summary). A check marked passed and "
        "current already ran on the files as the subagent left them: rely on it instead of running it again. Run a "
        "check yourself only when it is missing, failed, unverified or stale, or after you change files.")


def _json(content: Any) -> dict[str, Any] | None:
    """The result's leading JSON object, or None. Guard notes are appended after it, compaction replaces it with a
    stub, and multimodal results arrive as a list of parts: none of those may read as an empty, successful result."""
    if isinstance(content, list):
        content = next((p.get("text") for p in content if isinstance(p, dict) and isinstance(p.get("text"), str)), "")
    if isinstance(content, dict):
        return content
    if not isinstance(content, str):
        return None
    try:
        value, _end = json.JSONDecoder().raw_decode(content.lstrip())
    except ValueError:
        return None
    return value if isinstance(value, dict) else None


def _is_check(tokens: list[str]) -> bool:
    """True when the segment's command (not an argument to grep, pip or cat) is a test, lint, type or build run."""
    tokens = _strip_command_prefix(tokens)
    if tokens[:2] == ["uv", "run"]:
        tokens = tokens[2:]
        while tokens and tokens[0] in _UV_RUN_FLAGS:
            tokens = tokens[1:]
        if tokens[:1] and tokens[0].startswith("-"):
            return False  # an option that takes a value (`--with pytest`): what follows is not known to be the command
    while tokens and (os.path.basename(tokens[0]) in _LAUNCHERS or (tokens[0] in _PACKAGE_MANAGERS and tokens[1:2] == ["exec"])):
        tokens = tokens[2 if tokens[1:2] == ["exec"] else 1:]
    if not tokens or _INFO_ONLY.intersection(tokens):
        return False
    head, rest = os.path.basename(tokens[0]), tokens[1:]
    if _PYTHON.match(head):
        return any(a == "-m" and b in ("pytest", "unittest") for a, b in pairwise(rest))
    if head in _RUNNERS or head == "run_tests.sh" or tokens[0].endswith("scripts/check"):
        return True
    words = [t for t in rest if not t.startswith("-")]
    if head in _PACKAGE_MANAGERS and words[:1] == ["run"]:
        words = words[1:]
    return bool(words) and words[0].split(":")[0] in _SUBCOMMANDS.get(head, ())  # `npm run test:unit`


def _own_status(command: str, exit_code: int) -> tuple[bool, bool | None, str]:
    """``(is_check, passed, cd_target)`` for the command AS SENT (a newline separates commands like ``;``).
    ``passed`` is None when the shell hid the check's own status."""
    segments = _split_shell_segments(command)
    checks = [i for i, s in enumerate(segments) if _is_check(s.tokens)]
    if not checks:
        return False, None, ""
    where = next((s.tokens[1] for s in reversed(segments[:checks[0]]) if s.tokens[0] == "cd" and len(s.tokens) == 2), "")
    statuses = [_segment_status(segments, i, exit_code) for i in checks]
    if any(statuses) or exit_code != 0:
        return True, False, where
    return True, (True if all(s == 0 for s in statuses) else None), where


def _verdict_line(output: str) -> str:
    lines = [ln.strip() for ln in output.splitlines() if ln.strip()]
    hit = next((ln for ln in reversed(lines) if _VERDICT.search(ln)), lines[-1] if lines else "")
    return redact_child_text(hit.strip("= "), force=False)[:140]


_SETUP = re.compile(r"^(?:cd\s+\S+\s*(?:&&|;)\s*|[A-Za-z_][A-Za-z0-9_]*=\S*\s+)+")  # the directory is shown separately


def _short(text: str, limit: int = 180) -> str:
    text = redact_child_text(text, force=False)  # before the cut: a token split in half is no longer recognisable
    return text if len(text) <= limit else text[:limit // 2 - 20] + " … " + text[-(limit // 2 + 15):]


def _run(raw: str, args: dict[str, Any], result: dict[str, Any] | None) -> dict[str, Any] | None:
    """One terminal call as a receipt row, or None when it was not a check or has no exit code yet."""
    exit_code = result.get("exit_code") if result is not None else None
    if result is not None and type(exit_code) is not int:
        return None
    is_check, passed, cd_target = _own_status(raw, exit_code or 0)
    command = " ".join(raw.split())
    if not is_check:
        return None
    if result is None:  # compacted or spilled: whatever it said is gone, so it proves nothing
        passed, line = None, "(result no longer readable)"
    else:
        line = _verdict_line(str(result.get("output") or ""))
        if passed is not False and _BAD.search(line):
            passed = False
    where = str(args.get("workdir") or cd_target)
    return {"command": _short(_SETUP.sub("", command) or command), "exit_code": exit_code, "passed": passed, "result": line,
            **({"cwd": _short(where, _MAX_PATH)} if where else {})}


def build_receipts(messages: Any, since: int = 0) -> dict[str, Any] | None:
    """``{"runs": [...], "files_changed": [...], "note": ...}`` or None when the child ran no check and changed no file.

    A run is ``current`` when no patch/write_file came after it: the tree it judged is the tree the child returned.
    Background and still-running commands have no exit code and are left out rather than guessed. A result that can
    no longer be read counts against trust: an unreadable edit makes earlier runs stale, an unreadable check replaces
    that command's earlier verdict with "unverified", an edit call with no result at all makes every run stale.
    ``since`` is where this run's own messages start (``action='continue'`` replays the earlier run's history first):
    a check from before it judged files that the parent or a sibling may have changed in between.
    """
    if not isinstance(messages, list):
        return None
    from agent.message_metadata import TOOL_CALL_UID
    from session_rules.turns import TOOL_CALL_UIDS, ordered_tool_call_uids

    pending: dict[str, deque[dict[str, Any]]] = {}  # a call waits under its durable uid AND its provider id
    edits: list[dict[str, Any]] = []
    runs: dict[str, tuple[int, dict[str, Any]]] = {}
    files: list[str] = []
    last_edit = -1
    for index, msg in enumerate(messages):
        if not isinstance(msg, dict):
            continue
        if msg.get("role") == "assistant":
            calls = [c for c in msg.get("tool_calls") or [] if isinstance(c, dict)]
            for call, uid in zip(calls, ordered_tool_call_uids(calls, msg.get(TOOL_CALL_UIDS))):
                fn = call.get("function") or {}
                waiting = {"name": fn.get("name") or "", "args": _json(fn.get("arguments")) or {}, "open": True}
                if waiting["name"] in _EDIT_TOOLS:
                    edits.append(waiting)
                for key in {uid, call.get("id")} - {None, ""}:  # an id repeated in one response is answered in order
                    pending.setdefault(key, deque()).append(waiting)
            continue
        if msg.get("role") != "tool":
            continue
        waiting = next((w for key in (msg.get(TOOL_CALL_UID), msg.get("tool_call_id")) if isinstance(key, str)
                        for w in pending.get(key, ()) if w["open"]), None)
        if waiting is None:
            continue
        waiting["open"] = False
        name, args = waiting["name"], waiting["args"]
        result = _json(msg.get("content"))
        if name in _EDIT_TOOLS:
            if result is None:
                last_edit = index
            elif not result.get("error") and result.get("success", True) and not result.get("no_change"):
                last_edit = index
                for path in result.get("files_modified") or [args.get("path")]:
                    if isinstance(path, str) and path and path not in files:
                        files.append(path)
        elif name == "terminal" and not args.get("background"):
            if row := _run(str(args.get("command") or ""), args, result):
                key = f"{row.get('cwd', '')}\0{row['command']}"
                runs.pop(key, None)  # keep the latest run of a repeated command, in order
                runs[key] = (index, row)
    if not runs and not files:
        return None
    if any(w["open"] for w in edits):  # an edit whose result never arrived may have landed
        last_edit = len(messages)
    every = [{**row, "current": at > last_edit and at >= since} for at, row in runs.values()]
    # Runs from before the last edit judged a tree that no longer exists: only the newest one is kept, and only when
    # nothing ran afterwards, so the parent sees that the final tree is unchecked.
    kept = [run for run in every if run["current"]][-_MAX_RUNS:] or every[-1:]
    out: dict[str, Any] = {"runs": kept, "files_changed": [f[-_MAX_PATH:] for f in files[:_MAX_FILES]]}
    if len(files) > 1 and all(os.path.isabs(f) for f in files):
        root = os.path.commonpath(files)
        if root not in ("", os.sep):
            out.update(root=root[-_MAX_PATH:], files_changed=[os.path.relpath(f, root)[-_MAX_PATH:] for f in files[:_MAX_FILES]])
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
            verdict = {True: "passed", False: "FAILED"}.get(run.get("passed"), "UNVERIFIED (its own exit status was not captured)")
            state = verdict + (", current" if run.get("current") else ", STALE (files changed after it)")
            where = f" (in {run['cwd']})" if run.get("cwd") else ""
            lines.append(f"  [{state}] exit {run.get('exit_code')}: `{run.get('command')}`{where}" + (f" -> {run['result']}" if run.get("result") else ""))
    files = receipts.get("files_changed") or []
    if files:
        total = receipts.get("files_changed_total") or len(files)
        where = f" under {receipts['root']}" if receipts.get("root") else ""
        lines.append(f"Files it changed ({total}){where}: " + ", ".join(files) + (" …" if total > len(files) else ""))
    return lines