"""A goal's linked plan file (``/goal planfile <path>``): the authority each progress check re-reads.

Only the path and a content revision are stored. Every continuation prompt names the file and its
current revision (and says when it changed since the last check); the agent re-reads the file
itself, so the plan's text never lands in goal state, and the prompt is a new user turn that leaves
the cached conversation prefix untouched. A plan that cannot be read is reported, never rebuilt.
"""
from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional


@dataclass
class GoalPlan:
    path: str            # absolute path, resolved when linked
    revision: str = ""   # content revision last shown to the agent

    @classmethod
    def from_dict(cls, data: Any) -> Optional[GoalPlan]:
        if not isinstance(data, dict) or not str(data.get("path") or "").strip():
            return None
        return cls(path=str(data["path"]), revision=str(data.get("revision") or ""))


def read_revision(path: str) -> tuple[str, str]:
    """``(revision, "")`` for a readable file, else ``("", problem)``."""
    try:
        data = Path(path).read_bytes()
    except FileNotFoundError:
        return "", "file not found"
    except OSError as exc:
        return "", exc.strerror or type(exc).__name__
    return hashlib.sha256(data).hexdigest()[:12], ""


def link_plan(path_text: str, cwd: Optional[str]) -> GoalPlan:
    path = Path(path_text.strip()).expanduser()
    if not path.is_absolute():
        path = Path(cwd or ".") / path
    path = path.resolve()
    revision, problem = read_revision(str(path))
    if problem:
        raise ValueError(f"cannot link {path}: {problem}")
    return GoalPlan(path=str(path), revision=revision)


def _modified(path: str) -> str:
    try:
        return time.strftime("%Y-%m-%d %H:%M", time.localtime(Path(path).stat().st_mtime))
    except OSError:
        return "unknown"


def plan_block(plan: GoalPlan) -> tuple[str, str]:
    """The continuation-prompt block and the current revision (empty when the file is unavailable)."""
    revision, problem = read_revision(plan.path)
    if problem:
        return (f"Authoritative plan: {plan.path} is unavailable ({problem}). Do not reconstruct it from "
                "memory or earlier messages; tell the user it is missing and ask the user for it before "
                "giving any progress advice."), ""
    changed = (f"\nIt changed since the last check (was {plan.revision})."
               if plan.revision and plan.revision != revision else "")
    return (f"Authoritative plan: {plan.path} — revision {revision} (modified {_modified(plan.path)}).{changed}\n"
            "Re-read this file before advising on progress. Where it disagrees with anything remembered from "
            "earlier in the conversation or from memory, the file wins. Say which points come from the file and "
            "which are remembered preferences."), revision


def describe(plan: Optional[GoalPlan]) -> str:
    if plan is None:
        return "(no plan file linked — /goal planfile <path> makes a file the goal's authoritative plan)"
    revision, problem = read_revision(plan.path)
    return f"Plan file: {plan.path} — " + (f"UNAVAILABLE ({problem})" if problem else f"revision {revision}")
