"""Starter agents: reviewed profile distributions bundled with Hermes.

Each starter is an ordinary distribution under ``assets/starter_agents/<key>/`` whose
``distribution.yaml`` also carries a ``starter:`` block (title, summary, example result,
accounts it needs, model cost). Previewing only reads those files: nothing is installed,
scheduled or sent to a model. ``hermes profile install starter:<key>`` installs it through
the normal distribution path, so it lands as a NEW profile with its scheduled tasks paused.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import hermes_yaml as yaml

STARTER_PREFIX = "starter:"
STARTERS_DIR = Path(__file__).parent / "assets" / "starter_agents"


@dataclass(frozen=True)
class StarterTask:
    name: str
    schedule: str
    prompt: str


@dataclass(frozen=True)
class StarterAgent:
    key: str
    title: str
    summary: str
    description: str
    example_result: str
    accounts: list[str] = field(default_factory=list)
    model_cost: str = ""
    tasks: list[StarterTask] = field(default_factory=list)


def starter_dir(key: str) -> Path | None:
    """Bundled directory for starter *key*, or None when no such starter ships."""
    key = key.strip()
    if not key or "/" in key or "\\" in key or key.startswith("."):
        return None
    path = STARTERS_DIR / key
    return path if (path / "distribution.yaml").is_file() else None


def shipped_tasks(path: Path) -> list[StarterTask]:
    store = path / "cron" / "jobs.json"
    if not store.is_file():
        return []
    jobs = json.loads(store.read_text(encoding="utf-8-sig")).get("jobs") or []
    return [StarterTask(str(j.get("name") or j.get("id")), str(j.get("schedule") or ""), str(j.get("prompt") or ""))
            for j in jobs if isinstance(j, dict)]


def load_starter(key: str) -> StarterAgent | None:
    path = starter_dir(key)
    if path is None:
        return None
    data: dict[str, Any] = yaml.safe_load((path / "distribution.yaml").read_text(encoding="utf-8-sig")) or {}
    meta = data.get("starter") or {}
    return StarterAgent(
        key=key, title=str(meta.get("title") or key), summary=str(meta.get("summary") or ""),
        description=str(data.get("description") or ""), example_result=str(meta.get("example_result") or "").rstrip(),
        accounts=[str(a) for a in meta.get("accounts") or []], model_cost=str(meta.get("model_cost") or ""),
        tasks=shipped_tasks(path),
    )


def list_starters() -> list[StarterAgent]:
    if not STARTERS_DIR.is_dir():
        return []
    found = (load_starter(p.name) for p in sorted(STARTERS_DIR.iterdir()) if p.is_dir())
    return [s for s in found if s is not None]


def render_gallery(starters: list[StarterAgent]) -> str:
    lines = ["Starter agents (preview one with `hermes profile starters <name>`):", ""]
    width = max((len(s.key) for s in starters), default=0)
    lines += [f"  {s.key.ljust(width)}  {s.title}: {s.summary}" for s in starters]
    return "\n".join(lines)


def _indent(text: str) -> str:
    return "\n".join(f"    {line}" for line in text.splitlines())


def render_preview(starter: StarterAgent) -> str:
    """Everything a user should see before adopting *starter*. Pure text: runs nothing."""
    lines = [f"{starter.title} ({starter.key})", f"  {starter.description}", "", "  Example result:",
             _indent(starter.example_result), "", "  Needs:"]
    lines += [f"    • {a}" for a in starter.accounts] or ["    • Nothing beyond a model provider."]
    if starter.model_cost:
        lines += ["", f"  Model cost: {starter.model_cost}"]
    lines += ["", "  Scheduled tasks (arrive paused; nothing runs until you resume one):"]
    for task in starter.tasks:
        lines += [f"    • {task.name}  [{task.schedule}]  paused", _indent(f"  {task.prompt}")]
    if not starter.tasks:
        lines.append("    • none")
    lines += ["", "  Preview only: nothing was installed, scheduled or run.",
              f"  Adopt it as a new agent:  hermes profile install {STARTER_PREFIX}{starter.key}",
              "  Your existing agents are not changed."]
    return "\n".join(lines)
