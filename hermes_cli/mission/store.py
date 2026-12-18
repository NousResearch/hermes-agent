"""Mission store: layout, state.json, flags — the file protocol of a mission."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

# Keys the operator or the evaluator may edit in run/state.json between
# cycles; the supervisor merges them from disk before every save so an
# external edit is never clobbered by a supervisor write.
TUNABLE_KEYS = (
    "stall_minutes",
    "max_turns",
    "run_budget_seconds",
    "eval_run_budget_seconds",
    "yolo",
)

VERDICTS = ("CONTINUE", "REDIRECT", "GOAL_MET", "ESCALATE", "BLOCKED")


def default_plans_root() -> Path:
    """Default root for mission directories (``~/plans``)."""
    return Path.home() / "plans"


@dataclass
class MissionStore:
    """File-backed state of one mission directory."""

    root: Path

    # --- paths -----------------------------------------------------------
    @property
    def run(self) -> Path:
        return self.root / "run"

    @property
    def state_file(self) -> Path:
        return self.run / "state.json"

    @property
    def goal(self) -> Path:
        return self.root / "goal.md"

    @property
    def plan(self) -> Path:
        return self.root / "plan.md"

    @property
    def status(self) -> Path:
        return self.root / "status.md"

    @property
    def log(self) -> Path:
        return self.root / "log.md"

    @property
    def inbox(self) -> Path:
        return self.root / "INBOX.md"

    @property
    def directives(self) -> Path:
        return self.root / "directives"

    @property
    def artifacts(self) -> Path:
        return self.root / "artifacts"

    # --- creation ---------------------------------------------------------
    @classmethod
    def init(
        cls, slug: str, title: str | None = None, root: Path | None = None
    ) -> MissionStore:
        """Create a dated mission layout under ``root/YYYY-MM/``.

        Refuses to touch an existing directory's files: every artifact is
        written only when missing, so re-running init is a no-op.
        """
        if not slug or "/" in slug or slug.startswith("."):
            raise ValueError(
                f"invalid mission slug {slug!r} — use kebab-case without path separators"
            )
        plans_root = root or default_plans_root()
        now = datetime.now()
        month = now.strftime("%Y-%m")
        mission_dir = plans_root / month / f"{now.strftime('%Y-%m-%d_%H%M')}_{slug}"
        store = cls(mission_dir)
        store._create_layout(title or slug, now)
        return store

    def _create_layout(self, title: str, now: datetime) -> None:
        for d in (self.directives, self.artifacts, self.run):
            d.mkdir(parents=True, exist_ok=True)
        stamp = now.strftime("%Y-%m-%d %H:%M")
        self._write_if_missing(
            self.goal,
            f"# Goal: {title}\n\n"
            "## Constraints\n- <hard rules the executor must never break>\n\n"
            "## Acceptance criteria\n- <each objectively checkable>\n\n"
            "## Done means\n- <usually: all acceptance criteria pass>\n",
        )
        self._write_if_missing(
            self.plan,
            "# Plan\n\n> Evaluator-owned. Checkpoints carry verifiable acceptance commands.\n"
            "> Populated by directive 0000 at first start.\n\n## Checkpoints\n",
        )
        self._write_if_missing(
            self.log, f"# Log (append-only)\n\n## [{stamp}] init | {title}\n"
        )
        self._write_if_missing(
            self.status, "# Status (executor journal, append-only)\n"
        )
        self._write_if_missing(
            self.inbox,
            "# INBOX (human -> mission; executor acknowledges every entry)\n",
        )
        self._write_if_missing(
            self.root / "INDEX.md",
            "# Artifact index (task-id | one-line result | path)\n",
        )
        if not self.state_file.exists():
            self.save_state(self.default_state())
        for lock in ("executor.lock", "evaluator.lock"):
            (self.run / lock).touch(exist_ok=True)

    @staticmethod
    def _write_if_missing(path: Path, content: str) -> None:
        if not path.exists():
            path.write_text(content, encoding="utf-8")

    @staticmethod
    def default_state() -> dict:
        return {
            "cycle": 0,
            "executor_session": None,
            "last_directive": None,
            "stall_minutes": 20,
            "max_turns": 40,
            "run_budget_seconds": 3600,
            "eval_run_budget_seconds": 1200,
            "evaluator_profile": "pmm-evaluator",
            "spine": None,
            "yolo": False,
            "started_at": datetime.now().isoformat(),
        }

    # --- state.json ---------------------------------------------------------
    def load_state(self) -> dict:
        state = self.default_state()
        if self.state_file.exists():
            try:
                state.update(
                    json.loads(self.state_file.read_text(encoding="utf-8-sig"))
                )
            except ValueError as exc:
                raise ValueError(
                    f"cannot parse {self.state_file} ({exc}) — fix or delete the JSON and "
                    "restart the mission; supervisor-owned keys fall back to defaults"
                ) from exc
        return state

    def refresh_tunables(self, state: dict) -> None:
        """Merge operator/evaluator edits of tunable keys from disk into ``state``."""
        try:
            disk = json.loads(self.state_file.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError):
            return
        for key in TUNABLE_KEYS:
            if key in disk:
                state[key] = disk[key]

    def save_state(self, state: dict) -> None:
        """Persist ``state`` atomically, preserving external tunable edits.

        Tunables (``TUNABLE_KEYS``) are owned by the disk file: this merge
        keeps edits made by the operator or the evaluator between supervisor
        saves. To change a tunable programmatically, use :meth:`set_tunables`
        — a plain ``load_state``/modify/``save_state`` round trip would be
        reverted by this merge.
        """
        self.refresh_tunables(state)
        tmp = self.state_file.with_suffix(".tmp")
        tmp.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
        tmp.replace(self.state_file)

    def set_tunables(self, overrides: dict) -> None:
        """Change tunable keys by editing state.json directly (disk-first).

        The sanctioned way to adjust ``stall_minutes``, budgets, ``yolo`` or
        ``evaluator_profile`` at runtime: external actors (operator, CLI,
        evaluator) and programmatic callers share the same semantics.
        """
        disk: dict = {}
        if self.state_file.exists():
            try:
                disk = json.loads(self.state_file.read_text(encoding="utf-8-sig"))
            except ValueError:
                disk = {}
        disk.update(overrides)
        tmp = self.state_file.with_suffix(".tmp")
        tmp.write_text(json.dumps(disk, indent=2) + "\n", encoding="utf-8")
        tmp.replace(self.state_file)

    # --- flags / journal ------------------------------------------------------
    def has_flag(self, name: str) -> bool:
        return (self.run / name).exists()

    def set_flag(self, name: str) -> Path:
        path = self.run / name
        path.touch()
        return path

    def clear_flag(self, name: str) -> None:
        (self.run / name).unlink(missing_ok=True)

    def append_log(self, action: str, subject: str) -> None:
        stamp = datetime.now().strftime("%Y-%m-%d %H:%M")
        with self.log.open("a", encoding="utf-8") as fh:
            fh.write(f"\n## [{stamp}] {action} | {subject}\n")

    def append_supervisor_log(self, event: str, detail: str = "") -> None:
        stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        line = f"[{stamp}] {event}" + (f" | {detail}" if detail else "")
        with (self.run / "supervisor.log").open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")

    def status_size(self) -> int:
        try:
            return self.status.stat().st_size
        except OSError:
            return 0

    def goal_is_unfilled(self) -> bool:
        """True when goal.md still carries the init placeholders."""
        try:
            text = self.goal.read_text(encoding="utf-8-sig")
        except OSError:
            return True
        return "<hard rules the executor must never break>" in text

    # --- directives -------------------------------------------------------------
    def next_directive_no(self) -> int:
        highest = -1
        if self.directives.is_dir():
            for path in self.directives.iterdir():
                name = path.name
                if name[:1].isdigit():
                    try:
                        highest = max(highest, int(name.split("-", 1)[0]))
                    except ValueError:
                        continue
        return highest + 1

    def user_units_dir(self) -> Path:
        """systemd user unit directory (XDG-aware)."""
        xdg = os.environ.get("XDG_CONFIG_HOME")
        base = Path(xdg) if xdg else Path.home() / ".config"
        return base / "systemd" / "user"
