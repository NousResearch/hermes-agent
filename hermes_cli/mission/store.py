"""Mission store: layout, state.json, flags — the file protocol of a mission."""

from __future__ import annotations

import contextlib
import json
import os
import re
import shutil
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
    "evaluator_profile",
    "yolo",
)

VERDICTS = ("CONTINUE", "REDIRECT", "GOAL_MET", "ESCALATE", "BLOCKED")

# Operator-owned launch settings: like tunables, these are preserved from
# disk by supervisor saves (an incumbent must not revert an operator's
# `mission start` write made while it was running).
OPERATOR_KEYS = ("profile", "spine")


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

        The directory name carries the creation timestamp, so re-running
        init creates a NEW mission a minute later rather than resuming the
        old one; within the same timestamp the layout is preserved as-is
        (no existing file is touched).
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
            "## Resource constraints\n"
            "- VM sizing ladder: 4 GiB first; 6 if needed; 8 only ONE at a "
            "time, shut down the moment the lane idles\n"
            "- Beyond 8 GiB or multiple large VMs: escalate the exact "
            "requirement for REMOTE execution, never grow the local footprint\n"
            "- One heavy lane at a time: one VM, or the container lane, "
            "never both\n"
            "- Teardown rule: stop/delete VMs and clusters the moment a lane "
            "no longer needs them\n"
            "- Host budget: leave headroom; a mission that OOMs the host "
            "loses its own cycles to the OOM killer\n\n"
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
        (self.run / "supervisor.lock").touch(exist_ok=True)

    @staticmethod
    def _write_if_missing(path: Path, content: str) -> None:
        if not path.exists():
            path.write_text(content, encoding="utf-8")

    @staticmethod
    def default_state() -> dict:
        return {
            "cycle": 0,
            "executor_session": None,
            "session_yolo": None,
            "last_directive": None,
            "pending_eval": None,
            "in_flight": None,
            "last_stop": None,
            "consecutive_crashes": 0,
            "stall_minutes": 20,
            "max_turns": 40,
            "run_budget_seconds": 3600,
            "eval_run_budget_seconds": 1200,
            "evaluator_profile": "mission-evaluator",
            "profile": "default",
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

    def _locked_state_write(
        self, state: dict | None = None, updates: dict | None = None
    ) -> None:
        """Write state.json under the state lock.

        Writers serialize on ``run/state.lock`` and use a unique temporary
        file, so two writers can never interleave or share a stale tmp.
        ``state`` is the supervisor's full new state (tunables merged back
        from disk so external edits survive); with ``state=None`` this is a
        read-modify-write of the disk file applying ``updates`` — malformed
        JSON is refused there, never silently replaced.
        """
        import contextlib
        import fcntl

        import time

        lock_path = self.run / "state.lock"
        with lock_path.open("w", encoding="utf-8") as lock_fh:
            fcntl.flock(lock_fh, fcntl.LOCK_EX)
            try:
                disk: dict = {}
                if self.state_file.exists():
                    if state is None:
                        try:
                            disk = json.loads(
                                self.state_file.read_text(encoding="utf-8-sig")
                            )
                        except ValueError as exc:
                            raise ValueError(
                                f"cannot parse {self.state_file} ({exc}) — fix "
                                "the JSON by hand; refusing to overwrite "
                                "mission state"
                            ) from exc
                    else:
                        with contextlib.suppress(OSError, ValueError):
                            disk = json.loads(
                                self.state_file.read_text(encoding="utf-8-sig")
                            )
                if state is None:
                    new = dict(disk)
                    if updates:
                        new.update(updates)
                else:
                    new = dict(state)
                    # disk-owned keys survive supervisor saves: tunables
                    # (operator/evaluator edits) and operator launch settings
                    for key in (*TUNABLE_KEYS, *OPERATOR_KEYS):
                        if key in disk:
                            new[key] = disk[key]
                tmp = self.state_file.with_suffix(
                    f".tmp.{os.getpid()}.{time.time_ns()}"
                )
                tmp.write_text(json.dumps(new, indent=2) + "\n", encoding="utf-8")
                tmp.replace(self.state_file)
            finally:
                fcntl.flock(lock_fh, fcntl.LOCK_UN)

    def save_state(self, state: dict) -> None:
        """Persist ``state`` atomically, preserving external tunable edits.

        Tunables (``TUNABLE_KEYS``) are owned by the disk file: this merge
        keeps edits made by the operator or the evaluator between supervisor
        saves. To change a tunable programmatically, use :meth:`set_tunables`
        — a plain ``load_state``/modify/``save_state`` round trip would be
        reverted by this merge.
        """
        self._locked_state_write(state=state)

    def set_tunables(self, overrides: dict) -> None:
        """Change tunable keys by editing state.json directly (disk-first).

        The sanctioned way to adjust ``stall_minutes``, budgets, ``yolo`` or
        ``evaluator_profile`` at runtime: external actors (operator, CLI,
        evaluator) and programmatic callers share the same semantics. Keys
        outside ``TUNABLE_KEYS`` are rejected — supervisor-owned state
        (cycle, session, directives) is not tunable.
        """
        unknown = sorted(set(overrides) - set(TUNABLE_KEYS))
        if unknown:
            raise ValueError(
                f"not tunable: {', '.join(unknown)} — "
                f"tunable keys are {', '.join(TUNABLE_KEYS)}"
            )
        self._locked_state_write(updates=overrides)

    def set_session_config(self, config: dict) -> None:
        """Change operator-owned launch settings (profile, spine) in place.

        A locked read-modify-write of the disk state — never a full replace,
        so a supervisor running concurrently keeps its progress.
        """
        self._locked_state_write(updates=config)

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
        """True when goal.md still carries any init placeholder."""
        try:
            text = self.goal.read_text(encoding="utf-8-sig")
        except OSError:
            return True
        return any(
            marker in text
            for marker in (
                "<hard rules the executor must never break>",
                "<each objectively checkable>",
                "<usually: all acceptance criteria pass>",
            )
        )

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

    def directive_path(self, number: int) -> Path:
        """The expected file for directive ``number`` (may not exist yet)."""
        first = next(
            (
                p
                for p in sorted(self.directives.glob(f"{number:04d}-*.md"))
                if p.is_file()
            ),
            None,
        )
        return first or self.directives / f"{number:04d}.md"

    # --- directive staging (evaluators write here; only validated
    # artifacts are promoted into directives/) -----------------------------
    def staging_dir(self, number: int, attempt: int = 1, invocation: int = 1) -> Path:
        """Per-invocation, per-attempt staging directory: attempt N of
        evaluation M validates only what IT staged — a failed attempt's (or a
        whole earlier evaluation's) artifact, even one that could not be
        cleaned up, can never authorize a later validation."""
        return self.run / "staging" / f"d{number:04d}-e{invocation}a{attempt}"

    def staged_directive_path(
        self, number: int, attempt: int = 1, invocation: int = 1
    ) -> Path:
        """The exact file path the evaluator is told to write (rendered into
        its prompt; the supervisor and the evaluator cannot disagree)."""
        return self.staging_dir(number, attempt, invocation) / "directive.md"

    def discard_staging(
        self, number: int, attempt: int = 1, invocation: int = 1
    ) -> None:
        """Drop a staged (unvalidated) directive — best effort; unique
        per-invocation directories make a failed cleanup harmless."""
        with contextlib.suppress(OSError):
            shutil.rmtree(self.staging_dir(number, attempt, invocation))

    def validate_staged_directive(
        self, number: int, attempt: int = 1, invocation: int = 1
    ) -> str | None:
        """The staged verdict, or None when the artifact is not trustworthy.

        Exactly one staged file; exactly one ``verdict:`` declaration line,
        which must be a bare known verdict word. Template lines, trailing
        junk, duplicated or malformed declarations all fail.
        """
        staging = self.staging_dir(number, attempt, invocation)
        if not staging.is_dir():
            return None
        files = sorted(p for p in staging.iterdir() if p.is_file())
        if len(files) != 1:
            return None  # zero or multiple candidates: ambiguous authority
        try:
            text = files[0].read_text(encoding="utf-8-sig")
        except OSError:
            return None
        # EVERY line that declares a verdict must be a bare known verdict;
        # there must be exactly one declaration.
        # leading whitespace is normalized: an indented conflicting
        # declaration is still a declaration
        declarations = [
            ln for ln in text.splitlines() if ln.strip().startswith("verdict:")
        ]
        if len(declarations) != 1:
            return None
        word = declarations[0].strip()[len("verdict:") :].strip()
        if word not in VERDICTS or " " in word:
            return None
        return word

    def promote_staged_directive(
        self, number: int, attempt: int = 1, invocation: int = 1
    ) -> Path:
        """Move the single validated staged file into directives/."""
        staging = self.staging_dir(number, attempt, invocation)
        staged = next(p for p in sorted(staging.iterdir()) if p.is_file())
        slug = "directive"
        try:
            title = staged.read_text(encoding="utf-8-sig").splitlines()[0]
        except (OSError, IndexError):
            title = ""
        if "—" in title:
            slug = title.split("—", 1)[1].strip().lower().replace(" ", "-")[:40] or slug
        promoted = self.directives / f"{number:04d}-{slug}.md"
        staged.replace(promoted)
        with contextlib.suppress(OSError):
            staging.rmdir()
        return promoted

    def archive_escalation(self) -> None:
        """Retire a resolved escalation file so the reason cannot linger."""
        escalation = self.run / "ESCALATION.md"
        if not escalation.exists():
            return
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        with contextlib.suppress(OSError):
            escalation.rename(self.run / f"ESCALATION.resolved-{stamp}.md")

    def user_units_dir(self) -> Path:
        """systemd user unit directory (XDG-aware)."""
        xdg = os.environ.get("XDG_CONFIG_HOME")
        base = Path(xdg) if xdg else Path.home() / ".config"
        return base / "systemd" / "user"
