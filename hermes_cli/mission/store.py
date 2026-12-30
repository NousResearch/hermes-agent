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

# Disk-owned pending-evaluation transition state: supervisor saves always
# take the disk value — the ONLY writers are the locked conditional
# operations (set_pending_eval / resolve_pending_eval / commit_cycle /
# set_operator_transition), so an operator resume issued while a child runs
# survives every routine save the incumbent makes afterwards.
TRANSITION_KEYS = ("pending_eval", "pending_gen")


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
            "evaluator_sessions": [],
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
                text = self.state_file.read_text(encoding="utf-8-sig")
            except OSError as exc:
                raise ValueError(f"cannot read {self.state_file} ({exc})") from exc
            state.update(self._parse_state_object(text))
        return state

    def refresh_tunables(self, state: dict) -> None:
        """Merge operator/evaluator edits of tunable keys from disk into ``state``."""
        try:
            disk = json.loads(self.state_file.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError):
            return
        if not isinstance(disk, dict):
            return
        for key in TUNABLE_KEYS:
            if key in disk:
                state[key] = disk[key]

    @contextlib.contextmanager
    def _state_lock(self):
        """Hold the run/state.lock flock for a read-modify-write section."""
        import fcntl

        lock_path = self.run / "state.lock"
        with lock_path.open("w", encoding="utf-8") as lock_fh:
            fcntl.flock(lock_fh, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lock_fh, fcntl.LOCK_UN)

    def _read_state_locked(self) -> dict:
        """Read state.json strictly for admission/transition sections.

        A MISSING file is a fresh mission (empty dict; callers substitute
        defaults). An EXISTING but unreadable or malformed file RAISES:
        substituting defaults would let admission run the executor without
        the pending evaluation, and a transition write would overwrite the
        operator's only copy with defaults — refuse instead, and never
        modify the file.
        """
        if not self.state_file.exists():
            return {}
        try:
            text = self.state_file.read_text(encoding="utf-8-sig")
        except OSError as exc:
            raise ValueError(f"cannot read {self.state_file} ({exc})") from exc
        return self._parse_state_object(text)

    def _parse_state_object(self, text: str) -> dict:
        """THE strict state decoder, shared by every reader: valid JSON that
        is a JSON object, or a readable refusal — never a silent substitute
        (a list or null document is as unusable as malformed syntax)."""
        try:
            disk = json.loads(text)
        except ValueError as exc:
            raise ValueError(
                f"cannot parse {self.state_file} ({exc}) — fix or delete the "
                "JSON and restart the mission"
            ) from exc
        if not isinstance(disk, dict):
            raise ValueError(
                f"{self.state_file} must be a JSON object, not "
                f"{type(disk).__name__} — fix or delete it and restart"
            )
        return disk

    def _write_state_locked(self, state: dict) -> None:
        import time

        tmp = self.state_file.with_suffix(f".tmp.{os.getpid()}.{time.time_ns()}")
        tmp.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
        tmp.replace(self.state_file)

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
                            disk = self._parse_state_object(
                                self.state_file.read_text(encoding="utf-8-sig")
                            )
                        except ValueError as exc:
                            raise ValueError(
                                f"cannot parse {self.state_file} ({exc}) — fix "
                                "the JSON by hand; refusing to overwrite "
                                "mission state"
                            ) from exc
                    else:
                        # strict: corrupt state is never silently replaced
                        # by a routine save (that would erase the pending
                        # evaluation); a missing file is a fresh mission
                        if self.state_file.exists():
                            disk = self._read_state_locked()
                if state is None:
                    # RMW converges the disk to the full default schema: a
                    # partial state (e.g. written by mission start before any
                    # supervisor save) must never persist as-partial — later
                    # readers (admission_snapshot feeding the supervisor's
                    # self.state) index required keys like "cycle" directly.
                    new = {**self.default_state(), **disk}
                    if updates:
                        new.update(updates)
                else:
                    new = dict(state)
                    # disk-owned keys survive supervisor saves: tunables
                    # (operator/evaluator edits), operator launch settings,
                    # and the pending-evaluation transition (its writers are
                    # the locked conditional ops, never a routine save)
                    for key in (*TUNABLE_KEYS, *OPERATOR_KEYS, *TRANSITION_KEYS):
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

    def set_flag(self, name: str, token: str | None = None) -> Path:
        path = self.run / name
        path.write_text(token or "", encoding="utf-8")
        return path

    def flag_token(self, name: str) -> str | None:
        """The identity carried by a flag file (empty means anonymous)."""
        with contextlib.suppress(OSError):
            return (self.run / name).read_text(encoding="utf-8-sig").strip()
        return None

    def set_flag_locked(self, name: str, token: str | None = None) -> Path:
        """Set a flag under the state lock (serialized against
        clear_flag_if, so a resume can never race an escalation's set)."""
        with self._state_lock():
            return self.set_flag(name, token)

    def clear_flag_if(self, name: str, token: str | None) -> bool:
        """Release a flag ONLY if it still carries `token` — a newer pause
        (a fresh token from a later escalation) is never released by a
        resume that observed the old one."""
        with self._state_lock():
            current = self.flag_token(name)
            if current != token:
                return False
            (self.run / name).unlink(missing_ok=True)
            return True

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
            raw = title.split("—", 1)[1].strip().lower()
            # directive titles come from evaluator prose and may contain
            # path separators (e.g. "m-red/p-green re-verified"); the slug
            # must stay a single filename component or the promotion below
            # targets a nonexistent subdirectory and dies.
            slug = re.sub(r"[^a-z0-9]+", "-", raw).strip("-")[:40] or slug
        promoted = self.directives / f"{number:04d}-{slug}.md"
        # Hand-assembled mission dirs (goal.md + run/ without a full init)
        # may lack directives/: create the destination parent instead of
        # dying on replace() — a missing layout dir must never take down
        # the supervisor after a successful evaluator run.
        promoted.parent.mkdir(parents=True, exist_ok=True)
        staged.replace(promoted)
        with contextlib.suppress(OSError):
            staging.rmdir()
        return promoted

    # --- pending-evaluation transitions (all locked + conditional) ---------
    def set_operator_transition(self, updates: dict) -> None:
        """An operator transition (resume): bump the pending generation and
        apply `updates` atomically. The generation bump is what makes a
        supervisor's in-flight resolution of an OLDER request a no-op."""
        with self._state_lock():
            disk = {**self.default_state(), **(self._read_state_locked() or {})}
            disk.update(updates)
            disk["pending_gen"] = int(disk.get("pending_gen", 0)) + 1
            self._write_state_locked(disk)

    def set_pending_eval(self, trigger: str, base_gen: int) -> str:
        """Queue a pending evaluation unless the operator superseded us.

        Writes `trigger` only when the disk generation still matches the
        generation this supervisor observed (base_gen); a newer operator
        request (a resume) wins and is returned unchanged."""
        with self._state_lock():
            disk = self._read_state_locked()
            gen = int(disk.get("pending_gen", 0))
            if gen != base_gen:
                return str(disk.get("pending_eval") or "")
            disk["pending_eval"] = trigger
            self._write_state_locked(disk)
            return trigger

    def resolve_pending_eval(self, base_gen: int) -> str | None:
        """Mark the pending evaluation resolved — unless the operator filed a
        newer request while it ran (base_gen superseded): then the newer
        request survives and is returned for immediate processing."""
        with self._state_lock():
            disk = self._read_state_locked()
            gen = int(disk.get("pending_gen", 0))
            if gen != base_gen:
                return disk.get("pending_eval")
            disk["pending_eval"] = None
            self._write_state_locked(disk)
            return None

    def commit_cycle(
        self, state: dict, trigger: str | None, base_gen: int
    ) -> tuple[int, str | None]:
        """The atomic cycle-completion save: cycle number, crash accounting,
        in-flight marker AND the next pending evaluation move together —
        while preserving any operator request filed during the cycle (a
        newer pending generation wins over our own trigger)."""
        with self._state_lock():
            disk = self._read_state_locked()
            state = dict(state)
            # concurrent external edits survive, exactly like save_state:
            # tunables (operator/evaluator) and operator launch settings
            for key in (*TUNABLE_KEYS, *OPERATOR_KEYS):
                if key in disk:
                    state[key] = disk[key]
            gen = int(disk.get("pending_gen", 0))
            effective = trigger
            if gen != base_gen:
                state["pending_eval"] = disk.get("pending_eval")
                effective = disk.get("pending_eval")
            else:
                state["pending_eval"] = trigger
            state["pending_gen"] = gen
            self._write_state_locked(state)
            return gen, effective

    def admission_snapshot(self) -> tuple[dict, bool, bool]:
        """State + SLEEP/PAUSE flags read atomically under the admission
        lock: an operator pause/resume can never land between the state read
        and the flag checks that gate executor admission."""
        with self._state_lock():
            # Merge defaults: a partial-but-valid state on disk (missing
            # file OR partial keys) must never reach the supervisor as
            # self.state — run() indexes required keys directly.
            state = {**self.default_state(), **(self._read_state_locked() or {})}
            return state, self.has_flag("SLEEP"), self.has_flag("PAUSE")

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
