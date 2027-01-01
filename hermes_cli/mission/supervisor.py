"""The mission supervisor: executor/evaluator state machine, no scheduler.

Reacts to process exits, file changes and stalls only. Wall-clock appears
solely in the stall watchdog and the run budgets. All durable state lives in
the mission directory; the supervisor process itself is disposable (the
systemd spine restarts it after crashes and reboots).

Lifecycle invariants (each is pinned by a test):

1. Exactly one supervisor admits work for a mission: a nonblocking
   mission-wide lock is taken before any state is trusted or any child
   spawned, and held for the supervisor's lifetime.
2. A stopped role cannot keep working alongside its successor: children are
   stopped signal-first (the CLI forwards an agent interrupt to the gateway,
   which owns the turn), then process-group-killed as final cleanup.
3. Every completed executor cycle gets a fresh, validated evaluation before
   the next cycle starts: the pending evaluation trigger is persisted before
   the evaluation runs and recovered after a supervisor restart.
4. Verdicts fail closed: missing, stale, unknown or conflicting verdicts are
   evaluator failures, never permission to continue.
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Protocol

from hermes_cli.mission.prompts import EVALUATOR_PROMPT, EXECUTOR_GO_PROMPT
from hermes_cli.mission.store import VERDICTS, MissionStore


SESSION_ID_RE = re.compile(r"session_id:\s+(\S+)")
#: The mission directory's timestamp prefix (``YYYY-MM-DD_HHMM_``) is dropped
#: from the display slug; over-long/charset edges are left to the CLI's own
#: MAX_TITLE_LENGTH/sanitize validation (PR A).
_MISSION_PREFIX_RE = re.compile(r"^\d{4}-\d{2}-\d{2}_\d{4}_")


def mission_slug(root: Path | str) -> str:
    """The mission's short name: its directory name minus the ``YYYY-MM-DD_HHMM_`` prefix."""
    name = Path(root).name
    return _MISSION_PREFIX_RE.sub("", name) or name or "mission"


def executor_title(slug: str, cycle: int) -> str:
    """Executor session display title for cycle ``cycle`` (1-based)."""
    return f"mission {slug} — executor cycle {cycle}"


def evaluator_title(slug: str, directive_no: int) -> str:
    """Evaluator session display title for the directive it is producing."""
    return f"mission {slug} — evaluator d{directive_no:04d}"


def child_title_prefix(slug: str) -> str:
    """Environment value that prefixes brief-derived subagent titles (H1).

    Exported as ``HERMES_CHILD_TITLE_PREFIX`` on executor and evaluator spawns so
    mission-spawned subagent children are titled ``mission <slug> — <brief first line>``
    at creation (agent/subagents/child_run.py reads it; unset = PR B behavior).
    """
    return f"mission {slug} — "


def brief_first_line(text: Any) -> str:
    """The first non-empty line of a brief, whitespace-collapsed (C22 child-title rule)."""
    if not isinstance(text, str):
        return ""
    for raw in text.splitlines():
        cleaned = " ".join(raw.split())
        if cleaned:
            return cleaned
    return ""


def child_title_candidates(prefix: str, line: str, session_id: str, max_length: int) -> list[str]:
    """Candidate titles for a derived child title: the cut line, then a session-id suffix.

    The prefix and the brief share the same head-cut rule (H1): the prefixed string is
    truncated to ``max_length`` (rstrip). On a uniqueness collision the retry appends
    `` (<first 6 chars of the session id>)``, cutting the head so the total stays within
    the limit.
    """
    candidate = prefix + line
    candidates = [candidate if len(candidate) <= max_length else candidate[:max_length].rstrip()]
    if session_id:
        suffix = f" ({session_id[:6]})"
        room = max_length - len(suffix)
        head = candidate if len(candidate) <= room else candidate[:room].rstrip()
        candidates.append(head + suffix)
    return candidates


def _slug_from_query_file(query_file: Path | str) -> str:
    """The mission root is two levels above ``<mission>/run/<prompt>.md``."""
    return mission_slug(Path(query_file).parent.parent)
VERDICT_RE = re.compile(r"MISSION-VERDICT:\s*(\S+)")


class Terminated(Exception):
    """SIGTERM/SIGINT reached the supervisor while a child was running."""


class HermesRunner(Protocol):
    """Spawns a hermes one-shot process; injectable for tests."""

    def spawn(
        self,
        argv: list[str],
        env: dict[str, str] | None = None,
        stdout=None,
    ) -> subprocess.Popen: ...


class CliHermesRunner:
    """Runs the real ``hermes`` CLI via the installation-aware launcher."""

    def executor_argv(self, state: dict, query_file: Path) -> list[str]:
        from hermes_cli.chat_launch import hermes_command

        args: list[str] = ["--profile", str(state.get("profile", "default"))]
        # yolo, like max_turns/run_budget, is frozen into the session's
        # creation policy at the gateway: the flag is passed only when
        # bootstrapping a fresh session. The environment never carries it
        # (scrubbed per spawn); a live session keeps its creation policy.
        if state.get("yolo") and not state.get("executor_session"):
            args.append("--yolo")
        # -Q: quiet mode is the machine-readable contract — the CLI then
        # prints `session_id: <id>` on exit (resume depends on it) instead
        # of the localized human summary.
        args += ["chat", "--oneshot", "-Q", "--checkpoints"]
        # max_turns / run_budget are frozen at session creation: the gateway
        # rejects changed values on resume, so they are only passed when
        # bootstrapping a fresh executor session.
        if not state.get("executor_session"):
            # Fresh executor session: name it at creation. The resume branch
            # below NEVER carries --title (PR A refuses --title with --resume);
            # later cycles retitle the row via the session store API instead.
            args += [
                "--title",
                executor_title(_slug_from_query_file(query_file), int(state.get("cycle", 0)) + 1),
                "--max-turns",
                str(state["max_turns"]),
                "--run-budget",
                str(state["run_budget_seconds"]),
            ]
        else:
            args += ["--resume", str(state["executor_session"])]
        return hermes_command([*args, "--query-file", str(query_file)])

    def evaluator_argv(
        self,
        state: dict,
        query_file: Path,
        directive_no: int | None = None,
        *,
        attempt: int = 1,
    ) -> list[str]:
        from hermes_cli.chat_launch import hermes_command

        args: list[str] = [
            "--profile",
            str(state["evaluator_profile"]),
            "chat",
        ]
        if directive_no is not None and attempt == 1:
            # Fresh spawn of the directive's evaluation only: a retry attempt
            # (same directive) carries no --title and its session stays untitled.
            args += [
                "--title",
                evaluator_title(_slug_from_query_file(query_file), directive_no),
            ]
        args += [
            "--oneshot",
            "-Q",
            "--ignore-rules",
            "--run-budget",
            str(state["eval_run_budget_seconds"]),
            "--query-file",
            str(query_file),
        ]
        return hermes_command(args)

    def spawn(
        self, argv: list[str], env: dict[str, str] | None = None, stdout=None
    ) -> subprocess.Popen:
        from hermes_cli.process_identity import spawn_owned

        # owned spawn: the child leads a new session/group AND dies with this
        # process by any cause (SIGKILL, OOM) — an executor orphaned by a
        # crashed supervisor would keep writing to the mission dir otherwise.
        kwargs: dict = {
            "env": env if env is not None else os.environ.copy(),
            "text": True,
        }
        if stdout is not None:
            kwargs["stdout"] = stdout
            kwargs["stderr"] = subprocess.STDOUT
        return spawn_owned(argv, purpose="hermes-mission", **kwargs)


class _Flock:
    """Advisory single-flight lock (POSIX only).

    ``fcntl`` is imported lazily so the module (and the platform-neutral CLI
    verbs that never supervise) stays importable on non-POSIX systems.
    Acquisition is explicit (``acquire``/``release``) so callers can scope
    contention handling to the lock operation alone.
    """

    def __init__(self, path: Path) -> None:
        try:
            import fcntl
        except ImportError as exc:  # pragma: no cover - non-POSIX
            raise RuntimeError(
                "mission supervision requires a POSIX OS (no fcntl); the "
                "file verbs `hermes mission init/inbox/status` work anywhere"
            ) from exc
        self._fcntl = fcntl
        self._fh = path.open("w", encoding="utf-8")

    def acquire(self) -> None:
        self._fcntl.flock(self._fh, self._fcntl.LOCK_EX | self._fcntl.LOCK_NB)

    def release(self) -> None:
        with contextlib.suppress(OSError):
            self._fcntl.flock(self._fh, self._fcntl.LOCK_UN)
        with contextlib.suppress(OSError):
            self._fh.close()

    def __enter__(self) -> _Flock:
        self.acquire()
        return self

    def __exit__(self, *_exc) -> None:
        self.release()


class Supervisor:
    """Drives one mission until put to sleep."""

    # Grace added to the evaluator's run budget before the hard stop.
    HARD_TIMEOUT_MARGIN = 120.0

    def __init__(
        self,
        store: MissionStore,
        runner: HermesRunner | None = None,
        poll_interval: float = 5.0,
        evaluator_retries: int = 2,
        notifier=None,
    ) -> None:
        self.store = store
        # A pre-lock snapshot only (run() reloads strictly under the lock);
        # malformed state must surface from run()'s admission, not crash the
        # constructor before the lock/pidfile exist.
        try:
            self.state = store.load_state()
        except (ValueError, OSError):
            self.state = store.default_state()
        self.runner = runner or CliHermesRunner()
        self.poll_interval = poll_interval
        self.evaluator_retries = evaluator_retries
        self.notifier = notifier or self._desktop_notify
        self.terminated = False
        self.child: subprocess.Popen | None = None
        self.killed_by_watchdog = False
        # True when the last child was stopped by a signal from the stop
        # ladder (watchdog/hard-timeout/SIGTERM). The CLI's signal path only
        # REQUESTS a gateway interrupt and exits; it does not await
        # settlement — so ANY signal-stop leaves the turn's fate unconfirmed
        # and the mission must pause rather than continue on top of it.
        self.interrupted_stop = False
        # True when the child's process group was confirmed empty/released
        # after exit (no surviving descendants still writing).
        self._cleanup_confirmed = True
        # The pending-evaluation generation this supervisor last observed on
        # disk: operator transitions (resumes) bump it; our resolutions of an
        # older generation are conditional no-ops (the operator's newer
        # request always wins).
        self._pending_gen = 0
        # Crash accounting is durable: a supervisor restart must not reset it.
        self.consecutive_executor_crashes = int(
            self.state.get("consecutive_crashes", 0)
        )

    # --- process plumbing ---------------------------------------------------
    def _await_process(
        self,
        role: str,
        proc: subprocess.Popen,
        log_path: Path,
        watchdog: bool,
        hard_timeout: float | None,
    ) -> tuple[int, str]:
        """Poll until exit; applies the stall watchdog and hard timeouts.

        Child output goes to *log_path* (never an unread pipe: a child that
        fills the 64 KiB pipe buffer would block forever and look stalled).
        """
        last_status = self.store.status_size()
        last_progress = started = time.monotonic()
        stall_seconds = float(self.state.get("stall_minutes", 20)) * 60
        self.interrupted_stop = False
        self._cleanup_confirmed = True
        while proc.poll() is None:
            if self.terminated:
                self._log("sigterm", f"terminating {role}")
                self._stop_child(proc, signal.SIGTERM, 30)
                raise Terminated()
            if hard_timeout is not None and time.monotonic() - started > hard_timeout:
                self._log(
                    "hard-timeout", f"{role} exceeded {hard_timeout:.0f}s, stopping"
                )
                self.interrupted_stop = True
                self._stop_child(proc, signal.SIGINT, 60)
            if watchdog:
                current = self.store.status_size()
                if current != last_status:
                    last_status = current
                    last_progress = time.monotonic()
                elif time.monotonic() - last_progress > stall_seconds:
                    self._log(
                        "stall-kill", f"no status progress for {stall_seconds:.0f}s"
                    )
                    self.killed_by_watchdog = True
                    self.interrupted_stop = True
                    self._stop_child(proc, signal.SIGINT, 60)
            time.sleep(self.poll_interval)
        try:
            output = log_path.read_text(encoding="utf-8-sig", errors="replace")
        except (OSError, ValueError):
            output = ""
        returncode = proc.returncode if proc.returncode is not None else -1
        return returncode, output

    @staticmethod
    def _stop_child(proc: subprocess.Popen, sig: int, wait_s: int) -> bool:
        """Stop a child the way the CLI can honor: signal first.

        The CLI forwards SIGINT as an agent-interrupt request to the gateway,
        which owns the in-flight turn — a bare SIGKILL would orphan that turn
        server-side. Group-SIGKILL is the final cleanup step only. Returns
        True when the child exited via the signal (graceful: the CLI waits
        for gateway settlement before exiting); False when SIGKILL was
        required (settlement unknown).
        """
        with contextlib.suppress(ProcessLookupError):
            proc.send_signal(sig)
        try:
            proc.wait(timeout=wait_s)
            return True
        except subprocess.TimeoutExpired:
            pass
        with contextlib.suppress(ProcessLookupError, PermissionError):
            # POSIX-only: unreachable on Windows (fcntl lock raises first)
            os.killpg(  # windows-footgun: ok — POSIX-only: unreachable on Windows (fcntl lock raises first)
                os.getpgid(proc.pid),
                getattr(signal, "SIGKILL", signal.SIGTERM),
            )
        with contextlib.suppress(ProcessLookupError):
            proc.kill()
        with contextlib.suppress(subprocess.TimeoutExpired):
            proc.wait(timeout=10)
        return False

    @staticmethod
    def _release_group(proc: subprocess.Popen) -> bool:
        """Hand an exited owned child's group back to the spawn ledger.

        False means the group still has live members (or the release could
        not be confirmed): the caller must stop the survivors before
        admitting another role to this mission.
        """
        try:
            from hermes_cli.process_identity import release_process_group_once_empty

            return bool(release_process_group_once_empty(proc.pid, proc=proc))
        except Exception:  # health: allow BLE001 -- best-effort ledger release: cleanup must never kill the supervision loop, and the ledger API's failure modes are internal to process_identity
            return False

    def _stop_survivors_of(self, proc: subprocess.Popen) -> None:
        """Stop anything left of an owned child's group after its exit."""
        with contextlib.suppress(Exception):
            from hermes_cli.process_identity import stop_owned_group_survivors

            stop_owned_group_survivors(proc.pid)

    def _spawn_and_wait(
        self,
        role: str,
        argv: list[str],
        tag: str,
        watchdog: bool = False,
        hard_timeout: float | None = None,
    ) -> tuple[int, str]:
        log_dir = self.store.run / "logs"
        log_dir.mkdir(exist_ok=True)
        log_path = log_dir / f"{role}-{tag}.log"
        # No role ever inherits executor autonomy settings: yolo is decided
        # per-launch by the state tunable (the --yolo flag), never by the
        # environment this supervisor happened to start under.
        env = {k: v for k, v in os.environ.items() if k != "HERMES_YOLO_MODE"}
        # Settlement evidence: a DISTINCT file the quiet child publishes
        # ONCE at its exit funnel (after every follow-up turn — cron's
        # early-delivery turn report is a different file and never evidence
        # here). Missing = unsettled: a failed write fails closed.
        settlement_path = log_dir / f"{role}-{tag}.settlement.json"
        env["HERMES_MISSION_SETTLEMENT_FILE"] = str(settlement_path)
        # Mission attribution for subagent children spawned under this child (H1):
        # child_run.py prepends the value to brief-derived child titles.
        env["HERMES_CHILD_TITLE_PREFIX"] = child_title_prefix(mission_slug(self.store.root))
        with contextlib.suppress(OSError):
            settlement_path.unlink()
        self._last_turn_report: dict | None = None
        with log_path.open("w", encoding="utf-8") as fh:
            self.child = self.runner.spawn(argv, env=env, stdout=fh)
            self.killed_by_watchdog = False
            try:
                return self._await_process(
                    role, self.child, log_path, watchdog, hard_timeout
                )
            finally:
                child, self.child = self.child, None
                self._cleanup_confirmed = self._release_group(child)
                if not self._cleanup_confirmed:
                    self._stop_survivors_of(child)
                    self._cleanup_confirmed = self._release_group(child)
                with contextlib.suppress(Exception):
                    from hermes_cli.quiet_single_query import read_turn_report

                    self._last_turn_report = read_turn_report(
                        str(settlement_path), child.pid
                    )

    def _unsettled_turn(self, rc: int) -> bool:
        """True when settlement is NOT positively established. The child's
        PID-bound settlement report — published ONCE at its exit funnel,
        after all follow-up turns — is the only evidence that counts: it
        must exist, describe THIS exit, and carry no unsettled failure
        class. Anything else (missing, pid-mismatch, exit disagreement,
        failure_reason=gateway_connection) is unsettled, including
        successful exits."""
        report = getattr(self, "_last_turn_report", None) or {}
        if not report or report.get("invalidated"):
            return True  # never published: unknown, never assume settled
        if report.get("failure_reason") == "gateway_connection":
            return True  # the gateway itself calls the outcome unknown
        if report.get("exit_code") != rc:
            return True  # not evidence for this exit
        return False

    # --- executor cycle --------------------------------------------------------
    def executor_cycle(self) -> tuple[int, int, str]:
        """Run one executor cycle; returns (cycle, rc, output).

        Persists ONLY the in-flight marker (before spawning); cycle
        completion (with its pending evaluation, stop disposition and crash
        accounting) is committed atomically by the caller, so a crash
        between cycle exit and that save can never skip the review — and a
        crash DURING the cycle leaves the in-flight marker for conservative
        recovery.
        """
        self.store.refresh_tunables(self.state)  # pick up mid-mission retunes
        cycle = self.state["cycle"] + 1
        query_file = self.store.run / f"go_prompt_cycle{cycle}.md"
        query_file.write_text(
            EXECUTOR_GO_PROMPT.format(cycle=cycle, mission_dir=self.store.root),
            encoding="utf-8",
        )
        if isinstance(self.runner, CliHermesRunner):
            argv = self.runner.executor_argv(self.state, query_file)
        else:
            argv = [str(query_file)]
        self._refresh_executor_title(cycle)
        self._set_in_flight("executor", cycle=cycle)
        self._log("executor-start", f"cycle {cycle}")
        started = time.monotonic()
        rc, out = self._spawn_and_wait("executor", argv, f"cycle{cycle}", watchdog=True)
        self._log(
            "executor-exit",
            f"cycle {cycle} rc={rc} "
            f"{'watchdog' if self.killed_by_watchdog else ''} "
            f"{time.monotonic() - started:.0f}s",
        )
        self._capture_session_id(out)
        return cycle, rc, out

    def _capture_session_id(self, output: str) -> None:
        if self.state.get("executor_session"):
            return
        # Machine-readable: the quiet CLI prints `session_id: <id>` on exit.
        # (The display label "Session:" is localized and must not be parsed.)
        found = SESSION_ID_RE.findall(output)
        if found:
            self.state["executor_session"] = found[-1]
            # yolo is frozen into the session's creation policy at the
            # gateway; record what this session actually launched with so
            # incompatible retunes can be refused.
            self.state["session_yolo"] = bool(self.state.get("yolo"))
            self._log("executor-session", found[-1])

    def _refresh_executor_title(self, cycle: int) -> None:
        """Move the executor session's title to ``cycle`` via the session store API.

        Same provenance as the creation flag (PR A: --title -> session.create
        title -> pending_title -> ``sessions.set_title(session_id, title)``,
        user provenance). No-op before the first session exists; every failure
        is logged and never fatal (C5 discipline).
        """
        executor_session = self.state.get("executor_session")
        if not executor_session:
            return
        title = executor_title(mission_slug(self.store.root), cycle)
        try:
            from hermes_cli.mission import archive

            sessions = archive.open_profile_sessions(self.state.get("profile"))
            if sessions.set_title(executor_session, title):
                self._log("title-refresh", f"cycle {cycle}: {title}")
        except Exception as exc:  # health: allow BLE001 -- best-effort archive hook: a failure is recorded and must never break the supervision loop
            self._log("title-refresh-error", f"cycle {cycle}: {type(exc).__name__}: {exc}")
            with contextlib.suppress(Exception):
                self.store.append_log("supervisor", f"title refresh failed: {exc}")

    def _capture_evaluator_session_id(
        self, output: str, directive_no: int | None = None, attempt: int = 1
    ) -> None:
        """D8: record evaluator session ids in state.json evaluator_sessions[].

        C22: after the id is known, also set the evaluator row's title through the store API
        when the row is still untitled. Every attempt is titled with the directive's scheme;
        a retry attempt (attempt > 1) adds the " (<sid[:6]>)" suffix so the title stays unique.
        """
        found = SESSION_ID_RE.findall(output or "")
        if not found:
            return
        sid = found[-1]
        recorded = self.state.get("evaluator_sessions")
        if not isinstance(recorded, list):
            recorded = []
        if sid not in recorded:
            recorded.append(sid)
            self.state["evaluator_sessions"] = recorded
            self.store.save_state(self.state)
            self._log("evaluator-session", sid)
        self._title_evaluator_session(sid, directive_no, attempt)

    def _title_evaluator_session(self, sid: str, directive_no: int | None, attempt: int = 1) -> None:
        """C22 2a: set an untitled evaluator row's title via the store API (never fatal).

        NULL/empty-title rows only (an existing title is never overwritten); idempotent; the
        call is ``set_title`` on the evaluator profile's session store, the same proven path
        as the executor refresh (title_source=user).
        """
        if not directive_no:
            return
        try:
            from hermes_cli.mission import archive

            sessions = archive.open_profile_sessions(self.state.get("evaluator_profile"))
            record = sessions.get(sid)
            if record is None:
                self._log("evaluator-title", f"d{directive_no:04d}: no row for {sid}")
                return
            if str(getattr(record, "title", None) or "").strip():
                return
            base = evaluator_title(mission_slug(self.store.root), directive_no)
            title = base if attempt <= 1 else f"{base} ({sid[:6]})"
            if sessions.set_title(sid, title):
                self._log("evaluator-title", f"d{directive_no:04d}: {title}")
            else:
                self._log("evaluator-title", f"d{directive_no:04d}: not applied")
        except Exception as exc:
            self._log("evaluator-title-error", f"d{directive_no:04d}: {type(exc).__name__}: {exc}")
            with contextlib.suppress(Exception):
                self.store.append_log("supervisor", f"evaluator title failed: {exc}")

    def _title_cycle_children(self, sessions: Any, persistence: Any, executor_session: str) -> None:
        """C22 2b: title the cycle's COMPLETED untitled subagent children from their brief.

        Each child's brief is the first user message of its transcript; the title is
        "mission <slug> — <brief first line>" (the C19 convention), sanitized and cut to
        MAX_TITLE_LENGTH, written with ``set_title`` (title_source=user) only when the row's
        title is NULL/empty. Idempotent; children with no recoverable brief stay untitled.
        Never raises.
        """
        try:
            from hermes_cli.mission import archive
            from persistence.conversation.sessions import MAX_TITLE_LENGTH, sanitize_title

            prefix = child_title_prefix(mission_slug(self.store.root))
            children = [
                record
                for record in archive.subagent_children(sessions, executor_session)
                if record.ended_at is not None and not str(getattr(record, "title", None) or "").strip()
            ]
            for record in children:
                sid = str(record.session_id)
                brief = archive.first_user_message_text(persistence, sid) if persistence is not None else None
                line = brief_first_line(brief)
                if not line:
                    self._log("child-title-skip", f"{sid}: no brief text")
                    continue
                applied = False
                for candidate in child_title_candidates(prefix, line, sid, MAX_TITLE_LENGTH):
                    try:
                        title = sanitize_title(candidate)
                    except ValueError:
                        continue
                    if not title:
                        continue
                    try:
                        if sessions.set_title(sid, title):
                            self._log("child-title", f"{sid}: {title}")
                            applied = True
                            break
                    except ValueError:
                        continue
                if not applied:
                    self._log("child-title-skip", f"{sid}: no candidate applied")
        except Exception as exc:
            self._log("child-title-error", f"{type(exc).__name__}: {exc}")
            with contextlib.suppress(Exception):
                self.store.append_log("supervisor", f"child title failed: {exc}")

    # --- auto-archive (C5) --------------------------------------------------------
    def _archive_cycle_children(self) -> None:
        """Title the cycle's completed untitled children (C22), then archive them (C5).

        Never fails the cycle.
        """
        executor_session = self.state.get("executor_session")
        if not executor_session:
            return
        try:
            from hermes_cli.mission import archive

            sessions = archive.open_profile_sessions(self.state.get("profile"))
            try:
                persistence = archive.open_profile_persistence(self.state.get("profile"))
            except Exception:
                persistence = None
            self._title_cycle_children(sessions, persistence, executor_session)
            result = archive.archive_completed_children(sessions, executor_session)
            if result["archived"]:
                self._log(
                    "archive-children",
                    f"archived {len(result['archived'])}: {','.join(result['archived'])}",
                )
                self.store.append_log(
                    "supervisor",
                    f"archived {len(result['archived'])} completed subagent session(s)",
                )
            for sid, why in result["errors"]:
                self._log("archive-error", f"{sid}: {why}")
                self.store.append_log("supervisor", f"archive failed for {sid}: {why}")
        except Exception as exc:  # health: allow BLE001 -- best-effort archive hook: a failure is recorded and must never break the supervision loop
            self._log("archive-error", f"cycle-end archive failed: {type(exc).__name__}: {exc}")
            with contextlib.suppress(Exception):
                self.store.append_log("supervisor", f"archive failed: {exc}")

    def _archive_mission_set(self) -> None:
        """GOAL_MET/BLOCKED: archive executor_session, its children and recorded evaluator sessions."""
        executor_session = self.state.get("executor_session")
        evaluator_ids = [str(s) for s in (self.state.get("evaluator_sessions") or []) if s]
        try:
            from hermes_cli.mission import archive

            if executor_session:
                sessions = archive.open_profile_sessions(self.state.get("profile"))
                result = archive.archive_mission_set(sessions, executor_session)
                if result["archived"]:
                    self._log(
                        "archive-mission-set",
                        f"archived {len(result['archived'])}: {','.join(result['archived'])}",
                    )
                    self.store.append_log(
                        "supervisor",
                        f"archived {len(result['archived'])} mission session(s)",
                    )
                for sid, why in result["errors"]:
                    self._log("archive-error", f"{sid}: {why}")
                    self.store.append_log("supervisor", f"archive failed for {sid}: {why}")
        except Exception as exc:  # health: allow BLE001 -- best-effort archive hook: a failure is recorded and must never break the supervision loop
            self._log("archive-error", f"mission-set archive failed: {type(exc).__name__}: {exc}")
            with contextlib.suppress(Exception):
                self.store.append_log("supervisor", f"archive failed: {exc}")
        if evaluator_ids:
            try:
                from hermes_cli.mission import archive

                sessions = archive.open_profile_sessions(self.state.get("evaluator_profile"))
                result = archive.archive_ids(sessions, evaluator_ids)
                if result["archived"]:
                    self._log(
                        "archive-evaluator",
                        f"archived {len(result['archived'])}: {','.join(result['archived'])}",
                    )
                    self.store.append_log(
                        "supervisor",
                        f"archived {len(result['archived'])} evaluator session(s)",
                    )
                for sid, why in result["errors"]:
                    self._log("archive-error", f"{sid}: {why}")
                    self.store.append_log("supervisor", f"archive failed for {sid}: {why}")
            except Exception as exc:  # health: allow BLE001 -- best-effort archive hook: a failure is recorded and must never break the supervision loop
                self._log("archive-error", f"evaluator archive failed: {type(exc).__name__}: {exc}")
                with contextlib.suppress(Exception):
                    self.store.append_log("supervisor", f"archive failed: {exc}")

    # --- evaluator run -----------------------------------------------------------
    def evaluate(self, trigger: str) -> str | None:
        """Run the evaluator until a validated verdict or exhausted retries.

        The evaluator stages its directive under ``run/staging/``; only a
        validated artifact (exactly one file, exactly one unambiguous
        verdict line) is promoted into ``directives/`` — a failed attempt's
        output never reaches the executor. ``pending_eval`` must already be
        persisted by the caller and stays set until the verdict's action is
        durable. An interrupted evaluator (watchdog/hard-timeout stop) does
        not retry: settlement is unconfirmed, so the mission pauses.
        """
        next_no = self.store.next_directive_no()
        query_file = self.store.run / f"eval_prompt_d{next_no:04d}.md"
        budget = float(self.state.get("eval_run_budget_seconds", 1200))
        # Each evaluation invocation gets its own staging namespace: attempt
        # numbers reset per invocation, so a stale artifact from an earlier
        # invocation (e.g. one killed mid-run, then resumed) can never be
        # validated by a later one. Advanced on disk BEFORE any staging.
        invocation = int(self.state.get("eval_invocations", 0)) + 1
        self.state["eval_invocations"] = invocation
        self.store.save_state(self.state)
        for attempt in range(1, self.evaluator_retries + 1):
            # A retry stages into its own directory: artifacts from a failed
            # attempt are never authority (and never reach the executor),
            # even if cleanup could not remove them. The prompt is rendered
            # per attempt with the exact path the validator will read.
            self.store.discard_staging(next_no, attempt, invocation)
            staged_path = self.store.staged_directive_path(next_no, attempt, invocation)
            staged_path.parent.mkdir(parents=True, exist_ok=True)
            if any(staged_path.parent.iterdir()):
                # not demonstrably fresh (a failed cleanup left content):
                # refuse to let it confer authority
                self._log("staging-not-fresh", str(staged_path.parent))
                continue
            query_file.write_text(
                EVALUATOR_PROMPT.format(
                    mission_dir=self.store.root,
                    cycle=self.state["cycle"],
                    trigger=trigger,
                    next_directive=next_no,
                    staged_path=staged_path,
                ),
                encoding="utf-8",
            )
            if isinstance(self.runner, CliHermesRunner):
                argv = self.runner.evaluator_argv(
                    self.state, query_file, next_no, attempt=attempt
                )
            else:
                argv = [str(query_file)]
            self._set_in_flight("evaluator", directive=next_no, attempt=attempt)
            self._log(
                "evaluator-start",
                f"directive {next_no:04d} trigger={trigger} attempt={attempt}",
            )
            rc, out = self._spawn_and_wait(
                "evaluator",
                argv,
                f"d{next_no:04d}-a{attempt}",
                hard_timeout=budget + self.HARD_TIMEOUT_MARGIN,
            )
            self._capture_evaluator_session_id(out, next_no, attempt)
            # Uncertainty is classified by HOW the child stopped, not only by
            # who stopped it: any death by signal — our ladder, an external
            # kill, the gateway — leaves settlement unconfirmed. A
            # gateway-connection failure (rc=1, failure_reason in the emitted
            # result record) is equally unsettled: the gateway itself calls
            # the outcome unknown.
            if (
                self.interrupted_stop
                or rc < 0
                or rc in (130, 143)
                or self._unsettled_turn(rc)
            ):
                self._log(
                    "uncertain-stop", f"evaluator rc={rc}; settlement unconfirmed"
                )
                self.state["last_stop"] = "interrupted"
                self._clear_in_flight()
                self.escalate(
                    "evaluator stopped mid-run (interrupt or signal death) — "
                    "settlement unconfirmed; manual resume required"
                )
                return "INTERRUPTED"  # already escalated: the caller must not
            if not self._cleanup_confirmed:
                self.escalate("evaluator process group cleanup could not be confirmed")
                return "INTERRUPTED"  # already escalated: the caller must not
            verdict = self._validated_verdict(rc, out, next_no, attempt, invocation)
            if verdict:
                promoted = self.store.promote_staged_directive(
                    next_no, attempt, invocation
                )
                self.state["last_directive"] = f"{next_no:04d}"
                self._clear_in_flight()
                self.store.save_state(self.state)
                self._log(
                    "verdict",
                    f"{verdict} (directive {next_no:04d} <- {promoted.name})",
                )
                return verdict
            self.store.discard_staging(next_no, attempt, invocation)
            self._log("evaluator-failed", f"rc={rc} no valid staged verdict")
        self._clear_in_flight()
        return None

    def _validated_verdict(
        self,
        rc: int,
        output: str,
        number: int,
        attempt: int = 1,
        invocation: int = 1,
    ) -> str | None:
        """Fail closed: staged artifact + stdout markers must agree.

        rc must be 0; the staged directive must validate to exactly one
        bare known verdict; every stdout ``MISSION-VERDICT:`` line must be
        well-formed with a known verdict, all agree, and agree with the
        staged verdict.
        """
        if rc != 0:
            return None
        staged_verdict = self.store.validate_staged_directive(
            number, attempt, invocation
        )
        if staged_verdict is None:
            return None
        # EVERY marker line must be a bare known verdict on its own line;
        # leading whitespace is normalized — an indented conflicting
        # declaration is still a declaration.
        declarations = [
            ln.strip()
            for ln in output.splitlines()
            if ln.strip().startswith("MISSION-VERDICT:")
        ]
        for line in declarations:
            word = line[len("MISSION-VERDICT:") :].strip()
            if word not in VERDICTS or " " in word:
                return None  # malformed or unknown marker declaration
        if declarations:
            words = {ln[len("MISSION-VERDICT:") :].strip() for ln in declarations}
            if len(words) > 1:
                return None  # contradictory markers: ambiguous
            if words.pop() != staged_verdict:
                return None  # stdout and staged verdict disagree
        return staged_verdict

    def _set_in_flight(self, role: str, **detail) -> None:
        """Persist that a role is being launched, BEFORE spawning.

        A supervisor death while a child runs leaves the execution
        unresolved; recovery sees the marker and pauses durably instead of
        re-running work whose side effects may already be complete. Each
        execution carries a unique token: an operator acknowledgement binds
        to the specific execution it was answering, never to a later one.
        """
        import uuid

        self.state["in_flight"] = {
            "role": role,
            "token": uuid.uuid4().hex,
            **detail,
        }
        self.store.save_state(self.state)

    def _clear_in_flight(self) -> None:
        """Resolve the in-flight marker AND any acknowledgement of it."""
        self.state["in_flight"] = None
        self.state["ack_in_flight"] = None
        self.store.save_state(self.state)

    def _clear_pending_eval(self) -> None:
        """Commit the verdict's action: the pending evaluation is resolved —
        unless the operator filed a newer request (a resume) while the
        evaluation ran: that one survives for the next loop iteration."""
        newer = self.store.resolve_pending_eval(self._pending_gen)
        if newer:
            self._log("pending-superseded", f"operator request {newer} survives")

    def _evaluate_and_apply(self, trigger: str) -> bool:
        """Evaluate, act on the verdict, then clear the pending marker.

        Returns True when the supervisor should exit. A crash anywhere
        before the clear re-runs the evaluation on restart — never skips it,
        never discards a blocking verdict.
        """
        verdict = self.evaluate(trigger)
        if verdict is None:
            self.escalate(f"evaluator failed ({trigger})")
            return False
        if verdict == "INTERRUPTED":
            # the interrupted path already escalated; a second escalation
            # would re-pause a resume answered from the first notification
            return False
        should_exit = self.handle_verdict(verdict)
        self._clear_pending_eval()
        return should_exit

    # --- verdict handling ------------------------------------------------------------
    def handle_verdict(self, verdict: str) -> bool:
        """Act on a verdict; True when the supervisor should exit."""
        if verdict in ("CONTINUE", "REDIRECT"):
            return False
        if verdict == "GOAL_MET":
            self.store.set_flag("SLEEP")
            self.store.append_log("supervisor", "goal-met — sleeping")
            self._log("goal-met", "sleeping")
            self._archive_mission_set()
            return True
        if verdict in ("ESCALATE", "BLOCKED"):
            self.escalate(
                f"evaluator verdict {verdict} "
                f"(directive {self.state.get('last_directive')})"
            )
            if verdict == "BLOCKED":
                self._archive_mission_set()
            return False
        self._log("unknown-verdict", verdict)
        return False

    def escalate(self, reason: str) -> None:
        import uuid

        # The pause carries a fresh identity, set under the state lock: a
        # concurrent resume can only release the pause it OBSERVED (token
        # match) — never this newer one.
        self.store.set_flag_locked("PAUSE", uuid.uuid4().hex)
        escalation = self.store.run / "ESCALATION.md"
        if not escalation.exists():
            stamp = time.strftime("%Y-%m-%d %H:%M")
            escalation.write_text(
                f"# Escalation\n\n[{stamp}] {reason}\n\n"
                "Answer in INBOX.md, then remove run/PAUSE.\n",
                encoding="utf-8",
            )
        self._log("escalated", reason)
        self.store.append_log("supervisor", f"escalated — {reason}")
        self.notifier(f"mission {self.store.root.name}: {reason}")

    def _desktop_notify(self, text: str) -> None:
        try:
            from hermes_platform.resolver import locate_command

            cmd = locate_command("notify-send").command
            if cmd:
                subprocess.run([*cmd, "Hermes mission", text], timeout=10, check=False)
        except Exception:  # health: allow BLE001 -- notifications are optional; a hung
            # notify-send (TimeoutExpired is not OSError) must never kill the
            # supervisor: the escalation file is authoritative
            self._log("desktop-notify", "notification failed; escalation file is authoritative")

    # --- main loop -----------------------------------------------------------------
    def run(self) -> int:
        if threading.current_thread() is threading.main_thread():
            signal.signal(signal.SIGTERM, self._on_signal)
            signal.signal(signal.SIGINT, self._on_signal)
        try:
            # Invariant 1: admission is a mission-wide lock held for the
            # supervisor's lifetime — acquired before any state is trusted
            # (a delayed contender must not run on a pre-lock snapshot) or
            # any child is spawned. Contention handling is scoped to the
            # acquisition itself: any other OSError is a real failure and
            # must reach systemd's Restart=on-failure.
            lock = _Flock(self.store.run / "supervisor.lock")
            try:
                lock.acquire()
            except OSError as exc:
                lock.release()
                self._log(
                    "supervisor-lock", f"another supervisor owns this mission: {exc}"
                )
                return 0  # not a failure: the incumbent keeps the mission
            try:
                # Authoritative state, loaded under the admission lock.
                self.state = self.store.load_state()
                self.consecutive_executor_crashes = int(
                    self.state.get("consecutive_crashes", 0)
                )
                self._write_pidfile()
                self._log(
                    "supervisor-start",
                    f"spine={self.state.get('spine')} "
                    f"cycle={self.state['cycle']} "
                    f"session={self.state.get('executor_session')}",
                )
                self.store.append_log(
                    "supervisor", f"start (cycle {self.state['cycle']})"
                )
                # Conservative recovery: an execution that was in flight
                # when the previous supervisor died is unresolved — its side
                # effects may be complete but unverified. Same for a stop
                # that interrupted a turn (settlement unconfirmed). Both
                # pause durably for a manual decision instead of running on.
                in_flight = self.state.get("in_flight")
                acknowledged = (
                    in_flight
                    and in_flight.get("token")
                    and self.state.get("ack_in_flight") == in_flight.get("token")
                )
                if in_flight and not acknowledged:
                    # Unresolved and unacknowledged — pause for a manual
                    # decision. A queued INBOX alone is NOT acknowledgement:
                    # it may answer an EARLIER interruption, not this one.
                    self._log("recovery", f"unresolved in-flight execution {in_flight}")
                    self.escalate(
                        f"supervisor died while {in_flight.get('role')} was "
                        "running — execution unresolved; verify side effects, "
                        "answer in INBOX, then resume"
                    )
                elif in_flight:
                    self._log("recovery", "in-flight execution acknowledged by resume")
                    self._clear_in_flight()
                elif self.state.get(
                    "last_stop"
                ) == "interrupted" and not self.store.has_flag("PAUSE"):
                    self._log("recovery", "previous cycle was interrupted; pausing")
                    self.escalate(
                        "previous executor cycle was interrupted — settlement "
                        "unconfirmed; check the session, answer in INBOX, then resume"
                    )
                try:
                    return self._run_loop()
                except (ValueError, OSError) as exc:
                    # unreadable/malformed state.json: never run on defaults —
                    # pause for manual repair instead of a restart crash-loop
                    self._log("state-error", str(exc))
                    with contextlib.suppress(Exception):
                        self.escalate(f"mission state unreadable — {exc}")
                    return 1
            finally:
                lock.release()
        except Terminated:
            self._log("terminated", "sigterm during child run")
            return 0
        except (ValueError, OSError) as exc:
            # the initial admission load is equally strict: malformed or
            # unreadable state never runs on defaults
            self._log("state-error", str(exc))
            with contextlib.suppress(Exception):
                self.escalate(f"mission state unreadable — {exc}")
            return 1
        finally:
            if self.child is not None:
                self._stop_survivors_of(self.child)
                self.child = None
            if threading.current_thread() is threading.main_thread():
                signal.signal(signal.SIGTERM, signal.SIG_DFL)
                signal.signal(signal.SIGINT, signal.SIG_DFL)

    def _run_loop(self) -> int:
        while True:
            # Disk is authoritative at every admission point, read ATOMICICALLY
            # with the flags: state + SLEEP + PAUSE under one lock, so an
            # operator transition written while we were inside the previous
            # iteration (a fast resume: PAUSE set AND cleared between
            # iterations) is always consumed, and a pause can never land
            # between the state read and the flag checks.
            self.state, sleeping, paused = self.store.admission_snapshot()
            self._pending_gen = int(self.state.get("pending_gen", 0))
            self.store.refresh_tunables(self.state)
            if sleeping:
                self._log("sleep-flag", "draining and exiting")
                self.store.append_log("supervisor", "sleep flag — exiting")
                return 0
            if paused:
                if self._wait_for_unpause():
                    return 0  # SLEEP arrived while paused
                # The operator's resume already queued pending_eval=INBOX (a
                # locked transition with a generation bump); queue it
                # ourselves only if they have not — the generation guard
                # makes the double write harmless.
                self.state, sleeping_now, paused_now = self.store.admission_snapshot()
                if sleeping_now:
                    return 0  # SLEEP arrived with the resume
                if paused_now:
                    continue  # re-paused before we could admit: wait again
                self._pending_gen = int(self.state.get("pending_gen", 0))
                self.store.set_pending_eval("INBOX", self._pending_gen)
                should_exit = self._evaluate_and_apply("INBOX")
                self.store.archive_escalation()
                if should_exit:
                    return 0
                continue
            # Invariant 3: a persisted pending evaluation runs first.
            pending = self.state.get("pending_eval")
            if pending:
                self._log("recovery", f"pending evaluation {pending} before next cycle")
                if self._evaluate_and_apply(pending):
                    return 0
                continue
            if self.store.next_directive_no() == 0:
                self.store.set_pending_eval("BOOTSTRAP", self._pending_gen)
                if self._evaluate_and_apply("BOOTSTRAP"):
                    return 0
                continue
            if self._run_one_iteration():
                return 0

    def _run_one_iteration(self) -> bool:
        """One executor cycle + evaluation; True when the supervisor should exit."""
        cycle, rc, _out = self.executor_cycle()
        if rc != 0:
            trigger = "CRASH"
            self.consecutive_executor_crashes += 1
        else:
            trigger = "CYCLE_END"
            self.consecutive_executor_crashes = 0
        # Uncertainty is classified by HOW the child stopped, not only by
        # who stopped it: a death by signal (our ladder, an external kill,
        # the gateway) or an unconfirmed process-group cleanup all leave the
        # turn's settlement unverified.
        uncertain = (
            self.interrupted_stop
            or rc < 0
            or rc in (130, 143)
            or not self._cleanup_confirmed
            or self._unsettled_turn(rc)
        )
        # ONE atomic save: cycle completion, its pending evaluation, the stop
        # disposition and the crash count move together — a crash after this
        # point re-runs the evaluation on restart, never skips it, and an
        # uncertain stop is visible to recovery even if we die before the
        # escalation lands.
        self.state["cycle"] = cycle
        self.state["last_stop"] = "interrupted" if uncertain else "exited"
        self.state["consecutive_crashes"] = self.consecutive_executor_crashes
        self.state["in_flight"] = None
        self.state["ack_in_flight"] = None
        # ONE atomic save: cycle completion, its pending evaluation, the stop
        # disposition and the crash count move together — while preserving
        # any operator request filed during the cycle (generation guard).
        gen, effective = self.store.commit_cycle(
            self.state, None if uncertain else trigger, self._pending_gen
        )
        self._pending_gen = gen
        # Cycle end (C5): archive the COMPLETED subagent children of this cycle's
        # executor session. Never fails the cycle; in-flight children are skipped.
        self._archive_cycle_children()
        if not uncertain and effective != trigger:
            # The operator filed a newer request during the cycle: it wins.
            # Never evaluate our local trigger against their generation —
            # return to loop-top admission and consume theirs.
            self._log(
                "pending-superseded",
                f"cycle trigger {trigger} yields to operator request {effective}",
            )
            return False
        if uncertain:
            # The executor's turn ended without confirmed settlement: our
            # stop ladder signaled it, it died by signal (external kill, the
            # gateway), or its process group could not be verified clean.
            # Pause durably — no evaluation, no successor cycle; the operator
            # resumes and the INBOX evaluation then judges what to do.
            self._log(
                "uncertain-stop",
                f"executor rc={rc} interrupted={self.interrupted_stop} "
                f"cleanup_confirmed={self._cleanup_confirmed}",
            )
            self.store.append_log(
                "supervisor",
                f"cycle {cycle} interrupted by the watchdog/hard-timeout; "
                "settlement unconfirmed, paused for manual resume",
            )
            self.escalate(
                f"executor cycle {cycle} was interrupted mid-turn — gateway "
                "settlement unconfirmed; check the session, then resume"
            )
            return False
        if not self._cleanup_confirmed:
            self.escalate(
                f"executor process group cleanup could not be confirmed "
                f"after cycle {cycle}; manual resume required"
            )
            return False
        if trigger == "CRASH":
            self._log(
                "executor-crash", f"consecutive={self.consecutive_executor_crashes}"
            )
            if self.consecutive_executor_crashes >= 3:
                self.escalate("executor crashed 3 consecutive cycles")
                return False
            self.store.append_log("supervisor", f"crash-review — cycle {cycle} rc!=0")
        return self._evaluate_and_apply(trigger)

    def _wait_for_unpause(self) -> bool:
        """Wait for PAUSE removal; True if SLEEP arrived while waiting."""
        self._log("paused", "waiting for run/PAUSE removal")
        while self.store.has_flag("PAUSE") and not self.terminated:
            if self.store.has_flag("SLEEP"):
                self._log("sleep-flag", "sleep while paused — exiting")
                return True
            time.sleep(max(self.poll_interval, 2))
        if self.terminated:
            raise Terminated()
        self._log("unpaused", "")
        self.store.append_log("supervisor", "unpaused — processing INBOX")
        return False

    def _on_signal(self, _signum, _frame) -> None:
        self.terminated = True

    def _write_pidfile(self) -> None:
        """Identity-carrying pidfile (see spines.daemon_pid)."""
        import contextlib

        birth = None
        with contextlib.suppress(Exception):
            import psutil

            birth = psutil.Process().create_time()
        (self.store.run / "pid").write_text(
            json.dumps({"pid": os.getpid(), "birth": birth}) + "\n",
            encoding="utf-8",
        )

    def _log(self, event: str, detail: str = "") -> None:
        self.store.append_supervisor_log(event, detail)
