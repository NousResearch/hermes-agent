"""The mission supervisor: executor/evaluator state machine, no scheduler.

Reacts to process exits, file changes and stalls only. Wall-clock appears
solely in the stall watchdog and the run budgets. All durable state lives in
the mission directory; the supervisor process itself is disposable (the
systemd spine restarts it after crashes and reboots).
"""

from __future__ import annotations

import contextlib
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Protocol

from hermes_cli.mission.prompts import EVALUATOR_PROMPT, EXECUTOR_GO_PROMPT
from hermes_cli.mission.store import MissionStore

SESSION_ID_RE = re.compile(r"Session:\s+(\S+)")
VERDICT_RE = re.compile(r"PMM-VERDICT:\s*(\w+)")
DIRECTIVE_VERDICT_RE = re.compile(r"^verdict:\s*(\w+)", re.MULTILINE)


class Terminated(Exception):
    """SIGTERM/SIGINT reached the supervisor while a child was running."""


class HermesRunner(Protocol):
    """Spawns a hermes one-shot process; injectable for tests."""

    def spawn(self, argv: list[str]) -> subprocess.Popen: ...


class CliHermesRunner:
    """Runs the real ``hermes`` CLI (resolved from PATH or this process)."""

    def __init__(self, hermes_bin: str | None = None) -> None:
        self._hermes_bin = hermes_bin

    @property
    def hermes_bin(self) -> str:
        if self._hermes_bin is None:
            self._hermes_bin = shutil.which("hermes") or sys.argv[0]
        return self._hermes_bin

    def executor_argv(self, state: dict, query_file: Path) -> list[str]:
        argv = [self.hermes_bin]
        if state.get("yolo"):
            argv.append("--yolo")
        argv += [
            "chat",
            "--oneshot",
            "--checkpoints",
            "--max-turns",
            str(state["max_turns"]),
            "--run-budget",
            str(state["run_budget_seconds"]),
        ]
        if state.get("executor_session"):
            argv += ["--resume", str(state["executor_session"])]
        return argv + ["--query-file", str(query_file)]

    def evaluator_argv(self, state: dict, query_file: Path) -> list[str]:
        return [
            self.hermes_bin,
            "--profile",
            str(state["evaluator_profile"]),
            "chat",
            "--oneshot",
            "--ignore-rules",
            "--run-budget",
            str(state["eval_run_budget_seconds"]),
            "--query-file",
            str(query_file),
        ]

    def spawn(self, argv: list[str]) -> subprocess.Popen:
        from hermes_cli.process_identity import spawn_owned

        # owned spawn: the child leads a new session/group AND dies with this
        # process by any cause (SIGKILL, OOM) — an executor orphaned by a
        # crashed supervisor would keep writing to the mission dir otherwise.
        return spawn_owned(
            argv,
            purpose="hermes-mission",
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )


class _Flock:
    """Advisory single-flight lock around one role's processes (POSIX only).

    ``fcntl`` is imported lazily so the module (and the platform-neutral CLI
    verbs that never supervise) stays importable on non-POSIX systems.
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

    def __enter__(self) -> _Flock:
        self._fcntl.flock(self._fh, self._fcntl.LOCK_EX | self._fcntl.LOCK_NB)
        return self

    def __exit__(self, *_exc) -> None:
        self._fcntl.flock(self._fh, self._fcntl.LOCK_UN)
        self._fh.close()


class Supervisor:
    """Drives one mission until put to sleep."""

    def __init__(
        self,
        store: MissionStore,
        runner: HermesRunner | None = None,
        poll_interval: float = 5.0,
        evaluator_retries: int = 2,
    ) -> None:
        self.store = store
        self.state = store.load_state()
        self.runner = runner or CliHermesRunner()
        self.poll_interval = poll_interval
        self.evaluator_retries = evaluator_retries
        self.terminated = False
        self.child: subprocess.Popen | None = None
        self.killed_by_watchdog = False
        self.consecutive_executor_crashes = 0

    # --- process plumbing ---------------------------------------------------
    def _await_process(
        self,
        role: str,
        proc: subprocess.Popen,
        watchdog: bool,
        hard_timeout: float | None,
    ) -> tuple[int, str]:
        """Poll until exit; applies the stall watchdog and hard timeouts."""
        last_status = self.store.status_size()
        last_progress = started = time.time()
        stall_seconds = float(self.state.get("stall_minutes", 20)) * 60
        while proc.poll() is None:
            if self.terminated:
                self._terminate_child(proc)
                raise Terminated()
            if hard_timeout is not None and time.time() - started > hard_timeout:
                self._log(
                    "hard-timeout", f"{role} exceeded {hard_timeout:.0f}s, killing"
                )
                self._kill_group(proc)
            if watchdog:
                current = self.store.status_size()
                if current != last_status:
                    last_status = current
                    last_progress = time.time()
                elif time.time() - last_progress > stall_seconds:
                    self._log(
                        "stall-kill", f"no status progress for {stall_seconds:.0f}s"
                    )
                    self.killed_by_watchdog = True
                    self._kill_group(proc)
            time.sleep(self.poll_interval)
        output = proc.stdout.read() if proc.stdout else ""
        returncode = proc.returncode if proc.returncode is not None else -1
        return returncode, output

    @staticmethod
    def _terminate_child(proc: subprocess.Popen) -> None:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()

    @staticmethod
    def _kill_group(proc: subprocess.Popen) -> None:
        """Kill the child and its whole process group (watchdog/timeouts).

        Owned children lead their own group (spawn_owned), so a group kill
        also reaps subagent grandchildren the executor dispatched.
        """
        with contextlib.suppress(ProcessLookupError, PermissionError):
            import os

            os.killpg(  # windows-footgun: ok — POSIX-only: unreachable on Windows (fcntl lock raises first)
                os.getpgid(proc.pid), getattr(signal, "SIGKILL", signal.SIGTERM)
            )
        proc.kill()

    @staticmethod
    def _release_group(proc: subprocess.Popen) -> None:
        """Hand an exited owned child's group back to the spawn ledger."""
        with contextlib.suppress(Exception):
            from hermes_cli.process_identity import release_process_group_once_empty

            release_process_group_once_empty(proc.pid, proc=proc)

    def _spawn_and_wait(
        self,
        role: str,
        argv: list[str],
        lock_name: str,
        watchdog: bool = False,
        hard_timeout: float | None = None,
    ) -> tuple[int, str]:
        self.child = self.runner.spawn(argv)
        self.killed_by_watchdog = False
        with _Flock(self.store.run / lock_name):
            try:
                return self._await_process(role, self.child, watchdog, hard_timeout)
            finally:
                if self.child is not None:
                    self._release_group(self.child)
                self.child = None

    # --- executor cycle --------------------------------------------------------
    def executor_cycle(self) -> int:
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
        self._log("executor-start", f"cycle {cycle}")
        started = time.time()
        rc, out = self._spawn_and_wait("executor", argv, "executor.lock", watchdog=True)
        self._log(
            "executor-exit",
            f"cycle {cycle} rc={rc} "
            f"{'watchdog' if self.killed_by_watchdog else ''} {time.time() - started:.0f}s",
        )
        self._capture_session_id(out)
        self.state["cycle"] = cycle
        self.store.save_state(self.state)
        return rc

    def _capture_session_id(self, output: str) -> None:
        if self.state.get("executor_session"):
            return
        found = SESSION_ID_RE.findall(output)
        if found:
            self.state["executor_session"] = found[-1]
            self._log("executor-session", found[-1])

    # --- evaluator run -----------------------------------------------------------
    def evaluate(self, trigger: str) -> str | None:
        next_no = self.store.next_directive_no()
        query_file = self.store.run / f"eval_prompt_d{next_no:04d}.md"
        query_file.write_text(
            EVALUATOR_PROMPT.format(
                mission_dir=self.store.root,
                cycle=self.state["cycle"],
                trigger=trigger,
                next_directive=next_no,
            ),
            encoding="utf-8",
        )
        if isinstance(self.runner, CliHermesRunner):
            argv = self.runner.evaluator_argv(self.state, query_file)
        else:
            argv = [str(query_file)]
        budget = float(self.state.get("eval_run_budget_seconds", 1200))
        for attempt in range(1, self.evaluator_retries + 1):
            self._log(
                "evaluator-start",
                f"directive {next_no:04d} trigger={trigger} attempt={attempt}",
            )
            rc, out = self._spawn_and_wait(
                "evaluator", argv, "evaluator.lock", hard_timeout=budget + 120
            )
            verdict = self._parse_verdict(rc, out)
            if verdict:
                self.state["last_directive"] = f"{next_no:04d}"
                self.store.save_state(self.state)
                self._log("verdict", f"{verdict} (directive {next_no:04d})")
                return verdict
            self._log("evaluator-failed", f"rc={rc} verdict={verdict}")
        return None

    def _parse_verdict(self, rc: int, output: str) -> str | None:
        if rc != 0:
            return None
        found = VERDICT_RE.findall(output)
        if found:
            return found[-1]
        files = (
            sorted(self.store.directives.glob("*.md"))
            if self.store.directives.is_dir()
            else []
        )
        if files:
            match = DIRECTIVE_VERDICT_RE.search(
                files[-1].read_text(encoding="utf-8-sig")
            )
            if match:
                return match.group(1)
        return None

    # --- verdict handling ------------------------------------------------------------
    def handle_verdict(self, verdict: str) -> bool:
        """Act on a verdict; True when the supervisor should exit."""
        if verdict in ("CONTINUE", "REDIRECT"):
            return False
        if verdict == "GOAL_MET":
            self.store.set_flag("SLEEP")
            self.store.append_log("supervisor", "goal-met — sleeping")
            self._log("goal-met", "sleeping")
            return True
        if verdict in ("ESCALATE", "BLOCKED"):
            self.escalate(
                f"evaluator verdict {verdict} "
                f"(directive {self.state.get('last_directive')})"
            )
            return False
        self._log("unknown-verdict", verdict)
        return False

    def escalate(self, reason: str) -> None:
        escalation = self.store.run / "ESCALATION.md"
        if not escalation.exists():
            stamp = time.strftime("%Y-%m-%d %H:%M")
            escalation.write_text(
                f"# Escalation\n\n[{stamp}] {reason}\n\n"
                "Answer in INBOX.md, then remove run/PAUSE.\n",
                encoding="utf-8",
            )
        self.store.set_flag("PAUSE")
        self._log("escalated", reason)
        self.store.append_log("supervisor", f"escalated — {reason}")
        self._notify(f"mission {self.store.root.name}: {reason}")

    def _notify(self, text: str) -> None:
        try:
            subprocess.run(
                ["notify-send", "Hermes mission", text], timeout=10, check=False
            )
        except OSError:
            pass  # notify-send is optional; the escalation file is authoritative

    # --- main loop -----------------------------------------------------------------
    def run(self) -> int:
        if threading.current_thread() is threading.main_thread():
            signal.signal(signal.SIGTERM, self._on_signal)
            signal.signal(signal.SIGINT, self._on_signal)
        (self.store.run / "pid").write_text(str(_pid()), encoding="utf-8")
        self._log(
            "supervisor-start",
            f"spine={self.state.get('spine')} "
            f"cycle={self.state['cycle']} session={self.state.get('executor_session')}",
        )
        self.store.append_log("supervisor", f"start (cycle {self.state['cycle']})")
        try:
            return self._run_loop()
        except Terminated:
            self._log("terminated", "sigterm during child run")
            return 0

    def _run_loop(self) -> int:
        if self.store.next_directive_no() == 0:
            verdict = self.evaluate("BOOTSTRAP")
            if verdict is None:
                self.escalate("evaluator failed during bootstrap")
            elif self.handle_verdict(verdict):
                return 0
        while True:
            self.store.refresh_tunables(self.state)
            if self.store.has_flag("SLEEP"):
                self._log("sleep-flag", "draining and exiting")
                self.store.append_log("supervisor", "sleep flag — exiting")
                return 0
            if self.store.has_flag("PAUSE"):
                self._wait_for_unpause()
                verdict = self.evaluate("INBOX")
                if verdict is None:
                    self.escalate("evaluator failed after unpause")
                elif self.handle_verdict(verdict):
                    return 0
                continue
            if self._run_one_iteration():
                return 0

    def _run_one_iteration(self) -> bool:
        """One executor cycle + evaluation; True when the supervisor should exit."""
        rc = self.executor_cycle()
        if self.killed_by_watchdog:
            self.consecutive_executor_crashes = 0  # a watchdog kill is not a crash
            self.store.append_log(
                "supervisor",
                f"stall — cycle {self.state['cycle']} killed by "
                "watchdog, crash-review requested",
            )
            verdict: str | None = self.evaluate("STALL")
        elif rc != 0:
            self.consecutive_executor_crashes += 1
            self._log(
                "executor-crash", f"consecutive={self.consecutive_executor_crashes}"
            )
            if self.consecutive_executor_crashes >= 3:
                self.escalate("executor crashed 3 consecutive cycles")
                return False
            self.store.append_log(
                "supervisor", f"crash-review — cycle {self.state['cycle']} rc!=0"
            )
            verdict = self.evaluate("CRASH")
        else:
            self.consecutive_executor_crashes = 0
            verdict = self.evaluate("CYCLE_END")
        if verdict is None:
            self.escalate("evaluator failed after retries")
            return False
        return self.handle_verdict(verdict)

    def _wait_for_unpause(self) -> None:
        self._log("paused", "waiting for run/PAUSE removal")
        while self.store.has_flag("PAUSE") and not self.terminated:
            time.sleep(max(self.poll_interval, 2))
        if self.terminated:
            raise Terminated()
        self._log("unpaused", "")
        self.store.append_log("supervisor", "unpaused — processing INBOX")

    def _on_signal(self, _signum, _frame) -> None:
        self.terminated = True

    def _log(self, event: str, detail: str = "") -> None:
        self.store.append_supervisor_log(event, detail)


def _pid() -> int:
    import os

    return os.getpid()
