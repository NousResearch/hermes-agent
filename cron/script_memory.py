"""Launch a cron script with an optional memory limit."""

from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import sys
import uuid
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger("cron.scheduler")
_MIB = 1024 * 1024


def script_memory_error(reason: str, *, exit_code: int | None = None) -> str:
    error: dict[str, str | int] = {"reason": reason}
    if exit_code is not None:
        error["exit_code"] = exit_code
    return f"Script execution failed: {json.dumps(error)}"


def memory_limit_bytes(value: object) -> int:
    if type(value) is not int or not 0 <= value < 2**43:
        raise ValueError("script_memory_limit_mb must be a nonnegative integer")
    return value * _MIB


@dataclass
class MemoryScope:
    unit: str
    control: list[str]
    env: dict[str, str]

    def _systemctl(self, *args: str) -> subprocess.CompletedProcess | None:
        try:
            return subprocess.run(
                [*self.control, *args, self.unit], env={**self.env, "LC_ALL": "C"},
                stdin=subprocess.DEVNULL,
                capture_output=True, timeout=5, check=False,
            )
        except (OSError, subprocess.SubprocessError):
            return None

    def oom_killed(self) -> bool:
        result = self._systemctl("show", "--property=Result", "--value")
        return result is not None and result.returncode == 0 and result.stdout.strip() == b"oom-kill"

    def stop(self) -> bool:
        result = self._systemctl("stop")
        self._systemctl("reset-failed")
        return result is not None and (
            result.returncode == 0 or b"not loaded" in result.stderr.lower()
        )


def limit_script_memory(
    argv: list[str], env: dict[str, str], limit: int,
) -> tuple[list[str], dict[str, str], MemoryScope | None]:
    if sys.platform == "linux" and Path("/sys/fs/cgroup/cgroup.controllers").is_file():
        from gateway import systemd_scope

        runner = shutil.which("systemd-run")
        controller = shutil.which("systemctl")
        manager = None
        if runner and controller and systemd_scope._systemd_run_user_scope_available():
            manager = ["--user"]
        elif (runner and controller and os.geteuid() == 0  # windows-footgun: ok — Linux only
                and Path("/run/systemd/system").is_dir()):
            manager = ["--system"]
        if manager is not None:
            unit = f"hermes-cron-script-{uuid.uuid4().hex}.scope"
            scope_env = systemd_scope.systemd_user_bus_env(env)
            # A failed scope stays loaded until Result has been read and cleanup resets it.
            no_expand = ["--expand-environment=no"] if systemd_scope._SYSTEMD_RUN_NO_EXPAND else []
            # Shared by the capability probe and the real workload so both exercise the same
            # properties; a generic user scope can pass while an older manager rejects OOMPolicy.
            prefix = [
                runner, *manager, "--scope", "--quiet", *no_expand,
                f"--property=MemoryMax={limit}", "--property=MemorySwapMax=0",
                "--property=OOMPolicy=kill", "--property=TimeoutStopSec=2s",
            ]
            probe_unit = f"hermes-cron-script-probe-{uuid.uuid4().hex}.scope"
            probe_argv = [
                *prefix, f"--unit={probe_unit}", "--collect", "--",
                sys.executable, "-I", "-S", "-c", "pass",
            ]
            try:
                probe = subprocess.run(
                    probe_argv, env={**scope_env, "LC_ALL": "C"}, stdin=subprocess.DEVNULL,
                    capture_output=True, timeout=5, check=False,
                )
                scope_ok = probe.returncode == 0
            except (OSError, subprocess.SubprocessError):
                scope_ok = False
            if scope_ok:
                command = [
                    *prefix, f"--unit={unit}", "--",
                    sys.executable, "-I", "-S", str(Path(__file__).resolve()), unit, str(limit), *argv,
                ]
                return command, scope_env, MemoryScope(unit, [controller, *manager, "--no-pager"], scope_env)

    # Import before launch so a configured limit never silently runs without a monitor.
    try:
        import psutil
    except ImportError as exc:
        raise OSError("memory_limit_unavailable") from exc
    logger.warning("Cron script memory enforcement uses sampled RSS: a systemd memory scope is unavailable")
    prlimit = shutil.which("prlimit") if sys.platform == "linux" else None
    if prlimit is not None:
        argv = [prlimit, f"--as={limit}:{limit}", "--", *argv]
    return argv, env, None


def script_tree_rss(pid: int) -> int:
    """Sample resident bytes for the live script and its observable descendants."""
    import psutil

    try:
        root = psutil.Process(pid)
        processes = [root, *root.children(recursive=True)]
    except psutil.NoSuchProcess:
        return 0
    except psutil.Error as exc:
        raise OSError("could not discover cron script descendants") from exc
    rss = 0
    for process in processes:
        try:
            rss += process.memory_info().rss
        except psutil.NoSuchProcess:
            continue
        except psutil.Error as exc:
            raise OSError("could not sample cron script memory") from exc
    return rss


def _exec_in_scope(unit: str, limit: str, argv: list[str]) -> None:
    """Verify the kernel settings from inside the scope before running the workload."""
    try:
        group = next(
            line.removeprefix("0::")
            for line in Path("/proc/self/cgroup").read_text(encoding="utf-8-sig").splitlines()
            if line.startswith("0::")
        )
        path = Path("/sys/fs/cgroup") / group.lstrip("/")
        if (path.name != unit or (path / "memory.max").read_bytes().strip() != limit.encode("ascii")
                or (path / "memory.swap.max").read_bytes().strip() != b"0"
                or (path / "memory.oom.group").read_bytes().strip() != b"1"):
            raise ValueError
    except (OSError, StopIteration, ValueError):
        print(script_memory_error("memory_scope_unverified"), file=sys.stderr)
        raise SystemExit(125)
    os.execvpe(argv[0], argv, os.environ)  # windows-footgun: ok — entry point is Linux only


if __name__ == "__main__":
    _exec_in_scope(sys.argv[1], sys.argv[2], sys.argv[3:])
