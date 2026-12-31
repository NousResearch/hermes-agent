"""Run one install/update E2E leg, and run the whole leg once more if a network fault failed it.

Every OS's leg calls this one helper instead of running its driver directly, so a one-off
network or service flake clears inside its own job instead of waiting for the whole
Stable Release run to finish before GitHub lets anyone rerun it.

A pass is the driver command run once per ``--phase`` (``{phase}`` in the command is
replaced), or once when no phase is given. The phases share state through the workroot
(install, then update), so a failed pass is never resumed: before the second pass every
process the first pass's phases started is stopped, so is the gateway each ``--gateway-home``
records (see below), the first pass's evidence and workroot are moved aside (``--archive
SRC=DST`` moves SRC's entries into DST; ``--keep NAME`` leaves NAME and its ``NAME.*``
sidecars in place, as the running screen recording's ``.state`` and ``.ctl`` must stay where
record-stop finds them), files the first pass created at an ``--absent`` path are deleted,
and each ``--user-env`` variable gets back its value from before the first pass. Then every
phase runs again from the first one.

Only a nonzero exit whose failing phase names a transient network or service fault in its
last lines retries; the patterns are scripts/build/transient-failures.json, the definition
the desktop build's own download retries use. Any other failure is deterministic until shown
otherwise: retrying it only doubles the time to the same red (a whole Windows leg is 10-40
minutes), so it fails at once and its log says why it was not retried. Each phase's console
output still streams to the job log; it is also kept to be judged. A driver that classifies
an exact historical failure (tests/install/KNOWN_FAILURES.md) exits 0 and writes
``known_failure=<id>`` to its step output, so a known failure is never retried; the remaining
phases of that pass are skipped, as the workflows skipped the stamp check before. Each phase
writes its step outputs to a private file, and only the deciding pass's outputs reach
GITHUB_OUTPUT.

The leg passes only when one whole pass passes. A pass on the second try is printed as
a FLAKY warning in the job log and the step summary, so flakes stay visible.

Two clocks keep a hung leg from riding the job's timeout: ``--pass-timeout SECONDS`` stops a
pass whose phases together run longer (a hang is judged like any other non-network failure:
it fails at once, and its last lines are still judged, so a download stuck on a dead host whose
own timeout fired just before is retried), and ``--budget SECONDS`` is the whole leg's: a retry
only starts while the budget still holds as long again as the failed pass took, and its pass
timeout is cut to what is left. A leg that cannot finish inside the job then fails with its own
reason instead of GitHub's "cancelled" on the job timeout.

A phase's processes are known by how they were started, never by their command text: on
POSIX each phase leads its own session and process group, and the cleanup kills those
groups; on Windows each phase runs in its own Job Object, which every descendant joins, and
the cleanup terminates those jobs. What leaves the tree on purpose survives the cleanup: a
POSIX daemon that calls setsid() or a macOS app opened through LaunchServices (``open``),
and a Windows process started by a service or the shell on the phase's behalf (Task
Scheduler, COM, ShellExecute through explorer). A Windows phase starts suspended and only
resumes once it is in its job, so not even its first child can be born outside it.

The fixture's gateway is one such escapee: the desktop detaches it, and it keeps the first
pass's mock-provider URL. ``--gateway-home HOME`` names a HERMES_HOME the leg's gateway runs
from; before the retry, the gateway its ``gateway.pid`` records is stopped, but only once the
live process's start-time fingerprint agrees with the recorded one (gateway.status's PID-reuse
guard: /proc on Linux, psutil elsewhere). A live gateway whose identity cannot be proven is
never killed, and the leg is then not retried: a retry that could reuse it proves nothing.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

# The repo's stdlib-only process helpers; the leg runs from a checkout, under the driver tools' Python.
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from hermes_cli._subprocess_compat import pid_exists_stdlib, process_start_time_stdlib

_POWERSHELL = ["powershell", "-NoProfile", "-NonInteractive", "-Command"]
_TRANSIENT_FAILURES = Path(__file__).resolve().parents[3] / "scripts" / "build" / "transient-failures.json"
# The failing phase's last lines hold its error and the logs a driver prints on failure (the
# bootstrap installer's, the update handoff's). Earlier lines carry routine retry warnings of
# downloads that went on to succeed.
_JUDGED_LINES = 600


def _parse(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run one install/update E2E leg with one clean retry.")
    parser.add_argument("--phase", action="append", default=[], help="run the command once per phase")
    parser.add_argument("--archive", action="append", default=[], metavar="SRC=DST",
                        help="move SRC's entries into DST before the retry")
    parser.add_argument("--keep", action="append", default=[], help="entry of an archived dir that stays")
    parser.add_argument("--absent", action="append", default=[], type=Path,
                        help="delete before the retry when it did not exist before the first pass")
    parser.add_argument("--user-env", action="append", default=[],
                        help="Windows user-scope variable restored before the retry")
    parser.add_argument("--gateway-home", action="append", default=[], type=Path,
                        help="HERMES_HOME whose recorded gateway is stopped before the retry")
    parser.add_argument("--pass-timeout", type=float, default=None, metavar="SECONDS",
                        help="stop a pass whose phases run longer than this")
    parser.add_argument("--budget", type=float, default=None, metavar="SECONDS",
                        help="the whole leg's time: a retry starts only when it still fits")
    parser.add_argument("--job-deadline", type=float, default=None, metavar="EPOCH",
                        help="wall-clock time (Unix seconds) the leg must end by: the job's own "
                             "timeout less evidence upload; cuts --budget to what is left")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    if args.job_deadline is not None:
        # Setup ran on the job's clock before this started: the leg gets only what is left.
        left = max(args.job_deadline - time.time(), 1.0)
        args.budget = left if args.budget is None else min(args.budget, left)
    if args.command[:1] == ["--"]:
        args.command = args.command[1:]
    if not args.command:
        parser.error("give the driver command after --")
    args.archive = [tuple(Path(side) for side in pair.split("=", 1)) for pair in args.archive]
    if any(len(pair) != 2 for pair in args.archive):
        parser.error("--archive takes SRC=DST")
    return args


def _outputs(path: Path) -> dict[str, str]:
    """``key=value`` lines a phase wrote to its step output file."""
    if not path.exists():
        return {}
    pairs = (line.partition("=") for line in path.read_text(encoding="utf-8-sig").splitlines())
    return {key.strip(): value.strip() for key, sep, value in pairs if sep}


class _WindowsJobs:
    """Each phase in its own Job Object: every process it starts joins the job, and stays in
    it after the phase exits, so terminating the job stops exactly the phase's processes."""

    _PROCESS_SET_QUOTA, _PROCESS_TERMINATE, _PROCESS_SUSPEND_RESUME = 0x0100, 0x0001, 0x0800
    _CREATE_SUSPENDED = 0x00000004
    _BASIC_ACCOUNTING = 1  # JobObjectBasicAccountingInformation
    # TerminateJobObject only starts the kills; the retry must not begin before they land.
    _STOP_DEADLINE_S = 30.0

    def __init__(self) -> None:
        import ctypes
        from ctypes import wintypes

        class _Accounting(ctypes.Structure):  # JOBOBJECT_BASIC_ACCOUNTING_INFORMATION
            _fields_ = [("times", ctypes.c_int64 * 4), ("page_faults", wintypes.DWORD),
                        ("total", wintypes.DWORD), ("active", wintypes.DWORD),
                        ("terminated", wintypes.DWORD)]

        self._ctypes = ctypes
        self._accounting = _Accounting
        ntdll = ctypes.WinDLL("ntdll")
        ntdll.NtResumeProcess.argtypes = [wintypes.HANDLE]
        self._ntdll = ntdll
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.QueryInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p,
                                                       wintypes.DWORD, ctypes.c_void_p]
        kernel32.CreateJobObjectW.restype = wintypes.HANDLE
        kernel32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
        kernel32.OpenProcess.restype = wintypes.HANDLE
        kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        kernel32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
        kernel32.TerminateJobObject.argtypes = [wintypes.HANDLE, wintypes.UINT]
        kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
        self._kernel32 = kernel32

    def _check(self, result):
        if not result:
            raise self._ctypes.WinError(self._ctypes.get_last_error())
        return result

    def start(self, argv: list[str], env: dict[str, str], console) -> tuple[subprocess.Popen, int]:
        job = self._check(self._kernel32.CreateJobObjectW(None, None))
        process = handle = None
        try:
            # Suspended until it is in the job: a phase that spawns at once cannot outrun the assignment.
            process = subprocess.Popen(argv, env=env, stdout=console, stderr=subprocess.STDOUT,
                                       creationflags=self._CREATE_SUSPENDED)
            access = self._PROCESS_SET_QUOTA | self._PROCESS_TERMINATE | self._PROCESS_SUSPEND_RESUME
            handle = self._check(self._kernel32.OpenProcess(access, False, process.pid))
            self._check(self._kernel32.AssignProcessToJobObject(job, handle))
            status = self._ntdll.NtResumeProcess(handle)
            if status != 0:
                raise OSError(f"NtResumeProcess failed: NTSTATUS {status:#x}")
        except BaseException:
            # A child that never made it into the job is outside what TerminateJobObject reaches.
            if process is not None:
                process.kill()
                process.wait()
            self._kernel32.TerminateJobObject(job, 1)
            self._kernel32.CloseHandle(job)
            raise
        finally:
            if handle:
                self._kernel32.CloseHandle(handle)
        return process, job

    def _active(self, job: int) -> int:
        info = self._accounting()
        self._check(self._kernel32.QueryInformationJobObject(
            job, self._BASIC_ACCOUNTING, self._ctypes.byref(info), self._ctypes.sizeof(info), None))
        return info.active

    def stop(self, job: int) -> None:
        """Terminate the job and wait until none of its processes is left."""
        try:
            self._kernel32.TerminateJobObject(job, 1)
            deadline = time.monotonic() + self._STOP_DEADLINE_S
            while self._active(job) and time.monotonic() < deadline:
                time.sleep(0.05)
            if self._active(job):
                print(f"::warning::a phase's processes were still exiting after {self._STOP_DEADLINE_S:.0f}s",
                      flush=True)
        finally:
            self._kernel32.CloseHandle(job)


class _PosixGroups:
    """Each phase leads its own session and process group; killing the group stops every
    process still in it, including the ones whose parent already exited."""

    def start(self, argv: list[str], env: dict[str, str], console) -> tuple[subprocess.Popen, int]:
        process = subprocess.Popen(argv, env=env, stdout=console, stderr=subprocess.STDOUT, start_new_session=True)
        return process, process.pid

    def stop(self, group: int) -> None:
        try:
            os.killpg(group, signal.SIGKILL)  # windows-footgun: ok — POSIX-only class, Windows uses _WindowsJobs
        except ProcessLookupError:
            pass  # the whole group already exited


class _Echo(threading.Thread):
    """Copy a phase's console file to the job log while the phase writes it.

    A file, not a pipe: a process that escapes the phase (the detached gateway) may keep the
    phase's stdout open for the rest of the job, and a pipe would then never reach EOF.
    """

    def __init__(self, path: Path) -> None:
        super().__init__(daemon=True)
        self._path = path
        self._done = threading.Event()
        # Where the copy stops: what the phase wrote by the time it exited. A process that
        # escaped it and keeps writing would otherwise keep the copy, and the group, going.
        self._end: int | None = None
        self._last = b"\n"

    def run(self) -> None:
        sink = sys.stdout.buffer
        with self._path.open("rb") as source:
            while True:
                # Sampled before the read: the phase's last write can land between an empty
                # read and the check, and only a read after finish() is bounded by its end.
                end = self._end if self._done.is_set() else None
                chunk = source.read(1 << 16 if end is None else max(0, min(1 << 16, end - source.tell())))
                if chunk:
                    sink.write(chunk)
                    sink.flush()
                    self._last = chunk[-1:]
                elif end is not None:
                    return
                else:
                    self._done.wait(0.2)

    def finish(self) -> None:
        """Copy what the phase wrote before it exited, then stop on a line boundary, so the
        ``::endgroup::`` that follows starts a line of its own."""
        self._end = self._path.stat().st_size
        self._done.set()
        self.join(timeout=60)
        if self.is_alive():
            print("\n::warning title=install/update leg::the phase's output did not finish copying", flush=True)
        elif self._last != b"\n":
            sys.stdout.buffer.write(b"\n")
            sys.stdout.buffer.flush()


# The exit code of a pass its --pass-timeout stopped, as coreutils timeout(1) reports one.
TIMED_OUT = 124


def _wait(process: subprocess.Popen, owners, owner: int, deadline: float | None) -> int:
    """The phase's exit code; past the deadline its processes are stopped and TIMED_OUT returned."""
    try:
        return process.wait(timeout=None if deadline is None else max(0.0, deadline - time.monotonic()))
    except subprocess.TimeoutExpired:
        owners.stop(owner)
        process.wait()
        print("\n::error title=install/update leg::the pass ran past its --pass-timeout; its processes "
              "were stopped", flush=True)
        return TIMED_OUT


def run_pass(command: list[str], phases: list[str], scratch: Path, owners,
             deadline: float | None = None) -> tuple[int, str, Path, list[int], Path]:
    """One whole leg: (exit code, phase it stopped in, the pass's merged step outputs, the
    owner handle of each phase's processes, the console output of the phase it stopped in).
    A pass still running at ``deadline`` (time.monotonic) is stopped and exits TIMED_OUT."""
    merged = scratch / "outputs"
    merged.write_text("", encoding="utf-8")
    started: list[int] = []
    for phase in phases or [""]:
        output = scratch / f"output-{phase or 'leg'}"
        output.write_text("", encoding="utf-8")
        console = scratch / f"console-{phase or 'leg'}"
        argv = [part.replace("{phase}", phase) for part in command]
        print(f"::group::leg phase {phase or 'all'}: {' '.join(argv)}", flush=True)
        try:
            # Append: a child that reopens its stdout by path must not truncate what is judged.
            with console.open("ab") as sink:
                echo = _Echo(console)
                echo.start()
                try:
                    process, owner = owners.start(argv, {**os.environ, "GITHUB_OUTPUT": str(output)}, sink)
                    code = _wait(process, owners, owner, deadline)
                    if code != TIMED_OUT:  # a timed-out phase's owner is already stopped and released
                        started.append(owner)
                finally:
                    echo.finish()
        finally:
            print("::endgroup::", flush=True)
        with merged.open("a", encoding="utf-8") as sink:
            sink.write(output.read_text(encoding="utf-8-sig"))
        if code != 0:
            return code, phase, merged, started, console
        if _outputs(output).get("known_failure"):
            return 0, phase, merged, started, console
    return 0, "", merged, started, console


def transient_signature(console: Path) -> str | None:
    """The last line among the failing phase's last lines that names a transient network fault.

    A line that announces a retry is skipped: it reports a fault some download went on to
    survive, not the one the phase failed on.
    """
    definition = json.loads(_TRANSIENT_FAILURES.read_text(encoding="utf-8"))
    patterns = [re.compile(pattern, re.IGNORECASE) for pattern in definition["patterns"]]
    # Split as the JS side does: a progress meter's bare \r does not end a line.
    # read_text's universal newlines would turn each bare \r into a line of its own.
    lines = re.split(r"\r?\n", console.read_bytes().decode("utf-8", errors="replace"))[-_JUDGED_LINES:]
    hits = [line.strip() for line in lines
            if "retrying" not in line.lower() and any(pattern.search(line) for pattern in patterns)]
    # Signed asset URLs make the line long; the annotation needs only its start.
    return hits[-1][:300] if hits else None


def _kept(name: str, keep: set[str]) -> bool:
    """``--keep NAME`` holds NAME and its ``NAME.*`` sidecars (a live recorder's state and FIFO)."""
    return any(name == kept or name.startswith(f"{kept}.") for kept in keep)


def archive(pairs: list[tuple[Path, Path]], keep: set[str]) -> None:
    for source, destination in pairs:
        if not source.is_dir():
            continue
        destination.mkdir(parents=True, exist_ok=True)
        for entry in list(source.iterdir()):
            if _kept(entry.name, keep) or entry.resolve() == destination.resolve():
                continue
            shutil.move(str(entry), str(destination / entry.name))


class UnprovenGateway(Exception):
    """A first-pass gateway is alive and its recorded identity cannot be confirmed."""


# gateway.status.START_TIME_DRIFT_TOLERANCE: both fingerprint scales are x100, so 2 s.
_START_TIME_TOLERANCE = 200
_GATEWAY_STOP_DEADLINE_S = 30.0


def _start_time(pid: int) -> int | None:
    """gateway.status._get_process_start_time without the repo's dependencies: /proc ticks on
    Linux, else psutil's birth in centiseconds (on macOS the kernel start, as process_birth)."""
    ticks = process_start_time_stdlib(pid)
    if ticks is not None:
        return ticks
    try:
        import psutil
    except ImportError:
        return None
    try:
        proc = psutil.Process(pid)
        if psutil.MACOS:
            try:
                return round(proc._proc.create_time(monotonic=True) * 100)
            except TypeError:  # a psutil without the monotonic read, as process_birth falls back
                pass
        return round(proc.create_time() * 100)
    except psutil.Error:
        return None


def _kill_tree(pid: int) -> None:
    if os.name == "nt":
        subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True, check=False)
    else:
        # A detached gateway leads its own session: its group holds what it started.
        try:
            if os.getpgid(pid) == pid:
                os.killpg(pid, signal.SIGKILL)  # windows-footgun: ok — POSIX branch, Windows used taskkill
            else:
                os.kill(pid, signal.SIGKILL)  # windows-footgun: ok — POSIX branch, Windows used taskkill
        except ProcessLookupError:
            return  # it exited on its own since the identity check
    deadline = time.monotonic() + _GATEWAY_STOP_DEADLINE_S
    while pid_exists_stdlib(pid) and time.monotonic() < deadline:
        time.sleep(0.05)


def stop_gateways(homes: list[Path]) -> None:
    """Stop the gateway each home's ``gateway.pid`` records, once its identity is proven."""
    for home in homes:
        try:
            raw = (home / "gateway.pid").read_text(encoding="utf-8-sig").strip()
        except FileNotFoundError:
            continue
        record = json.loads(raw) if raw.startswith("{") else {"pid": raw}
        pid = int(record["pid"])
        if not pid_exists_stdlib(pid):
            continue
        recorded, current = record.get("start_time"), _start_time(pid)
        if recorded is None or current is None or abs(int(current) - int(recorded)) > _START_TIME_TOLERANCE:
            raise UnprovenGateway(f"the gateway {home} records (pid {pid}) is alive, and its start time "
                                  f"{current} does not prove it is the recorded one ({recorded})")
        _kill_tree(pid)
        print(f"retry cleanup: stopped the gateway of {home} (pid {pid})", flush=True)


def _user_env(name: str) -> str | None:
    value = subprocess.run([*_POWERSHELL, f"[Environment]::GetEnvironmentVariable('{name}', 'User')"],
                           capture_output=True, text=True, encoding="utf-8", check=False).stdout.rstrip("\r\n")
    return value or None


def _restore_user_env(name: str, value: str | None) -> None:
    literal = "$null" if value is None else "'" + value.replace("'", "''") + "'"
    subprocess.run([*_POWERSHELL, f"[Environment]::SetEnvironmentVariable('{name}', {literal}, 'User')"],
                   check=False)


def _remove(path: Path) -> None:
    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path, ignore_errors=True)
    elif path.exists() or path.is_symlink():
        path.unlink()


def _append(env_name: str, text: str) -> None:
    target = os.environ.get(env_name)
    if target:
        with open(target, "a", encoding="utf-8") as sink:
            sink.write(text)


def _passed(outputs: Path, flaky: str | None) -> int:
    _append("GITHUB_OUTPUT", outputs.read_text(encoding="utf-8-sig"))
    if flaky:
        note = f"FLAKY: this install/update leg passed on retry. {flaky}; its evidence is under attempt-1/."
        print(f"::warning title=FLAKY install/update leg::{note}", flush=True)
        _append("GITHUB_STEP_SUMMARY", f"\n**{note}**\n")
        _append("GITHUB_OUTPUT", "flaky=true\n")
    return 0


def _clean(args: argparse.Namespace, fresh: list[Path], user_env: dict[str, str | None],
           owners, started: list[int]) -> None:
    """Undo what the failed pass left behind, so the retry starts where the first pass did."""
    for owner in started:
        owners.stop(owner)
    print(f"retry cleanup: stopped the processes of {len(started)} phase(s) of attempt 1", flush=True)
    stop_gateways(args.gateway_home)
    archive(args.archive, set(args.keep))
    for path in fresh:
        _remove(path)
    for name, value in user_env.items():
        _restore_user_env(name, value)


def _deadline(start: float, args: argparse.Namespace) -> float | None:
    """When a pass that starts now must end: its own timeout, cut to what the budget leaves."""
    ends = [end for end in ((time.monotonic() + args.pass_timeout) if args.pass_timeout else None,
                            (start + args.budget) if args.budget else None) if end is not None]
    return min(ends) if ends else None


def _not_retried(failure: str, code: int, started: list[int], owners, why: str) -> int:
    # Not retried, but the failed phases' processes still go, as a retry's cleanup would.
    for owner in started:
        owners.stop(owner)
    note = f"{failure}; not retried: {why}"
    print(f"::error title=install/update leg::{note}", flush=True)
    _append("GITHUB_STEP_SUMMARY", f"\nInstall/update leg {note}.\n")
    return code


def main(argv: list[str] | None = None) -> int:
    args = _parse(sys.argv[1:] if argv is None else argv)
    fresh = [path for path in args.absent if not (path.exists() or path.is_symlink())]
    user_env = {name: _user_env(name) for name in args.user_env}
    owners = _WindowsJobs() if os.name == "nt" else _PosixGroups()
    start = time.monotonic()
    # A process that escaped a phase can still hold its console file open, which Windows will
    # not let the cleanup delete.
    with tempfile.TemporaryDirectory(prefix="leg-retry-", ignore_cleanup_errors=True) as scratch:
        first, second = Path(scratch) / "attempt-1", Path(scratch) / "attempt-2"
        first.mkdir()
        second.mkdir()
        code, phase, outputs, started, console = run_pass(args.command, args.phase, first, owners,
                                                          _deadline(start, args))
        if code == 0:
            return _passed(outputs, None)
        took = time.monotonic() - start
        failure = f"Attempt 1 failed in phase '{phase or 'all'}' (exit {code}{', timed out' if code == TIMED_OUT else ''})"
        signature = transient_signature(console)
        if signature is None:
            return _not_retried(failure, code, started, owners,
                                f"its last {_JUDGED_LINES} lines name no transient network fault "
                                "(scripts/build/transient-failures.json), so a retry would repeat it")
        failure = f"{failure} on a network fault: {signature}"
        left = None if args.budget is None else args.budget - took
        if left is not None and left < took:
            return _not_retried(failure, code, started, owners,
                                f"the leg's --budget leaves {left:.0f}s, less than the {took:.0f}s the failed pass took")
        print(f"::warning title=install/update leg retry::{failure}; rerunning every phase from a clean "
              "workroot", flush=True)
        try:
            _clean(args, fresh, user_env, owners, started)
        except UnprovenGateway as error:
            print(f"::error title=install/update leg::{failure}; not retried: {error}", flush=True)
            _append("GITHUB_STEP_SUMMARY", f"\nInstall/update leg {failure}; not retried: {error}.\n")
            return code
        retry, retry_phase, outputs, _started, _console = run_pass(args.command, args.phase, second, owners,
                                                                   _deadline(start, args))
        if retry == 0:
            return _passed(outputs, failure)
    note = f"failed on both attempts. {failure}, attempt 2 in phase '{retry_phase or 'all'}' (exit {retry})"
    print(f"::error title=install/update leg::{note}", flush=True)
    _append("GITHUB_STEP_SUMMARY", f"\nInstall/update leg {note}.\n")
    return retry


if __name__ == "__main__":
    sys.exit(main())
