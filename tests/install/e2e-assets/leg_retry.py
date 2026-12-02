"""Run one install/update E2E leg, and run the whole leg once more if it fails.

Every OS's leg calls this one helper instead of running its driver directly, so a one-off
runner or network flake clears inside its own job instead of waiting for the whole
Stable Release run to finish before GitHub lets anyone rerun it.

A pass is the driver command run once per ``--phase`` (``{phase}`` in the command is
replaced), or once when no phase is given. The phases share state through the workroot
(install, then update), so a failed pass is never resumed: before the second pass every
process the first pass's phases started is stopped, the first pass's evidence is moved
aside (``--archive SRC=DST`` moves SRC's entries into DST, ``--keep`` names the entries,
like the running screen recording, that stay put), files the first pass created at an
``--absent`` path are deleted, and each ``--user-env`` variable gets back its value from
before the first pass. Then every phase runs again from the first one.

Only a nonzero exit retries. A driver that classifies an exact historical failure
(tests/install/KNOWN_FAILURES.md) exits 0 and writes ``known_failure=<id>`` to its step
output, so a known failure is never retried; the remaining phases of that pass are
skipped, as the workflows skipped the stamp check before. Each phase writes its step
outputs to a private file, and only the deciding pass's outputs reach GITHUB_OUTPUT.

The leg passes only when one whole pass passes. A pass on the second try is printed as
a FLAKY warning in the job log and the step summary, so flakes stay visible.

A phase's processes are known by how they were started, never by their command text: on
POSIX each phase leads its own session and process group, and the cleanup kills those
groups; on Windows each phase runs in its own Job Object, which every descendant joins, and
the cleanup terminates those jobs. What leaves the tree on purpose survives the cleanup: a
POSIX daemon that calls setsid() or a macOS app opened through LaunchServices (``open``),
and a Windows process started by a service or the shell on the phase's behalf (Task
Scheduler, COM, ShellExecute through explorer). A Windows phase starts suspended and only
resumes once it is in its job, so not even its first child can be born outside it.
"""
from __future__ import annotations

import argparse
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

_POWERSHELL = ["powershell", "-NoProfile", "-NonInteractive", "-Command"]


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
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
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

    def start(self, argv: list[str], env: dict[str, str]) -> tuple[subprocess.Popen, int]:
        job = self._check(self._kernel32.CreateJobObjectW(None, None))
        # Suspended until it is in the job: a phase that spawns at once cannot outrun the assignment.
        process = subprocess.Popen(argv, env=env, creationflags=self._CREATE_SUSPENDED)
        access = self._PROCESS_SET_QUOTA | self._PROCESS_TERMINATE | self._PROCESS_SUSPEND_RESUME
        handle = self._check(self._kernel32.OpenProcess(access, False, process.pid))
        try:
            self._check(self._kernel32.AssignProcessToJobObject(job, handle))
            status = self._ntdll.NtResumeProcess(handle)
            if status != 0:
                raise OSError(f"NtResumeProcess failed: NTSTATUS {status:#x}")
        except BaseException:
            self._kernel32.TerminateJobObject(job, 1)
            self._kernel32.CloseHandle(job)
            raise
        finally:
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

    def start(self, argv: list[str], env: dict[str, str]) -> tuple[subprocess.Popen, int]:
        process = subprocess.Popen(argv, env=env, start_new_session=True)
        return process, process.pid

    def stop(self, group: int) -> None:
        try:
            os.killpg(group, signal.SIGKILL)  # windows-footgun: ok — POSIX-only class, Windows uses _WindowsJobs
        except ProcessLookupError:
            pass  # the whole group already exited


def run_pass(command: list[str], phases: list[str], scratch: Path, owners) -> tuple[int, str, Path, list[int]]:
    """One whole leg: (exit code, phase it stopped in, the pass's merged step outputs, the
    owner handle of each phase's processes)."""
    merged = scratch / "outputs"
    merged.write_text("", encoding="utf-8")
    started: list[int] = []
    for phase in phases or [""]:
        output = scratch / f"output-{phase or 'leg'}"
        output.write_text("", encoding="utf-8")
        argv = [part.replace("{phase}", phase) for part in command]
        print(f"::group::leg phase {phase or 'all'}: {' '.join(argv)}", flush=True)
        try:
            process, owner = owners.start(argv, {**os.environ, "GITHUB_OUTPUT": str(output)})
            started.append(owner)
            code = process.wait()
        finally:
            print("::endgroup::", flush=True)
        with merged.open("a", encoding="utf-8") as sink:
            sink.write(output.read_text(encoding="utf-8-sig"))
        if code != 0:
            return code, phase, merged, started
        if _outputs(output).get("known_failure"):
            return 0, phase, merged, started
    return 0, "", merged, started


def archive(pairs: list[tuple[Path, Path]], keep: set[str]) -> None:
    for source, destination in pairs:
        if not source.is_dir():
            continue
        destination.mkdir(parents=True, exist_ok=True)
        for entry in list(source.iterdir()):
            if entry.name in keep or entry.resolve() == destination.resolve():
                continue
            shutil.move(str(entry), str(destination / entry.name))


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
    archive(args.archive, set(args.keep))
    for path in fresh:
        _remove(path)
    for name, value in user_env.items():
        _restore_user_env(name, value)


def main(argv: list[str] | None = None) -> int:
    args = _parse(sys.argv[1:] if argv is None else argv)
    fresh = [path for path in args.absent if not (path.exists() or path.is_symlink())]
    user_env = {name: _user_env(name) for name in args.user_env}
    owners = _WindowsJobs() if os.name == "nt" else _PosixGroups()
    with tempfile.TemporaryDirectory(prefix="leg-retry-") as scratch:
        first, second = Path(scratch) / "attempt-1", Path(scratch) / "attempt-2"
        first.mkdir()
        second.mkdir()
        code, phase, outputs, started = run_pass(args.command, args.phase, first, owners)
        if code == 0:
            return _passed(outputs, None)
        failure = f"Attempt 1 failed in phase '{phase or 'all'}' (exit {code})"
        print(f"::warning title=install/update leg retry::{failure}; rerunning every phase from a clean "
              "workroot", flush=True)
        _clean(args, fresh, user_env, owners, started)
        retry, retry_phase, outputs, _started = run_pass(args.command, args.phase, second, owners)
        if retry == 0:
            return _passed(outputs, failure)
    note = f"failed on both attempts. {failure}, attempt 2 in phase '{retry_phase or 'all'}' (exit {retry})"
    print(f"::error title=install/update leg::{note}", flush=True)
    _append("GITHUB_STEP_SUMMARY", f"\nInstall/update leg {note}.\n")
    return retry


if __name__ == "__main__":
    sys.exit(main())
