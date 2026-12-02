"""Run one install/update E2E leg, and run the whole leg once more if it fails.

Every OS's leg calls this one helper instead of running its driver directly, so a one-off
runner or network flake clears inside its own job instead of waiting for the whole
Stable Release run to finish before GitHub lets anyone rerun it.

A pass is the driver command run once per ``--phase`` (``{phase}`` in the command is
replaced), or once when no phase is given. The phases share state through the workroot
(install, then update), so a failed pass is never resumed: before the second pass every
process started from a ``--workroot`` is stopped, the first pass's evidence is moved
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
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

_POWERSHELL = ["powershell", "-NoProfile", "-NonInteractive", "-Command"]


def _parse(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run one install/update E2E leg with one clean retry.")
    parser.add_argument("--phase", action="append", default=[], help="run the command once per phase")
    parser.add_argument("--workroot", action="append", default=[], type=Path,
                        help="stop every process started from here before the retry")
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


def run_pass(command: list[str], phases: list[str], scratch: Path) -> tuple[int, str, Path]:
    """One whole leg: (exit code, phase it stopped in, the pass's merged step outputs)."""
    merged = scratch / "outputs"
    merged.write_text("", encoding="utf-8")
    for phase in phases or [""]:
        output = scratch / f"output-{phase or 'leg'}"
        output.write_text("", encoding="utf-8")
        argv = [part.replace("{phase}", phase) for part in command]
        print(f"::group::leg phase {phase or 'all'}: {' '.join(argv)}", flush=True)
        try:
            code = subprocess.run(argv, env={**os.environ, "GITHUB_OUTPUT": str(output)}, check=False).returncode
        finally:
            print("::endgroup::", flush=True)
        with merged.open("a", encoding="utf-8") as sink:
            sink.write(output.read_text(encoding="utf-8-sig"))
        if code != 0:
            return code, phase, merged
        if _outputs(output).get("known_failure"):
            return 0, phase, merged
    return 0, "", merged


def _workroot_pids(roots: list[Path]) -> set[int]:
    """Processes whose executable or command line names a workroot: the leg's own installs."""
    if os.name == "nt":
        query = ("Get-CimInstance Win32_Process | ForEach-Object { "
                 "'{0}`t{1} {2}' -f $_.ProcessId, $_.ExecutablePath, $_.CommandLine }")
        listing = subprocess.run([*_POWERSHELL, query], capture_output=True, text=True, encoding="utf-8",
                                 errors="replace", check=False).stdout
        rows = (line.partition("\t") for line in listing.splitlines())
    else:
        listing = subprocess.run(["ps", "-axww", "-o", "pid=,command="], capture_output=True, text=True,
                                 encoding="utf-8", errors="replace", check=False).stdout
        rows = (line.strip().partition(" ") for line in listing.splitlines())
    # Windows paths are case-insensitive; POSIX paths are not.
    fold = str.lower if os.name == "nt" else str
    needles = [fold(str(root.resolve())) for root in roots]
    found = {int(pid) for pid, _sep, text in rows
             if pid.strip().isdigit() and any(needle in fold(text) for needle in needles)}
    return found - _ancestors()


def _ancestors() -> set[int]:
    """This helper and the shells above it, whose command lines may name a workroot too."""
    pids, pid = {os.getpid()}, os.getppid()
    while pid > 1 and pid not in pids:
        pids.add(pid)
        if os.name == "nt":
            break  # The step's shell is the direct parent; Windows reuses parent ids freely.
        parent = subprocess.run(["ps", "-o", "ppid=", "-p", str(pid)], capture_output=True, text=True,
                                encoding="utf-8", check=False).stdout.strip()
        pid = int(parent) if parent.isdigit() else 0
    return pids


def stop_workroot_processes(roots: list[Path]) -> list[int]:
    pids = sorted(_workroot_pids(roots))
    for pid in pids:
        if os.name == "nt":
            subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True, check=False)
        else:
            subprocess.run(["kill", "-KILL", str(pid)], capture_output=True, check=False)
    return pids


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
    _append("GITHUB_OUTPUT", outputs.read_text(encoding="utf-8"))
    if flaky:
        note = f"FLAKY: this install/update leg passed on retry. {flaky}; its evidence is under attempt-1/."
        print(f"::warning title=FLAKY install/update leg::{note}", flush=True)
        _append("GITHUB_STEP_SUMMARY", f"\n**{note}**\n")
        _append("GITHUB_OUTPUT", "flaky=true\n")
    return 0


def _clean(args: argparse.Namespace, fresh: list[Path], user_env: dict[str, str | None]) -> None:
    """Undo what the failed pass left behind, so the retry starts where the first pass did."""
    stopped = stop_workroot_processes(args.workroot)
    print(f"retry cleanup: stopped processes {json.dumps(stopped)}", flush=True)
    archive(args.archive, set(args.keep))
    for path in fresh:
        _remove(path)
    for name, value in user_env.items():
        _restore_user_env(name, value)


def main(argv: list[str] | None = None) -> int:
    args = _parse(sys.argv[1:] if argv is None else argv)
    fresh = [path for path in args.absent if not (path.exists() or path.is_symlink())]
    user_env = {name: _user_env(name) for name in args.user_env}
    with tempfile.TemporaryDirectory(prefix="leg-retry-") as scratch:
        first, second = Path(scratch) / "attempt-1", Path(scratch) / "attempt-2"
        first.mkdir()
        second.mkdir()
        code, phase, outputs = run_pass(args.command, args.phase, first)
        if code == 0:
            return _passed(outputs, None)
        failure = f"Attempt 1 failed in phase '{phase or 'all'}' (exit {code})"
        print(f"::warning title=install/update leg retry::{failure}; rerunning every phase from a clean "
              "workroot", flush=True)
        _clean(args, fresh, user_env)
        retry, retry_phase, outputs = run_pass(args.command, args.phase, second)
        if retry == 0:
            return _passed(outputs, failure)
    note = f"failed on both attempts. {failure}, attempt 2 in phase '{retry_phase or 'all'}' (exit {retry})"
    print(f"::error title=install/update leg::{note}", flush=True)
    _append("GITHUB_STEP_SUMMARY", f"\nInstall/update leg {note}.\n")
    return retry


if __name__ == "__main__":
    sys.exit(main())
