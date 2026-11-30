"""pm.shell(): the one place Hermes resolves the shell it runs commands with.

Owned by pm because the shell is a bundled tool on Windows (Git for Windows
carries bash.exe), and the store is the authority on whether it exists.
Callers that need bash (the terminal backend, `_find_bash`) call this instead
of hunting fixed locations.

Resolution order:
  1. Windows: the git Package's staged bash (via facts.json) — the store
     structurally guarantees it in a bundle; no hunt.
  2. Windows: explicit override, Program Files, per-user and PortableGit,
     then PATH —
     minus C:\\Windows\\System32\bash.exe (the WSL launcher stub, first on PATH
     on most machines; #116818) and WindowsApps\bash.exe (an MSIX alias that
     only spawns inside its package). See windows_bash_candidates().
  3. Provisioned PATH: shutil.which("bash") — the store dirs are on the
     process PATH after pm.activate() ran.
  4. POSIX fallback table for non-bundle / daemon-launch PATH edge cases
     (/usr/bin, /bin, the Nix profiles, then $SHELL when it is bash). A
     systemd/cron-launched gateway may have a minimal PATH and macOS /bin/bash
     is not on PATH by default, so `which` alone is not enough there. See
     posix_bash_candidates().

Every Windows candidate must run ``bash -c "exit 0"`` within
``PROBE_TIMEOUT_SECONDS`` before it is used, and one resolution probes inside a
shared ``RESOLVE_BUDGET_SECONDS``. resolve_bash() keeps each
rejected candidate's outcome, so a slow-starting Git Bash is reported as slow
rather than as a missing installation.
"""

from __future__ import annotations

import ntpath
import os
import posixpath
import shutil
import string
import subprocess
import time
from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum

from pm import paths
from pm.lock import Facts


def _staged_bash() -> str | None:
    """The git Package's bash.exe under the store (Windows bundles only)."""
    import platform

    if platform.system() != "Windows":
        return None
    facts_path = paths.facts_path()
    if not facts_path.is_file():
        return None
    try:
        facts = Facts(facts_path)
        fact = facts.get("git")
        if fact is None or "entry" not in fact:
            return None
        entry = paths.store_root() / fact["entry"]
        for candidate in (
            entry / "usr" / "bin" / "bash.exe",
            entry / "bin" / "bash.exe",
        ):
            if candidate.is_file():
                return str(candidate)
    except Exception:
        return None
    return None


# PATH dirs whose bash.exe is not a shell: System32 holds the WSL launcher
# stub (prints "no installed distributions", exits 1) and WindowsApps holds
# MSIX execution aliases that fail with WinError 5 from an arbitrary process.
_WINDOWS_BASH_STUB_DIRS = ("system32", "windowsapps")


def windows_bash_candidates(on_path: str | None, env: Mapping[str, str]) -> list[str]:
    """Ordered bash.exe candidates for a Windows host, as pure data: the
    explicit override and Git for Windows roots first, then ``on_path``
    (the ``shutil.which("bash")`` result) unless it is a stub. System32
    precedes Git on most PATHs (#116818)."""
    programfiles = env.get("ProgramFiles", r"C:\Program Files")
    candidates = []
    if env.get("HERMES_GIT_BASH_PATH"):
        candidates.append(env["HERMES_GIT_BASH_PATH"])
    roots = [ntpath.join(programfiles, "Git")]
    if env.get("ProgramFiles(x86)"):
        roots.append(ntpath.join(env["ProgramFiles(x86)"], "Git"))
    if env.get("LOCALAPPDATA"):
        roots.extend((ntpath.join(env["LOCALAPPDATA"], "hermes", "git"),
                      ntpath.join(env["LOCALAPPDATA"], "Programs", "Git")))
    for root in roots:
        candidates.extend((ntpath.join(root, "bin", "bash.exe"),
                           ntpath.join(root, "usr", "bin", "bash.exe")))
    if on_path:
        norm = ntpath.normpath(on_path).lower()
        if not any(stub in norm for stub in _WINDOWS_BASH_STUB_DIRS):
            candidates.append(on_path)
    return list(dict.fromkeys(candidates))


# Git for Windows (MSYS2) bash has been measured at 6.6s for ``-c "exit 0"`` on a
# loaded host (agent-home #1109) and 7-13s under memory pressure (#133756), while
# a healthy start is well under a second. The bound stays finite: a candidate that
# has not exited by then is unverified and is not used. Probes run one after
# another and _find_bash resolves per command, so one resolution shares a total
# budget instead of paying the per-candidate bound for every candidate.
PROBE_TIMEOUT_SECONDS = 15
RESOLVE_BUDGET_SECONDS = 30


class ProbeOutcome(Enum):
    READY = "ready"
    TIMED_OUT = "timed out"
    LAUNCH_FAILED = "failed to launch"
    EXITED_NONZERO = "exited nonzero"


@dataclass(frozen=True)
class ProbeResult:
    """One candidate's probe. ``detail`` is an exit code or an exception class and
    errno, never the child's output or environment."""

    candidate: str
    outcome: ProbeOutcome
    detail: str = ""

    def describe(self) -> str:
        suffix = f" ({self.detail})" if self.detail else ""
        return f"{self.candidate}: {self.outcome.value}{suffix}"


def _probe(candidate: str, timeout: float = PROBE_TIMEOUT_SECONDS) -> ProbeResult:
    """An existing bash.exe can still be broken, slow, hung, or a launcher stub."""
    try:
        code = subprocess.run(
            [candidate, "-c", "exit 0"], stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=timeout,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0), check=False,
        ).returncode
    except subprocess.TimeoutExpired:
        return ProbeResult(candidate, ProbeOutcome.TIMED_OUT, f"no exit within {round(timeout, 1):g}s")
    except OSError as exc:
        code_attr = getattr(exc, "winerror", None) or exc.errno
        detail = type(exc).__name__ + (f" {code_attr}" if code_attr is not None else "")
        return ProbeResult(candidate, ProbeOutcome.LAUNCH_FAILED, detail)
    if code != 0:
        return ProbeResult(candidate, ProbeOutcome.EXITED_NONZERO, f"exit {code}")
    return ProbeResult(candidate, ProbeOutcome.READY)


@dataclass(frozen=True)
class BashResolution:
    """The resolved bash, or None, plus every probed candidate that was refused."""

    path: str | None
    rejected: tuple[ProbeResult, ...] = ()

    def failure_message(self) -> str:
        """Why no bash is usable. A timed-out candidate exists but was slow or hung,
        which reinstalling does not fix; a broken one still gets install advice."""
        tried = "; ".join(r.describe() for r in self.rejected)
        reinstall = "Run `hermes pm install` or reinstall Git for Windows."
        broken = any(r.outcome is not ProbeOutcome.TIMED_OUT for r in self.rejected)
        if any(r.outcome is ProbeOutcome.TIMED_OUT for r in self.rejected):
            advice = f" Candidates that failed outright: {reinstall}" if broken else ""
            return (
                "A bash candidate exists but did not finish starting in time (slow or "
                "hung), so it was not used. Host load or antivirus scanning can cause this; retry "
                f"once the host settles.{advice} Tried: {tried}"
            )
        if self.rejected:
            return (
                "No working shell found: every bash candidate failed its startup check. "
                f"{reinstall} Tried: {tried}"
            )
        return (
            "No shell found. Hermes needs bash (Git for Windows on Windows). "
            "Run `hermes pm install` or reinstall the bundle."
        )


# Where bash lives when PATH does not list it: the distribution's own dirs, then the Nix profiles
# (NixOS and nix-darwin have no /usr/bin/bash, and a service unit's PATH names none of them).
_POSIX_BASH_DIRS = (
    "/usr/bin",
    "/bin",
    "/run/current-system/sw/bin",
    "/etc/profiles/per-user/$USER/bin",
    "$HOME/.nix-profile/bin",
    "/nix/var/nix/profiles/default/bin",
)


def posix_bash_candidates(env: Mapping[str, str]) -> list[str]:
    """Ordered bash candidates for a POSIX host whose PATH has no bash (a systemd,
    launchd or cron launch), as pure data. The login shell counts only when it is
    bash: every command script is bash syntax, and zsh or dash reads a redirection
    on an fd above 9 (``114>&-``) as the word ``114`` followed by ``>&-``, which
    closes the command's stdout."""
    candidates = [posixpath.join(string.Template(d).safe_substitute(env), "bash")
                  for d in _POSIX_BASH_DIRS]
    login_shell = env.get("SHELL", "")
    if posixpath.basename(login_shell) == "bash":
        candidates.append(login_shell)
    return list(dict.fromkeys(candidates))


def resolve_bash() -> BashResolution:
    """Resolve the bash binary to use, keeping why each probed candidate was refused."""
    rejected: list[ProbeResult] = []
    deadline = time.monotonic() + RESOLVE_BUDGET_SECONDS

    def first_ready(candidates: list[str]) -> str | None:
        for candidate in candidates:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                rejected.append(ProbeResult(candidate, ProbeOutcome.TIMED_OUT,
                                            f"not probed: {RESOLVE_BUDGET_SECONDS}s budget spent"))
                continue
            result = _probe(candidate, min(PROBE_TIMEOUT_SECONDS, remaining))
            if result.outcome is ProbeOutcome.READY:
                return candidate
            rejected.append(result)
        return None

    staged = _staged_bash()
    if staged and first_ready([staged]):
        return BashResolution(staged, tuple(rejected))

    on_path = shutil.which("bash")
    if os.name == "nt":
        found = first_ready([c for c in windows_bash_candidates(on_path, os.environ)
                             if os.path.isfile(c)])
        return BashResolution(found, tuple(rejected))
    found = on_path or next((c for c in posix_bash_candidates(os.environ)
                             if os.path.isfile(c) and os.access(c, os.X_OK)), None)
    return BashResolution(found, tuple(rejected))


def bash() -> str | None:
    """Resolve the bash binary to use, or None if none is available."""
    return resolve_bash().path
