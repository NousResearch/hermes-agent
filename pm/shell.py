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
"""

from __future__ import annotations

import ntpath
import os
import posixpath
import shutil
import string
import subprocess
from collections.abc import Mapping

from pm import paths
from pm.lock import Facts


def _entry_bash(entry) -> str | None:
    for candidate in (entry / "usr" / "bin" / "bash.exe", entry / "bin" / "bash.exe"):
        if candidate.is_file():
            return str(candidate)
    return None


def _copied_bash() -> str | None:
    """bash.exe in PM's verified copy of Git outside a sealed Windows payload (#161495).

    Programs the terminal starts cannot start an executable inside the package, and a
    login bash puts its own ``/usr/bin`` first, so the packaged bash hands every child the
    packaged git and ssh. ``None`` outside an MSIX package or when PM may not copy.
    """
    from pm.package import InstallError
    from pm.user_facing import applies, in_package, writable_copy

    try:
        location = writable_copy("git") if applies() and in_package() else None
    except (InstallError, OSError):
        return None
    if location is None:
        return None
    from pm.filesystem import native

    facts, store = location
    bash_exe = _entry_bash(store.entry(facts.get("git")["entry"]))
    return native(bash_exe) if bash_exe else None  # argv, and the PATH dirs derived from it


def _staged_bash() -> str | None:
    """The git Package's bash.exe under the store (Windows bundles only)."""
    import platform

    if platform.system() != "Windows":
        return None
    facts_path = paths.facts_path()
    if not facts_path.is_file():
        return None
    try:
        copied = _copied_bash()
        if copied:
            return copied
        fact = Facts(facts_path).get("git")
        if fact is None or "entry" not in fact:
            return None
        return _entry_bash(paths.store_root() / fact["entry"])
    except Exception:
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


def _bash_starts(candidate: str) -> bool:
    """An existing bash.exe can still be broken or be a launcher stub.

    The budget is deliberately generous: under host memory pressure an MSYS
    bash start can take 7-13 s while native spawns stay sub-second, so a
    tight timeout misclassifies a healthy bash as broken and bash() returns
    None (#133756). The budget is env-tunable and a transient timeout gets
    one retry; a candidate that starts and exits non-zero within the budget
    is still rejected on the first attempt.
    """
    try:
        timeout = float(os.environ.get("HERMES_BASH_PROBE_TIMEOUT", "15") or "15")
    except ValueError:
        timeout = 15.0
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    for attempt in (1, 2):
        try:
            probe = subprocess.run(
                [candidate, "-c", "exit 0"],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=timeout,
                creationflags=flags,
                check=False,
            )
            return probe.returncode == 0
        except subprocess.TimeoutExpired:
            if attempt == 2:
                return False
        except OSError:
            return False
    return False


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


def bash() -> str | None:
    """Resolve the bash binary to use, or None if none is available."""
    staged = _staged_bash()
    if staged and _bash_starts(staged):
        return staged

    on_path = shutil.which("bash")
    if os.name == "nt":
        return next((c for c in windows_bash_candidates(on_path, os.environ)
                     if os.path.isfile(c) and _bash_starts(c)), None)
    if on_path:
        return on_path
    return next((c for c in posix_bash_candidates(os.environ)
                 if os.path.isfile(c) and os.access(c, os.X_OK)), None)
