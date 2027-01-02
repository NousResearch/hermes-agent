"""Working-tree git diff collection shared by the CLI and gateway ``/diff``.

Surface-agnostic so the CLI (colored terminal) and gateway (fenced, truncated
messages) render the same data. Modes: ``working`` (unstaged + untracked, plus a separate staged section),
``staged`` (``git diff --cached``), ``all`` (everything since HEAD plus untracked).
Untracked files are folded in via ``git diff --no-index /dev/null <file>`` so
brand-new files show as additions instead of being invisible; like ``git diff``
they cover the whole worktree even when run from a subdirectory.
"""

from __future__ import annotations

import os
import subprocess
from contextlib import suppress
from typing import Dict, List

from hermes_cli._subprocess_compat import (
    FILTER_DISCOVERY_FAILED,
    harden_git_argv,
    workspace_git,
    selected_git_env,
)
from hermes_platform.resolver.git import resolve_usable_git
from utils.git import run_git

_GIT_TIMEOUT = 15
# Return code of a git call that was not spawned because the repository's filter drivers could not
# be discovered (not a real git exit status; git never exits negative without a signal).
_REFUSED = -1
_REFUSED_ERROR = f"git could not be run safely for this repository ({FILTER_DISCOVERY_FAILED})."
_MAX_UNTRACKED_FILES = 50  # sanity cap so a node_modules explosion can't hang us

_MODE_ARGS = {
    "working": ["diff"],
    "staged": ["diff", "--cached"],
    "all": ["diff", "HEAD"],
}
VALID_MODES = tuple(_MODE_ARGS)


def _run(args: list[str], cwd: str, timeout: int = _GIT_TIMEOUT):
    """Run git, returning (returncode, stdout). Never raises on git failure.

    Hardened against a malicious repo's ``.git/config`` (GHSA-7x36-8jrh-v4pw):
    ``noninteractive_git_env`` disables fsmonitor/hooks/pager/editor/credential
    sinks, and ``harden_git_argv`` appends ``--no-ext-diff --no-textconv`` to
    the diff-rendering subcommands so attribute-scoped diff/textconv drivers
    can't execute either. ``noninteractive_repo_git_env`` also empties the
    clean/smudge/process filter commands the repository names, which ``diff``
    and ``ls-files`` run on a stat-dirty file; when those cannot be discovered
    git is not spawned and the code is ``_REFUSED``.
    """
    base = selected_git_env()
    command = resolve_usable_git(base)
    if command is None:
        return 127, ""
    guarded = workspace_git(cwd, base)
    if guarded is None:
        return _REFUSED, ""
    command, env = guarded
    proc = run_git(["-c", "core.quotePath=false", *harden_git_argv(args)],
                   cwd=cwd, env=env, timeout=timeout, git=command)
    return proc.returncode, proc.stdout


def _untracked_files(cwd: str, paths: list[str] | None = None) -> list[str]:
    """Untracked files as repo-root-relative paths. ``ls-files`` is cwd-scoped by default while
    ``git diff`` is repo-wide, so from a subdirectory files elsewhere in the worktree went missing;
    ``:/`` (top magic) widens it to the whole worktree, user ``paths`` narrow it like the diff."""
    code, out = _run(["ls-files", "--others", "--exclude-standard", "--full-name", "--", *(paths or [":/"])], cwd)
    return [line for line in out.splitlines() if line.strip()] if code == 0 else []


def _toplevel(cwd: str) -> str:
    code, out = _run(["rev-parse", "--show-toplevel"], cwd, timeout=5)
    return out.strip() if code == 0 and out.strip() else cwd


def _untracked_diff(cwd: str, files: list[str]) -> str:
    """Render untracked files as new-file diffs via ``git diff --no-index``."""
    chunks: list[str] = []
    for rel in files[:_MAX_UNTRACKED_FILES]:
        with suppress(subprocess.TimeoutExpired, OSError):
            # --no-index exits 1 when the files differ — that's the success
            # path here, so ignore the return code and keep the output.
            _, out = _run(
                ["diff", "--no-ext-diff", "--no-index", "--", os.devnull, rel], cwd,
            )
            if out.strip():
                chunks.append(out.rstrip("\n"))
    if len(files) > _MAX_UNTRACKED_FILES:
        chunks.append(f"... ({len(files) - _MAX_UNTRACKED_FILES} more untracked files not shown)")
    return "\n".join(chunks)


def collect_working_diff(cwd: str, mode: str = "working",
                         paths: list[str] | None = None) -> dict:
    """Collect a git diff of the working directory.

    Returns ``{"success", "stat", "diff", "untracked", "empty"}`` on success (``working`` mode
    adds ``staged_stat``/``staged_diff`` when the index differs from HEAD) or
    ``{"success": False, "error": ...}`` when git is unavailable / not a repo.
    ``paths`` optionally restricts the diff to specific pathspecs (passed
    through to git verbatim, so quoted paths with spaces survive).
    """
    if mode not in VALID_MODES:
        return {"success": False,
                "error": f"Unknown mode '{mode}'. Use: {', '.join(VALID_MODES)}"}

    try:
        code, _ = _run(["rev-parse", "--is-inside-work-tree"], cwd, timeout=5)
    except (subprocess.TimeoutExpired, OSError) as e:
        return {"success": False, "error": f"git failed: {e}"}
    if code == 127:
        return {"success": False, "error": "git is not installed or not on PATH."}
    if code == _REFUSED:
        return {"success": False, "error": _REFUSED_ERROR}
    if code != 0:
        return {"success": False, "error": "Not a git repository."}

    pathspec = ["--", *paths] if paths else []
    try:
        stat, diff = _mode_diff(cwd, mode, pathspec)
        # The default view also shows what is already staged: otherwise a
        # `git add` makes those changes vanish from /diff (and an all-staged
        # tree reads "No changes") right before they are committed.
        staged_stat, staged_diff = _mode_diff(cwd, "staged", pathspec) if mode == "working" else ("", "")
        untracked = _untracked_files(cwd, paths) if mode in ("working", "all") else []
        # Root-relative names, so render them from the top of the worktree (matches git diff's a/ b/ paths).
        untracked_diff = _untracked_diff(_toplevel(cwd), untracked) if untracked else ""
    except _Refused:
        return {"success": False, "error": _REFUSED_ERROR}
    except subprocess.TimeoutExpired:
        return {"success": False, "error": "git diff timed out."}
    except OSError as e:
        return {"success": False, "error": f"git failed: {e}"}

    if untracked_diff:
        diff = f"{diff}\n{untracked_diff}".strip()
    result = {"success": True, "stat": stat, "diff": diff, "untracked": untracked}
    if staged_stat or staged_diff:
        result.update(staged_stat=staged_stat, staged_diff=staged_diff)
    if not stat and not diff and not untracked and not staged_stat and not staged_diff:
        result["empty"] = True
    return result


class _Refused(Exception):
    """A git call was not spawned (repository filter drivers undiscoverable)."""


def _mode_diff(cwd: str, mode: str, pathspec: list[str]) -> tuple[str, str]:
    """``(stat, diff)`` text for one diff mode; raises ``_Refused`` when git was not run."""
    # --no-ext-diff: a user-configured external differ (diff.external in
    # gitconfig, e.g. difftastic) replaces the unified-diff format that the
    # CLI/gateway renderers and truncation logic parse. Force the internal
    # diff engine so the collected output shape is stable for all users.
    # (_run's harden_git_argv also enforces this; explicit here for clarity.)
    base_args = ["diff", "--no-ext-diff", *(a for a in _MODE_ARGS[mode] if a != "diff")]
    stat_code, stat_out = _run([*base_args, "--stat", *pathspec], cwd)
    diff_code, diff_out = _run([*base_args, *pathspec], cwd, timeout=_GIT_TIMEOUT * 2)
    if _REFUSED in (stat_code, diff_code):
        raise _Refused
    return stat_out.strip(), diff_out.strip()
