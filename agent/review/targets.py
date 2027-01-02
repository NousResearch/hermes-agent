"""The git changes a ``/review`` names (``uncommitted``, ``base <branch>``, ``commit <sha>``), as text for the
reviewer's briefing. Reads the repository of the session's folder through the guarded git runner and never
includes a file ``@diff`` would refuse (``.env``, credential stores): those are named, their contents are not."""

from __future__ import annotations

import json
import re
import stat
import subprocess
from collections.abc import Callable
from pathlib import Path

from agent.context_references import _ensure_reference_path_allowed
from agent.file_safety import is_project_env_basename
from agent.runtime_cwd import resolve_agent_cwd
from hermes_cli._subprocess_compat import FILTER_DISCOVERY_FAILED, harden_git_argv, workspace_git
from terminal_backends.terminal_scope import terminal_env
from utils.git import run_git

USAGE = "Usage: /review [--quick | --deep] [uncommitted | base <branch> | commit <sha>] [instructions]"
_TARGET = re.compile(r"(?:(uncommitted)|(base|commit)(?:\s+(\S+))?)(?!\S)")

_DEPTH = re.compile(r"--(quick|deep)(?!\S)")
_DEPTH_EFFORT = {"quick": "low", "deep": "high"}

_PATCH_CHARS = 100_000
# New files have a budget of their own, so a large tracked diff cannot push them out.
_NEW_FILE_BYTES = 20_000
_NEW_FILES_BYTES = 60_000
_NEW_FILE_NAMES = 200
_GIT_TIMEOUT = 20


class UnknownRef(ValueError):
    """``base``/``commit`` was followed by a word that names no commit here."""


def parse_target(text: str) -> tuple[tuple[str, str] | None, str]:
    """``((kind, ref) or None, instructions)``. Text that does not start with a target is all instructions."""
    text = text.strip()
    found = _TARGET.match(text)
    if found is None:
        return None, text
    if found[2] and not found[3]:
        raise ValueError(USAGE)
    return (found[1] or found[2], found[3] or ""), text[found.end():].strip()


def parse_request(text: str) -> tuple[str | None, tuple[str, str] | None, str]:
    """``(reasoning effort or None, target or None, instructions)``. ``--quick``/``--deep`` counts in front of the
    target or right after it; anywhere else it is part of the instructions."""
    before = _DEPTH.match(text.strip())
    target, rest = parse_target(text.strip()[before.end():] if before else text)
    after = _DEPTH.match(rest) if target else None
    depth = after or before
    return (_DEPTH_EFFORT[depth[1]] if depth else None), target, rest[after.end():].strip() if after else rest


def _git_in(cwd: Path) -> Callable[..., str]:
    guarded = workspace_git(cwd)
    if guarded is None:
        raise ValueError(f"Cannot read the git changes in {cwd}: {FILTER_DISCOVERY_FAILED}.")

    def git(*args: str) -> str:
        try:
            done = run_git(harden_git_argv(args), cwd=cwd, env=guarded.env, timeout=_GIT_TIMEOUT, git=guarded.git)
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise ValueError(f"Cannot read the git changes in {cwd}: {exc}") from None
        if done.returncode != 0:
            reason = (done.stderr.strip().splitlines() or [f"git {args[0]} found nothing"])[0]
            raise ValueError(f"Cannot read the git changes in {cwd}: {reason.removeprefix('fatal: ')[:300]}")
        return done.stdout
    return git


def _commit(git: Callable[..., str], ref: str) -> str:
    try:
        return git("rev-parse", "--verify", "--quiet", "--end-of-options", f"{ref}^{{commit}}").strip()
    except ValueError:
        raise UnknownRef(f"No branch or commit named {ref!r} here. {USAGE}") from None


def _changed(listing: str) -> list[tuple[str, ...]]:
    """The paths of each change in a ``--name-status -z`` listing: one, or the old and the new one of a rename or
    copy. They are judged together, or a renamed ``.env`` would be printed under its new name."""
    fields, changes = iter(listing.split("\0")), []
    for status in fields:
        if status:
            changes.append(tuple(next(fields) for _ in range(2 if status[0] in "RC" else 1)))
    return changes


def _secret(path: Path) -> bool:
    try:
        _ensure_reference_path_allowed(path)
    except ValueError:
        return True
    return is_project_env_basename(path.name)


def _bounded(text: str) -> str:
    if len(text) <= _PATCH_CHARS:
        return text
    return f"{text[:_PATCH_CHARS]}\n[... diff cut at {_PATCH_CHARS} characters; read the rest with git ...]"


def _new_file(path: Path, budget: int) -> tuple[str, str, int]:
    """``(note, text, bytes read)`` for one untracked path. Only a regular text file is read; a link is never followed."""
    try:
        info = path.lstat()
        if stat.S_ISLNK(info.st_mode):
            return "symbolic link, not followed", "", 0
        if not stat.S_ISREG(info.st_mode):
            return "not a regular file, not read", "", 0
        if _secret(path):
            return "may hold credentials, contents withheld", "", 0
        with path.open("rb") as handle:
            data = handle.read(min(_NEW_FILE_BYTES, budget))
    except OSError as exc:
        return f"could not be read: {exc.strerror}", "", 0
    if b"\0" in data:
        return f"binary, {info.st_size} bytes", "", 0
    cut = f", first {len(data)} shown" if len(data) < info.st_size else ""
    return f"{info.st_size} bytes{cut}", data.decode("utf-8", "replace"), len(data)


def _new_files(root: Path, names: list[str]) -> list[str]:
    lines, budget = ["New files git does not track yet:"], _NEW_FILES_BYTES
    for name in names[:_NEW_FILE_NAMES]:
        note, text, size = _new_file(root / name, budget)
        budget -= size
        lines.append(f"--- {json.dumps(name, ensure_ascii=False)} ({note}) ---")
        if text:
            lines.append(text.rstrip("\n"))
    if len(names) > _NEW_FILE_NAMES:
        lines.append(f"[... {len(names) - _NEW_FILE_NAMES} more new files not listed ...]")
    return [*lines, ""]


def git_changes(target: tuple[str, str]) -> str:
    """The changes *target* names in the session's repository. ``ValueError`` (a message for the user) when there
    are none or they cannot be read."""
    if terminal_env("TERMINAL_ENV", "local") not in ("", "local"):
        raise ValueError("/review can only read git changes when commands run on this machine. "
                         "Describe the change instead, for example: /review the last commit")
    kind, ref = target
    root = Path(_git_in(resolve_agent_cwd())("rev-parse", "--show-toplevel").removesuffix("\n"))
    git = _git_in(root)
    new: list[str] = []
    if kind == "uncommitted":
        # Before the first commit there is no HEAD: everything is new against git's empty tree.
        head = git("rev-parse", "--revs-only", "HEAD").strip() or git("hash-object", "-t", "tree", "--stdin").strip()
        label, diff = "uncommitted changes", ["diff", head]
        new = [name for name in git("ls-files", "--others", "--exclude-standard", "-z").split("\0") if name]
    elif kind == "base":
        fork = git("merge-base", "HEAD", _commit(git, ref)).strip()
        label, diff = f"commits on this branch since it left {ref} at {fork}", ["diff", fork, "HEAD"]
    else:
        # A merge is shown against its first parent: what it brought in.
        sha = _commit(git, ref)
        label, diff = f"commit {sha}", ["show", "-m", "--first-parent", "--format=", sha]
    diff += ["-M", "-C", "--submodule=short"]
    changed = _changed(git(*diff, "--name-status", "-z"))
    if not changed and not new:
        raise ValueError(f"Nothing to review: no changes for '{' '.join(target).strip()}' in {root}.")
    withheld = [name for names in changed if any(_secret(root / name) for name in names) for name in names]
    if any("\ufffd" in name for name in withheld):  # not the file's real name, so git could not leave it out
        raise ValueError("A changed file that may hold credentials has a name that is not valid UTF-8, so it cannot "
                         "be left out of the diff. Describe the change instead, or rename the file.")
    paths = ["--", ".", *(f":(exclude,literal){name}" for name in withheld)] if withheld else []
    lines = [f"Repository: {root}", f"Changes: {label}", ""]
    if kind == "commit":
        lines.append(git("show", "--no-patch", "--format=fuller", sha))
    if withheld:
        lines += ["Changed, but may hold credentials, so contents withheld: "
                  + ", ".join(json.dumps(name, ensure_ascii=False) for name in withheld), ""]
    if not all(name in withheld for names in changed for name in names):
        lines += [git(*diff, "--stat", *paths), _bounded(git(*diff, "--patch", *paths))]
    if new:
        lines += _new_files(root, new)
    return "\n".join(lines)
