"""The git changes a ``/review`` names (``uncommitted``, ``base <branch>``, ``commit <sha>``), as text for the
reviewer's briefing. Reads the repository of the session's folder through the guarded git runner and never
includes a file ``@diff`` would refuse (``.env``, credential stores): those are named, their contents are not."""

from __future__ import annotations

import json
import re
import subprocess
from collections.abc import Callable
from pathlib import Path

from agent.context_references import _ensure_reference_path_allowed
from agent.file_safety import is_project_env_basename
from agent.runtime_cwd import resolve_agent_cwd
from hermes_cli._subprocess_compat import FILTER_DISCOVERY_FAILED, harden_git_argv, workspace_git
from terminal_backends.terminal_scope import terminal_env
from utils.git import run_git

USAGE = "Usage: /review [uncommitted | base <branch> | commit <sha>] [instructions]"
_TARGET = re.compile(r"(?:(uncommitted)|(base|commit)(?:\s+(\S+))?)(?!\S)")

_PATCH_CHARS = 100_000
_GIT_TIMEOUT = 20


def parse_target(text: str) -> tuple[tuple[str, str] | None, str]:
    """``((kind, ref) or None, instructions)``. Text that does not start with a target is all instructions."""
    text = text.strip()
    found = _TARGET.match(text)
    if found is None:
        return None, text
    if found[2] and not found[3]:
        raise ValueError(USAGE)
    return (found[1] or found[2], found[3] or ""), text[found.end():].strip()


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
        raise ValueError(f"No branch or commit named {ref!r} here. {USAGE}") from None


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


def git_changes(target: tuple[str, str]) -> str:
    """The changes *target* names in the session's repository. ``ValueError`` (a message for the user) when there
    are none or they cannot be read."""
    if terminal_env("TERMINAL_ENV", "local") not in ("", "local"):
        raise ValueError("/review can only read git changes when commands run on this machine. "
                         "Describe the change instead, for example: /review the last commit")
    kind, ref = target
    root = Path(_git_in(resolve_agent_cwd())("rev-parse", "--show-toplevel").removesuffix("\n"))
    git = _git_in(root)
    if kind == "uncommitted":
        label, diff = "uncommitted changes", ["diff", "HEAD"]
    elif kind == "base":
        fork = git("merge-base", "HEAD", _commit(git, ref)).strip()
        label, diff = f"commits on this branch since it left {ref} at {fork}", ["diff", fork, "HEAD"]
    else:
        # A merge is shown against its first parent: what it brought in.
        sha = _commit(git, ref)
        label, diff = f"commit {sha}", ["show", "-m", "--first-parent", "--format=", sha]
    changed = [name for name in git(*diff, "--name-only", "--no-renames", "-z").split("\0") if name]
    if not changed:
        raise ValueError(f"Nothing to review: no changes for '{' '.join(target).strip()}' in {root}.")
    withheld = [name for name in changed if _secret(root / name)]
    paths = ["--", ".", *(f":(exclude,literal){name}" for name in withheld)] if withheld else []
    lines = [f"Repository: {root}", f"Changes: {label}", ""]
    if kind == "commit":
        lines.append(git("show", "--no-patch", "--format=fuller", diff[-1]))
    if withheld:
        lines += ["Changed, but may hold credentials, so contents withheld: "
                  + ", ".join(json.dumps(name, ensure_ascii=False) for name in withheld), ""]
    if len(changed) > len(withheld):
        lines += [git(*diff, "--stat", *paths), _bounded(git(*diff, "--patch", *paths))]
    return "\n".join(lines)
