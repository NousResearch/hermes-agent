"""Git side of a score race: a worktree per attempt, a clean checkout per score, the best branch.

Attempts live in the worktrees subagents already use (:mod:`agent.subagents.worktree`), so the
existing sweep and archive rules cover them. Nothing here touches the user's checked-out branch.
"""

from __future__ import annotations

import os
import shlex
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from agent.i18n import t
from agent.subagents.worktree import (
    create_subagent_worktree,
    finalize_subagent_worktree,
    local_backend_active,
    resolve_repo_root,
)
from hermes_cli._subprocess_compat import harden_git_argv, workspace_git
from hermes_cli.worktree_ops import _copy_worktree_includes, _path_is_within_root, _worktreeinclude_entries
from hermes_cli.worktree_registry import record_worktree_repo
from utils.git import run_git

_TIMEOUT = 120
_AUTHOR = ("-c", "user.name=Hermes", "-c", "user.email=hermes@localhost")


# The attempt trees this process has open. Each thread adds and removes only its own.
_open_trees: set[str] = set()


def in_attempt_tree(path: str | None) -> bool:
    """Is *path* in a tree a race is using now? Its agent needs no second one: work done there is lost."""
    if not path or not _open_trees:
        return False
    real = Path(os.path.realpath(path))
    return any(str(folder) in _open_trees for folder in (real, *real.parents))


class RaceError(RuntimeError):
    """The race cannot start or go on; the message is for the user."""


def git(cwd: str | Path, *args: str, worktree_add: bool = False) -> str:
    """One guarded git call in a workspace -> stdout; raises :class:`RaceError` on failure."""
    guarded = workspace_git(cwd, worktree_add=worktree_add)
    if guarded is None:
        raise RaceError("git's filter settings in this repository could not be read safely")
    result = run_git(harden_git_argv(args), cwd=cwd, env=guarded.env, timeout=_TIMEOUT, git=guarded.git)
    if result.returncode != 0:
        raise RaceError(f"git {args[0]} failed: {result.stderr.strip()[:300]}")
    return result.stdout.strip()


@dataclass(frozen=True)
class Commit:
    sha: str
    tree: str


@dataclass(frozen=True)
class Repo:
    root: str
    subdir: str  # where the user stood, relative to the root; the score command runs there
    start: Commit
    dirty: bool

    @classmethod
    def open(cls, cwd: str) -> Repo:
        if not local_backend_active():
            raise RaceError(t("swarm_race.error.not_local"))
        root = resolve_repo_root(cwd)
        if root is None:
            raise RaceError(t("swarm_race.error.no_repo", path=cwd))
        try:
            sha = git(root, "rev-parse", "--verify", "HEAD")
        except RaceError as exc:
            raise RaceError(t("swarm_race.error.no_commit")) from exc
        subdir = os.path.relpath(os.path.realpath(cwd), os.path.realpath(root))
        return cls(root=root, subdir="" if subdir == "." else subdir, start=commit_of(root, sha),
                   dirty=bool(git(root, "status", "--porcelain", "--untracked-files=no")))

    def tracked(self, path: str) -> bool:
        """Is *path* (relative to the root) a file, or a folder holding files, of the starting commit?"""
        return bool(git(self.root, "ls-tree", "-r", "--name-only", self.start.sha, "--", path))

    def shared_folders(self) -> list[str]:
        """Folders of ``.worktreeinclude`` that every copy links to: writing there writes in the user's checkout."""
        root = Path(self.root).resolve()
        names = [entry.strip("/") or "." for entry in _worktreeinclude_entries(self.root)]
        return [name for name in names if (root / name).is_dir() and not self.tracked(name)
                and _path_is_within_root((root / name).resolve(), root)]

    def protected_paths(self, command: str, extra: Sequence[str],
                        editable: Sequence[str] = ()) -> tuple[list[str], list[str]]:
        """Files an attempt may not change -> ``(repository paths, files outside the repository)``.

        Every file or folder the score command names, plus *extra*, minus *editable* (the command may
        name the very file to improve: ``python slow.py``). A named file that exists but is
        not committed would be missing from each clean checkout, so that is refused here.
        """
        try:
            words = shlex.split(command)
        except ValueError as exc:
            raise RaceError(t("swarm_race.error.bad_command", error=exc)) from exc
        free = {os.path.normpath(os.path.join(self.subdir, path)) for path in editable}
        inside: dict[str, None] = {}
        outside: dict[str, None] = {}
        for word in [*words, *extra]:
            # `--config=bench.toml` names a file too.
            value = word.partition("=")[2] if word.startswith("-") else word
            wanted = word in extra
            full = Path(os.path.expanduser(value))
            if not value or "\0" in value:
                continue
            if full.is_absolute():
                if full.is_file():
                    outside[str(full)] = None
                elif wanted:
                    raise RaceError(t("swarm_race.error.no_such_file", path=word))
                continue
            rel = os.path.normpath(os.path.join(self.subdir, value))
            if rel == "." or rel.startswith(".."):
                if wanted:
                    raise RaceError(t("swarm_race.error.no_such_file", path=word))
                continue
            if self.tracked(rel):
                if rel not in free:
                    inside[Path(rel).as_posix()] = None
            elif wanted or os.path.isfile(os.path.join(self.root, rel)):
                raise RaceError(t("swarm_race.error.not_committed", path=value))
        return list(inside), list(outside)

    @contextmanager
    def clean_copy(self, commit: Commit, name: str) -> Iterator[str]:
        """A fresh checkout of *commit*, removed afterwards -> the folder the score command runs in.

        Named and registered like a subagent's tree, so the worktree sweep finds one left by a killed process.
        """
        path = Path(self.root) / ".worktrees" / f"subagent-{name}"
        record_worktree_repo(self.root)
        path.parent.mkdir(parents=True, exist_ok=True)
        git(self.root, "worktree", "add", "--detach", str(path), commit.sha, worktree_add=True)
        try:
            _copy_worktree_includes(self.root, path)
            workdir = path / self.subdir
            if not workdir.is_dir():
                raise RaceError(f"the attempt removed {self.subdir}")
            yield str(workdir)
        finally:
            git(self.root, "worktree", "remove", "--force", str(path))

    def set_branch(self, branch: str, commit: Commit) -> None:
        git(self.root, "update-ref", f"refs/heads/{branch}", commit.sha)


def commit_of(cwd: str | Path, rev: str) -> Commit:
    sha, tree = git(cwd, "rev-parse", f"{rev}^{{commit}}", f"{rev}^{{tree}}").split()
    return Commit(sha, tree)


class AttemptTree:
    """One attempt's worktree and branch, started from the best verified commit."""

    def __init__(self, repo: Repo, base: Commit, name: str) -> None:
        info = create_subagent_worktree(repo.root, name)
        if info is None:
            raise RaceError("no worktree could be made for the attempt (see the Hermes log for the reason)")
        self.repo, self.base, self._info = repo, base, {**info, "base_commit": base.sha}
        self.path, self.branch = info["path"], info["branch"]
        git(self.path, "reset", "--hard", base.sha)
        _copy_worktree_includes(repo.root, Path(self.path))
        self._key = os.path.realpath(self.path)
        _open_trees.add(self._key)

    @property
    def workdir(self) -> str:
        return str(Path(self.path) / self.repo.subdir)

    def commit(self, message: str) -> Commit:
        """Commit what the agent left uncommitted -> the attempt's result, which its branch then names."""
        shared = [f":(exclude,literal){entry.strip('/')}" for entry in _worktreeinclude_entries(self.repo.root)]
        # Bytecode from running the score is not work, and would make an unchanged attempt look changed.
        git(self.path, "add", "-A", "--", ".", ":(exclude,glob)**/__pycache__/**", *shared)
        if git(self.path, "diff", "--cached", "--name-only"):
            git(self.path, *_AUTHOR, "commit", "--no-verify", "--no-gpg-sign", "-m", message)
        result = commit_of(self.path, "HEAD")
        self.repo.set_branch(self.branch, result)
        return result

    def changed(self, paths: Sequence[str], result: Commit) -> list[str]:
        """Which of the protected *paths* differ from the user's starting commit."""
        if not paths:
            return []
        out = git(self.path, "diff", "--name-only", "--no-renames", self.repo.start.sha, result.sha, "--",
                  *(f":(top,literal){path}" for path in paths))
        return out.splitlines()

    def close(self) -> str:
        """Remove the tree -> the branch that keeps its work, or "" when there was none to keep."""
        _open_trees.discard(self._key)
        finalize_subagent_worktree(self._info)
        kept = git(self.repo.root, "for-each-ref", "--format=%(refname:short)", f"refs/heads/{self.branch}")
        return self.branch if kept else ""
