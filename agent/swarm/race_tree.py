"""Git side of a score race: a worktree per attempt, a clean checkout per score, the best branch.

Attempts live in the worktrees subagents already use (:mod:`agent.subagents.worktree`), so the
existing sweep and archive rules cover them. Nothing here touches the user's checked-out branch.
"""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
import uuid
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path, PurePath, PurePosixPath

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

logger = logging.getLogger(__name__)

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


def git(cwd: str | Path, *args: str, worktree_add: bool = False, env: Mapping[str, str] | None = None) -> str:
    """One guarded git call in a workspace -> stdout; raises :class:`RaceError` on failure."""
    guarded = workspace_git(cwd, worktree_add=worktree_add)
    if guarded is None:
        raise RaceError("git's filter settings in this repository could not be read safely")
    result = run_git(harden_git_argv(args), cwd=cwd, env={**guarded.env, **(env or {})}, timeout=_TIMEOUT, git=guarded.git)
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

    def tracked(self, commit: Commit) -> tuple[frozenset[str], frozenset[str]]:
        """``(files, folders)`` of *commit*, relative to the root."""
        return _tracked(self.root, commit.sha)

    def provided(self, commit: Commit) -> list[str]:
        """The ``.worktreeinclude`` entries a checkout of *commit* gets from the user's folder.

        Only what git tracks neither in *commit* nor in the starting commit: a tracked file comes from git, and
        one that an attempt deleted stays gone. No result may hold any of these.
        """
        known = frozenset().union(*self.tracked(commit), *self.tracked(self.start))
        names = [PurePath(os.path.normpath(entry.rstrip("/") or ".")).as_posix()
                 for entry in _worktreeinclude_entries(self.root)]
        return [name for name in names if name not in known and name.split("/")[0] not in ("", ".", "..")]

    def shared_folders(self) -> list[str]:
        """Folders of ``.worktreeinclude`` that every copy links to: writing there writes in the user's checkout."""
        root = Path(self.root).resolve()
        return [name for name in self.provided(self.start) if (root / name).is_dir()
                and _path_is_within_root((root / name).resolve(), root)]

    def add_local_files(self, commit: Commit, tree: Path) -> None:
        _copy_worktree_includes(self.root, tree, entries=self.provided(commit))

    @contextmanager
    def clean_copy(self, commit: Commit, name: str) -> Iterator[str]:
        """A fresh checkout of *commit*, removed afterwards -> the folder the score command runs in.

        Named and registered like a subagent's tree, so the worktree sweep finds one left by a killed process.
        Each has its own path: what a score leaves behind never stands in the way of the next one.
        """
        path = Path(self.root) / ".worktrees" / f"subagent-{name}-{uuid.uuid4().hex[:6]}"
        record_worktree_repo(self.root)
        path.parent.mkdir(parents=True, exist_ok=True)
        git(self.root, "worktree", "add", "--detach", str(path), commit.sha, worktree_add=True)
        try:
            self.add_local_files(commit, path)
            workdir = path / self.subdir
            if not workdir.is_dir():
                raise RaceError(f"the attempt removed {self.subdir}")
            yield str(workdir)
        finally:
            self._discard(path)

    def _discard(self, path: Path) -> None:
        """Remove a checkout, also one with read-only folders. A failure is logged: the reading counts."""
        for last in (False, True):
            try:
                git(self.root, "worktree", "remove", "--force", str(path))
                return
            except (RaceError, OSError, subprocess.SubprocessError) as exc:
                if last and path.exists():
                    logger.warning("could not remove the checkout of a score, %s: %s", path, exc)
            _make_deletable(path)
            shutil.rmtree(path, ignore_errors=True)  # does not follow links

    def set_branch(self, branch: str, commit: Commit) -> None:
        git(self.root, "update-ref", f"refs/heads/{branch}", commit.sha)


@lru_cache(maxsize=16)
def _tracked(root: str, sha: str) -> tuple[frozenset[str], frozenset[str]]:
    files = frozenset(filter(None, git(root, "ls-tree", "-r", "-z", "--name-only", sha).split("\0")))
    return files, frozenset(str(folder) for name in files for folder in PurePosixPath(name).parents) - {"."}


def _make_deletable(path: Path) -> None:
    """Give the user write access to every folder in *path*, without entering linked ones."""
    for folder, names, _ in os.walk(path):
        for inner in (os.path.join(folder, name) for name in names):
            with suppress(OSError):
                if not os.path.islink(inner):
                    os.chmod(inner, os.stat(inner).st_mode | 0o700)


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
        repo.add_local_files(base, Path(self.path))
        self._key = os.path.realpath(self.path)
        _open_trees.add(self._key)

    @property
    def workdir(self) -> str:
        return str(Path(self.path) / self.repo.subdir)

    def commit(self, message: str) -> Commit:
        """The attempt's files as one commit on its base -> the result, which the attempt's branch then names.

        Built from the folder in an index of its own. What the agent staged or committed, and on which branch,
        plays no part: a link to the user's folder cannot get in, and no other branch moves.
        """
        git_dir = Path(git(self.path, "rev-parse", "--absolute-git-dir"))
        index = git_dir / "race-index"
        # Keeps what git knows of unchanged files. With its time: git needs that to notice an edit which left
        # size and time alone.
        shutil.copy2(git_dir / "index", index)
        env = {"GIT_INDEX_FILE": str(index)}
        git(self.path, "read-tree", "--reset", self.base.sha, env=env)
        # git refuses an ignored path even as an exclusion, so name only what it would add.
        local = [f":(exclude,literal){entry}" for entry in self.repo.provided(self.base)
                 if git(self.path, "ls-files", "--others", "--exclude-standard", "--", f":(literal){entry}", env=env)]
        # Bytecode from running the score is not work, and would make an unchanged attempt look changed.
        git(self.path, "add", "-A", "--", ".", ":(exclude,glob)**/__pycache__/**", *local, env=env)
        tree = git(self.path, "write-tree", env=env)
        result = self.base
        if tree != self.base.tree:
            sha = git(self.path, *_AUTHOR, "commit-tree", "--no-gpg-sign", "-p", self.base.sha, "-m", message, tree)
            result = Commit(sha, tree)
        self.repo.set_branch(self.branch, result)
        # Put the folder on its own branch at the result, so closing it finds nothing left over.
        git(self.path, "symbolic-ref", "HEAD", f"refs/heads/{self.branch}")
        try:
            git(self.path, "reset", "--quiet", "--mixed", result.sha)
        except RaceError as exc:  # a lock the agent's git left; the result stands
            logger.warning("the folder of %s does not show its result: %s", self.branch, exc)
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
        _make_deletable(Path(self.path))
        if not finalize_subagent_worktree(self._info)["pruned"]:
            finalize_subagent_worktree(self._info)  # Ctrl-C in a terminal also ends the git at work in there
        kept = git(self.repo.root, "for-each-ref", "--format=%(refname:short)", f"refs/heads/{self.branch}")
        return self.branch if kept else ""
