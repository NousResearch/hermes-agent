"""Git-root validity — the one rule every repository-root resolver shares.

Three consumers walk up from a working directory looking for a ``.git`` entry:
``agent.coding_context._git_root``, ``agent.prompt_builder._find_git_root`` and
``hermes_cli.web_routers.files._fs_find_git_root``. Each originally tested the entry
with a bare ``.exists()``, which a *phantom* ``.git`` satisfies — an empty directory
left behind by tooling. Git itself does not treat that directory as a repository.

A phantom that wins the upward walk hijacks every project below it: AGENTS.md /
.hermes.md lookup chains climb to that ancestor (so an ancestor ``AGENTS.md`` would be
injected as project context for every non-git project under it), the
coding posture's workspace snapshot resolves to the wrong root, and the web UI reports
the home directory as the "git root" for any file under it.

The rule therefore lives here once, rather than being re-derived per consumer. This
module is dependency-free (stdlib only), so prompt assembly, the coding posture and the
web layer can all import it without risking an import cycle. The walk loops stay with
their consumers — each has its own termination guard and error shape — and only the
validity test is shared.

Both layouts git itself writes are valid:

* ``.git`` is a **directory**: requires ``HEAD`` as a file plus ``objects`` and ``refs``
  as directories — the same trio git's own ``is_git_directory`` demands. ``HEAD`` +
  ``objects`` alone is not enough: ``git rev-parse`` still answers "not a git repository"
  for it, so accepting it would be the phantom bug again in a slightly better disguise;
* ``.git`` is a **file**: requires a ``gitdir:`` pointer at a real git admin directory —
  either a normal one (``HEAD`` + ``objects`` + ``refs``) or a linked-worktree admin
  directory (``HEAD`` + ``commondir`` whose resolved common directory holds ``objects``
  and ``refs``).

Everything doubtful is rejected so the caller keeps walking up (fail closed). No path
here raises: a parent the process may not stat is "not a repository", not a crash.
Filesystem checks only — no shelling out.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

_GITDIR_PREFIX = "gitdir:"


def _is_git_admin_dir(target: Path) -> bool:
    """Whether *target* is a real git admin dir (normal or linked worktree), fail closed."""
    try:
        if not (target / "HEAD").is_file():
            return False
        if (target / "objects").is_dir() and (target / "refs").is_dir():
            return True
        commondir = target / "commondir"
        if not commondir.is_file():
            return False
        raw = commondir.read_text(encoding="utf-8-sig", errors="replace").strip()
        if not raw:
            return False
        common = Path(raw).expanduser()
        if not common.is_absolute():
            common = target / common
        common = common.resolve()
        return (common / "objects").is_dir() and (common / "refs").is_dir()
    except OSError:
        return False


def gitdir_target(dot_git: Path) -> Optional[Path]:
    """The real git admin directory a ``.git`` *file* points at, or ``None`` (fail closed).

    ``git worktree add`` and submodule checkouts replace ``.git`` with a file holding a
    single ``gitdir: <path>`` line; a relative path is relative to that file's directory.
    """
    try:
        text = dot_git.read_text(encoding="utf-8-sig", errors="replace")
    except OSError:
        return None
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped.lower().startswith(_GITDIR_PREFIX):
            continue
        raw = stripped[len(_GITDIR_PREFIX):].strip()
        if not raw:
            return None
        target = Path(raw).expanduser()
        if not target.is_absolute():
            target = dot_git.parent / target
        try:
            target = target.resolve()
        except OSError:
            return None
        return target if _is_git_admin_dir(target) else None
    return None


def is_valid_git_root(p: Path) -> bool:
    """Whether *p* really is a repository root — not merely a path with a ``.git`` entry.

    See the module docstring for why a bare ``.exists()`` is not enough. Never raises:
    an unreadable path is treated as "not a repository here" so the caller keeps walking.
    """
    dot_git = p / ".git"
    try:
        if dot_git.is_dir():
            # git's own `is_git_directory` requires all three as the right kinds; HEAD +
            # objects without refs, or a regular file standing in for either, is rejected.
            return (
                (dot_git / "HEAD").is_file()
                and (dot_git / "objects").is_dir()
                and (dot_git / "refs").is_dir()
            )
        if dot_git.is_file():
            return gitdir_target(dot_git) is not None
    except OSError:
        return False
    return False
