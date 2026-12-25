"""Project-root resolution and subfolder scoping for checkpoints (#175964).

File tools snapshot under the nearest registered checkpoint root or project
marker (``.git``, ``pyproject.toml``, ``package.json``, …). When a chat's working
directory is a subfolder of that project, readers (``/rollback``, ``/rollback diff``,
``/diff session``, ``/undo``) resolve to the same root and scope diffs, restores,
and undo hints to that subfolder so files outside it are never touched.
"""
from __future__ import annotations

import os
import re
import tempfile
from pathlib import Path, PurePosixPath
from typing import Any, Callable, Optional

PROJECT_MARKERS: frozenset[str] = frozenset({
    ".git", "pyproject.toml", "package.json", "Cargo.toml",
    "go.mod", "Makefile", "pom.xml", ".hg", "Gemfile",
})


def resolve_candidate_dir(candidate: Path, registered_roots: list[Path]) -> Path:
    """Resolve directory *candidate* to its owning checkpoint root: nearest registered
    root first, then nearest project marker below ``Path.home()``, else *candidate*."""
    owners = [root for root in registered_roots if candidate.is_relative_to(root)]
    if owners:
        return max(owners, key=lambda root: len(root.parts))
    home = Path.home().resolve()
    broad = {home, *home.parents}
    check = candidate
    while check != check.parent and check not in broad:
        if any((check / marker).exists() for marker in PROJECT_MARKERS):
            return check
        check = check.parent
    return candidate


def resolve_checkpoint_scope(
    working_dir: str,
    store: Path,
    normalize: Callable[[str], Path],
    list_projects: Callable[[Path], list[dict]],
) -> tuple[str, Optional[str]]:
    """Resolve *working_dir* (a directory) to ``(checkpoint_root, subdir_posix)``.

    ``subdir_posix`` is the caller's relative path inside ``checkpoint_root`` using
    POSIX slashes when ``working_dir`` sits below the resolved root, else ``None``.
    Treats *working_dir* directly as a directory so a nonexistent path never steps
    up to its parent.
    """
    raw = normalize(working_dir)
    roots = [normalize(meta["workdir"]) for meta in list_projects(store) if meta.get("workdir")]
    root = resolve_candidate_dir(raw, roots)
    if raw != root and raw.is_relative_to(root):
        return str(root), raw.relative_to(root).as_posix()
    return str(root), None


def path_in_subdir(rel_posix: str, subdir: Optional[str]) -> bool:
    """True when *rel_posix* equals *subdir* or sits inside it (or *subdir* is None)."""
    if subdir is None:
        return True
    return rel_posix == subdir or rel_posix.startswith(subdir + "/")


def scoped_diff_pathspecs(store_excludes: list[str], subdir: Optional[str]) -> list[str]:
    """Combine an optional literal subfolder filter with store exclude pathspecs."""
    if subdir is None:
        return store_excludes
    excludes = store_excludes[1:] if store_excludes and store_excludes[0] == "--" else store_excludes
    return ["--", f":(literal){subdir}", *excludes]


def scoped_nested_repos(nested_repos: list[str], subdir: str) -> list[str]:
    """Return nested git repositories that intersect *subdir*."""
    subdir_parts = tuple(PurePosixPath(subdir).parts)
    blocked: list[str] = []
    for repo in nested_repos:
        repo_parts = tuple(PurePosixPath(repo).parts)
        if (
            repo_parts[:len(subdir_parts)] == subdir_parts
            or subdir_parts[:len(repo_parts)] == repo_parts
        ):
            blocked.append(repo)
    return blocked


def escape_git_glob(path_posix: str) -> str:
    """Escape git pathspec glob metacharacters so a literal directory prefix stays literal."""
    return re.sub(r"([*?\[\]\\])", r"\\\1", path_posix)


def _safe_subfolder_git_spec(subdir: str, rel_posix: str, has_glob: bool) -> str:
    """Build a git pathspec for *rel_posix* inside *subdir* that cannot interpret a
    subfolder name starting with ``:`` (e.g. ``:!x``, ``:^x``, ``:(exclude)x``) as pathspec magic."""
    if has_glob:
        return f":(glob){escape_git_glob(subdir)}/{rel_posix}"
    return f":(literal){PurePosixPath(subdir, rel_posix).as_posix()}"


def resolve_subfolder_file_path(
    file_path: str,
    raw_dir: str,
    abs_dir: str,
    subdir: str,
    validate_fn: Callable[[str, str], Optional[str]],
    commit_has_path: Callable[[str], bool],
) -> tuple[Optional[str], Optional[str], Optional[str]]:
    """Rebase a file-scoped restore path from a subfolder onto the project root.

    Returns ``(plain_rel_path, git_pathspec, error)``. Rejects absolute paths,
    traversal outside *raw_dir* or *abs_dir*, and git pathspec magic (``:...``).
    Accepts both subfolder-relative paths (``memo.txt`` → ``sub/memo.txt``) and
    project-relative paths copy-pasted from ``/rollback diff`` when they stay
    inside *subdir* (``sub/memo.txt``).
    """
    req_posix = file_path.replace("\\", "/")
    if req_posix.lstrip().startswith(":") and not path_in_subdir(req_posix, subdir):
        return (
            None,
            None,
            f"Git pathspec magic is not supported for subfolder file restores: {file_path!r}",
        )

    raw_err = validate_fn(file_path, raw_dir)
    if raw_err:
        return None, None, raw_err

    rebased_plain = PurePosixPath(subdir, req_posix).as_posix()

    if path_in_subdir(req_posix, subdir) and not commit_has_path(rebased_plain) and commit_has_path(req_posix):
        root_err = validate_fn(req_posix, abs_dir)
        if root_err:
            return None, None, root_err
        tail = req_posix[len(subdir) + 1:] if len(req_posix) > len(subdir) else ""
        if not tail:
            return req_posix, f":(literal){req_posix}", None
        has_glob = any(ch in tail for ch in "*?[")
        return req_posix, _safe_subfolder_git_spec(subdir, tail, has_glob), None

    root_err = validate_fn(rebased_plain, abs_dir)
    if root_err:
        return None, None, root_err

    has_glob = any(ch in req_posix for ch in "*?[")
    return rebased_plain, _safe_subfolder_git_spec(subdir, req_posix, has_glob), None


def ensure_terminal_checkpoint(mgr: Any, cwd: str, command: str) -> None:
    """Snapshot the owning project root before a destructive terminal command, falling back to
    *cwd* when the root was refused as oversized or too broad (not when already checkpointed)."""
    from agent.checkpoints.manager import CheckpointManager

    reason = f"before terminal: {command[:60]}"
    target = mgr.get_working_dir_for_path(cwd)
    if not mgr.ensure_checkpoint(target, reason):
        if (
            target != cwd
            and isinstance(mgr, CheckpointManager)
            and target in mgr._fallback_eligible_dirs
        ):
            mgr.ensure_checkpoint(cwd, reason)


def check_nested_repos_for_restore(
    nested_repos: list[str],
    store: Path,
    abs_dir: str,
    commit_hash: str,
    file_path: Optional[str],
    plain_file_path: Optional[str],
    git_target: str,
    subdir: Optional[str],
    run_git: Callable[..., tuple[bool, str, str]],
    store_paths: list[str],
) -> tuple[Optional[list[str]], Optional[dict[str, Any]]]:
    """Inspect *nested_repos* intersecting a restore scope.

    Returns ``(selected_paths, error_response)``; when *error_response* is set, abort restore.
    """
    if not nested_repos:
        return None, None
    selected_paths: Optional[list[str]] = None
    blocked_repos = scoped_nested_repos(nested_repos, subdir) if (not file_path and subdir) else nested_repos
    if plain_file_path:
        root_path = Path(abs_dir)
        requested_path = Path(os.path.normpath(root_path / plain_file_path))
        try:
            requested_rel = requested_path.relative_to(root_path)
        except ValueError:
            requested_rel = Path(plain_file_path)
        blocked_repos = scoped_nested_repos(nested_repos, PurePosixPath(*requested_rel.parts).as_posix())
        if not blocked_repos:
            with tempfile.TemporaryDirectory(prefix="restore-inspect-", dir=store) as scratch:
                inspect_index = Path(scratch) / "index"
                ok, _, err = run_git(
                    ["read-tree", commit_hash], store, abs_dir, index_file=inspect_index,
                )
                if ok:
                    ok, selected, err = run_git(
                        ["ls-files", "--stage", "--error-unmatch", "-z", "--", git_target],
                        store, abs_dir, index_file=inspect_index,
                    )
                if not ok:
                    return None, {"success": False, "error": f"Could not inspect restore selection: {err}"}
            blocked_repos = [
                record.split("\t", 1)[1]
                for record in selected.split("\x00")
                if record.startswith("160000 ") and "\t" in record
            ]
            selected_paths = [
                path for record in selected.split("\x00") if "\t" in record
                for path in [record.split("\t", 1)[1]]
                if not any(path == sp or path.startswith(sp + "/") for sp in store_paths)
            ]
            if not selected_paths:
                return None, {
                    "success": False,
                    "error": f"Restore selection matched no files in checkpoint: {file_path}",
                }
    if blocked_repos:
        paths = ", ".join(blocked_repos)
        return None, {
            "success": False,
            "error": (
                "Checkpoint contains nested git repositories that were not captured "
                f"({paths}); rollback was not performed"
            ),
            "nested_repositories": blocked_repos,
        }
    return selected_paths, None

