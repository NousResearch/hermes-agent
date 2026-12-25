"""Project-root resolution and subfolder scoping for checkpoints (#175964).

File tools snapshot under the nearest registered checkpoint root or project
marker (``.git``, ``pyproject.toml``, ``package.json``, …), while destructive
terminal commands snapshot the caller's ``cwd`` directly. When a chat's working
directory is a subfolder of a project, readers (``/rollback``, ``/rollback diff``,
``/diff session``, ``/undo``) resolve across both the subfolder's own store (if
any) and the ancestor project store, and scope ancestor-store diffs, restores,
and undo hints to that subfolder so files outside it are never touched.
"""
from __future__ import annotations

import os
import re
import tempfile
from pathlib import Path, PurePosixPath
from typing import Any, Callable, Iterable, Optional

PROJECT_MARKERS: frozenset[str] = frozenset({
    ".git", "pyproject.toml", "package.json", "Cargo.toml",
    "go.mod", "Makefile", "pom.xml", ".hg", "Gemfile",
})


def _find_marker_root(candidate: Path) -> Optional[Path]:
    """Walk up from *candidate* below ``Path.home()`` to the nearest project marker."""
    home = Path.home().resolve()
    broad = {home, *home.parents}
    check = candidate
    while check != check.parent and check not in broad:
        if any((check / marker).exists() for marker in PROJECT_MARKERS):
            return check
        check = check.parent
    return None


def resolve_candidate_dir(candidate: Path, registered_roots: list[Path]) -> Path:
    """Resolve directory *candidate* to its owning checkpoint root: nearest registered
    root first, then nearest project marker below ``Path.home()``, else *candidate*."""
    owners = [root for root in registered_roots if candidate.is_relative_to(root)]
    if owners:
        return max(owners, key=lambda root: len(root.parts))
    marker_root = _find_marker_root(candidate)
    return marker_root if marker_root is not None else candidate


def resolve_checkpoint_scopes(
    working_dir: str,
    store: Path,
    normalize: Callable[[str], Path],
    list_projects: Callable[[Path], list[dict]],
) -> list[tuple[str, Optional[str]]]:
    """Return ordered unique ``(checkpoint_root, subdir_posix)`` scopes for *working_dir*.

    Nearest registered owner comes first (so a subfolder with its own direct store
    from a destructive terminal command is inspected first), followed by any ancestor
    registered owner and the nearest project-marker root below ``Path.home()``.
    Treats *working_dir* directly as a directory so a nonexistent path never steps up
    to its parent.
    """
    raw = normalize(working_dir)
    roots = [normalize(meta["workdir"]) for meta in list_projects(store) if meta.get("workdir")]
    owners = sorted(
        (root for root in roots if raw.is_relative_to(root)),
        key=lambda root: len(root.parts),
        reverse=True,
    )
    ordered_roots: list[Path] = []
    seen: set[Path] = set()
    for root in owners:
        if root not in seen:
            seen.add(root)
            ordered_roots.append(root)
    marker_root = _find_marker_root(raw)
    if marker_root is not None and marker_root not in seen:
        seen.add(marker_root)
        ordered_roots.append(marker_root)
    if not ordered_roots:
        ordered_roots.append(raw)
    return [
        (str(root), raw.relative_to(root).as_posix() if raw != root and raw.is_relative_to(root) else None)
        for root in ordered_roots
    ]


def resolve_checkpoint_scope(
    working_dir: str,
    store: Path,
    normalize: Callable[[str], Path],
    list_projects: Callable[[Path], list[dict]],
) -> tuple[str, Optional[str]]:
    """Return the primary ``(checkpoint_root, subdir_posix)`` scope for *working_dir*."""
    return resolve_checkpoint_scopes(working_dir, store, normalize, list_projects)[0]


def resolve_scope_for_commit(
    scopes: list[tuple[str, Optional[str]]],
    commit_hash: str,
    store: Path,
    ref_name_for_dir: Callable[[str], str],
    run_git: Callable[..., tuple[bool, str, str]],
) -> tuple[Optional[tuple[str, Optional[str]]], Optional[dict[str, Any]]]:
    """Verify *commit_hash* exists and pick its owning ``(checkpoint_root, subdir_posix)`` scope.

    When multiple scopes exist (e.g. a subfolder store plus an ancestor project store) and no
    owning scope's ref contains *commit_hash* (for example after pruning), returns an error
    dict instead of falling back to ``scopes[0]`` and checking out a parent tree into the
    subfolder worktree.
    """
    primary_dir = scopes[0][0]
    ok, _, err = run_git(["cat-file", "-t", commit_hash], store, primary_dir)
    if not ok:
        return None, {
            "success": False,
            "error": f"Checkpoint '{commit_hash}' not found",
            "debug": err or None,
        }
    if len(scopes) <= 1:
        return scopes[0], None
    for root_dir, subdir in scopes:
        ok_anc, _, _ = run_git(
            ["merge-base", "--is-ancestor", commit_hash, ref_name_for_dir(root_dir)],
            store, root_dir, allowed_returncodes={1, 128},
        )
        if ok_anc:
            return (root_dir, subdir), None
    return None, {
        "success": False,
        "error": (
            f"Checkpoint '{commit_hash[:8]}' is no longer in this folder's "
            "checkpoint list; run /rollback again to see current checkpoints"
        ),
    }


def commit_has_path(
    store: Path,
    abs_dir: str,
    commit_hash: str,
    path_posix: str,
    run_git: Callable[..., tuple[bool, str, str]],
) -> bool:
    """True when *commit_hash* contains at least one tree entry at or under *path_posix*."""
    ok, out, _ = run_git(
        ["ls-tree", "-r", "--name-only", commit_hash, "--", f":(literal){path_posix}"],
        store, abs_dir, allowed_returncodes={128},
    )
    return ok and bool(out.strip())


def check_subfolder_full_restore(
    store: Path,
    abs_dir: str,
    commit_hash: str,
    subdir: str,
    index_file: Path,
    ref_name: str,
    stage_all_args: list[str],
    store_excludes: list[str],
    timeout: int,
    run_git: Callable[..., tuple[bool, str, str]],
) -> Optional[dict[str, Any]]:
    """Validate that a full subfolder checkout has tracked files in *commit_hash* and
    actual changes on disk inside *subdir*, returning an error dict if not."""
    if not commit_has_path(store, abs_dir, commit_hash, subdir, run_git):
        return {
            "success": False,
            "error": f"No files under '{subdir}' existed in checkpoint '{commit_hash[:8]}'",
        }
    stage_ok, _, _ = run_git(stage_all_args, store, abs_dir, timeout=timeout, index_file=index_file)
    if not stage_ok:
        run_git(["read-tree", ref_name], store, abs_dir, index_file=index_file, allowed_returncodes={128})
        return None
    pathspecs = scoped_diff_pathspecs(store_excludes, subdir)
    ok, names_out, _ = run_git(
        ["diff", "--name-only", "-z", commit_hash, "--cached", *pathspecs],
        store, abs_dir, index_file=index_file,
    )
    run_git(["read-tree", ref_name], store, abs_dir, index_file=index_file, allowed_returncodes={128})
    if not ok:
        return None
    if not names_out.strip("\x00\n"):
        return {
            "success": False,
            "error": (
                f"Nothing to restore inside '{subdir}' "
                f"(no changes under this subfolder since checkpoint {commit_hash[:8]})"
            ),
        }
    return None


def _entry_ts(entry: dict) -> float:
    raw = entry.get("ts")
    if isinstance(raw, bool) or raw is None:
        return 0.0
    try:
        return float(raw)
    except (TypeError, ValueError):
        return 0.0


def merge_scope_ledgers(
    store: Path,
    ledger_keys: Iterable[str],
    load_ledger: Callable[[Path, str], dict],
) -> dict:
    """Merge agent-write ledgers across scopes, keeping the newest entry per file path."""
    merged: dict = {}
    seen: set[str] = set()
    for key in ledger_keys:
        if key in seen:
            continue
        seen.add(key)
        for path_str, entry in load_ledger(store, key).items():
            if not isinstance(entry, dict):
                continue
            prev = merged.get(path_str)
            if prev is None or _entry_ts(entry) >= _entry_ts(prev):
                merged[path_str] = entry
    return merged


def subfolder_noop_error(
    subdir: str, commit_hash: str, skipped_user_edits: list[str],
) -> dict[str, Any]:
    """Return a ``success=False`` payload when safe restore has nothing to revert under *subdir*."""
    if skipped_user_edits:
        return {
            "success": False,
            "error": (
                f"Nothing to restore inside '{subdir}' "
                f"(only user-edited files changed under this subfolder: "
                f"{', '.join(skipped_user_edits[:5])})"
            ),
            "skipped_user_edits": skipped_user_edits,
        }
    return {
        "success": False,
        "error": (
            f"Nothing to restore inside '{subdir}' "
            f"(no changes under this subfolder since checkpoint {commit_hash[:8]})"
        ),
    }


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


def _safe_subfolder_glob_spec(subdir: str, rel_posix: str) -> str:
    """Build a default-glob git pathspec confined to *subdir* that keeps ``*`` crossing ``/``
    (matching project-root behavior) while preventing a leading ``:`` in *subdir* (e.g. ``:!x``)
    from being parsed as git pathspec magic."""
    return f"./{escape_git_glob(subdir)}/{rel_posix}"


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
    Accepts subfolder-relative literal paths (``memo.txt``, ``a[1].txt``),
    project-relative paths copy-pasted from ``/rollback diff`` inside *subdir*
    (``sub/memo.txt``), and globs confined to *subdir* (``*.txt``).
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

    # Exact literal entry in the commit under subdir (including literal brackets like a[1].txt)
    # takes precedence over glob interpretation so a[1].txt never overwrites a1.txt.
    if commit_has_path(rebased_plain):
        root_err = validate_fn(rebased_plain, abs_dir)
        if root_err:
            return None, None, root_err
        return rebased_plain, f":(literal){rebased_plain}", None

    # Copy-pasted diff path (e.g. "sub/memo.txt" from inside "sub/").
    if path_in_subdir(req_posix, subdir) and commit_has_path(req_posix):
        root_err = validate_fn(req_posix, abs_dir)
        if root_err:
            return None, None, root_err
        return req_posix, f":(literal){req_posix}", None

    root_err = validate_fn(rebased_plain, abs_dir)
    if root_err:
        return None, None, root_err

    if any(ch in req_posix for ch in "*?["):
        return rebased_plain, _safe_subfolder_glob_spec(subdir, req_posix), None
    return rebased_plain, f":(literal){rebased_plain}", None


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
