"""Backend git operations for the desktop coding rail + review pane.

Mirrors the desktop's Electron-local git ops over the dashboard's authenticated
REST surface so a *remote* gateway acts on the right filesystem. Shells out to
system ``git`` (and ``gh`` for PRs). Reads degrade to ``None``/empty on a
non-repo; mutations raise so the renderer can toast. ``cwd`` is already hardened.
"""

from __future__ import annotations

import itertools
import json
import os
import re
import shutil
import subprocess
import time
from collections.abc import Callable
from pathlib import Path

from hermes_cli._subprocess_compat import (
    FILTER_DISCOVERY_FAILED,
    UPLOAD_PACK_ARGS,
    _git_argv0_unusable,
    harden_git_argv,
    noninteractive_git_env,
    workspace_git,
)

_GIT_TIMEOUT = 30
_GH_TIMEOUT = 30
# How much of a failed gh command's stderr rides into the surfaced error. A
# toast can carry the informative tail; the full traceback helps nobody (#87731).
_GH_ERR_TAIL_CHARS = 400
_UNTRACKED_LINE_MAX_BYTES = 1024 * 1024
_UNTRACKED_SCAN_CAP = 500
_COMMIT_CONTEXT_DIFF_MAX_CHARS = 120_000
_COMMIT_CONTEXT_UNTRACKED_MAX = 80
_TRUNK_BRANCHES = ("main", "master")


def _run(argv: list[str], cwd: str, timeout: int, env: dict) -> subprocess.CompletedProcess | None:
    """Non-interactive subprocess (stdin nulled, prompts disabled): a credential prompt from
    ``fetch``/``push`` could never be answered from a REST request, so fail fast and surface
    the real auth error in the toast. None when the process could not run at all, including a
    git that is missing or is macOS's uninstalled CLT stub (launching it opens Apple's dialog)."""
    if _git_argv0_unusable(argv, env, cwd=cwd):
        return None
    try:
        return subprocess.run(
            argv, cwd=cwd, capture_output=True, text=True, encoding='utf-8',
            errors='replace', timeout=timeout, stdin=subprocess.DEVNULL, env=env,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None


def _git_in(cwd: str, args: list[str], timeout: int, env: dict, git: str = "git") -> tuple[int, str, str]:
    proc = _run([git, *harden_git_argv(args)], cwd, timeout, env)
    if proc is None:
        return 1, "", "git invocation failed"
    return proc.returncode, proc.stdout, proc.stderr


def _git(cwd: str, args: list[str], *, timeout: int = _GIT_TIMEOUT) -> tuple[int, str, str]:
    """(returncode, stdout, stderr) of a READ-ONLY ``git`` call in ``cwd``; never raises on non-zero exit.

    Read-only calls (status, diff, log, rev-parse, ref listing, config reads) run under
    ``noninteractive_repo_git_env``: ``status``/``diff`` run the clean filter the repository names
    in ``.gitattributes`` on a stat-dirty file, and those commands are emptied. When the filters
    cannot be discovered git is not spawned and the result is ``(1, "", FILTER_DISCOVERY_FAILED)``.
    """
    guarded = workspace_git(cwd)
    if guarded is None:
        return 1, "", FILTER_DISCOVERY_FAILED
    return _git_in(cwd, args, timeout, guarded[1], guarded[0])


def _git_write(cwd: str, args: list[str], *, timeout: int = _GIT_TIMEOUT) -> tuple[int, str, str]:
    """``_git`` for a MUTATING call, and for the reads that decide one, under ``noninteractive_git_env``.

    Repository filters stay active: staging or checking out with an emptied clean/smudge filter
    would store or write unconverted content (encrypted files, large-file pointers).
    """
    # worktree_add matches git's stderr by an English phrase, so a translated git must answer in English.
    return _git_in(cwd, args, timeout, {**noninteractive_git_env(), "LANGUAGE": "C"})


_GitRunner = Callable[..., tuple[int, str, str]]


def _git_out(cwd: str, args: list[str], *, run: _GitRunner = _git) -> str:
    """stdout of a git command, or "" on any failure. ``run`` is ``_git`` (read) or ``_git_write``."""
    code, out, _ = run(cwd, args)
    return out if code == 0 else ""


def _git_line(cwd: str, args: list[str], *, run: _GitRunner = _git) -> str:
    """Stripped stdout of a single-value git query ("" on failure)."""
    return _git_out(cwd, args, run=run).strip()


def _git_ok(cwd: str, args: list[str]) -> str:
    """Run a git command, raising RuntimeError with stderr on failure and returning stdout."""
    code, out, err = _git_write(cwd, args)
    if code != 0:
        raise RuntimeError(err.strip() or f"git {' '.join(args)} failed")
    return out


def _is_dir(cwd: str) -> bool:
    try:
        return Path(cwd).is_dir()
    except OSError:
        return False


def _status_z(cwd: str, *extra: str, run: _GitRunner = _git) -> tuple[int, str]:
    """(returncode, raw) of ``git status --porcelain=v2 -z``. A repo's ``status.showUntrackedFiles=no``
    is overruled: it would hide new files that Revert all deletes and Commit takes. An explicit
    ``all`` is kept, so each new file stays a row of its own to stage or revert."""
    untracked = "all" if _git_line(cwd, ["config", "status.showUntrackedFiles"], run=run) == "all" else "normal"
    code, raw, _ = run(cwd, ["status", "--porcelain=v2", f"--untracked-files={untracked}", *extra, "-z"])
    return code, raw


def _origin_head(cwd: str, *, run: _GitRunner = _git) -> str:
    """Short name of origin's default branch (``main``), or "" without a remote."""
    return _git_line(cwd, ["symbolic-ref", "--quiet", "--short", "refs/remotes/origin/HEAD"], run=run)


def _origin_head_abbrev(cwd: str) -> str:
    return _git_line(cwd, ["rev-parse", "--abbrev-ref", "origin/HEAD"])


def _ref_exists(cwd: str, ref: str, *, run: _GitRunner = _git) -> bool:
    return run(cwd, ["rev-parse", "--verify", "--quiet", ref])[0] == 0


# ── shared helpers ───────────────────────────────────────────────────────────


def resolve_rename_path(raw: str) -> str:
    """``old => new`` (and ``dir/{old => new}/f``) → the NEW path, so a row addresses the real file."""
    path = str(raw or "").strip()
    if " => " not in path:
        return path
    head, _, tail = path.partition("{")
    if tail and "}" in tail:
        inner, _, suffix = tail.partition("}")
        _, _, to = inner.partition(" => ")
        return f"{head}{to}{suffix}".replace("//", "/")
    return path.split(" => ")[-1].strip()


def _numstat(cwd: str, args: list[str]) -> dict[str, tuple[int, int]]:
    """``git diff --numstat`` → {path: (added, removed)}; binary files (``-``) → 0.

    ``diff`` rewrites ``.git/index`` under ``index.lock`` whenever a file is stat-dirty and ignores
    ``GIT_OPTIONAL_LOCKS``, so the polled coding rail made a concurrent ``git add`` fail.
    ``diff.autoRefreshIndex=false`` skips that write; numstat compares content, so a stat-only file
    still yields no row (``--name-only`` would list it, which is why only this call opts out).
    """
    counts: dict[str, tuple[int, int]] = {}
    for line in _git_out(cwd, ["-c", "diff.autoRefreshIndex=false", "diff", "--numstat", *args]).splitlines():
        parts = line.split("\t")
        if len(parts) >= 3:
            added, removed = (0 if p == "-" else int(p or 0) for p in parts[:2])
            counts[resolve_rename_path(parts[2])] = (added, removed)
    return counts


def _untracked_insertions(cwd: str, rel: str) -> int:
    """Line count of an untracked file (+N for new files in the review tree). Binary/oversized → 0."""
    try:
        target = Path(cwd) / rel
        if not os.path.isfile(target) or target.stat().st_size > _UNTRACKED_LINE_MAX_BYTES:
            return 0
        data = target.read_bytes()
        if b"\0" in data:
            return 0
        lines = data.count(b"\n")
        return lines + 1 if data and not data.endswith(b"\n") else lines
    except OSError:
        return 0


def _revision_arg(ref: str) -> str:
    """A caller-supplied revision; one starting with ``-`` would be read as a git option."""
    if ref.startswith("-"):
        raise RuntimeError(f"Invalid revision: {ref}")
    return ref


def _branch_base(cwd: str) -> str | None:
    """Merge-base with the remote default branch for "all branch changes"."""
    head = _origin_head_abbrev(cwd)
    candidates = ([head] if head else []) + ["origin/main", "origin/master", "main", "master"]
    return next((b for b in (_git_line(cwd, ["merge-base", "HEAD", ref]) for ref in candidates) if b), None)


def _default_branch_name(cwd: str) -> str | None:
    """The repo's trunk name ("main"/"master"/…), preferring origin/HEAD."""
    head = _origin_head_abbrev(cwd)
    if head and head != "origin/HEAD":
        return head.split("/", 1)[-1]
    for ref in ("refs/heads/main", "refs/heads/master",
                "refs/remotes/origin/main", "refs/remotes/origin/master"):
        if _ref_exists(cwd, ref):
            return ref.split("/")[-1]
    return None


# ── porcelain v2 status parsing ──────────────────────────────────────────────


def _walk_entries(raw: str):
    """Yield (tag, xy, path) per changed file from porcelain-v2 ``-z`` output,
    skipping branch headers and rename/copy origin-path records."""
    records = iter(raw.split("\0"))
    for rec in records:
        tag = rec[0] if rec else ""
        if tag == "?":
            yield "?", "??", rec[2:]
        elif tag == "u":
            yield "u", rec.split(" ")[1], rec.split(" ", 10)[-1]
        elif tag in ("1", "2"):
            path = rec.split(" ", 8)[-1] if tag == "1" else rec.split(" ", 9)[-1]
            if tag == "2":
                next(records, None)  # rename/copy: the origin path is the next NUL record
            yield tag, rec.split(" ")[1], resolve_rename_path(path)


def _entry_staged(tag: str, xy: str) -> bool:
    """A tracked entry whose index (staged) code is set."""
    return tag in ("1", "2") and xy[0] not in (".", "?")


def _classify(tag: str, xy: str, path: str) -> dict:
    y = xy[1] if len(xy) > 1 else "."
    return {"path": path, "staged": _entry_staged(tag, xy),
            "unstaged": tag == "?" or (tag in ("1", "2") and y not in (".", "?")),
            "untracked": tag == "?", "conflicted": tag == "u"}


def _status_letter(tag: str, xy: str) -> str:
    if tag in ("?", "u"):
        return tag.upper()
    code = xy[0] if xy[0] != "." else (xy[1] if len(xy) > 1 else ".")
    return (code if code != "." else "M").upper()


# ── coding rail ──────────────────────────────────────────────────────────────


def repo_status(cwd: str) -> dict | None:
    """Compact working-tree status for the coding rail. None on a non-repo."""
    if not _is_dir(cwd):
        return None
    code, raw = _status_z(cwd, "--branch")
    if code != 0:
        return None

    branch: str | None = None
    detached = False
    ahead = behind = 0
    for rec in raw.split("\0"):
        if rec.startswith("# branch.head "):
            head = rec[len("# branch.head ") :]
            detached = head == "(detached)"
            branch = None if detached else head
        elif rec.startswith("# branch.ab "):
            for tok in rec.split()[2:]:
                if tok.startswith("+"):
                    ahead = int(tok[1:] or 0)
                elif tok.startswith("-"):
                    behind = int(tok[1:] or 0)

    files = [_classify(tag, xy, path) for tag, xy, path in _walk_entries(raw)]
    # +/- vs HEAD, then fold in untracked insertions (`git diff HEAD` ignores them, so a
    # new-file-only turn would read +0); bounded scan.
    counts = _numstat(cwd, ["HEAD"]).values()
    added = sum(a for a, _ in counts)
    added += sum(_untracked_insertions(cwd, f["path"]) for f in files[:_UNTRACKED_SCAN_CAP] if f["untracked"])
    return {
        "branch": branch, "defaultBranch": _default_branch_name(cwd), "detached": detached,
        "ahead": ahead, "behind": behind,
        **{flag: sum(f[flag] for f in files) for flag in ("staged", "unstaged", "untracked", "conflicted")},
        "changed": len(files), "added": added, "removed": sum(r for _, r in counts), "files": files[:200],
    }


# ── review pane ──────────────────────────────────────────────────────────────


def _review_result(cwd: str, files: list[dict], base: str | None) -> dict:
    """Sorted rows; untracked rows with no counts get their insertion count filled in."""
    files.sort(key=lambda f: f["path"])
    for file in files:
        if file["status"] == "?" and file["added"] == 0 and file["removed"] == 0:
            file["added"] = _untracked_insertions(cwd, file["path"])
    return {"files": files, "base": base}


def review_list(cwd: str, scope: str, base_ref: str | None) -> dict:
    """Changed files for a scope. Mirrors the Electron reviewList shapes."""
    if not _is_dir(cwd):
        return {"files": [], "base": None}
    if scope in ("branch", "lastTurn"):
        base = _branch_base(cwd) if scope == "branch" else base_ref
        if not base:
            return {"files": [], "base": None}
        rng = f"{base}...HEAD" if scope == "branch" else _revision_arg(base)
        files = [
            {"path": path, "added": a, "removed": r, "status": "M", "staged": False}
            for path, (a, r) in _numstat(cwd, ["--end-of-options", rng, "--"]).items()
        ]
        if scope == "lastTurn":
            seen = {f["path"] for f in files}
            files += [
                {"path": path, "added": 0, "removed": 0, "status": "?", "staged": False}
                for tag, _xy, path in _walk_entries(_status_z(cwd)[1])
                if tag == "?" and path not in seen
            ]
        return _review_result(cwd, files, base)

    code, raw = _status_z(cwd)
    if code != 0:
        return {"files": [], "base": None}
    staged = _numstat(cwd, ["--cached"])
    unstaged = _numstat(cwd, [])
    files = []
    for tag, xy, path in _walk_entries(raw):
        sa, sr = staged.get(path, (0, 0))
        ua, ur = unstaged.get(path, (0, 0))
        files.append({"path": path, "added": sa + ua, "removed": sr + ur,
                      "status": _status_letter(tag, xy), "staged": _entry_staged(tag, xy),
                      "unstaged": _classify(tag, xy, path)["unstaged"]})
    return _review_result(cwd, files, None)


def _all_add_diff(cwd: str, file_path: str) -> str:
    """Synthesized all-add diff for an untracked file (``--no-index`` exits non-zero by design)."""
    if not (Path(cwd) / file_path).is_file():
        return ""
    return _git(cwd, ["diff", "--no-index", "--", os.devnull, file_path])[1]


def _single_file_diff(cwd: str, args: list[str], file_path: str) -> str:
    """Literal Git pathspecs still expand directories, including deleted ones."""
    literal = f":(literal){file_path}"
    names = _git_out(cwd, ["diff", "--no-renames", "--name-only", "-z", *args, "--", literal])
    if not names:
        return ""
    root = Path(_git_line(cwd, ["rev-parse", "--show-toplevel"]))
    target = (Path(cwd) / file_path).resolve()
    if any((root / name).resolve() != target for name in names.split("\0") if name):
        raise RuntimeError("Expected a single file, not a directory")
    return _git_out(cwd, ["diff", "--no-renames", *args, "--", literal])


def review_diff(cwd: str, file_path: str, scope: str, base_ref: str | None, staged: bool) -> str:
    if not _is_dir(cwd):
        return ""
    if scope == "branch":
        base = _branch_base(cwd)
        return _single_file_diff(cwd, ["--end-of-options", f"{base}...HEAD"], file_path) if base else ""
    if scope == "lastTurn":
        return _single_file_diff(cwd, ["--end-of-options", _revision_arg(base_ref)], file_path) if base_ref else ""
    if staged:
        return _single_file_diff(cwd, ["--cached"], file_path)
    worktree = _single_file_diff(cwd, [], file_path)
    return worktree if worktree.strip() else _all_add_diff(cwd, file_path)


def file_diff_vs_head(cwd: str, file_path: str) -> str:
    """Working-tree-vs-HEAD diff for one file (the preview's diff view). Unlike
    review_diff, never all-adds a clean tracked file; only a genuinely untracked one."""
    if not _is_dir(cwd):
        return ""
    literal = f":(literal){file_path}"
    head = _single_file_diff(cwd, ["HEAD"], file_path)
    if head.strip():
        return head
    status = _git_out(cwd, ["status", "--porcelain", "--", literal])
    return _all_add_diff(cwd, file_path) if status.strip().startswith("??") else ""


def review_stage(cwd: str, file_path: str | None) -> dict:
    _git_ok(cwd, ["add", "--", f":(literal){file_path}"] if file_path else ["add", "-A"])
    return {"ok": True}


def review_unstage(cwd: str, file_path: str | None) -> dict:
    _git_ok(cwd, ["reset", "-q", "HEAD", *(["--", f":(literal){file_path}"] if file_path else [])])
    return {"ok": True}


_GIT_IN_PROGRESS_MARKERS = (
    "MERGE_HEAD",
    "CHERRY_PICK_HEAD",
    "REVERT_HEAD",
    "rebase-merge",
    "rebase-apply",
    "sequencer",
)
_CLEAN_BATCH_MAX_CHARS = 8_000


def _batch_pathspecs(pathspecs: list[str], max_chars: int = _CLEAN_BATCH_MAX_CHARS) -> list[list[str]]:
    batches: list[list[str]] = []
    current: list[str] = []
    chars = 0
    for spec in pathspecs:
        if current and chars + len(spec) + 1 > max_chars:
            batches.append(current)
            current = []
            chars = 0
        current.append(spec)
        chars += len(spec) + 1
    if current:
        batches.append(current)
    return batches


def _assert_no_git_operation_in_progress(cwd: str) -> None:
    for marker in _GIT_IN_PROGRESS_MARKERS:
        raw = _git_ok(cwd, ["rev-parse", "--git-path", marker]).strip()
        if not raw:
            continue
        p = Path(raw)
        full = p if p.is_absolute() else (Path(cwd) / p)
        if full.exists():
            raise RuntimeError("Cannot revert all changes while a git merge, rebase, cherry-pick, or revert is in progress")


def _parse_diff_cached_renames(raw: str) -> list[tuple[str, str]]:
    records = raw.split("\0")
    pairs: list[tuple[str, str]] = []
    idx = 0
    while idx < len(records):
        status = records[idx]
        idx += 1
        if not status:
            continue
        if status.startswith(("R", "C")):
            src = records[idx] if idx < len(records) else ""
            dest = records[idx + 1] if idx + 1 < len(records) else ""
            idx += 2
            if status.startswith("R") and src and dest:
                pairs.append((dest, src))
        else:
            idx += 1
    return pairs


def _resolve_staged_rename_sources_for_revert(
    cwd: str, file_path: str | None, staged_before: set[str]
) -> list[str]:
    # Index-only diff avoids running unrelated working-tree clean filters.
    code, raw, _ = _git_write(cwd, ["diff", "--cached", "--no-relative", "--name-status", "-M", "-z"])
    if code != 0:
        return []
    return [
        src
        for dest, src in _parse_diff_cached_renames(raw)
        if (dest == file_path if file_path else dest in staged_before)
    ]


def _assert_rename_sources_unobstructed(top: Path, sources: list[str], selected: set[str]) -> None:
    for src in sources:
        for parent in reversed(Path(src).parents):
            if parent.as_posix() in selected:
                break  # The staged destination itself will be removed.
            entry = top / parent
            if entry.is_symlink() or (entry.exists() and not entry.is_dir()):
                raise RuntimeError(f"A file prevents restoring {src}")


def _entry_exists_on_disk(path: Path) -> bool:
    try:
        os.lstat(path)
        return True
    except FileNotFoundError:
        return False


def review_revert(cwd: str, file_path: str | None) -> dict:
    """Discard changes back to the committed state (restore tracked, remove untracked)."""
    if _git_argv0_unusable(["git"], cwd=cwd):
        raise RuntimeError("git is not available")
    if not file_path:
        _assert_no_git_operation_in_progress(cwd)
    # Literal + top: Review rows carry repo-root paths, and ``a[1].txt`` must stay literal.
    target = ["--", f":(top,literal){file_path}" if file_path else "."]
    staged_before = [p for p in _git_ok(cwd, ["ls-files", "--full-name", "-z", *target]).split("\0") if p]
    rename_sources = _resolve_staged_rename_sources_for_revert(cwd, file_path, set(staged_before))
    top = Path(_git_ok(cwd, ["rev-parse", "--show-toplevel"]).rstrip("\r\n") or cwd) if (rename_sources or staged_before) else Path(cwd)
    if rename_sources:
        _assert_rename_sources_unobstructed(top, rename_sources, set(staged_before))
    # Unstage first: ``checkout`` cannot restore a staged new file (it is not in HEAD)
    # and ``clean`` skips whatever the index holds, so reverting one did nothing. A
    # repository without commits just ends with an empty index.
    _git_ok(cwd, ["reset", "-q", *target])
    # Only paths the index now holds (i.e. HEAD has) can be restored; a new file is
    # left for ``clean`` to remove. Every failure raises so the pane can toast.
    tracked_after = [p for p in _git_ok(cwd, ["ls-files", "--full-name", "-z", *target]).split("\0") if p]
    if tracked_after:
        _git_ok(cwd, ["checkout", "HEAD", *target])
    _git_ok(cwd, ["clean", "-fd", *target])
    # A force-added (`git add -f`) staged new file matches `.gitignore`, so plain
    # `clean -fd` leaves it on disk after reset. Remove only those exact staged
    # additions in bounded batches without touching unrelated ignored files.
    tracked_set = set(tracked_after)
    # Only pass remaining non-directory files/symlinks to ``clean -fdx`` so a
    # replacement directory at a previously staged file path never loses ignored
    # children inside it.
    staged_additions = [
        f":(top,literal){p}"
        for p in staged_before
        if p not in tracked_set and ((top / p).is_symlink() or (top / p).is_file())
    ]
    for batch in _batch_pathspecs(staged_additions):
        _git_ok(cwd, ["clean", "-fdx", "--", *batch])
    # Restore the source end of any staged rename pair so reverting the renamed
    # destination never leaves the original staged as deleted. Checking existence
    # AFTER `clean` removed the destination handles case-only renames on both
    # case-insensitive and case-sensitive filesystems, plus recreated files,
    # hardlinks, and symlinks: any distinct entry still on disk is preserved.
    for src in rename_sources:
        src_spec = f":(top,literal){src}"
        _git_ok(cwd, ["reset", "-q", "HEAD", "--", src_spec])
        if not _entry_exists_on_disk(top / src):
            _git_ok(cwd, ["checkout", "HEAD", "--", src_spec])
    return {"ok": True}


_HUNK_APPLY_FLAGS = {"revert": ["-R"], "stage": ["--cached"], "unstage": ["--cached", "-R"]}
STALE_HUNK_ERROR = "This change no longer matches the file. Refresh the review and try again."
FILTERED_FILE_ERROR = "Git converts this file when it is stored. Stage or revert the whole file instead."


def _plain_newlines(text: str) -> str:
    """*text* as the displayed diff carries it: ``_git`` reads with universal newlines."""
    return text.replace("\r\n", "\n").replace("\r", "\n")


def _single_hunk_patch(diff: str, hunk: str) -> str | None:
    """The patch for ONE ``@@`` hunk of *diff*, or None when *hunk* is not one of its hunks verbatim.
    Mirrors ``apps/shared/src/diff-hunks.ts::singleHunkPatch``."""
    header: list[str] = []
    hunks: list[list[str]] = []
    for line in diff.removesuffix("\n").split("\n"):
        if line.startswith("@@"):
            hunks.append([])
        (hunks[-1] if hunks else header).append(line)
    chosen = next((h for h in ("\n".join(h) + "\n" for h in hunks) if _plain_newlines(h) == hunk + "\n"), None)
    if chosen is None or not any(line.startswith("+++ ") for line in header):
        return None
    # A permission change beside the edit is not part of the chosen block.
    return "\n".join(line for line in header if not line.startswith(("old mode ", "new mode "))) + "\n" + chosen


def review_hunk(cwd: str, file_path: str, hunk: str, action: str) -> dict:
    """Stage, unstage or revert one change (hunk) of *file_path*. The patch is rebuilt from a fresh
    diff, so a hunk the file no longer holds verbatim is refused rather than applied blind."""
    flags = _HUNK_APPLY_FLAGS.get(action)
    if not flags or not file_path or not hunk:
        raise RuntimeError("Invalid hunk request")
    # A clean filter (Git LFS, encryption) stores something other than the shown text, and a patch to the index skips it.
    attr = _git_ok(cwd, ["check-attr", "-z", "filter", "--", file_path]).split("\0")
    if len(attr) > 2 and attr[2] not in ("unspecified", "unset"):
        raise RuntimeError(FILTERED_FILE_ERROR)
    git_dir = Path(_git_line(cwd, ["rev-parse", "--absolute-git-dir"]))
    patch_path = git_dir / f"hermes-review-hunk-{os.getpid()}-{time.monotonic_ns()}.patch"
    cached = ["--cached"] if action == "unstage" else []
    try:
        # Through a file: read as text, git's output would lose the carriage returns the patch must match.
        code, _, err = _git(cwd, ["diff", "--no-color", "--src-prefix=a/", "--dst-prefix=b/", f"--output={patch_path}",
                                  *cached, "--", f":(literal){file_path}"])
        if code != 0:
            raise RuntimeError(err.strip() or "git diff failed")
        patch_text = _single_hunk_patch(patch_path.read_bytes().decode("utf-8", "surrogateescape"), hunk)
        if patch_text is None:
            raise RuntimeError(STALE_HUNK_ERROR)
        patch_path.write_bytes(patch_text.encode("utf-8", "surrogateescape"))
        _git_ok(cwd, ["apply", *flags, "--", str(patch_path)])
    finally:
        patch_path.unlink(missing_ok=True)
    return {"ok": True}


def repo_root(cwd: str) -> str | None:
    """Top of the work tree holding ``cwd`` (a linked worktree's own root), or None off a repo."""
    if not _is_dir(cwd):
        return None
    return _git_line(cwd, ["rev-parse", "--show-toplevel"]) or None


def review_rev_parse(cwd: str, ref: str | None) -> str | None:
    return _git_line(cwd, ["rev-parse", "--verify", "--end-of-options", _revision_arg(ref or "HEAD")]) or None


def _has_staged(raw: str) -> bool:
    return any(_entry_staged(tag, xy) for tag, xy, _ in _walk_entries(raw))


def _review_commit_env(cwd: str) -> dict[str, str]:
    """Carry Git's effective identity into an otherwise isolated commit.

    Only read-only ``git var`` queries see the original config files. Git resolves
    local/conditional config and author/committer environment precedence in *cwd*;
    status, staging and the commit itself retain all noninteractive isolation.
    """
    base = dict(os.environ)
    env = noninteractive_git_env(base)
    probe_env = dict(env)
    for key in ("GIT_CONFIG_GLOBAL", "GIT_CONFIG_SYSTEM", "GIT_CONFIG_NOSYSTEM"):
        if key in base:
            probe_env[key] = base[key]
        else:
            probe_env.pop(key, None)
    for role in ("AUTHOR", "COMMITTER"):
        proc = _run(["git", "var", f"GIT_{role}_IDENT"], cwd, 5, probe_env)
        if proc is None:
            raise RuntimeError("git identity lookup failed")
        if proc.returncode != 0:
            raise RuntimeError(proc.stderr.strip() or "git identity lookup failed")
        ident = re.fullmatch(r"(.*) <([^<>]*)> -?\d+ [+-]\d{4}", proc.stdout.strip())
        if ident is None:
            raise RuntimeError("git returned an invalid commit identity")
        env[f"GIT_{role}_NAME"], env[f"GIT_{role}_EMAIL"] = ident.groups()
    return env


def review_commit(cwd: str, message: str, push: bool) -> dict:
    """Commit the working tree; stage everything first when nothing is staged."""
    env = _review_commit_env(cwd)
    if not _has_staged(_status_z(cwd, run=_git_write)[1]):
        _git_ok(cwd, ["add", "-A"])
    proc = _run(
        ["git", *harden_git_argv(["commit", "-m", message])], cwd, _GIT_TIMEOUT, env
    )
    if proc is None or proc.returncode != 0:
        raise RuntimeError(
            (proc.stderr.strip() if proc is not None else "") or "git commit failed"
        )
    if push:
        _review_push(cwd)
    return {"ok": True}


def _review_push(cwd: str) -> None:
    if _git_line(cwd, ["rev-parse", "--abbrev-ref", "--symbolic-full-name", "@{u}"], run=_git_write):
        _git_ok(cwd, ["push"])
        return
    branch = _git_line(cwd, ["rev-parse", "--abbrev-ref", "HEAD"], run=_git_write)
    if branch and branch != "HEAD":
        _git_ok(cwd, ["push", "-u", "origin", branch])


def review_push(cwd: str) -> dict:
    if _git_argv0_unusable(["git"], cwd=cwd):
        raise RuntimeError("git is not available")
    _review_push(cwd)
    return {"ok": True}


def review_commit_context(cwd: str, path_allowed: Callable[[Path], bool] | None = None) -> dict:
    """Diff of what WILL commit + recent subjects, for drafting a commit message."""
    code, raw = _status_z(cwd) if _is_dir(cwd) else (1, "")
    if code != 0:
        return {"diff": "", "recent": ""}
    entries = list(_walk_entries(raw))
    args = ["diff", "--cached"] if _has_staged(raw) else ["diff", "HEAD"]
    if path_allowed is None:
        diff = _git_out(cwd, args)
    else:
        # Disable rename pairing so an allowed destination cannot include the
        # old contents of a credential path excluded from the diff.
        repo = _git_line(cwd, ["rev-parse", "--show-toplevel"])
        if not repo:
            return {"diff": "", "recent": ""}
        names = _git_out(repo, [*args, "--no-renames", "--name-only", "-z"]).split("\0")
        allowed = [f":(literal){name}" for name in names if name and path_allowed(Path(repo) / name)]
        diff = _git_out(repo, [*args, "--no-renames", "--", *allowed]) if allowed else ""
        entries = [entry for entry in entries if path_allowed(Path(repo) / entry[2])]
    if len(diff) > _COMMIT_CONTEXT_DIFF_MAX_CHARS:
        omitted = len(diff) - _COMMIT_CONTEXT_DIFF_MAX_CHARS
        diff = f"{diff[:_COMMIT_CONTEXT_DIFF_MAX_CHARS]}\n# diff truncated: {omitted} chars omitted\n"
    untracked = [path for tag, _xy, path in entries if tag == "?"]
    if untracked:
        visible = untracked[:_COMMIT_CONTEXT_UNTRACKED_MAX]
        diff += "\n# New (untracked) files:\n" + "".join(f"#   {p}\n" for p in visible)
        if len(untracked) > len(visible):
            diff += f"#   ... {len(untracked) - len(visible)} more omitted\n"
    return {"diff": diff or "", "recent": _git_line(cwd, ["log", "-n", "10", "--pretty=format:%s"])}


# ── ship flow (gh) ───────────────────────────────────────────────────────────


def _gh(cwd: str, args: list[str]) -> tuple[bool, str, str]:
    """``(ok, stdout, stderr)`` of ``gh`` in ``cwd``. Never raises on non-zero exit —
    the caller decides what a failure means, and the real reason rides in stderr."""
    if not shutil.which("gh"):
        return False, "", ""
    # GH_PROMPT_DISABLED: gh's documented kill-switch for interactive prompts.
    env = noninteractive_git_env()
    env["GH_PROMPT_DISABLED"] = "1"
    proc = _run(["gh", *args], cwd, _GH_TIMEOUT, env)
    if proc is None:
        return False, "", ""
    return proc.returncode == 0, proc.stdout or "", proc.stderr or ""


def _gh_json(cwd: str, args: list[str]):
    """Parsed JSON stdout of a successful gh call, else None."""
    ok, out, _stderr = _gh(cwd, args)
    if not ok:
        return None
    try:
        return json.loads(out)
    except json.JSONDecodeError:
        return None


def review_ship_info(cwd: str) -> dict:
    """gh availability/auth + this branch's PR. ghReady false when gh missing/unauthed, or when git
    is macOS's CLT stub: gh reads the branch and repo with git, so neither the PR lookup nor
    Create PR (gated on ghReady) can run without launching it."""
    if not _is_dir(cwd) or _git_argv0_unusable(["git"], cwd=cwd):
        return {"ghReady": False, "pr": None}
    # `auth status` exits 1 when ANY stored account or host is stale; `repo view` then asks whether the
    # login gh uses for THIS repository works.
    if not any(_gh(cwd, args)[0] for args in (["auth", "status"], ["repo", "view", "--json", "url"])):
        return {"ghReady": False, "pr": None}
    pr = _gh_json(cwd, ["pr", "view", "--json", "url,state,number"])
    if pr and pr.get("url"):
        return {"ghReady": True, "pr": {"url": pr["url"], "state": pr.get("state"), "number": pr.get("number")}}
    return {"ghReady": True, "pr": None}


# GraphQL asks per branch so the answer can't be crowded out like a `gh pr list`
# page. Aliases carry many branches per request; 50 stays inside GitHub's node budget.
_PR_QUERY_BRANCH_CHUNK = 50
_PR_QUERY_BRANCH_CAP = 300
_PR_NODE_FIELDS = "number state isDraft isCrossRepository title url headRefName"


def _pr_query(owner: str, name: str, branches: list[str], numbers: list[int]) -> str:
    fields = [
        f"b{i}: pullRequests(headRefName: {json.dumps(branch)}, first: 5, "
        f"orderBy: {{field: CREATED_AT, direction: DESC}}) "
        f"{{ nodes {{ {_PR_NODE_FIELDS} }} }}"
        for i, branch in enumerate(branches)
    ]
    # A PR recovered from a transcript is known by number; asking directly also
    # yields its branch, so it lands in the same by-branch map.
    fields += [f"n{i}: pullRequest(number: {n}) {{ {_PR_NODE_FIELDS} }}" for i, n in enumerate(numbers)]
    return (f"query {{ repository(owner: {json.dumps(owner)}, name: {json.dumps(name)}) {{\n"
            + "\n".join(fields) + "\n} }")


def _pr_payload(pr: dict) -> dict:
    return {"branch": str(pr.get("headRefName")), "draft": bool(pr.get("isDraft")),
            "number": int(pr.get("number") or 0), "state": str(pr.get("state") or "").lower(),
            "title": str(pr.get("title") or ""), "url": str(pr.get("url") or "")}


def _own_pr(key: str, field: dict) -> dict | None:
    """The PR a GraphQL alias resolved to. Asked-by-number (``n<i>``) → ours by construction (a
    fork PR can't come from our own transcript). Fork PRs share our branch namespace (a
    contributor's `main` would badge a trunk session with a stranger's PR), so by-branch
    lookups only count own-repo nodes."""
    if key.startswith("n"):
        return field
    return next((n for n in (field.get("nodes") or []) if n and not n.get("isCrossRepository")), None)


def review_pr_list(cwd: str, branches: list[str], numbers: list[int] | None = None) -> dict:
    """PRs on the given branches (plus any asked for by number) — queried per branch
    rather than paging the repo's newest PRs and hoping ours are in the page."""
    not_ready = {"ghReady": False, "prs": []}
    if not _is_dir(cwd):
        return not_ready
    wanted = list(dict.fromkeys(str(b) for b in (branches or []) if b))[:_PR_QUERY_BRANCH_CAP]
    by_number = list(dict.fromkeys(int(n) for n in (numbers or []) if n))[:_PR_QUERY_BRANCH_CAP]
    if (not wanted and not by_number) or _git_argv0_unusable(["git"], cwd=cwd):  # gh reads the repo from git
        return not_ready
    repo_ok, repo_out, _repo_err = _gh(cwd, ["repo", "view", "--json", "nameWithOwner", "-q", ".nameWithOwner"])
    owner, _, name = repo_out.strip().partition("/")
    if not repo_ok or not owner or not name:
        # gh missing, unauthenticated, or no GitHub remote — all "nothing to badge".
        return not_ready

    prs: list[dict] = []
    step = _PR_QUERY_BRANCH_CHUNK
    chunks = ([(wanted[i:i + step], []) for i in range(0, len(wanted), step)]
              + [([], by_number[i:i + step]) for i in range(0, len(by_number), step)])
    for branch_chunk, number_chunk in chunks:
        # A failed/malformed chunk drops its branches; the rest still resolve.
        data = _gh_json(cwd, ["api", "graphql", "-f", f"query={_pr_query(owner, name, branch_chunk, number_chunk)}"])
        repository = ((data or {}).get("data") or {}).get("repository") or {}
        for key, field in repository.items():
            pr = _own_pr(key, field) if field else None
            if pr and pr.get("headRefName"):
                prs.append(_pr_payload(pr))
    return {"ghReady": True, "prs": prs}


def review_create_pr(cwd: str) -> dict:
    """Create a PR for the current branch (push first), letting gh fill title/body."""
    if _git_argv0_unusable(["git"], cwd=cwd):  # gh pr create --fill reads the branch and commits with git
        raise RuntimeError("git is not available")
    try:
        _review_push(cwd)
    except RuntimeError:
        pass
    created, out, err = _gh(cwd, ["pr", "create", "--fill"])
    if not created:
        # gh's own stderr says why the create failed ("no commits between main
        # and feature", a missing upstream, a publish-email refusal). The generic
        # fallback lied whenever gh itself was fine — keep it only for the case
        # gh reported nothing (#87731). Bounded: a toast carries the tail, not
        # the whole traceback.
        detail = err.strip()[-_GH_ERR_TAIL_CHARS:] or "is gh installed and authenticated?"
        raise RuntimeError(f"gh pr create failed: {detail}")
    url = next((line for line in reversed(out.strip().splitlines()) if line.strip()), "")
    return {"url": url}


# ── worktrees & branches ─────────────────────────────────────────────────────


def worktree_list(cwd: str, *, run: _GitRunner = _git) -> list[dict]:
    """``git worktree list --porcelain`` -> one dict per tree (main tree first)."""
    trees: list[dict] = []
    for line in _git_out(cwd, ["worktree", "list", "--porcelain"], run=run).split("\n"):
        if line.startswith("worktree "):
            trees.append({"path": line[9:].strip(), "branch": None, "isMain": not trees,
                          "detached": False, "locked": False})
        elif not trees:
            continue
        elif line.startswith("branch "):
            trees[-1]["branch"] = line[7:].strip().replace("refs/heads/", "", 1)
        elif line == "detached":
            trees[-1]["detached"] = True
        elif line.startswith("locked"):
            trees[-1]["locked"] = True
    return trees


def _main_root(cwd: str) -> str:
    """Main tree of *cwd*'s repository; only the mutating worktree operations ask."""
    trees = worktree_list(cwd, run=_git_write)
    return trees[0]["path"] if trees else cwd


_BRANCH_SANITIZERS = (
    (r"\s+", "-"), (r"[^\w./-]", ""), (r"-{2,}", "-"), (r"/{2,}", "/"), (r"\.{2,}", "."), (r"^[-./]+|[-./]+$", ""),
)


def _sanitize_branch(name: str) -> str:
    value = str(name or "")
    for pattern, repl in _BRANCH_SANITIZERS:
        value = re.sub(pattern, repl, value)
    return value


def _fetch_tracking_ref(root: str, remote: str, branch: str) -> bool:
    """Fetch ``<remote>/<branch>`` by explicit refspec; True when the remote has the branch.

    A tag-pinned narrow clone maps only the tag in ``remote.<remote>.fetch``, so a by-name
    fetch writes FETCH_HEAD without creating the tracking ref (#125686).
    """
    from hermes_cli.update_cmd_check import tracking_refspec

    # Not the plain _git_write env: the ref update runs the repository's configured hooks, so this
    # follow-on fetch takes the discovered pins and is skipped (best effort) when discovery fails.
    guarded = workspace_git(root)
    if guarded is None:
        return False
    args = ["fetch", *UPLOAD_PACK_ARGS, "--no-recurse-submodules", remote, tracking_refspec(remote, branch)]
    return _git_in(root, args, _GIT_TIMEOUT, guarded[1], guarded[0])[0] == 0


def _slugify(name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", str(name or "").strip().lower())
    slug = re.sub(r"^-+|-+$", "", slug)[:40].rstrip("-")
    return slug or "work"


def _default_branch(cwd: str, *, run: _GitRunner = _git) -> str:
    return (
        _origin_head(cwd, run=run).replace("origin/", "", 1)
        or _git_line(cwd, ["config", "--get", "init.defaultBranch"], run=run)
        or next((b for b in _TRUNK_BRANCHES
                 if _git_line(cwd, ["show-ref", "--verify", f"refs/heads/{b}"], run=run)), "")
    )


class WorktreeNeedsGitInit(RuntimeError):
    """A folder that already holds files is not a repo; ``initGit`` makes it one."""

    def __init__(self, path: str):
        super().__init__(f"{path} is not a Git repository.")
        self.path = path


def _ensure_repo(cwd: str, options: dict) -> None:
    """A new project folder may not be a repo (or has no commit to branch from);
    init it with a root commit so worktrees just work. No-op for a committed repo.
    A folder that already holds files is only initialized once the user agreed
    (``initGit``), and the free-space gate runs before anything is written, so
    cancelling either prompt leaves the folder exactly as it was.

    Both probes decide a mutation (``init``, a root commit), so they run as ``_git_write``."""
    code, inside, err = _git_write(cwd, ["rev-parse", "--is-inside-work-tree"])
    # Only "not a git repository (or any of the parent directories)" is that answer. A missing
    # folder, a checkout whose repository moved ("not a git repository: <path>"), or a repository
    # git refuses to open (another owner) keeps its real error.
    if code != 0 and "not a git repository (or any" not in err.lower():
        raise RuntimeError(err.strip() or "git rev-parse failed")
    fresh = inside.strip() != "true"
    if fresh and options.get("initGit") is not True and os.listdir(cwd):
        raise WorktreeNeedsGitInit(cwd)
    needs_root = fresh or not _ref_exists(cwd, "HEAD", run=_git_write)
    if needs_root:
        _check_disk_space(cwd, options, "HEAD")
    if fresh:
        _git_ok(cwd, ["init"])
    if needs_root:
        _git_ok(cwd, ["-c", "user.email=hermes@localhost", "-c", "user.name=Hermes",
                      "commit", "--allow-empty", "-m", "Initial commit"])


def _unique_dir(base: str) -> str:
    candidates = itertools.chain([base], (f"{base}-{n}" for n in itertools.count(2)))
    return next(c for c in candidates if not os.path.exists(c))


def _remote_of_ref(cwd: str, name: str) -> str:
    """The remote a ref belongs to ("origin" for "origin/main"), or "" when ``name`` is not a
    remote-tracking ref here. Asks git rather than assuming "origin" (mirrors the Electron op).
    Only ``_worktree_for_existing`` asks, to decide its mutation: ``_git_write``."""
    if "/" not in name or _git_write(cwd, ["show-ref", "--verify", "--quiet", f"refs/remotes/{name}"])[0] != 0:
        return ""
    return name.split("/", 1)[0]


def _worktree_for_existing(root: str, raw_name: str, options: dict) -> dict:
    """Check out an existing local or remote-tracking branch into a worktree (or switch the
    main tree when it IS the trunk).

    "origin/feature" is a remote-tracking ref — `git worktree add <dir> origin/feature` detaches
    HEAD. Create a local branch of the same short name tracking it, like `git switch feature`
    does (Electron-op parity).
    """
    requested = _sanitize_branch(raw_name)
    if not requested:
        raise RuntimeError("Branch name is required.")
    # "origin/feature" is a remote-tracking ref, not a branch git can check out — `git worktree add <dir>
    # origin/feature` detaches HEAD. Create a local branch of the same short name that tracks the remote
    # ref, like `git switch feature` does for a branch on exactly one remote. (Parity with the Electron op;
    # a remote gateway serves this mirror, so the desktop's convert-a-branch flow must behave identically.
    # #81724)
    # Every probe here decides the mutation that follows (switch / worktree add), so all run as
    # ``_git_write``: a refused read must not turn into a different mutation.
    remote = _remote_of_ref(root, requested)
    fetched = False
    if not remote and "/" in requested and not _ref_exists(root, f"refs/heads/{requested}", run=_git_write):
        # A tag-pinned narrow clone has no tracking ref for any branch, so the ref-based reading
        # above misreads "origin/feature" as a local branch. When no such local branch exists
        # and the remote carries the branch, fetching it creates the ref; otherwise keep the
        # local-branch reading and its error.
        maybe_remote, maybe_branch = requested.split("/", 1)
        if _git_line(root, ["remote", "get-url", maybe_remote], run=_git_write) and _fetch_tracking_ref(
            root, maybe_remote, maybe_branch
        ):
            remote, fetched = maybe_remote, True
    existing = requested.split("/", 1)[1] if remote else requested
    if not remote and existing == _default_branch(root, run=_git_write):
        _git_ok(root, ["switch", existing])
        return {"path": root, "branch": existing, "repoRoot": root}
    # A new checkout of what git will check out needs room; switching the main tree does not.
    _check_disk_space(root, options, requested if remote else existing)
    target = _unique_dir(os.path.join(root, ".worktrees", _slugify(existing)))
    if remote:
        # Best-effort freshness: on failure (offline, branch gone) the last known ref is still
        # there to branch from.
        fetched = fetched or _fetch_tracking_ref(root, remote, existing)
        if _git_write(root, ["worktree", "add", "--track", "-b", existing, target, requested])[0] != 0:
            # `--track` needs remote.<remote>.fetch to map the ref back to a remote branch; a
            # narrow clone maps only its tag. Branch untracked, then register the branch and
            # wire upstream, but only for a branch the fetch just proved exists: a configured
            # refspec whose source is gone makes every later plain `git fetch` fail.
            _git_ok(root, ["worktree", "add", "-b", existing, target, requested])
            if fetched:
                _git_write(root, ["remote", "set-branches", "--add", remote, existing])
                _git_write(root, ["branch", f"--set-upstream-to={requested}", existing])
    else:
        _git_ok(root, ["worktree", "add", target, existing])
    return {"path": target, "branch": existing, "repoRoot": root}


class WorktreeLowDisk(RuntimeError):
    """A fresh checkout refused for lack of free space; ``ignoreDiskSpace`` creates it anyway."""

    def __init__(self, shortfall):
        from hermes_cli.worktree_space import shortfall_summary
        super().__init__(shortfall_summary(shortfall))
        self.shortfall = shortfall


def _check_disk_space(root: str, options: dict, ref: str) -> None:
    from hermes_cli.worktree_space import worktree_space_shortfall
    shortfall = None if options.get("ignoreDiskSpace") else worktree_space_shortfall(root, ref)
    if shortfall is not None:
        raise WorktreeLowDisk(shortfall)


def worktree_add(cwd: str, options: dict) -> dict:
    options = options or {}
    if not options.get("existingBranch") and options.get("base"):
        _revision_arg(str(options["base"]))  # before _ensure_repo may init a plain folder
    _ensure_repo(cwd, options)
    root = _main_root(cwd)
    if options.get("existingBranch"):
        result = _worktree_for_existing(root, options["existingBranch"], options)
        if result.get("path") != root:  # a new checkout, not a switch of the main tree
            from hermes_cli.worktree_registry import record_worktree_repo
            record_worktree_repo(root)
        return result

    _check_disk_space(root, options, str(options.get("base") or "HEAD"))
    slug = _slugify(options.get("name") or f"work-{os.urandom(4).hex()}")
    branch = _sanitize_branch(options.get("branch") or "") or f"hermes/{slug}"
    target = _unique_dir(os.path.join(root, ".worktrees", slug))
    args = ["worktree", "add", "-b", branch, target]
    if options.get("base"):
        base = str(options["base"])
        # Fetch just that branch so a stale remote-tracking ref is fresh; fetch failures
        # (offline / no remote) are ignored — git uses the local ref or raises a clear error
        # below if it is entirely missing.
        if base.startswith("origin/"):
            remote_branch = base[len("origin/"):]
            # `base` comes straight from the API, and inside a refspec a glob such as
            # "origin/*" would fetch every branch: only fetch valid branch names.
            if _git_write(root, ["check-ref-format", "--branch", remote_branch])[0] == 0:
                _fetch_tracking_ref(root, "origin", remote_branch)
            # Branching off a remote-tracking ref auto-wires upstream tracking; the user wants
            # a standalone local branch (Electron-op parity).
            args.append("--no-track")
        args += ["--end-of-options", base]
    code, _, err = _git_write(root, args)
    if code != 0:
        if "already exists" not in (err or "").lower():
            raise RuntimeError(err.strip() or "git worktree add failed")
        _git_ok(root, ["worktree", "add", target, branch])
    from hermes_cli.worktree_registry import record_worktree_repo
    record_worktree_repo(root)
    return {"path": target, "branch": branch, "repoRoot": root}


def worktree_remove(cwd: str, worktree_path: str, force: bool) -> dict:
    _git_ok(_main_root(cwd), ["worktree", "remove", *(["--force"] if force else []), worktree_path])
    return {"removed": worktree_path}


def _ref_names(cwd: str, *patterns: str, fmt: str = "%(refname:short)") -> list[str]:
    """Non-empty ``for-each-ref`` lines, newest commit first."""
    out = _git_out(cwd, ["for-each-ref", f"--format={fmt}", "--sort=-committerdate", *patterns])
    return [line.strip() for line in out.split("\n") if line.strip()]


def branch_list(cwd: str) -> list[dict]:
    """Branches for the convert-a-branch picker: local heads first, then remote-tracking
    refs with no local head yet (a teammate's branch without a manual checkout).

    Parity with the Electron op — a remote gateway serves this mirror for the same desktop UI (#81724).
    """
    locals_ = _ref_names(cwd, "refs/heads")
    if not locals_:
        return []
    path_by_branch = {t["branch"]: t["path"] for t in worktree_list(cwd) if t["branch"]}
    trunk = _default_branch(cwd)
    local_set = set(locals_)
    # "origin/HEAD" is a symbolic alias, not a branch; a remote branch tracked locally is
    # reachable via its head (checking out the remote ref detaches).
    remotes = [name for name in _ref_names(cwd, "refs/remotes")
               if not name.endswith("/HEAD") and name.split("/", 1)[-1] not in local_set]
    return [
        *({"name": name, "checkedOut": name in path_by_branch, "isDefault": bool(trunk and name == trunk),
           "isRemote": False, "worktreePath": path_by_branch.get(name)} for name in locals_),
        # Remote rows: no local checkout, and never the local trunk.
        *({"name": name, "checkedOut": False, "isDefault": False, "isRemote": True,
           "worktreePath": None} for name in remotes),
    ]


def branch_switch(cwd: str, branch: str) -> dict:
    target = _sanitize_branch(branch)
    if not target:
        raise RuntimeError("Branch name is required.")
    _git_ok(cwd, ["switch", target])
    return {"branch": target}


def base_branch_list(cwd: str) -> list[dict]:
    """Local heads + remote-tracking refs for the base-branch picker; the remote default
    (origin/HEAD) is flagged so the UI can preselect it."""
    lines = _ref_names(cwd, "refs/heads", "refs/remotes", fmt="%(refname:short)\t%(committerdate:iso)")
    if not lines:
        return []
    # origin/HEAD when a remote exists; else the local default so a no-remote repo still flags its trunk.
    default = _origin_head(cwd) or _default_branch(cwd)
    return [
        {"name": name, "isRemote": name.startswith("origin/"), "isDefault": bool(default and name == default)}
        for name in (line.split("\t")[0] for line in lines)
    ]
