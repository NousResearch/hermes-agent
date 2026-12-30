"""Completion helpers (@-mention / path fuzzy ranking, repo file listing) for the complete.* RPCs.

Bodies are rebound onto server.py's globals at install time (see
method_ctx.bind_module), so they reference server.py globals bare.
"""

from __future__ import annotations

import os
import threading

# This module's functions run on the server's globals; bind_module skips unaliased plain functions.
from hermes_platform.host.facts import os_family as _os_family

from .method_ctx import HandlerRegistry, bind_module

_registry = HandlerRegistry()

_FUZZY_CACHE_TTL_S = 5.0
_FUZZY_CACHE_MAX_FILES = 20000
_FUZZY_FALLBACK_EXCLUDES = frozenset(
    {".git", ".hg", ".svn", ".next", ".cache", ".venv", "venv", "node_modules", "__pycache__",
     "dist", "build", "target", ".mypy_cache", ".pytest_cache", ".ruff_cache"})
# Folders of the macOS home ``Library`` that mainly hold what apps manage for themselves: data, caches,
# sandbox containers. iCloud Drive (``Mobile Documents``) and ``CloudStorage`` are deliberately not here.
_MACOS_LIBRARY_APP_DATA = ("Application Support", "Caches", "Containers", "Group Containers")
_fuzzy_cache_lock = threading.Lock()
_fuzzy_cache: dict[str, tuple[float, list[str]]] = {}


def _git_repo_files(root: str):
    """Yield ``git ls-files`` paths (tracked + untracked) relative to ``root``; empty outside a
    repo or on git failure/timeout. Entries above ``root`` are skipped (Cmd-P workspace scope).

    :func:`noninteractive_git_env` (GHSA-7x36-8jrh-v4pw): runs on a keystroke in the session cwd,
    and ``ls-files`` reads the index, which executes a repo-configured ``core.fsmonitor``."""
    from hermes_platform.resolver.git import resolve_usable_git
    if resolve_usable_git() is None:
        return
    from hermes_cli._subprocess_compat import noninteractive_git_env, windows_hide_flags
    run_kw = dict(capture_output=True, timeout=2.0, check=False, stdin=subprocess.DEVNULL,
                  creationflags=windows_hide_flags(), env=noninteractive_git_env())
    try:
        top_result = subprocess.run(["git", "-C", root, "rev-parse", "--show-toplevel"], **run_kw)
        if top_result.returncode != 0:
            return
        top = top_result.stdout.decode("utf-8", "replace").strip()
        list_result = subprocess.run(
            ["git", "-C", top, "ls-files", "-z", "--cached", "--others", "--exclude-standard"], **run_kw)
        if list_result.returncode != 0:
            return
    except (OSError, subprocess.TimeoutExpired):
        return
    for p in list_result.stdout.decode("utf-8", "replace").split("\0"):
        if p:
            rel = os.path.relpath(os.path.join(top, p), root).replace(os.sep, "/")
            if not rel.startswith("../"):
                yield rel


def _is_home_library(path: str) -> bool:
    """Whether ``path`` is the home folder's ``Library``, under any spelling or alias."""
    try:
        return os.path.samefile(path, os.path.join(os.path.expanduser("~"), "Library"))
    except OSError:
        return False


def _walk_repo_files(root: str):
    """Non-git fallback: a breadth-first walk skipping vendor/build dirs + dot-dirs; dotfiles survive
    (the ranker decides based on whether the query starts with `.`).

    Breadth-first because the caller keeps only the first ``_FUZZY_CACHE_MAX_FILES`` paths: walked
    depth-first, one deep subtree (a copied checkout, a dataset under a home folder) used up the
    whole budget and every later folder's files were missing from bare ``@name`` search. Like
    ``os.walk(followlinks=False)``, a symlinked directory is neither listed nor entered.

    On macOS the app data folders of the home ``Library`` (``_MACOS_LIBRARY_APP_DATA``) are not
    entered: they hold thousands of folders, over a hundred of which refuse ``scandir`` only after
    several milliseconds, and made a breadth-first walk of ``~`` take over a second. The rest of
    ``Library`` is walked, so iCloud Drive and File Provider documents stay searchable."""
    from collections import deque
    app_data = _MACOS_LIBRARY_APP_DATA if _os_family() == "darwin" else ()
    pending = deque([""])
    while pending:
        rel_dir = pending.popleft()
        try:
            with os.scandir(os.path.join(root, rel_dir) if rel_dir else root) as entries:
                listed = sorted(entries, key=lambda entry: entry.name)
        except OSError:
            continue
        for entry in listed:
            rel = f"{rel_dir}/{entry.name}" if rel_dir else entry.name
            # Mirrors os.walk(followlinks=False): an entry that can't be stat'ed is listed as a file,
            # a directory symlink is neither listed nor entered.
            try:
                is_dir = entry.is_dir()
            except OSError:
                is_dir = False
            if not is_dir:
                yield rel
                continue
            try:
                walk_into = not entry.is_symlink()
            except OSError:
                walk_into = False
            if not walk_into or entry.name in _FUZZY_FALLBACK_EXCLUDES or entry.name.startswith("."):
                continue
            if entry.name in app_data and _is_home_library(os.path.join(root, rel_dir)):
                continue
            pending.append(rel)


def _list_repo_files(root: str) -> list[str]:
    """File paths relative to ``root`` (git listing, else a bounded walk), cached per-root for
    ``_FUZZY_CACHE_TTL_S`` so rapid keystrokes don't respawn git."""
    now = time.monotonic()
    with _fuzzy_cache_lock:
        cached = _fuzzy_cache.get(root)
        if cached and now - cached[0] < _FUZZY_CACHE_TTL_S:
            return cached[1]
    from itertools import islice
    files = list(islice(_git_repo_files(root), _FUZZY_CACHE_MAX_FILES))
    if not files:
        files = list(islice(_walk_repo_files(root), _FUZZY_CACHE_MAX_FILES))
    with _fuzzy_cache_lock:
        # The TTL is only consulted on read, so a root that stops being queried (one .worktrees/<id>
        # root per worktree flow, MBs each) would stay pinned for the process lifetime (#62950).
        for stale in [r for r, (ts, _) in _fuzzy_cache.items() if now - ts >= _FUZZY_CACHE_TTL_S]:
            del _fuzzy_cache[stale]
        _fuzzy_cache[root] = (now, files)
    return files


def _fuzzy_basename_rank(name: str, query: str) -> tuple[int, int] | None:
    """Rank ``name`` against ``query`` as (tier, len(name)); lower wins, None rejects.
    Tiers: 0 exact · 1 prefix · 2 word-boundary/camelCase hit (`chrome` → `appChrome.tsx`)
    · 3 substring · 4 subsequence (query chars appear in order)."""
    if not query:
        return (3, len(name))
    nl, ql = name.lower(), query.lower()
    if nl == ql:
        return (0, len(name))
    if nl.startswith(ql):
        return (1, len(name))
    # Word boundaries: split on -_. and camelCase (`appChrome` → ["app","Chrome"]); cheap
    # approximation, falls through to substring/subsequence if it misses.
    parts: list[str] = []
    buf = ""
    for ch in name:
        if ch in "-_." or (ch.isupper() and buf and not buf[-1].isupper()):
            parts += [buf] if buf else []
            buf = ch if ch not in "-_." else ""
        else:
            buf += ch
    if any(p.lower().startswith(ql) for p in parts + ([buf] if buf else [])):
        return (2, len(name))
    if ql in nl:
        return (3, len(name))
    it = iter(nl)
    return (4, len(name)) if all(any(c == q for c in it) for q in ql) else None


def _abs_completion_prefix_exists(path_part: str) -> bool:
    """True when ``path_part`` reads sensibly as an absolute path (parent exists and a
    partially-typed final segment matches an entry): decides `@/foo` = `/foo` vs cwd `foo`."""
    expanded = _normalize_completion_path(path_part)
    parent = os.path.dirname(expanded.rstrip("/")) or "/"
    tail = os.path.basename(expanded.rstrip("/"))
    if not os.path.isdir(parent):
        return False
    if not tail or expanded.endswith("/"):
        return os.path.isdir(expanded) or expanded == "/"
    try:
        tail_lower = tail.lower()
        return any(e.lower().startswith(tail_lower) for e in os.listdir(parent))
    except OSError:
        return False


def _model_picker_context(agent):
    """Layer live session state onto config without losing custom identity."""
    from hermes_cli.inventory import load_picker_context
    ctx = load_picker_context()
    provider, base_url, model = (getattr(agent, k, "") if agent else "" for k in ("provider", "base_url", "model"))
    if str(provider or "").strip().lower() == "custom":
        try:
            from hermes_cli.runtime_provider import canonical_custom_identity
            provider = canonical_custom_identity(
                base_url=base_url or None, config_provider=ctx.current_provider, model=model or None,
                requested=getattr(agent, "requested_provider", None)) or provider
        except Exception:
            logger.debug("custom provider identity recovery failed (model picker)", exc_info=True)
    return ctx.with_overrides(
        current_provider=provider, current_model=model or _resolve_model(), current_base_url=base_url)


def register(server) -> None:
    """Publish this module's helpers + handlers onto ``server``, rebound to its globals."""
    bind_module(globals(), server, skip=("_",))
