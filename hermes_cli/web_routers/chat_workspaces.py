"""Chat workspace picker: which host directories a NEW dashboard chat can start in.

The dashboard's ``/chat`` tab used to spawn every fresh TUI in the dashboard process's own
launch directory, so from a phone or browser there was no way to say "work in ~/code/foo".
This lists the same projects and discovered repositories the Desktop sidebar shows (the
per-profile ``projects.db`` plus session-derived and scanned git roots) so the SPA can offer
a picker, and ``/api/pty?cwd=`` (``chat_ws``) honours the choice.
"""

from __future__ import annotations

import os
import threading
import time
from pathlib import Path
from typing import Any, Optional

from fastapi import APIRouter, HTTPException, Request

from hermes_cli.web_deps import late
from hermes_cli.web_routers._common import http_failure, scoped_to_thread

router = APIRouter()

_open_session_db_for_profile = late("_open_session_db_for_profile", "hermes_cli.web_server_sessions")


def resolve_chat_cwd(raw: Optional[str]) -> Optional[str]:
    """Validate a ``?cwd=`` for a fresh chat: an existing host directory, or None when unset.

    A dead or relative path fails closed (400) instead of silently falling back to the launch
    dir — the user picked a workspace and would otherwise get a session in the wrong place.
    """
    text = (raw or "").strip()
    if not text:
        return None
    resolved = os.path.abspath(os.path.expanduser(text))
    if not os.path.isdir(resolved):
        raise HTTPException(status_code=400, detail=f"Working directory does not exist: {text}")
    return resolved


def _collect_workspaces(profile: Optional[str], scan: bool) -> dict:
    # The dashboard hosts the in-process gateway (``web_server`` imports ``tui_gateway.server``
    # at startup), so the sidebar's repo-discovery helpers are already bound there.
    import tui_gateway.server as gateway
    from hermes_cli import projects_db as pdb

    # Browsing never bootstraps the owner's session store: a profile whose gateway has not
    # yet initialized state.db simply contributes no session-derived roots (``persistence=None``).
    try:
        persistence = _open_session_db_for_profile(profile, read_only=True)
    except HTTPException as exc:
        if exc.status_code != 503:
            raise
        persistence = None
    from tui_gateway import methods_projects

    try:
        with pdb.connect_closing() as conn:
            policy = gateway._repo_discovery_policy()
            if scan:
                methods_projects.reconcile_repo_discovery_policy(conn, policy)
            if scan and policy["enabled"]:
                gateway._scan_discovered_repos_remote(conn, policy)
            projects = [p.to_dict() for p in pdb.list_projects(conn)]
            repos = gateway._discover_repos_payload(
                None, conn=conn, backfill=False, include_cached=policy["enabled"], persistence=persistence)
    finally:
        if persistence is not None:
            persistence.close()
    default_cwd = gateway._completion_cwd({"profile": profile} if profile else {})
    return {
        "projects": projects, "repos": repos, "default_cwd": default_cwd,
        "home": str(Path.home()), "scan_enabled": bool(policy["enabled"])}


_WORKSPACES_CACHE_LOCK = threading.Lock()
_WORKSPACES_CACHE_TTL_S = 5.0
_WORKSPACES_CACHE_MAX = 16
# (hermes_home_str, profile_key) -> (fingerprint, monotonic_ts, body_bytes, etag)
_WORKSPACES_CACHE: dict[tuple[str, str], tuple[Any, float, bytes, str]] = {}


def _workspaces_path_sig(path: str) -> Optional[tuple[int, int]]:
    try:
        st = os.stat(path)
        return (st.st_mtime_ns, st.st_size)
    except OSError:
        return None


def _workspaces_fingerprint(home_str: str) -> tuple[Any, ...]:
    return (
        home_str,
        _workspaces_path_sig(os.path.join(home_str, "config.yaml")),
        _workspaces_path_sig(os.path.join(home_str, "projects.db")),
        _workspaces_path_sig(os.path.join(home_str, "projects.db-wal")),
        _workspaces_path_sig(os.path.join(home_str, "state.db")),
        _workspaces_path_sig(os.path.join(home_str, "state.db-wal")),
        id(_open_session_db_for_profile._resolve()),
    )


@router.get("/api/chat/workspaces")
async def get_chat_workspaces(profile: Optional[str] = None, scan: bool = False, request: Request = None):
    """Projects + discovered repos a fresh chat may start in; ``scan=1`` rescans the
    configured discovery roots on the host first (headless installs have no Desktop to do it)."""
    if request is not None and not scan:
        from hermes_constants import get_hermes_home
        from hermes_cli.web_routers.sessions import _conditional_response_from_encoded, _encode_conditional_list
        cache_key = (str(get_hermes_home()), (profile or "").strip())
        now = time.monotonic()
        with _WORKSPACES_CACHE_LOCK:
            cached = _WORKSPACES_CACHE.get(cache_key)
        if cached is not None and (now - cached[1]) < _WORKSPACES_CACHE_TTL_S:
            cached_fp, _ts, body, etag = cached
            if _workspaces_fingerprint(cached_fp[0]) == cached_fp:
                return _conditional_response_from_encoded(request, body, etag)

    def _run():
        from hermes_constants import get_hermes_home
        scoped_home = str(get_hermes_home())
        payload = _collect_workspaces(profile, scan)
        fp = _workspaces_fingerprint(scoped_home) if request is not None else None
        return payload, fp

    with http_failure("GET /api/chat/workspaces failed", 500, "Failed to list workspaces"):
        payload, fp = await scoped_to_thread(profile, _run)
    if request is None:
        return payload
    from hermes_constants import get_hermes_home
    from hermes_cli.web_routers.sessions import _conditional_response_from_encoded, _encode_conditional_list
    cache_key = (str(get_hermes_home()), (profile or "").strip())
    body, etag = _encode_conditional_list(payload)
    with _WORKSPACES_CACHE_LOCK:
        if len(_WORKSPACES_CACHE) >= _WORKSPACES_CACHE_MAX:
            _WORKSPACES_CACHE.clear()
        _WORKSPACES_CACHE[cache_key] = (fp, time.monotonic(), body, etag)
    return _conditional_response_from_encoded(request, body, etag)
