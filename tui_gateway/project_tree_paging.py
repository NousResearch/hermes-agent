"""Cursor-paged ``projects.tree`` and ``projects.project_sessions`` (Sidebar Perf S4).

Keeps at most one bounded snapshot slot per ``(profile_home, profile_name)`` so consecutive
``Load older`` requests walk a stable page set without repeating DB reads or git probes. Every
cursor also carries the anchor chat's exact keyset ``(last_active, session_id)``, so even after
snapshot eviction, TTL expiry, gateway restart, or a new chat arriving mid-scroll, the next page
resumes strictly after the anchor chat with zero duplicates and zero skipped rows.
"""

from __future__ import annotations

import base64
from collections import OrderedDict
import contextlib
from dataclasses import dataclass
import hashlib
import json
import math
import os
import threading
import time
from typing import Any, Callable

from hermes_constants import get_hermes_home
from tui_gateway.project_tree import session_order_key, stamp_profile

DEFAULT_PAGE_SIZE = 25
MAX_PAGE_SIZE = 200
MAX_CACHED_PROFILES = 32
SNAPSHOT_TTL_SECONDS = 120.0
_CURSOR_VERSION = 1


class InvalidCursorError(ValueError):
    """Raised when a paging cursor is malformed, wrong version, or for another project."""


@dataclass(frozen=True)
class ParsedCursor:
    project_id: str
    last_active: float
    session_id: str
    snapshot_id: str


@dataclass(frozen=True)
class _ProjectEntry:
    full_node: dict[str, Any]
    ordered_sessions: list[dict[str, Any]]
    snapshot_id: str


@dataclass(frozen=True)
class _SnapshotData:
    created_at: float
    session_limit: int | None
    truncated: bool
    projects: dict[str, _ProjectEntry]


def _project_snapshot_id(
    project_id: str,
    full_node: dict[str, Any],
    ordered_sessions: list[dict[str, Any]],
) -> str:
    """Deterministic per-project content hash so unchanged projects keep byte-identical
    ``nextCursor`` across tree refreshes (preserving ``replaceEqualDeep`` identity on Desktop)."""
    h = hashlib.sha256()
    h.update(project_id.encode("utf-8"))
    h.update(f"\0{int(full_node.get('sessionCount', 0))}".encode())
    for row in ordered_sessions:
        ts, sid = session_order_key(row)
        h.update(f"\0{sid}:{ts!r}".encode())
    return h.hexdigest()[:12]


@dataclass
class _ProfileSlot:
    tree: _SnapshotData | None = None
    active_project: _SnapshotData | None = None


_SNAPSHOT_LOCK = threading.Lock()
_SNAPSHOTS: OrderedDict[tuple[str, str], _ProfileSlot] = OrderedDict()


def clear_snapshots() -> None:
    """Drop all cached paging snapshots (tests and explicit cache resets)."""
    with _SNAPSHOT_LOCK:
        _SNAPSHOTS.clear()


def clamp_page_size(value: int | None) -> int:
    if value is None:
        return DEFAULT_PAGE_SIZE
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return DEFAULT_PAGE_SIZE
    return max(1, min(MAX_PAGE_SIZE, parsed))


def encode_cursor(project_id: str, session: dict[str, Any], snapshot_id: str) -> str:
    last_active, session_id = session_order_key(session)
    payload = {
        "v": _CURSOR_VERSION,
        "p": project_id,
        "t": last_active,
        "id": session_id,
        "s": snapshot_id,
    }
    raw = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
    return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


def decode_cursor(raw: str, expected_project_id: str) -> ParsedCursor:
    if not isinstance(raw, str) or not raw.strip():
        raise InvalidCursorError("cursor must be a non-empty string")
    token = raw.strip()
    padding = "=" * (-len(token) % 4)
    try:
        decoded = base64.urlsafe_b64decode((token + padding).encode("ascii"))
        data = json.loads(decoded.decode("utf-8"))
    except Exception as exc:
        raise InvalidCursorError("invalid cursor encoding") from exc
    if not isinstance(data, dict) or data.get("v") != _CURSOR_VERSION:
        raise InvalidCursorError("unsupported cursor version")
    project_id = data.get("p")
    session_id = data.get("id")
    snapshot_id = data.get("s")
    raw_t = data.get("t")
    if project_id != expected_project_id:
        raise InvalidCursorError("cursor does not belong to this project")
    if not isinstance(session_id, str) or not session_id:
        raise InvalidCursorError("cursor missing session id")
    if not isinstance(snapshot_id, str):
        raise InvalidCursorError("cursor missing snapshot id")
    if not isinstance(raw_t, (int, float)) or isinstance(raw_t, bool) or not math.isfinite(raw_t):
        raise InvalidCursorError("cursor has invalid timestamp")
    return ParsedCursor(
        project_id=project_id,
        last_active=float(raw_t),
        session_id=session_id,
        snapshot_id=snapshot_id,
    )


def _profile_key(profile_home: str, profile_name: str) -> tuple[str, str]:
    resolved = os.path.realpath(profile_home) if profile_home else ""
    return (resolved, profile_name or "default")


def _store_snapshot(
    key: tuple[str, str],
    snapshot: _SnapshotData,
    *,
    is_tree: bool,
) -> None:
    with _SNAPSHOT_LOCK:
        slot = _SNAPSHOTS.get(key)
        if slot is None:
            slot = _ProfileSlot()
            _SNAPSHOTS[key] = slot
        else:
            _SNAPSHOTS.move_to_end(key)
        if is_tree:
            slot.tree = snapshot
        else:
            slot.active_project = snapshot
        while len(_SNAPSHOTS) > MAX_CACHED_PROFILES:
            _SNAPSHOTS.popitem(last=False)


def _lookup_snapshot(
    key: tuple[str, str],
    project_id: str,
    snapshot_id: str,
    requested_session_limit: int | None,
) -> tuple[_ProjectEntry, str] | None:
    now = time.monotonic()
    with _SNAPSHOT_LOCK:
        slot = _SNAPSHOTS.get(key)
        if slot is None:
            return None
        _SNAPSHOTS.move_to_end(key)
        for snap in (slot.active_project, slot.tree):
            if snap is None:
                continue
            if (now - snap.created_at) > SNAPSHOT_TTL_SECONDS:
                continue
            if snap.truncated and (
                requested_session_limit is None
                or (snap.session_limit is not None and requested_session_limit > snap.session_limit)
            ):
                continue
            entry = snap.projects.get(project_id)
            if entry is not None and entry.snapshot_id == snapshot_id:
                return entry, entry.snapshot_id
        return None


def _session_matches_ids(session: dict[str, Any], target_ids: set[str]) -> bool:
    if not target_ids:
        return False
    sid = session.get("id")
    if isinstance(sid, str) and sid in target_ids:
        return True
    root = session.get("_lineage_root_id")
    if isinstance(root, str) and root in target_ids:
        return True
    lineage = session.get("_lineage_ids")
    if isinstance(lineage, (list, tuple)):
        return any(isinstance(item, str) and item in target_ids for item in lineage)
    return False


def _copy_session_row(session: dict[str, Any], running_ids: set[str]) -> dict[str, Any]:
    # Page, shelf and lane responses own their copies. The full membership snapshot
    # can be shared with another request, including its nested list of segment IDs.
    row = dict(session)
    if row.get("_lineage_ids"):
        row["_lineage_ids"] = list(row["_lineage_ids"])
    row.setdefault("is_active", False)
    if _session_matches_ids(row, running_ids):
        row["is_active"] = True
        row["is_running"] = True
    return row


def _collect_shelf_sessions(
    ordered_sessions: list[dict[str, Any]],
    page_ids: set[str],
    pinned_ids: set[str],
    running_ids: set[str],
) -> list[dict[str, Any]]:
    shelf: list[dict[str, Any]] = []
    for session in ordered_sessions:
        sid = session.get("id")
        if sid in page_ids:
            continue
        is_pinned = bool(session.get("pinned")) or _session_matches_ids(session, pinned_ids)
        is_running = (
            bool(session.get("is_running") or session.get("is_active"))
            or _session_matches_ids(session, running_ids)
        )
        if is_pinned or is_running:
            shelf.append(_copy_session_row(session, running_ids))
    return shelf


def slice_project_page(
    full_node: dict[str, Any],
    ordered_sessions: list[dict[str, Any]],
    *,
    limit: int,
    cursor: ParsedCursor | None,
    snapshot_id: str,
    pinned_ids: set[str],
    running_ids: set[str],
    hydrate_lanes: bool,
) -> dict[str, Any]:
    """Produce one paged ``ProjectTreeNode`` dict without mutating ``full_node``."""
    if cursor is None:
        eligible = ordered_sessions
    else:
        anchor = (cursor.last_active, cursor.session_id)
        eligible = [s for s in ordered_sessions if session_order_key(s) < anchor]

    page_rows = [_copy_session_row(s, running_ids) for s in eligible[:limit]]
    has_more = len(eligible) > limit
    next_cursor = (
        encode_cursor(full_node["id"], page_rows[-1], snapshot_id)
        if (has_more and page_rows)
        else None
    )
    page_id_set = {s["id"] for s in page_rows if s.get("id")}
    shelf_rows = (
        _collect_shelf_sessions(ordered_sessions, page_id_set, pinned_ids, running_ids)
        if cursor is None
        else []
    )

    repos: list[dict[str, Any]] = []
    for repo in full_node.get("repos") or []:
        groups: list[dict[str, Any]] = []
        for group in repo.get("groups") or []:
            group_copy = {
                "id": group["id"],
                "label": group["label"],
                "path": group.get("path"),
                "isMain": bool(group.get("isMain", False)),
                "isKanban": bool(group.get("isKanban", False)),
                "isGit": bool(group.get("isGit", True)),
                "sessions": (
                    [_copy_session_row(s, running_ids) for s in group.get("sessions") or [] if s.get("id") in page_id_set]
                    if hydrate_lanes
                    else []
                ),
                "sessionCount": int(group.get("sessionCount", len(group.get("sessions") or []))),
            }
            groups.append(group_copy)
        repos.append({
            "id": repo["id"],
            "label": repo["label"],
            "path": repo.get("path"),
            "groups": groups,
            "sessionCount": int(repo.get("sessionCount", 0)),
        })

    session_ids: list[str] = []
    seen_ids: set[str] = set()
    for row in (*page_rows, *shelf_rows):
        sid = row.get("id")
        if isinstance(sid, str) and sid and sid not in seen_ids:
            seen_ids.add(sid)
            session_ids.append(sid)

    return {
        "id": full_node["id"],
        "label": full_node["label"],
        "path": full_node.get("path"),
        "color": full_node.get("color"),
        "icon": full_node.get("icon"),
        "isAuto": bool(full_node.get("isAuto", False)),
        "isNoProject": bool(full_node.get("isNoProject", False)),
        **({"folders": full_node["folders"]} if "folders" in full_node else {}),
        "sessionCount": int(full_node.get("sessionCount", 0)),
        "lastActive": float(full_node.get("lastActive", 0.0)),
        "totalTokens": int(full_node.get("totalTokens", 0)),
        "totalCostUsd": float(full_node.get("totalCostUsd", 0.0)),
        "repos": repos,
        "previewSessions": [] if hydrate_lanes else page_rows,
        "sessionIds": session_ids,
        "hasMore": has_more,
        "nextCursor": next_cursor,
        "shelfSessions": shelf_rows,
    }


def _normalize_id_set(values: Any) -> set[str]:
    if not isinstance(values, (list, tuple, set)):
        return set()
    return {str(v).strip() for v in values if isinstance(v, str) and v.strip()}


def _collect_returned_session_ids(nodes: list[dict[str, Any]]) -> list[str]:
    ids: list[str] = []
    seen: set[str] = set()
    for node in nodes:
        for row in (*node.get("previewSessions", ()), *node.get("shelfSessions", ())):
            sid = row.get("id")
            if isinstance(sid, str) and sid and sid not in seen:
                seen.add(sid)
                ids.append(sid)
        for repo in node.get("repos", ()):
            for group in repo.get("groups", ()):
                for row in group.get("sessions", ()):
                    sid = row.get("id")
                    if isinstance(sid, str) and sid and sid not in seen:
                        seen.add(sid)
                        ids.append(sid)
    return ids


def _hydrate_node_previews(
    nodes: list[dict[str, Any]],
    fetch_previews: Callable[[list[str]], dict[str, str]] | None,
) -> None:
    """Hydrate ``preview`` on fresh copies of ONLY the returned page/shelf rows so cached
    full-membership snapshots never retain preview text for unshown rows."""
    if fetch_previews is None or not nodes:
        return
    ids = _collect_returned_session_ids(nodes)
    if not ids:
        return
    previews = fetch_previews(ids)
    if not previews:
        return
    for node in nodes:
        node["previewSessions"] = [
            {**r, "preview": previews.get(r["id"], r.get("preview", ""))}
            for r in node.get("previewSessions", ())
        ]
        node["shelfSessions"] = [
            {**r, "preview": previews.get(r["id"], r.get("preview", ""))}
            for r in node.get("shelfSessions", ())
        ]
        for repo in node.get("repos", ()):
            for group in repo.get("groups", ()):
                group["sessions"] = [
                    {**r, "preview": previews.get(r["id"], r.get("preview", ""))}
                    for r in group.get("sessions", ())
                ]


def build_paged_tree(
    build_fn: Callable[..., tuple[dict[str, Any], str | None]],
    *,
    profile_home: str,
    profile_name: str,
    per_project_limit: int,
    session_limit: int | None = None,
    pinned_ids: Any = None,
    running_ids: set[str] | None = None,
    fetch_previews: Callable[[list[str]], dict[str, str]] | None = None,
) -> tuple[dict[str, Any], str | None]:
    """Run one authoritative hydrated build, cache one bounded snapshot per profile, and slice
    every project to its newest ``per_project_limit`` chats + shelf + cursor."""
    limit = clamp_page_size(per_project_limit)
    pinned_set = _normalize_id_set(pinned_ids)
    running_set = set(running_ids or ())
    collected: dict[str, list[dict[str, Any]]] = {}
    fetched_count = [0]
    tree, active_id = build_fn(
        preview_limit=0,
        hydrate=True,
        session_limit=session_limit,
        include_discovered=True,
        include_pinned=True,
        include_lane_counts=True,
        include_preview=fetch_previews is None,
        collect_sessions=collected,
        fetched_count_out=fetched_count,
    )

    entries: dict[str, _ProjectEntry] = {}
    for node in tree["projects"]:
        pid = node["id"]
        ordered = collected.get(pid, [])
        entries[pid] = _ProjectEntry(
            full_node=node,
            ordered_sessions=ordered,
            snapshot_id=_project_snapshot_id(pid, node, ordered),
        )

    snapshot = _SnapshotData(
        created_at=time.monotonic(),
        session_limit=session_limit,
        truncated=session_limit is not None and fetched_count[0] >= session_limit,
        projects=entries,
    )
    _store_snapshot(_profile_key(profile_home, profile_name), snapshot, is_tree=True)

    paged_projects: list[dict[str, Any]] = []
    scoped_ids: list[str] = []
    seen_scoped: set[str] = set()
    for node in tree["projects"]:
        entry = entries[node["id"]]
        sliced = slice_project_page(
            entry.full_node,
            entry.ordered_sessions,
            limit=limit,
            cursor=None,
            snapshot_id=entry.snapshot_id,
            pinned_ids=pinned_set,
            running_ids=running_set,
            hydrate_lanes=False,
        )
        # When the global projects.tree scan hit session_limit, a project with <=limit rows
        # inside that window may still have older chats past the global cap. Omit hasMore so
        # Desktop leaves the project unhydrated and falls through to projects.project_sessions
        # (which queries the wider 5000-row window) on expand instead of locking hasMore=False.
        if snapshot.truncated and not sliced["hasMore"]:
            sliced["hasMore"] = None
            sliced["nextCursor"] = None
        paged_projects.append(sliced)
        for sid in sliced["sessionIds"]:
            if sid not in seen_scoped:
                seen_scoped.add(sid)
                scoped_ids.append(sid)

    _hydrate_node_previews(paged_projects, fetch_previews)
    stamp_profile(paged_projects, profile_name)
    return {"projects": paged_projects, "scoped_session_ids": scoped_ids}, active_id


def build_paged_project_sessions(
    build_fn: Callable[..., tuple[dict[str, Any], str | None]],
    *,
    profile_home: str,
    profile_name: str,
    project_id: str,
    limit: int | None,
    cursor: str | None,
    session_limit: int | None = None,
    pinned_ids: Any = None,
    running_ids: set[str] | None = None,
    fetch_previews: Callable[[list[str]], dict[str, str]] | None = None,
) -> dict[str, Any] | None:
    """Return one cursor-paged hydrated ``ProjectTreeNode`` for ``project_id`` (or None)."""
    page_size = clamp_page_size(limit)
    parsed_cursor = decode_cursor(cursor, project_id) if cursor is not None else None
    pinned_set = _normalize_id_set(pinned_ids)
    running_set = set(running_ids or ())
    key = _profile_key(profile_home, profile_name)

    entry: _ProjectEntry | None = None
    snapshot_id = ""
    if parsed_cursor is not None:
        hit = _lookup_snapshot(key, project_id, parsed_cursor.snapshot_id, session_limit)
        if hit is not None:
            entry, snapshot_id = hit

    if entry is None:
        collected: dict[str, list[dict[str, Any]]] = {}
        fetched_count = [0]
        tree, _active = build_fn(
            preview_limit=0,
            hydrate=True,
            session_limit=session_limit,
            include_discovered=False,
            only_project_id=project_id,
            include_pinned=True,
            include_lane_counts=True,
            include_preview=fetch_previews is None,
            collect_sessions=collected,
            fetched_count_out=fetched_count,
        )
        full_node = next(iter(tree["projects"]), None)
        if full_node is None:
            return None
        ordered = collected.get(project_id, [])
        snapshot_id = _project_snapshot_id(project_id, full_node, ordered)
        entry = _ProjectEntry(full_node=full_node, ordered_sessions=ordered, snapshot_id=snapshot_id)
        snapshot = _SnapshotData(
            created_at=time.monotonic(),
            session_limit=session_limit,
            truncated=session_limit is not None and fetched_count[0] >= session_limit,
            projects={project_id: entry},
        )
        _store_snapshot(key, snapshot, is_tree=False)

    sliced = slice_project_page(
        entry.full_node,
        entry.ordered_sessions,
        limit=page_size,
        cursor=parsed_cursor,
        snapshot_id=snapshot_id,
        pinned_ids=pinned_set,
        running_ids=running_set,
        hydrate_lanes=True,
    )
    _hydrate_node_previews([sliced], fetch_previews)
    stamp_profile([sliced], profile_name)
    return sliced


def running_session_ids_for_home(
    profile_home: str,
    db: Any = None,
    *,
    persistence: Any = None,
) -> set[str]:
    """Read-only snapshot of live running session keys owned by ``profile_home``
    (in-process legacy ``_sessions`` plus active canonical ``session_turn_leases``)."""
    from tui_gateway import server

    target = os.path.realpath(profile_home) if profile_home else ""
    default_home = os.path.realpath(str(server._hermes_home)) if server._hermes_home else ""
    running: set[str] = set()
    with server._sessions_lock:
        records = list(server._sessions.values())
    for rec in records:
        if not isinstance(rec, dict) or rec.get("_finalized") or not rec.get("running"):
            continue
        raw_home = rec.get("profile_home")
        rec_home = os.path.realpath(str(raw_home)) if raw_home else default_home
        if target and rec_home and rec_home != target:
            continue
        for field in ("session_key", "lineage_root_id"):
            val = rec.get(field)
            if isinstance(val, str) and val.strip():
                running.add(val.strip())
    if persistence is not None:
        with contextlib.suppress(Exception):
            for sid in persistence.coordination.list_active_turn_lease_ids():
                if sid:
                    running.add(str(sid))
    elif db is not None:
        persistence_for = getattr(server, "_persistence_for", None)
        if persistence_for is not None:
            with contextlib.suppress(Exception):
                with persistence_for(db) as store:
                    for sid in store.coordination.list_active_turn_lease_ids():
                        if sid:
                            running.add(str(sid))
    return running


def session_is_running_for_home(
    session: dict[str, Any],
    profile_home: str,
    *,
    persistence: Any = None,
) -> bool:
    """True iff ``session`` (or its lineage) matches a live running turn in ``profile_home``."""
    return _session_matches_ids(
        session,
        running_session_ids_for_home(profile_home, persistence=persistence),
    )


def _server_build_project_tree(server_mod: Any) -> Callable[..., tuple[dict[str, Any], str | None]]:
    fn = getattr(server_mod, "_build_project_tree", None)
    if fn is None:
        raise RuntimeError("_build_project_tree not registered on tui_gateway.server")
    return fn


def _fetch_previews_for_db(server_mod: Any, db: Any, session_ids: list[str]) -> dict[str, str]:
    from persistence.core.identity import SessionId

    persistence_for = getattr(server_mod, "_persistence_for", None)
    if persistence_for is None or not session_ids:
        return {}
    with persistence_for(db) as persistence:
        raw = persistence.sessions.previews_for([SessionId(sid) for sid in session_ids])
    return {str(sid): preview for sid, preview in raw.items()}


def handle_projects_tree_paged(rid: Any, params: dict[str, Any], db: Any) -> dict[str, Any]:
    """Handle opt-in paged ``projects.tree`` inside an already-bound ``_profile_db`` scope."""
    from tui_gateway import server

    profile_name = server._response_profile_name(params.get("profile"))
    profile_home = str(get_hermes_home())
    build_tree = _server_build_project_tree(server)
    raw_session_limit = params.get("session_limit")
    session_limit = int(raw_session_limit) if raw_session_limit is not None else None
    tree, active_id = build_paged_tree(
        lambda **kw: build_tree(db, **kw),
        profile_home=profile_home,
        profile_name=profile_name,
        per_project_limit=int(params["per_project_limit"]),
        session_limit=session_limit,
        pinned_ids=params.get("pinned_ids"),
        running_ids=running_session_ids_for_home(profile_home, db=db),
        fetch_previews=lambda sids: _fetch_previews_for_db(server, db, sids),
    )
    return server._ok(
        rid,
        {
            "projects": tree["projects"],
            "active_id": active_id,
            "scoped_session_ids": tree["scoped_session_ids"],
        },
    )


def handle_project_sessions_paged(
    rid: Any, params: dict[str, Any], db: Any, project_id: str,
) -> dict[str, Any]:
    """Handle opt-in cursor-paged ``projects.project_sessions`` inside ``_profile_db`` scope."""
    from tui_gateway import server

    profile_name = server._response_profile_name(params.get("profile"))
    profile_home = str(get_hermes_home())
    build_tree = _server_build_project_tree(server)
    raw_session_limit = params.get("session_limit")
    session_limit = int(raw_session_limit) if raw_session_limit is not None else None
    try:
        node = build_paged_project_sessions(
            lambda **kw: build_tree(db, **kw),
            profile_home=profile_home,
            profile_name=profile_name,
            project_id=project_id,
            limit=params.get("limit"),
            cursor=params.get("cursor"),
            session_limit=session_limit,
            pinned_ids=params.get("pinned_ids"),
            running_ids=running_session_ids_for_home(profile_home, db=db),
            fetch_previews=lambda sids: _fetch_previews_for_db(server, db, sids),
        )
    except InvalidCursorError as exc:
        return server._err(rid, 5063, str(exc))
    return server._ok(rid, {"project": node})
