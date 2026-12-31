"""Read-only multi-board queries for the ``kanban_query`` tool (SPEC.md §2).

Search tasks across boards or walk the dependency graph around a seed. Every
board is read through its own ``mode=ro`` connection with ``PRAGMA query_only=ON``;
this module never opens a write connection, never initializes or migrates a DB.
"""
from __future__ import annotations

import json
import logging
import os
import re
import sqlite3
from pathlib import Path
from typing import Any, Mapping

from hermes_cli.kanban_constants import VALID_STATUSES

logger = logging.getLogger(__name__)

KANBAN_QUERY_FIELDS = (
    "title", "status", "assignee", "priority", "tenant", "block_kind",
    "parents", "children", "unsatisfied_parents", "last_failure_error",
    "result_preview", "comment_count", "updated_at", "body_preview",
)
KANBAN_QUERY_DEFAULT_FIELDS = (
    "title", "status", "assignee", "priority", "block_kind",
    "parents", "children", "unsatisfied_parents",
)
KANBAN_QUERY_DEFAULT_LIMIT = 25
KANBAN_QUERY_MAX_LIMIT = 100
KANBAN_QUERY_MAX_OFFSET = 10_000
KANBAN_QUERY_DEFAULT_DEPTH = 1
KANBAN_QUERY_MAX_DEPTH = 3
KANBAN_QUERY_MAX_CHARS = 40_000
KANBAN_QUERY_NEIGHBOURS_MAX = 12
KANBAN_QUERY_TITLE_CHARS = 160
KANBAN_QUERY_PREVIEW_CHARS = 180
KANBAN_QUERY_BODY_PREVIEW_CHARS = 220

_SEED_RE = re.compile(r"^t_[0-9a-f]{8}$")
_INT_RE = re.compile(r"^[+-]?[0-9]+$")
_BOARDS_MSG = "boards must be a slug, 'current', 'all', or a non-empty list of slugs"
_FIELDS_MSG = "fields must be a non-empty list of: " + ", ".join(KANBAN_QUERY_FIELDS)
_STATUS_MSG = "status must be one of: " + ", ".join(sorted(VALID_STATUSES))
_INVALID = object()
_DETAIL_COLUMNS = (
    "id, title, status, assignee, priority, tenant, block_kind, last_failure_error, "
    "result, body, COALESCE(last_heartbeat_at, completed_at, started_at, created_at) AS ts"
)
_UNSATISFIED_SQL = (
    "EXISTS (SELECT 1 FROM task_links l JOIN tasks p ON p.id = l.parent_id "
    "WHERE l.child_id = t.id AND p.status NOT IN ('done','archived'))"
)


def _fail(error: str, errors: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    return {"ok": False, "error": error, "errors": list(errors or ())}


# --- Coercion and previews ---------------------------------------------------

def _coerce_bool(raw: Any) -> Any:
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, int):
        return True if raw == 1 else (False if raw == 0 else _INVALID)
    if isinstance(raw, str):
        text = raw.strip().lower()
        if text in ("true", "1", "yes"):
            return True
        if text in ("false", "0", "no"):
            return False
    return _INVALID


def _coerce_int(raw: Any) -> int | None:
    if isinstance(raw, bool):
        return None
    if isinstance(raw, int):
        return raw
    if isinstance(raw, float):
        return int(raw) if raw.is_integer() else None
    if isinstance(raw, str) and _INT_RE.match(raw.strip()):
        return int(raw.strip())
    return None


def _esc_like(text: str) -> str:
    return text.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def _preview(value: Any, limit: int) -> str | None:
    if value is None:
        return None
    text = " ".join(str(value).split())
    if len(text) > limit:
        return text[: limit - 1].rstrip() + "…"
    return text


def _compact(resp: dict[str, Any]) -> str:
    return json.dumps(resp, ensure_ascii=False, separators=(",", ":"))


# --- Validation --------------------------------------------------------------

def _validate_boards(raw: Any) -> str | None:
    if raw is None:
        return None
    if isinstance(raw, str):
        return None if raw.strip() else _BOARDS_MSG
    if isinstance(raw, list):
        if not raw:
            return _BOARDS_MSG
        if any(not isinstance(entry, str) for entry in raw):
            return "boards entries must be strings"
        return None
    return _BOARDS_MSG


def _check_boards(args: Mapping[str, Any], params: dict[str, Any]) -> str | None:
    raw = args.get("boards")
    error = _validate_boards(raw)
    if error:
        return error
    params["boards"] = raw
    return None


def _check_seed(args: Mapping[str, Any], params: dict[str, Any]) -> str | None:
    raw = args.get("seed")
    params["seed"] = None
    if raw is None:
        return None
    seed = raw.strip() if isinstance(raw, str) else ""
    if not seed or not _SEED_RE.match(seed):
        return "seed must be a task id like t_0123abcd"
    params["seed"] = seed
    return None


def _check_graph_options(args: Mapping[str, Any], params: dict[str, Any]) -> str | None:
    params["depth"] = KANBAN_QUERY_DEFAULT_DEPTH
    if args.get("depth") is not None:
        depth = _coerce_int(args["depth"])
        if depth is None or not 0 <= depth <= KANBAN_QUERY_MAX_DEPTH:
            return "depth must be an integer between 0 and 3"
        params["depth"] = depth
    params["direction"] = "both"
    if args.get("direction") is not None:
        if args["direction"] not in ("parents", "children", "both"):
            return "direction must be one of: parents, children, both"
        params["direction"] = args["direction"]
    return None


def _check_status(args: Mapping[str, Any], params: dict[str, Any]) -> str | None:
    params["status"] = None
    raw = args.get("status")
    if raw is None:
        return None
    if isinstance(raw, str):
        entries: list[Any] = [raw]
    elif isinstance(raw, list):
        entries = raw
    else:
        return _STATUS_MSG
    if not entries:
        return "status must not be empty"
    statuses: list[str] = []
    for entry in entries:
        if not isinstance(entry, str) or entry not in VALID_STATUSES:
            return _STATUS_MSG
        if entry not in statuses:
            statuses.append(entry)
    params["status"] = statuses
    return None


def _check_text_filters(args: Mapping[str, Any], params: dict[str, Any]) -> str | None:
    for name in ("assignee", "tenant"):
        raw = args.get(name)
        if raw is None:
            params[name] = None
        elif not isinstance(raw, str):
            return f"{name} must be a string"
        else:
            params[name] = raw.strip() or None
    raw_search = args.get("search")
    if raw_search is None:
        params["search"] = None
    elif not isinstance(raw_search, str):
        return "search must be a string"
    else:
        params["search"] = raw_search or None
    return None


def _check_bool_option(args: Mapping[str, Any], name: str, default: Any) -> tuple[Any, str | None]:
    if args.get(name) is None:
        return default, None
    value = _coerce_bool(args[name])
    if value is _INVALID:
        return default, f"{name} must be a boolean"
    return value, None


def _check_fields(args: Mapping[str, Any], params: dict[str, Any]) -> str | None:
    raw = args.get("fields")
    if raw is None:
        params["fields"] = KANBAN_QUERY_DEFAULT_FIELDS
        return None
    if (not isinstance(raw, list) or not raw
            or any(not isinstance(name, str) or name not in KANBAN_QUERY_FIELDS for name in raw)):
        return _FIELDS_MSG
    wanted = set(raw)
    params["fields"] = tuple(name for name in KANBAN_QUERY_FIELDS if name in wanted)
    return None


def _check_paging(args: Mapping[str, Any], params: dict[str, Any]) -> str | None:
    params["limit"] = KANBAN_QUERY_DEFAULT_LIMIT
    if args.get("limit") is not None:
        limit = _coerce_int(args["limit"])
        if limit is None or not 1 <= limit <= KANBAN_QUERY_MAX_LIMIT:
            return "limit must be an integer between 1 and 100"
        params["limit"] = limit
    params["offset"] = 0
    if args.get("offset") is not None:
        offset = _coerce_int(args["offset"])
        if offset is None or not 0 <= offset <= KANBAN_QUERY_MAX_OFFSET:
            return f"offset must be an integer between 0 and {KANBAN_QUERY_MAX_OFFSET}"
        params["offset"] = offset
    return None


def _check_output_options(args: Mapping[str, Any], params: dict[str, Any]) -> str | None:
    for name, default in (("include_archived", False), ("has_unsatisfied_parents", None),
                          ("include_edges", True)):
        value, error = _check_bool_option(args, name, default)
        if error:
            return error
        params[name] = value
    return _check_fields(args, params) or _check_paging(args, params)


def _validate_search_params(args: Mapping[str, Any]) -> tuple[dict[str, Any], str | None]:
    params: dict[str, Any] = {}
    for check in (_check_boards, _check_seed, _check_graph_options, _check_status,
                  _check_text_filters, _check_output_options):
        error = check(args, params)
        if error:
            return params, error
    return params, None


# --- Worker scope guard and board resolution ---------------------------------

def _expected_db_path(slug: str) -> Path:
    """Physical DB path of ``slug``, ignoring ``HERMES_KANBAN_DB``-style pins."""
    from hermes_cli import kanban_db as kb

    return kb._board_path(None, slug, ("kanban.db",), "kanban.db")


def _pinned_board_for_db_path() -> str | None:
    """Board slug owning the inherited ``HERMES_KANBAN_DB`` pin, if any."""
    from hermes_cli import kanban_db as kb

    raw = os.environ.get("HERMES_KANBAN_DB", "").strip()
    if not raw:
        return None
    try:
        target = Path(raw).expanduser().resolve()
    except OSError:
        return None
    for meta in kb.list_boards(include_archived=True):
        slug = meta["slug"]
        try:
            if _expected_db_path(slug).expanduser().resolve() == target:
                return slug
        except OSError:
            continue
    return None


def _dispatcher_worker_pinned_slug() -> str | None:
    """Slug pinned by a dispatcher-spawned worker (``HERMES_KANBAN_TASK`` + board)."""
    from hermes_cli import kanban_db as kb

    if not os.environ.get("HERMES_KANBAN_TASK", "").strip():
        return None
    raw = os.environ.get("HERMES_KANBAN_BOARD", "").strip()
    if not raw:
        return None
    try:
        return kb._normalize_board_slug(raw)
    except ValueError:
        return None


def _worker_pinned_board(boards: Any) -> tuple[str | None, dict[str, Any] | None]:
    """Pinned board for a dispatcher worker or a pinned delegated descendant."""
    from hermes_cli import kanban_db as kb

    delegated_pin = False
    if not os.environ.get("HERMES_KANBAN_TASK", "").strip():
        pin = os.environ.get("HERMES_KANBAN_DB", "").strip()
        if not pin or not kb._explicit_board_intent_pinned():
            return None, None
        delegated_pin = True
    raw = os.environ.get("HERMES_KANBAN_BOARD", "").strip()
    if raw:
        try:
            pinned = kb._normalize_board_slug(raw)
        except ValueError:
            pinned = None
        if not pinned:
            return None, _fail(f"worker board pin is invalid: {raw}")
    elif delegated_pin:
        pinned = _pinned_board_for_db_path() or kb.get_current_board()
    else:
        pinned = kb.get_current_board()
    allowed = {"current", pinned}
    if boards is None:
        return pinned, None
    if isinstance(boards, str):
        if boards.strip().lower() in allowed:
            return pinned, None
    elif all(isinstance(entry, str) and entry.strip().lower() in allowed for entry in boards):
        return pinned, None
    return None, _fail(f"boards is restricted to the worker's pinned board ({pinned})")


def _resolve_token(token: Any) -> tuple[str, dict[str, Any] | None]:
    from hermes_cli import kanban_db as kb

    try:
        slug = kb._normalize_board_slug(token)
    except ValueError:
        slug = None
    if not slug:
        return "", {"board": token, "error": "invalid board slug"}
    if kb.read_board_metadata(slug).get("archived"):
        return "", {"board": slug, "error": "board is archived"}
    if not kb.board_exists(slug):
        return "", {"board": slug, "error": "board not found"}
    path = kb.kanban_db_path(slug)
    if not path.is_file():
        return "", {"board": slug, "error": "board database not found"}
    try:
        expected = _expected_db_path(slug).expanduser().resolve()
        actual = path.expanduser().resolve()
    except OSError:
        expected = actual = None
    if expected is not None and actual != expected:
        # A dispatcher worker's HERMES_KANBAN_DB may be a user pin (documented
        # highest precedence) that is not the board's canonical path. Trust it
        # for the pinned slug unless it is another board's database: that case
        # stays refused, as does any mismatch in a delegated descendant.
        if (_dispatcher_worker_pinned_slug() != slug
                or _pinned_board_for_db_path() is not None):
            return "", {"board": slug, "error": "board database path mismatch"}
    return slug, None


def _resolve_boards(boards: Any, *, pinned: str | None = None) -> tuple[list[str], list[dict[str, Any]]]:
    from hermes_cli import kanban_db as kb

    if pinned is not None:
        tokens: list[Any] = [pinned]
    elif boards is None:
        tokens = [kb.get_current_board()]
    elif isinstance(boards, str):
        tokens = [boards]
    else:
        tokens = list(boards)

    slugs: list[str] = []
    errors: list[dict[str, Any]] = []
    seen_tokens: set[str] = set()

    def add_slug(slug: str) -> None:
        if slug not in slugs:
            slugs.append(slug)

    for token in tokens:
        key = token.strip().lower()
        if key in seen_tokens:
            continue
        seen_tokens.add(key)
        if pinned is None and key == "all":
            for meta in kb.list_boards(include_archived=False):
                if kb.kanban_db_path(meta["slug"]).is_file():
                    add_slug(meta["slug"])
            continue
        if pinned is None and key == "current":
            token = kb.get_current_board()
        slug, error = _resolve_token(token)
        if error:
            errors.append(error)
        else:
            add_slug(slug)
    return slugs, errors


# --- Read-only connection ----------------------------------------------------

def _connect_ro(path: Path) -> sqlite3.Connection:
    from hermes_cli import kanban_db as kb

    conn = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    conn.text_factory = kb._lossy_text
    conn.execute("PRAGMA query_only=ON")
    # Keep selection, node details and edges on one board snapshot until close.
    conn.execute("BEGIN")
    return conn


# --- Nodes and edges ---------------------------------------------------------

def _board_nodes(conn: sqlite3.Connection, slug: str, ids: list[str],
                 fields: tuple[str, ...]) -> list[dict[str, Any]]:
    if not ids:
        return []
    placeholders = ",".join("?" * len(ids))
    rows = {
        row["id"]: row
        for row in conn.execute(
            f"SELECT {_DETAIL_COLUMNS} FROM tasks WHERE id IN ({placeholders})", ids)
    }
    nodes = []
    for tid in ids:
        row = rows.get(tid)
        if row is None:
            continue
        node: dict[str, Any] = {"id": tid, "board": slug}
        for field in fields:
            node[field] = _node_field(conn, tid, field, row)
        nodes.append(node)
    return nodes


def _node_field(conn: sqlite3.Connection, tid: str, field: str, row: sqlite3.Row) -> Any:
    if field == "title":
        return _preview(row["title"], KANBAN_QUERY_TITLE_CHARS)
    if field == "status":
        return row["status"]
    if field == "assignee":
        return row["assignee"]
    if field == "priority":
        value = _coerce_int(row["priority"])
        return 0 if value is None else value
    if field == "tenant":
        return row["tenant"]
    if field == "block_kind":
        return row["block_kind"]
    if field == "parents":
        return [r[0] for r in conn.execute(
            "SELECT l.parent_id FROM task_links l JOIN tasks p ON p.id = l.parent_id "
            "WHERE l.child_id = ? ORDER BY l.parent_id LIMIT ?",
            (tid, KANBAN_QUERY_NEIGHBOURS_MAX))]
    if field == "children":
        return [r[0] for r in conn.execute(
            "SELECT l.child_id FROM task_links l JOIN tasks c ON c.id = l.child_id "
            "WHERE l.parent_id = ? ORDER BY l.child_id LIMIT ?",
            (tid, KANBAN_QUERY_NEIGHBOURS_MAX))]
    if field == "unsatisfied_parents":
        return [{"id": r[0], "status": r[1]} for r in conn.execute(
            "SELECT p.id, p.status FROM task_links l JOIN tasks p ON p.id = l.parent_id "
            "WHERE l.child_id = ? AND p.status NOT IN ('done','archived') "
            "ORDER BY p.id LIMIT ?",
            (tid, KANBAN_QUERY_NEIGHBOURS_MAX))]
    if field == "last_failure_error":
        return _preview(row["last_failure_error"], KANBAN_QUERY_PREVIEW_CHARS)
    if field == "result_preview":
        return _preview(row["result"], KANBAN_QUERY_PREVIEW_CHARS)
    if field == "comment_count":
        return conn.execute(
            "SELECT COUNT(*) FROM task_comments WHERE task_id = ?", (tid,)).fetchone()[0]
    if field == "updated_at":
        from hermes_cli import kanban_db as kb

        return kb._to_epoch(row["ts"])
    return _preview(row["body"], KANBAN_QUERY_BODY_PREVIEW_CHARS)


def _board_edges(conn: sqlite3.Connection, slug: str, ids: list[str]) -> list[dict[str, str]]:
    if not ids:
        return []
    placeholders = ",".join("?" * len(ids))
    page = set(ids)
    rows = conn.execute(
        f"SELECT parent_id, child_id FROM task_links "
        f"WHERE parent_id IN ({placeholders}) AND child_id IN ({placeholders})",
        [*ids, *ids])
    return [
        {"board": slug, "parent": row[0], "child": row[1]}
        for row in rows
        if row[0] in page and row[1] in page
    ]


# --- Cap ---------------------------------------------------------------------

def _finalize(resp: dict[str, Any], offset: int) -> dict[str, Any]:
    counts = resp["counts"]
    total = counts["total"]
    nodes = resp["nodes"]

    def recompute() -> None:
        returned = len(nodes)
        truncated = offset + returned < total
        counts["returned"] = returned
        counts["truncated"] = truncated
        resp["truncated"] = truncated
        resp["next_offset"] = offset + returned if truncated else None

    recompute()
    while len(_compact(resp)) > KANBAN_QUERY_MAX_CHARS and len(nodes) > 1:
        nodes.pop()
        keep = {(node["board"], node["id"]) for node in nodes}
        resp["edges"] = [
            edge for edge in resp["edges"]
            if (edge["board"], edge["parent"]) in keep and (edge["board"], edge["child"]) in keep
        ]
        recompute()
    if len(_compact(resp)) > KANBAN_QUERY_MAX_CHARS:
        return _fail("response exceeds 40000 characters")
    return resp


# --- Search mode -------------------------------------------------------------

def _search_where(params: dict[str, Any]) -> tuple[str, list[Any]]:
    clauses: list[str] = []
    sql_params: list[Any] = []
    if params["status"]:
        clauses.append("t.status IN (" + ",".join("?" * len(params["status"])) + ")")
        sql_params.extend(params["status"])
    elif not params["include_archived"]:
        clauses.append("t.status != 'archived'")
    if params["assignee"] is not None:
        clauses.append("t.assignee = ?")
        sql_params.append(params["assignee"])
    if params["tenant"] is not None:
        clauses.append("t.tenant = ?")
        sql_params.append(params["tenant"])
    if params["search"] is not None:
        pattern = "%" + _esc_like(params["search"]) + "%"
        clauses.append("(t.title LIKE ? ESCAPE '\\' OR t.body LIKE ? ESCAPE '\\')")
        sql_params.extend((pattern, pattern))
    if params["has_unsatisfied_parents"] is not None:
        clauses.append(_UNSATISFIED_SQL if params["has_unsatisfied_parents"] else "NOT " + _UNSATISFIED_SQL)
    return (" AND ".join(clauses) if clauses else "1=1"), sql_params


def _search(params: dict[str, Any], slugs: list[str], errors: list[dict[str, Any]]) -> dict[str, Any]:
    from hermes_cli import kanban_db as kb

    conns: dict[str, sqlite3.Connection] = {}
    try:
        where, sql_params = _search_where(params)
        board_counts: dict[str, int] = {}
        merged: list[tuple[int, int, str, str]] = []
        for slug in slugs:
            try:
                conn = _connect_ro(kb.kanban_db_path(slug))
            except Exception:
                logger.debug("kanban_query: cannot open board %s", slug, exc_info=True)
                errors.append({"board": slug, "error": "board read failed"})
                continue
            board_rows: list[tuple[int, int, str, str]] = []
            try:
                count = conn.execute(
                    f"SELECT COUNT(*) FROM tasks t WHERE {where}", sql_params).fetchone()[0]
                rows = conn.execute(
                    "SELECT t.id, t.priority, COALESCE(t.last_heartbeat_at, t.completed_at, "
                    f"t.started_at, t.created_at) AS ts FROM tasks t WHERE {where}",
                    sql_params).fetchall()
                for row in rows:
                    priority = _coerce_int(row["priority"])
                    ts = kb._to_epoch(row["ts"])
                    board_rows.append((
                        -(0 if priority is None else priority),
                        0 if ts is None else ts,
                        slug,
                        row["id"],
                    ))
            except Exception:
                logger.debug("kanban_query: board %s read failed", slug, exc_info=True)
                conn.close()
                errors.append({"board": slug, "error": "board read failed"})
                continue
            conns[slug] = conn
            board_counts[slug] = count
            merged.extend(board_rows)

        if not conns:
            return _fail("no readable boards", errors)

        merged.sort()
        offset, limit = params["offset"], params["limit"]
        while True:
            page = merged[offset:offset + limit]
            page_ids: dict[str, list[str]] = {}
            for _, _, slug, tid in page:
                page_ids.setdefault(slug, []).append(tid)
            node_map: dict[tuple[str, str], dict[str, Any]] = {}
            edges: list[dict[str, str]] = []
            failed: set[str] = set()
            for slug, ids in page_ids.items():
                try:
                    board_nodes = _board_nodes(conns[slug], slug, ids, params["fields"])
                    board_edges = _board_edges(conns[slug], slug, ids) if params["include_edges"] else []
                except Exception:
                    logger.debug("kanban_query: board %s details read failed", slug, exc_info=True)
                    failed.add(slug)
                    continue
                for node in board_nodes:
                    node_map[(slug, node["id"])] = node
                edges.extend(board_edges)
            if not failed:
                break
            for slug in failed:
                conns.pop(slug).close()
                board_counts.pop(slug, None)
                errors.append({"board": slug, "error": "board read failed"})
            merged = [entry for entry in merged if entry[2] not in failed]
            if not board_counts:
                return _fail("no readable boards", errors)
        edges.sort(key=lambda edge: (edge["board"], edge["parent"], edge["child"]))
        nodes = [node_map[(slug, tid)] for _, _, slug, tid in page if (slug, tid) in node_map]
        resp = {
            "ok": True,
            "pattern": "search",
            "nodes": nodes,
            "edges": edges,
            "counts": {"total": sum(board_counts.values()), "returned": len(nodes), "truncated": False},
            "boards": {slug: board_counts[slug] for slug in sorted(board_counts)},
            "truncated": False,
            "next_offset": None,
            "errors": errors,
        }
        return _finalize(resp, offset)
    finally:
        for conn in conns.values():
            conn.close()


# --- Graph mode --------------------------------------------------------------

def _neighbours(conn: sqlite3.Connection, select_col: str, match_col: str, frontier: set[str]) -> set[str]:
    ids = sorted(frontier)
    placeholders = ",".join("?" * len(ids))
    rows = conn.execute(
        f"SELECT DISTINCT l.{select_col} FROM task_links l "
        f"JOIN tasks t ON t.id = l.{select_col} WHERE l.{match_col} IN ({placeholders})", ids)
    return {row[0] for row in rows}


def _graph(params: dict[str, Any], slugs: list[str], errors: list[dict[str, Any]]) -> dict[str, Any]:
    from hermes_cli import kanban_db as kb

    seed = params["seed"]
    conns: dict[str, sqlite3.Connection] = {}
    try:
        for slug in slugs:
            try:
                conns[slug] = _connect_ro(kb.kanban_db_path(slug))
            except Exception:
                logger.debug("kanban_query: cannot open board %s", slug, exc_info=True)
                errors.append({"board": slug, "error": "board read failed"})
        if errors:
            return _fail("graph query requires every selected board readable", errors)

        hits: list[str] = []
        for slug in slugs:
            try:
                if conns[slug].execute("SELECT 1 FROM tasks WHERE id = ?", (seed,)).fetchone():
                    hits.append(slug)
            except Exception:
                logger.debug("kanban_query: board %s read failed", slug, exc_info=True)
                errors.append({"board": slug, "error": "board read failed"})
        if errors:
            return _fail("graph query requires every selected board readable", errors)
        if not hits:
            return _fail(f"seed {seed} not found in: {', '.join(slugs)}")
        if len(hits) > 1:
            return _fail(
                f"seed {seed} exists on multiple boards: {', '.join(sorted(hits))}; "
                "pass boards to select one")

        board = hits[0]
        conn = conns[board]
        try:
            visited = {seed}
            frontier = {seed}
            for _ in range(params["depth"]):
                if not frontier:
                    break
                found: set[str] = set()
                if params["direction"] in ("parents", "both"):
                    found |= _neighbours(conn, "parent_id", "child_id", frontier)
                if params["direction"] in ("children", "both"):
                    found |= _neighbours(conn, "child_id", "parent_id", frontier)
                frontier = found - visited
                visited |= frontier

            order = [seed] + sorted(visited - {seed})
            offset, limit = params["offset"], params["limit"]
            page = order[offset:offset + limit]
            nodes = _board_nodes(conn, board, page, params["fields"])
            edges = _board_edges(conn, board, page) if params["include_edges"] else []
        except Exception:
            logger.debug("kanban_query: board %s details read failed", board, exc_info=True)
            errors.append({"board": board, "error": "board read failed"})
            return _fail("graph query requires every selected board readable", errors)
        resp = {
            "ok": True,
            "pattern": "graph",
            "seed": seed,
            "board": board,
            "nodes": nodes,
            "edges": edges,
            "counts": {"total": len(visited), "returned": len(nodes), "truncated": False},
            "boards": {board: len(visited)},
            "truncated": False,
            "next_offset": None,
            "errors": errors,
        }
        return _finalize(resp, offset)
    finally:
        for conn in conns.values():
            conn.close()


# --- Entry point -------------------------------------------------------------

def query_kanban(args: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Validate, read and answer; never raises for a contract error (D-13)."""
    try:
        raw = dict(args or {})
        params, error = _validate_search_params(raw)
        if error:
            return _fail(error)

        pinned, refusal = _worker_pinned_board(params["boards"])
        if refusal is not None:
            return refusal

        slugs, errors = _resolve_boards(params["boards"], pinned=pinned)
        if not slugs:
            return _fail("no readable boards", errors)
        if params["seed"] is not None:
            return _graph(params, slugs, errors)
        return _search(params, slugs, errors)
    except Exception:
        logger.exception("kanban_query failed")
        return _fail("kanban query failed")
