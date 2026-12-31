#!/usr/bin/env python3
"""
SQLite Query Tool - Safe, parameterized SQLite queries

Reads (SELECT / EXPLAIN / read-only PRAGMA) run on a read-only connection by default.
Mutating statements (INSERT / UPDATE / DELETE and mutating PRAGMA) are routed through the
shared approval gate (which honors the operator's configured approval policy), are contained
to working_dir, and refuse paths blocked by the shared read guard (Hermes credential/state
files, project .env). With no interactive/gateway approver and no unattended policy, gate
calls fail closed instead of running the write. Every statement runs under a real execution
deadline (SQLite progress handler). Result sets are bounded by row and byte budgets.
"""

import json
import os
import re
import sqlite3
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

MAX_RESULT_ROWS = 1000
MAX_RESULT_BYTES = 1_000_000


def _dict_factory(cursor: sqlite3.Cursor, row: tuple) -> dict:
    """Convert SQLite row to dictionary."""
    return {col[0]: row[i] for i, col in enumerate(cursor.description)}


def _row_bytes(row: Any) -> int:
    return len(json.dumps(row, ensure_ascii=False, default=str).encode("utf-8"))


def _collect_rows(
    cursor: sqlite3.Cursor,
    *,
    max_rows: Optional[int] = None,
    max_bytes: Optional[int] = None,
    drain_remaining: bool = False,
) -> tuple[list[dict], bool, Optional[str]]:
    """Fetch rows incrementally under row/byte budgets, returning (rows, truncated, reason)."""
    max_rows = MAX_RESULT_ROWS if max_rows is None else max_rows
    max_bytes = MAX_RESULT_BYTES if max_bytes is None else max_bytes
    rows: list[dict] = []
    total_bytes = 0
    truncated = False
    reason: Optional[str] = None
    while True:
        row = cursor.fetchone()
        if row is None:
            break
        if not truncated:
            size = _row_bytes(row)
            if len(rows) >= max_rows:
                truncated, reason = True, "row_limit"
            elif total_bytes + size > max_bytes:
                truncated, reason = True, "byte_limit"
            else:
                rows.append(row)
                total_bytes += size
        if truncated and not drain_remaining:
            break
    return rows, truncated, reason


def _resolve_db_path(db_path: str, working_dir: Optional[str] = None) -> tuple[Optional[str], Optional[str]]:
    """Validate *db_path* is contained in *working_dir* (default cwd) and not read-denied.

    Relative paths resolve against *working_dir* (not the process cwd when they differ).
    Returns ``(abs_path, None)`` or ``(None, error_message)``.
    """
    if not db_path:
        return None, "Invalid database path"
    root = working_dir if working_dir is not None else os.getcwd()
    base = os.path.realpath(os.path.abspath(root))
    candidate = db_path if os.path.isabs(db_path) else os.path.join(root, db_path)
    abs_path = os.path.realpath(os.path.abspath(candidate))
    try:
        Path(abs_path).relative_to(Path(base))
    except ValueError:
        return None, (
            f"Path validation failed: {db_path} resolves outside the working "
            f"directory ({root}). Use a database path within the working directory."
        )
    try:
        from agent.file_safety import get_read_block_error
        blocked = get_read_block_error(abs_path)
    except Exception:
        blocked = None
    if blocked:
        return None, f"Blocked database path: {blocked}"
    return abs_path, None


_READ_ONLY_PRAGMAS = frozenset({
    "table_info", "table_xinfo", "table_list", "index_list", "index_info", "index_xinfo",
    "foreign_key_list", "database_list", "collation_list", "function_list", "module_list",
    "pragma_list", "compile_options", "integrity_check", "quick_check", "foreign_key_check",
})


def _strip_leading_sql_comments(sql: str) -> str:
    s = sql.lstrip()
    while True:
        if s.startswith("--"):
            nl = s.find("\n")
            s = "" if nl == -1 else s[nl + 1:].lstrip()
        elif s.startswith("/*"):
            end = s.find("*/")
            s = "" if end == -1 else s[end + 2:].lstrip()
        else:
            return s


def _classify_statement(query: str) -> tuple[str, str]:
    """Return ``(kind, keyword)`` where kind is ``read``, ``write`` or ``blocked``.

    * ``SELECT`` / ``EXPLAIN`` are reads.
    * ``PRAGMA`` is a read unless it assigns a value (``=``) or uses the argument form
      for a non-read-only pragma (e.g. ``PRAGMA journal_mode(OFF)``).
    * ``INSERT`` / ``UPDATE`` / ``DELETE`` are writes (approval required).
    * Everything else (DROP, CREATE, ALTER, ATTACH, VACUUM, ...) is blocked.
    """
    stripped = _strip_leading_sql_comments(query)
    m = re.match(r"\s*([A-Za-z_]+)", stripped)
    keyword = m.group(1).upper() if m else ""
    if not keyword:
        return "blocked", ""
    if keyword in ("SELECT", "EXPLAIN", "WITH"):
        # WITH (common table expression) runs on the read-only connection, so a CTE that
        # tries INSERT/UPDATE/DELETE fails with "readonly database" instead of mutating.
        return "read", keyword
    if keyword == "PRAGMA":
        rest = stripped[m.end():].strip().rstrip(";").strip()
        pm = re.match(r"^(?:\w+\s*\.\s*)?(\w+)\s*(.*)$", rest, re.DOTALL)
        if not pm:
            return "blocked", keyword
        name, arg = pm.group(1).lower(), pm.group(2).strip()
        if "=" in arg:
            return "write", keyword
        if arg.startswith("("):
            return ("read" if name in _READ_ONLY_PRAGMAS else "write"), keyword
        return "read", keyword
    if keyword in ("INSERT", "UPDATE", "DELETE"):
        return "write", keyword
    return "blocked", keyword


def _approve_mutation(abs_path: str, keyword: str) -> Optional[str]:
    """Return None when the shared approval gate approves a write, else a denial message.

    The shared gate honors the configured approval policy (yolo / approvals.mode: off /
    unattended approve modes may auto-approve, matching every other gated action). A
    non-interactive, non-gateway caller with no approver and no approving unattended
    context fails closed instead of running the write.
    """
    try:
        from approval.gate import _run_approval_gate
    except Exception as exc:
        return f"BLOCKED: sqlite_query write approval gate unavailable ({exc})"
    description = (
        f"Allow sqlite_query to run a mutating SQLite statement ({keyword}) on {abs_path}?"
    )
    result = _run_approval_gate(
        pattern_key=f"sqlite_query:write:{keyword.lower()}",
        description=description,
        display_target=f"sqlite_query: {keyword} on {os.path.basename(abs_path)}",
        subject="sqlite_query write requires approval",
        noun="database writes",
        advice="Use the terminal tool to run the statement so the approval gate can review it.",
        autoapprove_log_prefix="sqlite_query write in non-interactive non-gateway context",
        fail_closed_when_no_human=True,
        no_human_block_message=(
            "BLOCKED: sqlite_query write requires approval but no interactive user or "
            "gateway is present to approve it."
        ),
    )
    if result.get("approved"):
        return None
    return result.get("message") or "denied by user"


def sqlite_query(
    db_path: str,
    query: str,
    params: Optional[dict[str, Any]] = None,
    fetch: str = "all",
    timeout: float = 10.0,
    working_dir: Optional[str] = None,
    task_id: Optional[str] = None,
) -> str:
    """
    Execute safe, parameterized SQLite queries.

    Args:
        db_path: Path to SQLite database file (must resolve inside working_dir)
        query: SQL query with optional named parameters (:key)
        params: Parameter values for the query (dict with :key keys)
        fetch: Fetch mode: "all", "one", or "none"
        timeout: Execution timeout in seconds (enforced with a SQLite progress handler,
            and used as the busy/lock timeout)
        working_dir: Directory that db_path must stay inside (default: process cwd)

    Returns:
        JSON string with query results
    """
    abs_path, path_error = _resolve_db_path(db_path, working_dir=working_dir)
    if path_error:
        return json.dumps({"success": False, "error": path_error})
    assert abs_path is not None

    if not os.path.exists(abs_path):
        return json.dumps({
            "success": False,
            "error": f"Database not found: {db_path}",
        })

    if not os.path.isfile(abs_path):
        return json.dumps({
            "success": False,
            "error": f"Not a file: {db_path}",
        })

    MAX_DB_SIZE = 500 * 1024 * 1024
    file_size = os.path.getsize(abs_path)
    if file_size > MAX_DB_SIZE:
        return json.dumps({
            "success": False,
            "error": f"Database too large: {file_size / (1024*1024):.1f}MB (max 500MB)",
        })

    if not query.strip():
        return json.dumps({
            "success": False,
            "error": "Empty query",
        })

    kind, keyword = _classify_statement(query)
    if kind == "blocked":
        return json.dumps({
            "success": False,
            "error": (
                "Only SELECT, EXPLAIN, PRAGMA, INSERT, UPDATE, DELETE queries allowed. "
                f"Got: {keyword or 'empty'}"
            ),
        })

    if fetch not in ("all", "one", "none"):
        return json.dumps({
            "success": False,
            "error": "fetch must be 'all', 'one', or 'none'",
        })

    if kind == "write":
        denial = _approve_mutation(abs_path, keyword)
        if denial:
            return json.dumps({
                "success": False,
                "error": denial,
                "approval_required": True,
                "statement_type": keyword,
            })

    try:
        timeout_val = float(timeout)
    except (TypeError, ValueError):
        timeout_val = 10.0
    if timeout_val <= 0:
        timeout_val = 10.0

    conn = None
    try:
        if kind == "read":
            # Open read-only at the SQLite level too: a misclassified statement cannot write.
            uri = Path(abs_path).as_uri() + "?mode=ro"
            conn = sqlite3.connect(uri, uri=True, timeout=timeout_val)
        else:
            conn = sqlite3.connect(abs_path, timeout=timeout_val)
        conn.row_factory = _dict_factory
        cursor = conn.cursor()

        # Real execution deadline for execute + fetch (not just a busy/lock timeout):
        # returning non-zero from the progress handler aborts the running statement.
        deadline = time.monotonic() + timeout_val

        def _progress() -> int:
            return 1 if time.monotonic() > deadline else 0

        conn.set_progress_handler(_progress, 1000)

        cursor.execute(query, params or {})

        result: dict[str, Any] = {"success": True, "read_only": kind == "read", "truncated": False}

        if kind == "read":
            if fetch == "all":
                rows, truncated, reason = _collect_rows(cursor)
                result["rows"] = rows
                result["count"] = len(rows)
                if truncated:
                    result["truncated"] = True
                    result["truncation_reason"] = reason
                    result["max_rows"] = MAX_RESULT_ROWS
                    result["max_bytes"] = MAX_RESULT_BYTES
            elif fetch == "one":
                row = cursor.fetchone()
                if row is not None and _row_bytes(row) > MAX_RESULT_BYTES:
                    result["row"] = None
                    result["count"] = 0
                    result["truncated"] = True
                    result["truncation_reason"] = "byte_limit"
                    result["max_bytes"] = MAX_RESULT_BYTES
                else:
                    result["row"] = row
                    result["count"] = 1 if row else 0
            else:
                result["count"] = 0
        else:
            if cursor.description is not None:
                # INSERT/UPDATE/DELETE ... RETURNING: consume result rows before commit,
                # keeping only the bounded prefix and draining the rest so commit is safe.
                rows, truncated, reason = _collect_rows(cursor, drain_remaining=True)
                result["rows"] = rows
                result["count"] = len(rows)
                if truncated:
                    result["truncated"] = True
                    result["truncation_reason"] = reason
                    result["max_rows"] = MAX_RESULT_ROWS
                    result["max_bytes"] = MAX_RESULT_BYTES
            conn.commit()
            result["changes"] = conn.total_changes
            result["last_row_id"] = cursor.lastrowid

        return json.dumps(result, ensure_ascii=False, default=str)

    except sqlite3.OperationalError as e:
        if "interrupted" in str(e).lower():
            return json.dumps({
                "success": False,
                "error": f"Query exceeded execution timeout ({timeout_val}s) and was interrupted",
            })
        return json.dumps({
            "success": False,
            "error": f"SQLite error: {e}",
        })
    except sqlite3.Error as e:
        return json.dumps({
            "success": False,
            "error": f"SQLite error: {e}",
        })
    except Exception as e:
        return json.dumps({
            "success": False,
            "error": str(e),
        })
    finally:
        if conn:
            conn.close()


def check_sqlite_query_requirements() -> bool:
    """SQLite is available in Python standard library."""
    return True


SQLITE_QUERY_SCHEMA = {
    "name": "sqlite_query",
    "description": (
        "Execute safe, parameterized SQLite queries. Reads (SELECT, EXPLAIN, read-only PRAGMA)\n"
        "run on a read-only connection by default. Mutating statements (INSERT, UPDATE, DELETE,\n"
        "mutating PRAGMA such as journal_mode=OFF) are routed through the shared approval gate;\n"
        "with no interactive/gateway approver and no approving unattended policy they fail closed,\n"
        "while explicit operator approval policy (yolo, approvals.mode: off, or unattended approve\n"
        "mode) can auto-approve like other gated actions. db_path must resolve inside working_dir\n"
        "(default process cwd) and cannot target read-denied credential/state files. timeout is a\n"
        "real execution deadline (SQLite progress handler interrupts long-running statements).\n"
        "Results are capped at 1000 rows / 1 MB and report truncated=true with a truncation_reason\n"
        "when the cap is hit; write statements with RETURNING return bounded rows before commit.\n\n"
        "Parameters:\n"
        "- db_path: Path to SQLite database file (contained in working_dir)\n"
        "- query: SQL query with optional named parameters (:key)\n"
        "- params: Parameter values as JSON dict (e.g., {\"key\": \"value\"})\n"
        "- fetch: Fetch mode: all, one, none\n"
        "- timeout: Execution timeout in seconds\n"
        "- working_dir: Directory db_path must stay inside (default: process cwd)"
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "db_path": {
                "type": "string",
                "description": "Path to SQLite database file (must be inside working_dir)",
            },
            "query": {
                "type": "string",
                "description": "SQL query with optional named parameters (:key)",
            },
            "params": {
                "type": "object",
                "description": "Parameter values as JSON dict",
                "default": {},
            },
            "fetch": {
                "type": "string",
                "description": "Fetch mode: all, one, none",
                "enum": ["all", "one", "none"],
                "default": "all",
            },
            "timeout": {
                "type": "number",
                "description": "Execution timeout in seconds (interrupts long-running queries)",
                "default": 10.0,
            },
            "working_dir": {
                "type": "string",
                "description": "Directory db_path must resolve inside (default: process cwd)",
            },
            "task_id": {
                "type": "string",
                "description": "Optional task ID for tracking",
            },
        },
        "required": ["db_path", "query"],
    },
}


from tools.registry import registry

registry.register(
    name="sqlite_query",
    toolset="database",
    schema=SQLITE_QUERY_SCHEMA,
    handler=lambda args, **kw: sqlite_query(
        db_path=args.get("db_path", ""),
        query=args.get("query", ""),
        params=args.get("params"),
        fetch=args.get("fetch", "all"),
        timeout=args.get("timeout", 10.0),
        working_dir=args.get("working_dir"),
        task_id=kw.get("task_id"),
    ),
    check_fn=check_sqlite_query_requirements,
    emoji="🗄️",
)
