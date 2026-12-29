#!/usr/bin/env python3
"""
Database Schema Tool - Inspect SQLite database schema

Provides schema inspection: list tables, describe columns, list indexes.
"""

import json
import os
import re
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional


def _dict_factory(cursor: sqlite3.Cursor, row: tuple) -> dict:
    return {col[0]: row[i] for i, col in enumerate(cursor.description)}


def database_schema(
    db_path: str,
    operation: str = "list_tables",
    table_name: Optional[str] = None,
    working_dir: Optional[str] = None,
    task_id: Optional[str] = None,
) -> str:  # noqa: D205
    """
    Inspect SQLite database schema.

    Args:
        db_path: Path to SQLite database file (must resolve inside working_dir)
        operation: list_tables, describe_table, list_indexes
        table_name: Table name for describe_table/list_indexes
        working_dir: Directory db_path must stay inside (default: process cwd)
        task_id: Optional task ID for tracking

    Returns:
        JSON string with schema information
    """
    from tools.sqlite_query import _resolve_db_path

    abs_path, path_error = _resolve_db_path(db_path, working_dir=working_dir)
    if path_error:
        return json.dumps({
            "success": False,
            "error": path_error,
        })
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

    if operation not in ("list_tables", "describe_table", "list_indexes"):
        return json.dumps({
            "success": False,
            "error": "operation must be list_tables, describe_table, or list_indexes",
        })

    if operation != "list_tables" and not table_name:
        return json.dumps({
            "success": False,
            "error": f"table_name required for {operation} operation",
        })

    if operation != "list_tables" and table_name:
        if not re.match(r"^[a-zA-Z_][a-zA-Z0-9_]*$", table_name):
            return json.dumps({
                "success": False,
                "error": f"Invalid table name: must be alphanumeric and underscore only",
            })

    conn = None
    try:
        # Read-only connection: schema inspection never writes or mutates the database.
        conn = sqlite3.connect(Path(abs_path).as_uri() + "?mode=ro", uri=True)
        conn.row_factory = _dict_factory
        cursor = conn.cursor()

        if operation == "list_tables":
            cursor.execute(
                "SELECT name AS table_name, type AS object_type "
                "FROM sqlite_master WHERE type='table' ORDER BY name"
            )
            tables = cursor.fetchall()

            result: Dict[str, Any] = {
                "success": True,
                "operation": "list_tables",
                "database": os.path.basename(db_path),
                "tables": tables,
                "count": len(tables),
            }

        elif operation == "describe_table":
            cursor.execute(f"PRAGMA table_info(\"{table_name}\")")
            columns = cursor.fetchall()

            cursor.execute(
                "SELECT name, type FROM sqlite_master "
                "WHERE type='table' AND name=?",
                (table_name,),
            )
            table_info = cursor.fetchone()

            result = {
                "success": True,
                "operation": "describe_table",
                "database": os.path.basename(db_path),
                "table_name": table_name,
                "columns": columns,
                "column_count": len(columns),
            }

            if not columns:
                result["warning"] = f"Table '{table_name}' not found"

        elif operation == "list_indexes":
            # sqlite_master has no ``origin``/``unique`` columns; PRAGMA index_list reports
            # each index with its name, uniqueness and origin (c/u/pk). Use the table-valued
            # pragma function with a bound table name so no identifier/literal quoting is needed.
            cursor.execute(
                'SELECT name AS index_name, "unique" AS is_unique, origin '
                "FROM pragma_index_list(?) ORDER BY name",
                (table_name,),
            )
            indexes = cursor.fetchall()

            result = {
                "success": True,
                "operation": "list_indexes",
                "database": os.path.basename(db_path),
                "table_name": table_name,
                "indexes": indexes,
                "count": len(indexes),
            }

        return json.dumps(result, ensure_ascii=False, default=str)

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


def check_database_schema_requirements() -> bool:
    """SQLite is available in Python standard library."""
    return True


DATABASE_SCHEMA_SCHEMA = {
    "name": "database_schema",
    "description": (
        "Inspect SQLite database schema: list tables, describe columns, list indexes (read-only).\n\n"
        "Parameters:\n"
        "- db_path: Path to SQLite database file (must be inside working_dir)\n"
        "- operation: list_tables, describe_table, list_indexes\n"
        "- table_name: Required for describe_table and list_indexes\n"
        "- working_dir: Directory db_path must resolve inside (default: process cwd)"
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "db_path": {
                "type": "string",
                "description": "Path to SQLite database file",
            },
            "operation": {
                "type": "string",
                "description": "Operation: list_tables, describe_table, list_indexes",
                "enum": ["list_tables", "describe_table", "list_indexes"],
                "default": "list_tables",
            },
            "table_name": {
                "type": "string",
                "description": "Table name for describe_table/list_indexes",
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
        "required": ["db_path"],
    },
}


from tools.registry import registry

registry.register(
    name="database_schema",
    toolset="database",
    schema=DATABASE_SCHEMA_SCHEMA,
    handler=lambda args, **kw: database_schema(
        db_path=args.get("db_path", ""),
        operation=args.get("operation", "list_tables"),
        table_name=args.get("table_name"),
        working_dir=args.get("working_dir"),
        task_id=kw.get("task_id"),
    ),
    check_fn=check_database_schema_requirements,
    emoji="📋",
)