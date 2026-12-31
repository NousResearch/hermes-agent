#!/usr/bin/env python3
"""
CSV Processing Tool - Read, filter, transform, aggregate, and export CSV files

Provides CSV file processing capabilities including reading, filtering rows,
selecting columns, transforming data, and exporting results.

Reads are resolved task-aware and contained to working_dir; exports go through the
established file write policy (tools/builtin/files/tool.py write_file_tool).
"""

import csv
import io
import json
import os
import posixpath
import re
from pathlib import Path, PurePosixPath
from typing import Any, Optional


_CONDITION_RE = re.compile(r"^\s*(\w+)\s*(==|!=|>=|<=|>|<)\s*(.+?)\s*$")


def _task_id(task_id: Optional[str]) -> str:
    return task_id or "default"


def _task_backend(task_id: Optional[str]) -> tuple[Any, bool, Optional[str]]:
    """Return ``(file_ops, is_host, error)`` BEFORE any path resolution.

    Backend selection decides the path namespace: host paths use ``Path`` containment
    and read guards, remote/sandboxed backends use their native POSIX namespace and
    must never be converted through a Windows host ``Path``.
    """
    tid = _task_id(task_id)
    try:
        from tools.builtin.files.tool import _file_ops_uses_host_paths, _get_file_ops

        file_ops = _get_file_ops(tid)
    except Exception as exc:
        return None, False, f"Task file backend unavailable: {exc}"
    return file_ops, _file_ops_uses_host_paths(file_ops), None


def _resolve_task_base(working_dir: Optional[str], task_id: Optional[str], *, host: bool) -> Any:
    """Resolve the allowed root in the backend's namespace (task cwd when omitted)."""
    raw = working_dir if working_dir is not None else "."
    from terminal_backends.workspace_paths import _resolve_path_for_task

    resolved = _resolve_path_for_task(raw, _task_id(task_id))
    if host:
        return Path(str(resolved)).resolve()
    return PurePosixPath(posixpath.normpath(str(resolved)))


def _resolve_host_csv_path(
    file_path: str, working_dir: Optional[str], task_id: Optional[str],
) -> tuple[Optional[Path], Optional[str]]:
    base_dir = working_dir if working_dir is not None else "."
    try:
        base = _resolve_task_base(working_dir, task_id, host=True)
        candidate = Path(file_path)
        abs_path = (candidate if candidate.is_absolute() else base / candidate).resolve()
        abs_path.relative_to(base)
    except ValueError:
        return None, (
            f"Path validation failed: {file_path} resolves outside the "
            f"working directory ({base_dir}). Use a path within the "
            f"project root."
        )
    except Exception as e:
        return None, f"Invalid path: {e!s}"
    try:
        from agent.file_safety import get_read_block_error

        blocked = get_read_block_error(str(abs_path))
    except Exception:
        blocked = None
    if blocked:
        return None, f"Blocked path: {blocked}"
    return abs_path, None


def _resolve_remote_csv_path(
    file_path: str, working_dir: Optional[str], task_id: Optional[str],
) -> tuple[Optional[PurePosixPath], Optional[str]]:
    """Containment in the remote backend's POSIX namespace without host ``Path``.

    The resolved backend-native POSIX path is returned unchanged so Docker/SSH/
    sandbox file operations receive e.g. ``/workspace/data.csv`` even on a Windows
    Hermes host (where ``Path('/workspace/data.csv')`` would become ``C:\\workspace...``).
    """
    base_dir = working_dir if working_dir is not None else "."
    try:
        base = _resolve_task_base(working_dir, task_id, host=False)
        candidate = PurePosixPath(file_path)
        if not candidate.is_absolute():
            candidate = base / candidate
        abs_path = PurePosixPath(posixpath.normpath(str(candidate)))
        abs_path.relative_to(base)
    except ValueError:
        return None, (
            f"Path validation failed: {file_path} resolves outside the "
            f"working directory ({base_dir}). Use a path within the "
            f"project root."
        )
    except Exception as e:
        return None, f"Invalid path: {e!s}"
    try:
        from agent.file_safety import is_credential_name

        if is_credential_name(abs_path.name):
            return None, f"Blocked path: credential filename {abs_path.name}"
    except Exception:
        pass
    return abs_path, None


def _resolve_csv_target(
    file_path: str, working_dir: Optional[str] = None, task_id: Optional[str] = None,
) -> tuple[Any, bool, Any, Optional[str]]:
    """Resolve *file_path* task-aware and contained, returning ``(path, is_host, file_ops, error)``."""
    if not file_path:
        return None, False, None, "Invalid path: empty path"
    file_ops, is_host, backend_error = _task_backend(task_id)
    if backend_error:
        return None, False, None, backend_error
    if is_host:
        resolved, error = _resolve_host_csv_path(file_path, working_dir, task_id)
    else:
        resolved, error = _resolve_remote_csv_path(file_path, working_dir, task_id)
    return resolved, is_host, file_ops, error


def _resolve_csv_path(
    file_path: str, working_dir: Optional[str] = None, task_id: Optional[str] = None,
) -> tuple[Optional[Any], Optional[str]]:
    """Resolve *file_path* against *working_dir* (default task cwd) and require containment.

    Relative paths are anchored task-aware (not the process cwd when they differ),
    symlinks/``..`` are resolved for host backends, and the resolved path must stay
    inside *working_dir*. Returns ``(abs_path, None)`` or ``(None, error)``.
    """
    resolved, _is_host, _file_ops, error = _resolve_csv_target(file_path, working_dir, task_id)
    return resolved, error


def _validate_csv_path(file_path: str, working_dir: Optional[str] = None) -> Optional[str]:
    """Validate path is contained within the working directory (error string or None)."""
    _, error = _resolve_csv_path(file_path, working_dir)
    return error


def _read_csv_rows(
    path: Any, is_host: bool, file_ops: Any,
) -> tuple[Optional[list[dict[str, str]]], Optional[str]]:
    """Read CSV rows through the selected task backend (host open or remote read_file_raw)."""
    if is_host:
        if not path.exists():
            return None, f"File not found: {path}"
        if not path.is_file():
            return None, f"Not a file: {path}"
        try:
            with open(path, "r", newline="", encoding="utf-8") as f:
                return list(csv.DictReader(f)), None
        except Exception as exc:
            return None, f"Failed to read CSV: {exc}"

    read_result = file_ops.read_file_raw(str(path))
    read_error = getattr(read_result, "error", None)
    if read_error:
        return None, str(read_error)
    if getattr(read_result, "is_binary", False):
        return None, f"Not a text file: {path}"
    content = getattr(read_result, "content", "") or ""
    return list(csv.DictReader(io.StringIO(content))), None


def _condition_error(condition: Optional[str]) -> Optional[str]:
    """Return an explicit error for a malformed filter condition, else None."""
    if not condition:
        return None
    if not _CONDITION_RE.match(condition.strip()):
        return (
            f"Invalid filter_condition: {condition!r}. Expected a simple comparison like "
            "\"age > 25\" or \"status == 'active'\" "
            "(operators: ==, !=, >, <, >=, <=)."
        )
    return None


def csv_process(
    operation: str,
    file_path: str,
    columns: Optional[list[str]] = None,
    filter_condition: Optional[str] = None,
    output_path: Optional[str] = None,
    working_dir: Optional[str] = None,
    task_id: Optional[str] = None,
) -> str:
    """
    Process CSV files with various operations.

    Args:
        operation: Operation to perform (read, filter, transform, aggregate, export)
        file_path: Path to CSV file
        columns: Columns to select
        filter_condition: Filter condition (e.g., "age > 25")
        output_path: Output path for export (written through the file write policy)
        working_dir: Directory paths must stay inside (default: task/process cwd)
        task_id: Optional task ID for task-aware file access

    Returns:
        JSON string with operation results
    """
    condition_error = _condition_error(filter_condition)
    if condition_error:
        return json.dumps({"success": False, "error": condition_error})

    try:
        input_path, input_is_host, input_file_ops, path_error = _resolve_csv_target(
            file_path, working_dir, task_id,
        )
        if path_error or input_path is None:
            return json.dumps({"success": False, "error": path_error or "Invalid path"})

        rows, read_error = _read_csv_rows(input_path, input_is_host, input_file_ops)
        if read_error or rows is None:
            return json.dumps({
                "success": False,
                "error": read_error or f"Failed to read CSV: {file_path}",
            })

        if operation == "read":
            selected_rows = _select_columns(rows, columns)
            return json.dumps({
                "success": True,
                "operation": "read",
                "row_count": len(selected_rows),
                "columns": list(selected_rows[0].keys()) if selected_rows else [],
                "data": selected_rows[:1000] if selected_rows else [],
            }, ensure_ascii=False)

        elif operation == "filter":
            filtered_rows = list(_filter_rows(rows, filter_condition))
            selected_rows = _select_columns(filtered_rows, columns)
            return json.dumps({
                "success": True,
                "operation": "filter",
                "original_count": len(rows),
                "filtered_count": len(selected_rows),
                "data": selected_rows[:1000] if selected_rows else [],
            }, ensure_ascii=False)

        elif operation == "transform":
            selected_rows = _select_columns(rows, columns)
            return json.dumps({
                "success": True,
                "operation": "transform",
                "row_count": len(selected_rows),
                "columns": list(selected_rows[0].keys()) if selected_rows else [],
                "data": selected_rows[:1000] if selected_rows else [],
            }, ensure_ascii=False)

        elif operation == "aggregate":
            if not rows:
                return json.dumps({
                    "success": True,
                    "operation": "aggregate",
                    "results": {},
                    "message": "No data to aggregate",
                }, ensure_ascii=False)
            agg_result = _aggregate(rows, columns)
            return json.dumps({
                "success": True,
                "operation": "aggregate",
                "results": agg_result,
            }, ensure_ascii=False)

        elif operation == "export":
            if not output_path:
                return json.dumps({
                    "success": False,
                    "error": "output_path required for export operation",
                })

            output_resolved, _output_is_host, _output_ops, output_error = _resolve_csv_target(
                output_path, working_dir, task_id,
            )
            if output_error or output_resolved is None:
                return json.dumps({
                    "success": False,
                    "error": f"Output path validation failed: {output_error or 'Invalid path'}",
                })

            # Filter the ORIGINAL rows before projecting columns, so a condition on a
            # column that is not exported still evaluates correctly.
            filtered_rows = list(_filter_rows(rows, filter_condition))
            selected_rows = _select_columns(filtered_rows, columns)

            buf = io.StringIO()
            if selected_rows:
                writer = csv.DictWriter(buf, fieldnames=selected_rows[0].keys())
                writer.writeheader()
                writer.writerows(selected_rows)

            # Route export through the established file write contract:
            # write_file_tool -> guards -> file_ops.write_file (deny list, syntax/encoding
            # checks, atomic backend write, hash verification, edit ledger).
            try:
                from tools.builtin.files.tool import write_file_tool

                write_result = json.loads(
                    write_file_tool(str(output_resolved), buf.getvalue(), task_id=_task_id(task_id))
                )
            except Exception as exc:
                return json.dumps({"success": False, "error": f"Export write failed: {exc}"})
            if write_result.get("error"):
                return json.dumps({
                    "success": False,
                    "error": f"Export write refused: {write_result['error']}",
                })

            return json.dumps({
                "success": True,
                "operation": "export",
                "output_path": write_result.get("resolved_path", str(output_resolved)),
                "row_count": len(selected_rows),
            }, ensure_ascii=False)

        else:
            return json.dumps({
                "success": False,
                "error": f"Unknown operation: {operation}",
            })

    except Exception as e:
        return json.dumps({
            "success": False,
            "error": str(e),
        })


def _select_columns(rows: list[dict[str, str]], columns: Optional[list[str]]) -> list[dict[str, str]]:
    """Select only the specified columns."""
    if not columns:
        return rows
    return [{col: row.get(col, "") for col in columns if col in row} for row in rows]


def _filter_rows(rows: list[dict[str, str]], condition: Optional[str]) -> list[dict[str, str]]:
    """Filter rows based on a condition like 'age > 25' or 'status == active'."""
    if not condition:
        return list(rows)
    return [row for row in rows if _evaluate_condition(row, condition)]


def _evaluate_condition(row: dict[str, str], condition: str) -> bool:
    """Evaluate a simple condition against a row."""
    match = _CONDITION_RE.match(condition.strip())
    if not match:
        return False

    column, operator, value = match.groups()
    row_value = row.get(column, "")

    try:
        if operator == "==":
            return str(row_value) == value.strip().strip("'\"")
        elif operator == "!=":
            return str(row_value) != value.strip().strip("'\"")
        elif operator == ">":
            return float(row_value) > float(value)
        elif operator == "<":
            return float(row_value) < float(value)
        elif operator == ">=":
            return float(row_value) >= float(value)
        elif operator == "<=":
            return float(row_value) <= float(value)
    except (ValueError, TypeError):
        return str(row_value) == value.strip().strip("'\"")
    return True


def _aggregate(rows: list[dict[str, str]], columns: Optional[list[str]]) -> dict[str, Any]:
    """Aggregate data - calculate counts, sums, averages for numeric columns."""
    if not columns:
        columns = list(rows[0].keys()) if rows else []

    result = {}
    for col in columns:
        values = [row.get(col, "") for row in rows]
        numeric_values = []

        for v in values:
            try:
                numeric_values.append(float(v))
            except (ValueError, TypeError):
                pass

        result[col] = {
            "count": len(values),
            "unique": len(set(values)),
            "numeric_count": len(numeric_values),
        }

        if numeric_values:
            result[col].update({
                "sum": sum(numeric_values),
                "avg": sum(numeric_values) / len(numeric_values),
                "min": min(numeric_values),
                "max": max(numeric_values),
            })

    return result


def check_csv_process_requirements() -> bool:
    """CSV processing tool has no external requirements -- always available."""
    return True


CSV_PROCESS_SCHEMA = {
    "name": "csv_process",
    "description": (
        "Process CSV files: read, filter, transform, aggregate, and export.\n\n"
        "Paths are resolved task-aware and must stay inside working_dir; exports are written\n"
        "through the established file write policy (write_file_tool). Malformed filter\n"
        "conditions return an explicit error.\n\n"
        "Operations:\n"
        "- read: Read CSV and return data (optionally select columns)\n"
        "- filter: Filter rows by condition (e.g., \"age > 25\", \"status == active\")\n"
        "- transform: Select specific columns from data\n"
        "- aggregate: Calculate statistics (count, sum, avg, min, max)\n"
        "- export: Filter original rows, then project columns and write a new CSV file\n\n"
        "Filter operators: ==, !=, >, <, >=, <= (for numbers)\n"
        "String values in conditions should use single quotes: status == 'active'"
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "operation": {
                "type": "string",
                "description": "Operation to perform",
                "enum": ["read", "filter", "transform", "aggregate", "export"],
            },
            "file_path": {
                "type": "string",
                "description": "Path to CSV file",
            },
            "columns": {
                "type": "array",
                "description": "Columns to select (for read, transform, export)",
                "items": {"type": "string"},
            },
            "filter_condition": {
                "type": "string",
                "description": "Filter condition (e.g., \"age > 25\", \"status == 'active'\")",
            },
            "output_path": {
                "type": "string",
                "description": "Output path for export operation (relative paths resolve against working_dir)",
            },
            "working_dir": {
                "type": "string",
                "description": "Directory file_path/output_path must stay inside (default: task/process cwd)",
            },
            "task_id": {
                "type": "string",
                "description": "Optional task ID for tracking",
            },
        },
        "required": ["operation", "file_path"],
    },
}


from tools.registry import registry

registry.register(
    name="csv_process",
    toolset="data",
    schema=CSV_PROCESS_SCHEMA,
    handler=lambda args, **kw: csv_process(
        operation=args.get("operation", "read"),
        file_path=args.get("file_path", ""),
        columns=args.get("columns"),
        filter_condition=args.get("filter_condition"),
        output_path=args.get("output_path"),
        working_dir=args.get("working_dir"),
        task_id=kw.get("task_id"),
    ),
    check_fn=check_csv_process_requirements,
    emoji="📊",
)
