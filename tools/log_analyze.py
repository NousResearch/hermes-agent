#!/usr/bin/env python3
"""
Log Analyze Tool - Analyze log files

Provides log file analysis: filter by level, search patterns, and aggregate statistics.
Files are resolved through the task-aware file backend and read guards, and records are
streamed line-by-line instead of materializing the input plus all parsed dictionaries.
"""

import json
import os
import re
from typing import Any, Optional


LOG_LEVELS = ["DEBUG", "INFO", "WARN", "WARNING", "ERROR", "CRITICAL", "FATAL", "ALL"]
_MATCHABLE_LEVELS = frozenset(LOG_LEVELS) - {"ALL"}
MAX_FILE_SIZE = 50 * 1024 * 1024  # 50MB limit

# Matchable level tokens, most specific first. "ALL" is only a filter sentinel and
# is never matched inside line text (so "call failed" is not classified as ALL).
_LEVEL_RE = re.compile(r"\b(CRITICAL|ERROR|WARNING|WARN|INFO|DEBUG|FATAL)\b", re.IGNORECASE)


def _parse_log_line(line: str) -> dict[str, str]:
    """Parse a log line to extract level and message.

    The level is a case-insensitive, word-boundary token match (so lowercase
    "info hello" is INFO, "WARNING ..." prefers WARNING over WARN, and a line
    like "2026-01-01 call failed" has no level instead of matching ALL). The
    message is the remainder after the matched token, split case-insensitively.
    """
    line = line.strip()
    if not line:
        return {"raw": "", "level": None, "message": ""}

    match = _LEVEL_RE.search(line)
    if match:
        remainder = line[match.end():]
        message = re.sub(r"^[\s:\-\]\[|,;]+", "", remainder).strip()
        return {
            "raw": line,
            "level": match.group(1).upper(),
            "message": message,
        }

    return {"raw": line, "level": None, "message": line}


def _level_matches(line_level: Optional[str], requested: str) -> bool:
    """Level filter semantics: ALL accepts every line; WARN/WARNING are aliases."""
    requested = (requested or "ALL").upper()
    if requested == "ALL":
        return True
    if not line_level:
        return False
    lvl = line_level.upper()
    if requested in ("WARN", "WARNING"):
        return lvl in ("WARN", "WARNING")
    return lvl == requested


def _resolve_task_file(file_path: str, task_id: Optional[str]) -> tuple[Optional[str], Any, bool, Optional[str]]:
    """Resolve *file_path* for the task and return ``(resolved, file_ops, is_host, error)``."""
    tid = task_id or "default"
    try:
        from terminal_backends.workspace_paths import _resolve_path_for_task

        resolved = _resolve_path_for_task(file_path, tid)
    except Exception as exc:
        return None, None, False, f"File path could not be resolved: {exc}"
    try:
        from tools.builtin.files.tool import _file_ops_uses_host_paths, _get_file_ops

        file_ops = _get_file_ops(tid)
    except Exception as exc:
        return None, None, False, f"Task file backend unavailable: {exc}"
    return str(resolved), file_ops, _file_ops_uses_host_paths(file_ops), None


def _process_lines(
    line_iter: Any,
    level: str,
    regex: Optional[re.Pattern[str]],
    limit: int,
    statistics: bool,
) -> dict[str, Any]:
    """Stream *line_iter* and retain only a bounded list of matching raw lines."""
    total_lines = 0
    filtered_count = 0
    returned: list[str] = []
    level_counts: dict[str, int] = {}
    for raw_line in line_iter:
        total_lines += 1
        parsed = _parse_log_line(raw_line)
        if statistics:
            lvl = parsed.get("level") or "UNKNOWN"
            level_counts[lvl] = level_counts.get(lvl, 0) + 1
        if not _level_matches(parsed.get("level"), level):
            continue
        if regex is not None and not regex.search(parsed.get("message", "") or parsed.get("raw", "")):
            continue
        filtered_count += 1
        if len(returned) < limit:
            returned.append(parsed["raw"])
    return {
        "total_lines": total_lines,
        "filtered_count": filtered_count,
        "lines": returned,
        "level_counts": level_counts if statistics else None,
    }


def log_analyze(
    file_path: str,
    level: str = "ALL",
    search_pattern: Optional[str] = None,
    limit: int = 100,
    statistics: bool = False,
    task_id: Optional[str] = None,
) -> str:
    """
    Analyze log files.

    Args:
        file_path: Path to log file (resolved through the task-aware file backend)
        level: Filter by log level (DEBUG, INFO, WARN, WARNING, ERROR, CRITICAL, FATAL, ALL);
            WARN and WARNING are aliases covering both tokens
        search_pattern: Search pattern (regex)
        limit: Limit number of results
        statistics: Return log level statistics

    Returns:
        JSON string with analysis results
    """
    level_upper = (level or "ALL").upper()
    if level_upper not in set(LOG_LEVELS):
        return json.dumps({
            "success": False,
            "error": f"Unsupported log level: {level}. Valid: {', '.join(LOG_LEVELS)}",
        })

    regex: Optional[re.Pattern[str]] = None
    if search_pattern:
        try:
            regex = re.compile(search_pattern, re.IGNORECASE)
        except re.error as e:
            return json.dumps({
                "success": False,
                "error": f"Invalid regex pattern: {e}",
            })

    try:
        limit_value = max(0, int(limit))
    except (TypeError, ValueError):
        limit_value = 100

    try:
        from agent.file_safety import get_nt_namespace_error

        nt_err = get_nt_namespace_error(file_path, verb="Read")
    except Exception:
        nt_err = None
    if nt_err:
        return json.dumps({"success": False, "error": nt_err})

    resolved, file_ops, is_host, resolve_error = _resolve_task_file(file_path, task_id)
    if resolve_error or resolved is None:
        return json.dumps({"success": False, "error": resolve_error or "Invalid file path"})

    try:
        if is_host:
            # Same read guards as tools/builtin/files/tool.py: read-denied Hermes files,
            # blocked device paths, regular-file and size checks before opening.
            from agent.file_safety import get_read_block_error

            block_error = get_read_block_error(resolved)
            if block_error:
                return json.dumps({"success": False, "error": block_error})
            try:
                from tools.builtin.files.tool import _is_blocked_device

                if _is_blocked_device(resolved):
                    return json.dumps({
                        "success": False,
                        "error": f"Cannot read '{file_path}': blocked device path.",
                    })
            except Exception:
                pass
            if not os.path.exists(resolved):
                return json.dumps({"success": False, "error": f"File not found: {file_path}"})
            if not os.path.isfile(resolved):
                return json.dumps({"success": False, "error": f"Not a file: {file_path}"})
            file_size = os.path.getsize(resolved)
            if file_size > MAX_FILE_SIZE:
                return json.dumps({
                    "success": False,
                    "error": f"File too large: {file_size / (1024*1024):.1f}MB (max 50MB)",
                })
            with open(resolved, "r", encoding="utf-8", errors="replace") as f:
                processed = _process_lines(f, level_upper, regex, limit_value, statistics)
        else:
            # Remote/sandboxed task backend: read through its file operations, never the host disk.
            read_result = file_ops.read_file_raw(resolved)
            read_error = getattr(read_result, "error", None)
            if read_error:
                error_text = str(read_error)
                if getattr(read_result, "not_found", False) or "not found" in error_text.lower():
                    error_text = f"File not found: {file_path}"
                return json.dumps({"success": False, "error": error_text})
            if getattr(read_result, "is_binary", False):
                return json.dumps({"success": False, "error": f"Not a text file: {file_path}"})
            file_size = getattr(read_result, "file_size", 0) or 0
            if file_size > MAX_FILE_SIZE:
                return json.dumps({
                    "success": False,
                    "error": f"File too large: {file_size / (1024*1024):.1f}MB (max 50MB)",
                })
            content = getattr(read_result, "content", "") or ""
            processed = _process_lines(content.splitlines(), level_upper, regex, limit_value, statistics)

        result: dict[str, Any] = {
            "success": True,
            "file": file_path,
            "backend": "host" if is_host else type(file_ops).__name__,
            "total_lines": processed["total_lines"],
            "filtered_count": processed["filtered_count"],
            "returned_count": len(processed["lines"]),
            "lines": processed["lines"],
        }
        if statistics:
            result["statistics"] = {
                "total": processed["total_lines"],
                "by_level": dict(sorted((processed["level_counts"] or {}).items())),
            }
        return json.dumps(result, ensure_ascii=False)

    except Exception as e:
        return json.dumps({
            "success": False,
            "error": str(e),
        })


def check_log_analyze_requirements() -> bool:
    """Log analyze tool has no external requirements."""
    return True


LOG_ANALYZE_SCHEMA = {
    "name": "log_analyze",
    "description": (
        "Analyze log files using the task-aware file backend/read guards: filter by level, "
        "search patterns, and aggregate statistics. Records are streamed line-by-line and "
        "only up to `limit` matching lines are retained.\n\n"
        "Parameters:\n"
        "- level: Filter by log level (DEBUG, INFO, WARN, WARNING, ERROR, CRITICAL, FATAL, ALL); "
        "WARN and WARNING are aliases covering both tokens\n"
        "- search_pattern: Regex pattern to search in log messages\n"
        "- limit: Maximum number of lines to return\n"
        "- statistics: Include level distribution counts"
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "file_path": {
                "type": "string",
                "description": "Path to log file",
            },
            "level": {
                "type": "string",
                "description": "Filter by log level (WARN/WARNING are aliases)",
                "enum": LOG_LEVELS,
                "default": "ALL",
            },
            "search_pattern": {
                "type": "string",
                "description": "Search pattern (regex)",
            },
            "limit": {
                "type": "integer",
                "description": "Limit number of results",
                "default": 100,
            },
            "statistics": {
                "type": "boolean",
                "description": "Return log level statistics",
                "default": False,
            },
            "task_id": {
                "type": "string",
                "description": "Optional task ID for tracking",
            },
        },
        "required": ["file_path"],
    },
}


from tools.registry import registry

registry.register(
    name="log_analyze",
    toolset="monitoring",
    schema=LOG_ANALYZE_SCHEMA,
    handler=lambda args, **kw: log_analyze(
        file_path=args.get("file_path", ""),
        level=args.get("level", "ALL"),
        search_pattern=args.get("search_pattern"),
        limit=args.get("limit", 100),
        statistics=args.get("statistics", False),
        task_id=kw.get("task_id"),
    ),
    check_fn=check_log_analyze_requirements,
    emoji="📋",
)
