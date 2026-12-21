"""Read-only search over folders the user approved in ``local_docs.roots``.

Off by default: with no approved folder the tool is not offered. Nothing is indexed or cached;
every call walks the approved folders as configured right now, so removing a folder (or moving a
file out of one) takes effect on the next search. Files are matched only when their real path
stays inside the approved folder (symlinks pointing elsewhere are skipped), and the read guards
that protect credential files still apply inside an approved folder.
"""

from __future__ import annotations

import json
import logging
import os
import re
from datetime import UTC, datetime
from typing import Any, Optional

from agent.file_safety import get_read_block_error, is_broad_root
from hermes_cli.config import load_config_readonly
from tools.registry import no_cache_check_fn, registry, tool_error

logger = logging.getLogger(__name__)

TEXT_SUFFIXES = frozenset({
    ".md", ".markdown", ".txt", ".text", ".rst", ".org", ".adoc", ".csv", ".tsv",
    ".json", ".yaml", ".yml", ".toml", ".html", ".htm", ".tex", ".log",
})
MAX_FILE_BYTES = 1_000_000
MAX_FILES_SCANNED = 5_000
MAX_RESULTS = 50
DEFAULT_RESULTS = 10
SNIPPET_RADIUS = 120


def approved_roots(config: Optional[dict[str, Any]] = None) -> list[str]:
    """The ``local_docs.roots`` entries as written (empty when missing or malformed)."""
    if config is None:
        try:
            config = load_config_readonly()
        except Exception:
            logger.debug("Could not read local_docs config", exc_info=True)
            return []
    section = config.get("local_docs") if isinstance(config, dict) else None
    roots = section.get("roots") if isinstance(section, dict) else None
    if not isinstance(roots, list):
        return []
    return [r for r in roots if isinstance(r, str) and r.strip()]


@no_cache_check_fn
def check_local_docs_requirements() -> bool:
    """Offered only once the user approved at least one folder."""
    return bool(approved_roots())


def _contained(path: str, root: str) -> bool:
    return path == root or path.startswith(root.rstrip(os.sep) + os.sep)


def _resolve_root(raw: str) -> tuple[Optional[str], Optional[str]]:
    """``(real root, None)`` or ``(None, reason it is skipped)``."""
    real = os.path.realpath(os.path.expanduser(raw))
    if not os.path.isdir(real):
        return None, "not a folder"
    if is_broad_root(real):
        return None, "too broad (a drive root or a home folder); approve a subfolder"
    return real, None


def _snippet(text: str, terms: list[str]) -> tuple[str, int]:
    low = text.lower()
    pos = min(p for p in (low.find(t) for t in terms) if p >= 0)
    start, end = max(0, pos - SNIPPET_RADIUS), min(len(text), pos + SNIPPET_RADIUS)
    snippet = re.sub(r"\s+", " ", text[start:end]).strip()
    return ("…" if start else "") + snippet + ("…" if end < len(text) else ""), text.count("\n", 0, pos) + 1


def _iter_files(root: str):
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        dirnames[:] = sorted(d for d in dirnames if not d.startswith("."))
        for name in sorted(filenames):
            if not name.startswith("."):
                yield os.path.join(dirpath, name)


def _match_file(path: str, root: str, terms: list[str]) -> Optional[dict[str, Any]]:
    if os.path.splitext(path)[1].lower() not in TEXT_SUFFIXES:
        return None
    real = os.path.realpath(path)
    if not _contained(real, root) or get_read_block_error(real):
        return None
    try:
        st = os.stat(real)
        if st.st_size > MAX_FILE_BYTES:
            return None
        with open(real, encoding="utf-8-sig", errors="replace") as fh:
            text = fh.read()
    except OSError:
        return None
    low = text.lower()
    if not all(t in low for t in terms):
        return None
    snippet, line = _snippet(text, terms)
    return {
        "path": path, "line": line, "snippet": snippet,
        "modified": datetime.fromtimestamp(st.st_mtime, tz=UTC).isoformat(timespec="seconds"),
        "_hits": sum(low.count(t) for t in terms), "_mtime": st.st_mtime,
    }


def local_docs_search(query: str, limit: Any = None, config: Optional[dict[str, Any]] = None) -> str:
    terms = [t for t in (query or "").lower().split() if t]
    if not terms:
        return tool_error("Provide a non-empty query.")
    try:
        cap = max(1, min(int(limit or DEFAULT_RESULTS), MAX_RESULTS))
    except (TypeError, ValueError):
        cap = DEFAULT_RESULTS
    raws = approved_roots(config)
    if not raws:
        return tool_error("No folders are approved for search (local_docs.roots is empty).")
    matches: list[dict[str, Any]] = []
    skipped: list[dict[str, str]] = []
    scanned, truncated = 0, False
    for raw in raws:
        root, reason = _resolve_root(raw)
        if root is None:
            skipped.append({"root": raw, "reason": reason or ""})
            continue
        for path in _iter_files(root):
            if scanned >= MAX_FILES_SCANNED:
                truncated = True
                break
            scanned += 1
            hit = _match_file(path, root, terms)
            if hit:
                matches.append(hit)
    matches.sort(key=lambda m: (-m["_hits"], -m["_mtime"]))
    results = [{k: v for k, v in m.items() if not k.startswith("_")} for m in matches[:cap]]
    payload: dict[str, Any] = {"success": True, "query": query, "results": results,
                               "total_matches": len(matches), "files_scanned": scanned}
    if skipped:
        payload["skipped_roots"] = skipped
    if truncated:
        payload["note"] = f"Stopped after {MAX_FILES_SCANNED} files; narrow the approved folders."
    return json.dumps(payload, ensure_ascii=False)


LOCAL_DOCS_SEARCH_SCHEMA = {
    "name": "local_docs_search",
    "description": (
        "Search text documents in the folders the user approved for search. Read-only; the "
        "folders come from config local_docs.roots. Returns each matching file's path, the "
        "matching line number, a snippet and its last-modified time. Every word in the query "
        "must appear in the file (case-insensitive). Files outside the approved folders are never searched."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "Words to find; all must appear in a file."},
            "limit": {"type": "integer", "description": f"Max results (default {DEFAULT_RESULTS}, max {MAX_RESULTS})."},
        },
        "required": ["query"],
    },
}

registry.register(
    name="local_docs_search",
    toolset="local_docs",
    schema=LOCAL_DOCS_SEARCH_SCHEMA,
    handler=lambda args, **kw: local_docs_search(query=args.get("query") or "", limit=args.get("limit")),
    check_fn=check_local_docs_requirements,
    emoji="📂",
)
