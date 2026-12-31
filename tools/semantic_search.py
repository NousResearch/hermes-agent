#!/usr/bin/env python3
"""
Semantic Search Tool - Natural language code search using LLM re-ranking

Indexes code files by chunking, then searches using keyword pre-filtering
and LLM-based semantic re-ranking via the auxiliary client for real understanding.
"""

import hashlib
import heapq
import json
import logging
import os
import re
import sqlite3
from pathlib import Path
from typing import Any, Optional

from hermes_constants import get_hermes_home

logger = logging.getLogger(__name__)


MAX_FILE_SIZE = 2 * 1024 * 1024

# Retrieval window documented in the schema: keyword-score the whole chunk, keep the
# best ``_MAX_RERANK_CANDIDATES`` (60) candidates, then send every one of those to the
# auxiliary LLM (``call_llm(task="session_search")``) in batches of 15. Each candidate
# only carries a bounded excerpt (up to 600 chars, centered on the first query-term
# match) so late matches stay visible without loading whole chunks into memory.
_MAX_RERANK_CANDIDATES = 60
_RERANK_BATCH_SIZE = 15
_EXCERPT_MAX_CHARS = 600
_EXCERPT_LEAD_CHARS = 200

# Fallback basename patterns (case-folded) used only if the shared matcher is unavailable.
_SENSITIVE_PATTERNS = (
    re.compile(r"^\.env(\.\w+)?$"),
    re.compile(r"^id_(?:rsa|dsa|ecdsa|ed25519)"),
    re.compile(r"^\.?netrc$"),
    re.compile(r"^\.pgpass$"),
    re.compile(r"\.(?:pem|key|p12|pfx)$"),
    re.compile(r"_history$"),
)


def _is_sensitive_file(filename: str) -> bool:
    """Check if a file is sensitive and must be excluded from indexing and prompts.

    Uses the shared ``agent.file_safety.is_credential_name`` matcher, which is
    case-insensitive and covers ``.env*``, ``.envrc``, ``*.pem``, ``*.key``,
    ``*.p12``, ``*.pfx``, ``id_rsa*``/``id_dsa*``/``id_ecdsa*``/``id_ed25519*`` private
    and public keys, ``*_history``, ``.netrc``/``_netrc``/``.pgpass``/``.npmrc``/
    ``.pypirc``/``.git-credentials``. Dotfiles are always excluded.
    """
    name = os.path.basename(filename)
    if name.startswith("."):
        return True
    try:
        from agent.file_safety import is_credential_name
        if is_credential_name(name):
            return True
    except Exception:
        pass
    folded = name.casefold()
    return any(p.search(folded) for p in _SENSITIVE_PATTERNS)


def _is_read_denied(file_path: str) -> bool:
    """True when the shared file-safety read guard denies this path (Hermes credentials etc.)."""
    try:
        from agent.file_safety import get_read_block_error
        return get_read_block_error(os.path.abspath(file_path)) is not None
    except Exception:
        return False


def _chunk_file_records(content: str, max_chars: int = 2000) -> list[dict[str, Any]]:
    """Split *content* into line-aligned chunks with their 1-based start line preserved."""
    records: list[dict[str, Any]] = []
    lines = content.split("\n")
    current: list[str] = []
    current_len = 0
    start_line = 1
    line_no = 1
    for line in lines:
        if current_len + len(line) > max_chars and current:
            records.append({"text": "\n".join(current), "start_line": start_line})
            current = []
            current_len = 0
            start_line = line_no
        current.append(line)
        current_len += len(line) + 1
        line_no += 1
    if current:
        records.append({"text": "\n".join(current), "start_line": start_line})
    return records


def _chunk_file(content: str, max_chars: int = 2000) -> list[str]:
    return [record["text"] for record in _chunk_file_records(content, max_chars)]


def _make_excerpt(text: str, query_words: list[str], max_chars: int = _EXCERPT_MAX_CHARS) -> tuple[str, int]:
    """Return ``(bounded_excerpt, line_offset_in_chunk)`` for a candidate chunk.

    Keyword scoring uses the whole chunk, so the excerpt is centered on the earliest
    query-term match (when present) instead of always taking the first 300 characters;
    a relevant definition late in a chunk therefore still reaches the reranker prompt.
    The excerpt is bounded to *max_chars* and the line offset keeps source locations.
    """
    lower = text.lower()
    match_pos: Optional[int] = None
    for word in query_words:
        if not word:
            continue
        pos = lower.find(word)
        if pos != -1 and (match_pos is None or pos < match_pos):
            match_pos = pos
    if match_pos is None:
        start = 0
    else:
        start = max(0, match_pos - _EXCERPT_LEAD_CHARS)
        if match_pos - start > max_chars - 50:
            start = max(0, match_pos - 50)
    end = min(len(text), start + max_chars)
    if end - start < max_chars and start > 0:
        start = max(0, end - max_chars)
    excerpt = text[start:end]
    focus_pos = match_pos if match_pos is not None else start
    line_offset = text[:focus_pos].count("\n")
    return excerpt, line_offset


def _resolve_task_root(project_root: str, task_id: Optional[str]) -> tuple[Optional[str], Optional[str]]:
    """Resolve *project_root* in the active task's namespace and require a host-local backend.

    Uses the same task-aware path resolution and file-ops backend check as
    ``tools/builtin/files/tool.py`` so relative roots follow the session/task working
    directory, and remote/sandboxed backends return an explicit unsupported error
    BEFORE any host filesystem walk.
    """
    tid = task_id or "default"
    try:
        from terminal_backends.workspace_paths import _resolve_path_for_task

        resolved = str(_resolve_path_for_task(project_root, tid))
    except Exception as exc:
        return None, f"Project root could not be resolved: {exc}"
    try:
        from tools.builtin.files.tool import _file_ops_uses_host_paths, _get_file_ops

        file_ops = _get_file_ops(tid)
    except Exception as exc:
        return None, f"Task file backend unavailable: {exc}"
    if not _file_ops_uses_host_paths(file_ops):
        return None, (
            "semantic_search requires a host-local terminal backend; this task's file "
            "backend is remote/sandboxed and direct directory walking is unsupported."
        )
    if not os.path.isdir(resolved):
        return None, f"Project root not found: {project_root}"
    return os.path.realpath(os.path.abspath(resolved)), None


def _classify_query(query: str) -> dict[str, Any]:
    query_lower = query.lower()

    symbol_indicators = [r"\bclass\s+\w+", r"\bfunction\s+\w+", r"\bdef\s+\w+",
                         r"\bfn\s+\w+", r"\bfunc\s+\w+", r"\b(struct|enum|trait)\s+\w+"]
    for pat in symbol_indicators:
        if re.search(pat, query):
            match = re.search(r"\b(\w+)\s*$", query)
            return {"type": "symbol", "target": match.group(1) if match else query, "confidence": 0.9}

    error_words = {"error", "bug", "fail", "crash", "issue", "problem", "wrong"}
    if any(w in query_lower for w in error_words):
        return {"type": "error", "target": query, "confidence": 0.7}

    find_words = {"find", "search", "where", "lookup", "locate"}
    if any(w in query_lower.split() for w in find_words):
        return {"type": "search", "target": query, "confidence": 0.6}

    return {"type": "semantic", "target": query, "confidence": 0.5}


def _get_index_db(project_root: str) -> str:
    """Derive index DB path from a canonical hash of the resolved project root.

    Uses the first 16 chars of the SHA-256 of the absolute path to avoid
    basename collisions between /work/a/app and /work/b/app.
    """
    abs_root = os.path.realpath(os.path.abspath(project_root))
    root_hash = hashlib.sha256(abs_root.encode()).hexdigest()[:16]
    index_dir = get_hermes_home() / "semantic-index"
    index_dir.mkdir(parents=True, exist_ok=True)
    return str(index_dir / f"{root_hash}.db")


def _rerank_with_llm(query: str, candidates: list[dict]) -> list[dict]:
    """LLM-rerank every candidate, in batches of ``_RERANK_BATCH_SIZE``.

    Batched so a low-keyword candidate later in the list still reaches the model
    instead of being silently dropped by a fixed first-15 slice. Errors are logged
    (warning/debug) and leave the keyword-ordered candidates untouched.
    """
    if not candidates:
        return candidates
    try:
        from agent.auxiliary_client import call_llm
    except Exception as exc:
        logger.warning("semantic_search: LLM reranker unavailable: %s", exc)
        return candidates

    try:
        batch_scores: list[dict[int, Any]] = []
        for start in range(0, len(candidates), _RERANK_BATCH_SIZE):
            batch = candidates[start:start + _RERANK_BATCH_SIZE]
            items = "\n".join(
                f"[{i}] {c['file']}:{c.get('line', 1)}\n{c['snippet']}"
                for i, c in enumerate(batch)
            )

            prompt = (
                f"Given this search query: \"{query}\"\n\n"
                f"Rank the following code snippets by relevance (0=unrelated, 10=perfect match). "
                f"Return a JSON list of {{index, score, reason}}.\n\n{items}"
            )

            response = call_llm(
                task="session_search",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.1,
                max_tokens=1000,
            )

            # call_llm returns an OpenAI-style response object; extract content
            content = response.choices[0].message.content
            if not content:
                logger.debug("semantic_search: reranker returned empty content for batch at %d", start)
                batch_scores.append({})
                continue

            # Strip markdown code fences if present
            content = content.strip()
            if content.startswith("```"):
                content = re.sub(r"^```(?:json)?\s*", "", content)
                content = re.sub(r"\s*```$", "", content)

            scores = json.loads(content)
            batch_scores.append({
                s["index"]: s["score"]
                for s in scores
                if isinstance(s, dict) and isinstance(s.get("index"), int)
            })

        # Apply scores only after all batches parsed; a bad batch raises above and
        # leaves the keyword ordering intact.
        offset = 0
        for score_map in batch_scores:
            batch_len = min(_RERANK_BATCH_SIZE, len(candidates) - offset)
            for i in range(batch_len):
                c = candidates[offset + i]
                c["relevance"] = score_map.get(i, 0)
                c["score"] = round(c["relevance"] / 10.0, 4)
            offset += batch_len
        candidates.sort(key=lambda c: c.get("relevance", 0), reverse=True)
    except Exception as exc:
        logger.warning("semantic_search: LLM reranking failed; returning keyword order: %s", exc)

    return candidates


def semantic_search(
    query: str,
    project_root: str,
    mode: str = "hybrid",
    max_results: int = 20,
    file_pattern: Optional[str] = None,
    task_id: Optional[str] = None,
) -> str:
    """
    Search code by natural language using LLM-based semantic re-ranking.

    Args:
        query: Natural language search query
        project_root: Root directory of the project
        mode: hybrid (keyword + LLM re-rank), keyword, index
        max_results: Maximum results to return
        file_pattern: Filter by file pattern (e.g., *.py)

    Returns:
        JSON string with ranked search results
    """
    abs_root, root_error = _resolve_task_root(project_root, task_id)
    if root_error or abs_root is None:
        return json.dumps({
            "success": False,
            "error": root_error or f"Project root not found: {project_root}",
        })
    intent = _classify_query(query)

    db_path = _get_index_db(abs_root)

    if mode == "index":
        conn = None
        try:
            conn = sqlite3.connect(db_path)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS chunks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    file_path TEXT,
                    language TEXT,
                    chunk_index INTEGER,
                    text TEXT,
                    start_line INTEGER DEFAULT 1,
                    start_offset INTEGER DEFAULT 0
                )
            """)
            # Migrate indexes built before source offsets were stored.
            existing_cols = {row[1] for row in conn.execute("PRAGMA table_info(chunks)")}
            if "start_line" not in existing_cols:
                conn.execute("ALTER TABLE chunks ADD COLUMN start_line INTEGER DEFAULT 1")
            if "start_offset" not in existing_cols:
                conn.execute("ALTER TABLE chunks ADD COLUMN start_offset INTEGER DEFAULT 0")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_file ON chunks(file_path)")
            conn.execute("PRAGMA synchronous = OFF")
            conn.execute("PRAGMA journal_mode = MEMORY")

            exclude_dirs = {".git", "__pycache__", "node_modules", ".venv", "venv",
                           ".tox", "build", "dist", ".hermes"}

            stats = {"files_processed": 0, "chunks_indexed": 0}
            seen_files = set()
            for root, dirs, files in os.walk(abs_root):
                dirs[:] = [d for d in dirs if d not in exclude_dirs and not d.startswith(".")]
                for file in files:
                    # Skip sensitive files (credentials, private keys, dotfiles, env files, secrets)
                    if _is_sensitive_file(file):
                        continue
                    file_path = os.path.join(root, file)
                    if _is_read_denied(file_path):
                        continue
                    rel_path = os.path.relpath(file_path, abs_root)
                    ext = os.path.splitext(file)[1].lower()
                    lang_map = {".py": "python", ".ts": "typescript", ".js": "javascript",
                                ".go": "go", ".rs": "rust", ".java": "java",
                                ".rb": "ruby", ".c": "c", ".cpp": "cpp", ".cs": "csharp"}
                    language = lang_map.get(ext, "unknown")
                    try:
                        stat_info = os.stat(file_path)
                        if stat_info.st_size > MAX_FILE_SIZE:
                            continue
                        with open(file_path, "r", encoding="utf-8", errors="replace") as f:
                            content = f.read()
                    except Exception:
                        continue
                    records = _chunk_file_records(content)
                    # Delete stale chunks for this file, then re-insert with source offsets.
                    conn.execute("DELETE FROM chunks WHERE file_path = ?", (rel_path,))
                    for i, record in enumerate(records):
                        chunk_text = record["text"]
                        start_line = record["start_line"]
                        start_offset = content.find(chunk_text)
                        conn.execute(
                            "INSERT INTO chunks (file_path, language, chunk_index, text, start_line, start_offset) "
                            "VALUES (?, ?, ?, ?, ?, ?)",
                            (rel_path, language, i, chunk_text, start_line, max(0, start_offset)),
                        )
                        stats["chunks_indexed"] += 1
                    seen_files.add(rel_path)
                    stats["files_processed"] += 1

            # Prune chunks for files not indexed in this pass: deleted files, files that
            # became sensitive/excluded, and files now over MAX_FILE_SIZE. Comparing against
            # the seen_files set (not a self-referential subquery) is what actually removes rows.
            existing_files = {row[0] for row in conn.execute("SELECT DISTINCT file_path FROM chunks")}
            stale_files = existing_files - seen_files
            for stale in stale_files:
                conn.execute("DELETE FROM chunks WHERE file_path = ?", (stale,))
            stats["stale_files_pruned"] = len(stale_files)
            conn.commit()
            return json.dumps({
                "success": True,
                "operation": "index",
                "project": abs_root,
                "stats": stats,
                "message": f"Indexed {stats['files_processed']} files, {stats['chunks_indexed']} chunks",
            })

        except Exception as e:
            return json.dumps({"success": False, "error": f"Index build failed: {e}"})
        finally:
            if conn:
                conn.close()

    query_words = query.lower().split()

    if mode == "keyword":
        try:
            results = []
            exclude_dirs = {".git", "__pycache__", "node_modules", ".venv",
                           "venv", ".tox", "build", "dist", ".hermes"}
            for root, dirs, files in os.walk(abs_root):
                dirs[:] = [d for d in dirs if d not in exclude_dirs and not d.startswith(".")]
                for file in files:
                    if _is_sensitive_file(file):
                        continue
                    if file_pattern:
                        pat = file_pattern.replace("*", ".*").replace("?", ".")
                        if not re.search(pat, file):
                            continue
                    file_path = os.path.join(root, file)
                    if _is_read_denied(file_path):
                        continue
                    try:
                        stat_info = os.stat(file_path)
                        if stat_info.st_size > MAX_FILE_SIZE:
                            continue
                        with open(file_path, "r", encoding="utf-8", errors="replace") as f:
                            content = f.read()
                    except Exception:
                        continue
                    score = sum(1 for w in query_words if w in content.lower()) / max(len(query_words), 1)
                    if score > 0:
                        results.append({
                            "file": os.path.relpath(file_path, abs_root),
                            "score": round(score, 3),
                            "snippet": content[:200],
                        })
            results.sort(key=lambda r: r["score"], reverse=True)
            return json.dumps({
                "success": True,
                "mode": "keyword",
                "query": query,
                "intent": intent,
                "total": len(results),
                "results": results[:max_results],
            }, ensure_ascii=False)

        except Exception as e:
            return json.dumps({"success": False, "error": f"Keyword search failed: {e}"})

    if not os.path.isfile(db_path):
        return json.dumps({
            "success": False,
            "error": "No index found. Run with mode='index' first.",
        })

    conn = None
    try:
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()

        sql = "SELECT file_path, language, chunk_index, text, start_line, start_offset FROM chunks"
        params: list[Any] = []
        if file_pattern:
            pat = file_pattern.replace("*", "%").replace("?", "_")
            sql += " WHERE file_path LIKE ?"
            params.append(pat)
        cursor.execute(sql, params)

        # Stream rows from the cursor and keep only a bounded top-K heap by keyword score:
        # the full index text is never materialized (no fetchall) and only K bounded
        # excerpts are retained for reranking/return.
        candidates: list[dict] = []
        heap: list[tuple[float, int, dict]] = []
        row_seq = 0
        for file_path, language, chunk_idx, text, start_line, start_offset in cursor:
            row_seq += 1
            # Stale/sensitive rows from an older index must never reach results or LLM prompts.
            if _is_sensitive_file(os.path.basename(file_path)) or _is_read_denied(
                os.path.join(abs_root, file_path)
            ):
                continue
            # Score the WHOLE chunk (keyword selection), but retain only a bounded excerpt
            # centered on the earliest query-term match plus source line/offset metadata.
            kw_score = sum(1 for w in query_words if w in text.lower()) / max(len(query_words), 1)
            excerpt, line_offset = _make_excerpt(text, query_words)
            chunk_start_line = int(start_line or 1)
            candidate = {
                "file": file_path,
                "language": language,
                "chunk": chunk_idx,
                "line": chunk_start_line + line_offset,
                "chunk_start_line": chunk_start_line,
                "start_offset": int(start_offset or 0),
                "keyword_score": kw_score,
                "snippet": excerpt,
            }
            if len(heap) < _MAX_RERANK_CANDIDATES:
                heapq.heappush(heap, (kw_score, -row_seq, candidate))
            elif kw_score > heap[0][0]:
                heapq.heapreplace(heap, (kw_score, -row_seq, candidate))

        # Pre-sort by keyword score so the reranker sees a reasonable order; an
        # explicit window bounds LLM work. Every candidate inside the window is
        # scored (batched inside _rerank_with_llm), so a low-keyword relevant chunk
        # beyond the first prompt-sized slice can still be surfaced.
        candidates = [entry[2] for entry in heap]
        candidates.sort(key=lambda c: c["keyword_score"], reverse=True)
        if row_seq > _MAX_RERANK_CANDIDATES:
            logger.debug(
                "semantic_search: reranking top %d of %d indexed chunks by keyword score",
                _MAX_RERANK_CANDIDATES, row_seq,
            )
        top_candidates = candidates

        if mode in ("semantic", "hybrid"):
            top_candidates = _rerank_with_llm(query, top_candidates)

        for c in top_candidates:
            if "score" not in c:
                c["score"] = c["keyword_score"]

        return json.dumps({
            "success": True,
            "mode": mode,
            "query": query,
            "intent": intent,
            "total": len(top_candidates),
            "results": top_candidates[:max_results],
        }, ensure_ascii=False)

    except Exception as e:
        return json.dumps({"success": False, "error": str(e)})
    finally:
        if conn:
            conn.close()


def check_semantic_search_requirements() -> bool:
    try:
        from agent.auxiliary_client import call_llm
        return True
    except ImportError:
        return False


SEMANTIC_SEARCH_SCHEMA = {
    "name": "semantic_search",
    "description": (
        "Search code by natural language using keyword selection plus LLM-based re-ranking "
        "through the auxiliary client (call_llm task='session_search').\n\n"
        "First run with mode='index' to build the chunk index.\n"
        "Modes:\n"
        "- hybrid (default): Keyword selection + auxiliary-LLM semantic re-ranking\n"
        "- semantic: Keyword selection + auxiliary-LLM re-ranking (same as hybrid)\n"
        "- keyword: Fast local keyword search (no index needed)\n"
        "- index: Build/update the chunk index\n\n"
        "Retrieval window: chunks are scored by keyword overlap over the whole chunk; the\n"
        "top 60 candidates are reranked by the auxiliary LLM in batches of 15 (only a bounded\n"
        "excerpt of up to 600 chars centered on the earliest query-term match is sent, with\n"
        "source line metadata). Requires a host-local terminal backend for directory walks.\n\n"
        "Query understanding: auto-detects symbol lookups, error searches, and general queries."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "Natural language search query",
            },
            "project_root": {
                "type": "string",
                "description": "Root directory of the project",
            },
            "mode": {
                "type": "string",
                "description": "Search mode: hybrid, semantic, keyword, index",
                "enum": ["hybrid", "semantic", "keyword", "index"],
                "default": "hybrid",
            },
            "max_results": {
                "type": "integer",
                "description": "Maximum results to return",
                "default": 20,
            },
            "file_pattern": {
                "type": "string",
                "description": "Filter by file pattern (e.g., *.py)",
            },
            "task_id": {
                "type": "string",
                "description": "Optional task ID for tracking",
            },
        },
        "required": ["query", "project_root"],
    },
}


from tools.registry import registry

registry.register(
    name="semantic_search",
    toolset="code_search",
    schema=SEMANTIC_SEARCH_SCHEMA,
    handler=lambda args, **kw: semantic_search(
        query=args.get("query", ""),
        project_root=args.get("project_root", ""),
        mode=args.get("mode", "hybrid"),
        max_results=args.get("max_results", 20),
        file_pattern=args.get("file_pattern"),
        task_id=kw.get("task_id"),
    ),
    check_fn=check_semantic_search_requirements,
    emoji="🧠",
)
