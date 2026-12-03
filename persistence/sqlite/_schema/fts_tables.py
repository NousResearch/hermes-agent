"""The two search-index tables at their lowest level: which of them this runtime can serve (the FTS5 module, the
trigram tokenizer), the layouts a stored table may carry, and how both are regenerated from ``messages``. The
open-time FTS paths in the package's ``__init__`` and the ``messages`` table rebuild (:mod:`.messages_pk`) share these.
"""

from __future__ import annotations

import logging
import sqlite3
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from .._holder import StoreHolder

# Pre-split logger identity so log filtering/capture is unchanged.
logger = logging.getLogger("hermes_state")

_LEGACY_INLINE_CONCAT_SQL = (
    "COALESCE(content, '') || ' ' || COALESCE(tool_name, '') || ' ' || COALESCE(tool_calls, '') "
)


_CLEAR_REBUILD_MARKERS_SQL = "DELETE FROM state_meta WHERE key IN ('fts_rebuild_high_water', 'fts_rebuild_progress')"


def _fts_table_probe(holder: StoreHolder, cursor: sqlite3.Cursor, table_name: str) -> Optional[bool]:
    """True = queryable, False = absent, None = FTS module/tokenizer missing or content
    undecodable (index degraded, store accessible). Invalid UTF-8 surfaces as a bare
    UnicodeDecodeError on some builds and OperationalError("Could not decode to UTF-8")
    on others; both are caught so the probe never raises into init/recovery flows.
    Anything else (malformed schema, corrupt vtable) re-raises."""
    try:
        cursor.execute(f"SELECT * FROM {table_name} LIMIT 0")
        return True
    except UnicodeDecodeError as exc:
        decode_exc = exc
    except sqlite3.OperationalError as exc:
        if _is_fts5_unavailable_error(exc):
            # A missing trigram tokenizer only affects trigram search; only a missing
            # FTS5 module disables FTS entirely.
            if _is_trigram_unavailable_error(exc):
                _warn_trigram_unavailable(holder, exc)
            else:
                _warn_fts5_unavailable(holder, exc)
            return None
        if "no such table" in str(exc).lower():
            return False
        if "decode to utf-8" not in str(exc).lower():
            raise
        decode_exc = exc
    logger.warning(
        "%s probe encountered invalid UTF-8 in FTS content; "
        "search may return incomplete results until FTS is rebuilt: %s", table_name, decode_exc,
    )
    return None


def _is_fts5_unavailable_error(exc: sqlite3.OperationalError) -> bool:
    """No FTS5 module, or an optional tokenizer missing (same capability-error shape)."""
    err = str(exc).lower()
    return ("no such module" in err and "fts5" in err) or _is_trigram_unavailable_error(exc)


def _is_trigram_unavailable_error(exc: sqlite3.OperationalError) -> bool:
    """Only the trigram tokenizer is missing (it needs SQLite >= 3.34): "this one index can't be served",
    never "disable FTS"."""
    return "no such tokenizer: trigram" in str(exc).lower()


def _db_has_legacy_inline_fts(cursor: sqlite3.Cursor) -> bool:
    """messages_fts exists in ANY pre-v23 shape: every legacy shape lacks
    tool_name, so "stored CREATE lacks tool_name" catches them all. False when absent.

    v23's messages_fts is external-content over THREE real columns (content, tool_name, tool_calls).
    Every pre-v23 shape lacks the tool_name/tool_calls columns — whether the old inline single-column
    form (v11..v22) or the even older external-content single-column form (v10-era, pre-#16751). We
    therefore detect "needs optimize" as "the stored CREATE lacks the tool_name column", which is the
    precise v23 marker and correctly catches BOTH legacy variants.
    """
    row = cursor.execute(
        "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'messages_fts'"
    ).fetchone()
    return row is not None and "tool_name" not in (row[0] or "")


def _warn_trigram_unavailable(holder: StoreHolder, exc: sqlite3.OperationalError) -> None:
    """Log once that the trigram tokenizer is missing; base FTS5 stays enabled."""
    if getattr(holder, "_trigram_unavailable_warned", False):  # attr is lazily created here
        return
    holder._trigram_unavailable_warned = True
    logger.info(
        "SQLite trigram tokenizer unavailable for %s "
        "(requires SQLite >= 3.34, this build is %s); "
        "CJK/substring search will fall back to LIKE: %s",
        holder.db_path,
        sqlite3.sqlite_version,
        exc,
    )


def _warn_fts5_unavailable(holder: StoreHolder, exc: sqlite3.OperationalError) -> None:
    holder._fts_enabled = False
    if holder._fts_unavailable_warned:
        return
    holder._fts_unavailable_warned = True
    logger.warning(
        "SQLite FTS5 unavailable for %s; full-text session search "
        "disabled. Run `hermes update` to rebuild the venv with a "
        "current Python (managed uv guarantees FTS5). (underlying error: %s)",
        holder.db_path,
        exc,
    )


def _rebuild_fts_indexes(cursor: sqlite3.Cursor, *, legacy: bool = False, include_trigram: bool = True) -> None:
    """v23+ external-content 'rebuild'. It indexes EVERY row, so the deferred-backfill
    markers are cleared or the worker would re-insert covered rows (duplicates).
    ``legacy`` (pre-v23 inline layout) has no external-content 'rebuild' source, so it
    DELETEs + reinserts the concatenated content the legacy triggers produced."""
    tables = ("messages_fts", "messages_fts_trigram") if include_trigram else ("messages_fts",)
    for tbl in tables:
        if legacy:
            cursor.execute(f"DELETE FROM {tbl}")
            cursor.execute(f"INSERT INTO {tbl}(rowid, content) SELECT id, {_LEGACY_INLINE_CONCAT_SQL}FROM messages")
        else:
            cursor.execute(f"INSERT INTO {tbl}({tbl}) VALUES('rebuild')")
    if not legacy:
        cursor.execute(_CLEAR_REBUILD_MARKERS_SQL)
