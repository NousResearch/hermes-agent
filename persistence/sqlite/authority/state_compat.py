"""Saved-state compatibility on SQLite: the check ``begin_runtime_epoch`` runs inside the owner takeover's write,
before the epoch bump, so this build's owner never recovers or dispatches saved state a marker declares this build
cannot read (the schema setup of the store's open precedes it). A refusal rolls the write back. The rules are
``session_rules.state_compat``.
"""

from __future__ import annotations

import hashlib
import sqlite3

from persistence.core.canonical import canonical_json
from session_rules.state_compat import (
    FEATURE_MARKER_PREFIX, STATE_FEATURES, WRITER_KEY, CompatVerdict, StateRelease, assess_state_compatibility,
    declared_features, parse_writer_record, require_compatible,
)

from .._schema_ddl import SCHEMA_VERSION
from .._state.keys import prefix_range


def running_release() -> StateRelease:
    """This build's saved-state identity; its version changes with the schema and with the feature set."""
    digest = hashlib.sha256(",".join(sorted(STATE_FEATURES)).encode()).hexdigest()[:8]
    return StateRelease(f"state-{SCHEMA_VERSION}+{digest}", SCHEMA_VERSION, STATE_FEATURES)


def _writer_stamp(conn: sqlite3.Connection) -> str | bytes | None:
    """The writer stamp as stored; None only when its row is absent. A present row that is SQL NULL or TEXT that is
    not valid in the database encoding reads as "" (unreadable), so it is refused like a torn stamp instead of read
    as an unstamped store and overwritten, or raised as a store error before the refusal. TEXT is decoded here, not
    by SQLite; BLOBs stay bytes as before."""
    row = conn.execute("SELECT CAST(COALESCE(value, '') AS BLOB), typeof(value), encoding "
                       "FROM state_meta, pragma_encoding WHERE key = ?", (WRITER_KEY,)).fetchone()
    if row is None:
        return None
    raw, kind, encoding = row
    if kind != "text":
        return raw
    try:
        return raw.decode(encoding)
    except UnicodeDecodeError:
        return ""


def activate_for_running_build(conn: sqlite3.Connection) -> CompatVerdict:
    """The owner takeover's check: every feature marker must name a feature this build reads and the writer stamp
    must parse; then the store is stamped with this build as its writer. It reads only ``state_meta`` and
    ``schema_version``, tables every writable open creates."""
    target = running_release()
    markers = conn.execute("SELECT key FROM state_meta WHERE key >= ? AND key < ?", prefix_range(FEATURE_MARKER_PREFIX))
    declared = declared_features(key for (key,) in markers)
    schema = conn.execute("SELECT MAX(version) FROM schema_version").fetchone()[0]
    source = parse_writer_record(_writer_stamp(conn), schema_version=schema)
    verdict = require_compatible(assess_state_compatibility(declared, source=source, target=target))
    conn.execute("INSERT INTO state_meta(key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value "
                 "WHERE state_meta.value IS NOT excluded.value", (WRITER_KEY, canonical_json(target.to_record())))
    return verdict
