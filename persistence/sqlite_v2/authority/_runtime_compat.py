"""Saved-state compatibility on sqlite-v2: the check ``begin_epoch`` runs inside the owner takeover's write, before the
epoch is appended, so this build's owner never recovers or dispatches saved state a marker declares this build cannot
read. A refusal rolls the write back. The rules are ``session_rules.state_compat``; the markers and the writer stamp
are ``state_meta`` keys, as legacy stores them (main 6b94e1f2f70, 015b9aa2b08).

Both key families start with ``state_compat.``, so one seek of the key index reads the markers and the stamp together.
"""

from __future__ import annotations

from typing import Any, Optional

from persistence.core.canonical import canonical_json
from session_rules.state_compat import (
    FEATURE_MARKER_PREFIX, STATE_FEATURES, WRITER_KEY, CompatVerdict, StateRelease, assess_state_compatibility,
    declared_features, parse_writer_record, release_for, require_compatible,
)

from .. import sql_registry
from .._ddl import SCHEMA_VERSION

__all__ = ["activate_for_running_build", "compat_facts", "running_release"]

_FAMILY = "state_compat."
assert FEATURE_MARKER_PREFIX.startswith(_FAMILY) and WRITER_KEY.startswith(_FAMILY)
_FAMILY_END = _FAMILY[:-1] + chr(ord(_FAMILY[-1]) + 1)

# The stored value as bytes: text that is not valid UTF-8 reads as unreadable instead of raising before the refusal.
_FACTS = sql_registry.declare(
    "runtime.state_compat.facts", "admin",
    """SELECT key, CAST(value AS BLOB) FROM state_meta INDEXED BY sqlite_autoindex_state_meta_1
    WHERE key >= ?1 AND key < ?2""",
)
_STAMP = sql_registry.declare(
    "runtime.state_compat.stamp", "admin",
    """INSERT INTO state_meta(key, value) VALUES (?1, ?2) ON CONFLICT(key) DO UPDATE SET value = excluded.value
    WHERE state_meta.value IS NOT excluded.value""",
)


def running_release() -> StateRelease:
    """This build's saved-state identity; its version changes with the schema and with the feature set."""
    return release_for(SCHEMA_VERSION, STATE_FEATURES)


def _decoded(raw: Any) -> str:
    """A stamp row that is NULL (a legacy file) or not valid UTF-8 reads as "" (unreadable), as legacy's."""
    if raw is None:
        return ""
    try:
        return bytes(raw).decode("utf-8")
    except UnicodeDecodeError:
        return ""


def compat_facts(conn: Any) -> tuple[frozenset[str], Optional[str]]:
    """The declared feature markers and the raw writer stamp (None when absent) of the store on ``conn``."""
    keys: list[str] = []
    writer: Optional[str] = None
    for key, raw in conn.execute(_FACTS, (_FAMILY, _FAMILY_END)).fetchall():
        if key == WRITER_KEY:
            writer = _decoded(raw)
        else:
            keys.append(key)
    return declared_features(keys), writer


def activate_for_running_build(conn: Any) -> CompatVerdict:
    """The owner takeover's check: every feature marker must name a feature this build reads and the writer stamp
    must parse; then the store is stamped with this build as its writer."""
    target = running_release()
    declared, writer = compat_facts(conn)
    source = parse_writer_record(writer, schema_version=SCHEMA_VERSION)
    verdict = require_compatible(assess_state_compatibility(declared, source=source, target=target))
    conn.execute(_STAMP, (WRITER_KEY, canonical_json(target.to_record())))
    return verdict
