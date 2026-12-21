"""state-declared-schema variants in data order."""

from dataclasses import replace
from functools import partial

from hermes_upgrade.passes.api import Deviation, Variant
from hermes_upgrade.routines.early_fts_ddl import DEFERRED_INDEX_SQL, DEFERRED_INDEX_SQL_212
from hermes_upgrade.routines.floor_ddl import (
    SCHEMA_0_20_2,
    SCHEMA_0_20_6,
    SCHEMA_0_21_0,
    SCHEMA_0_21_1,
    SCHEMA_0_21_2,
)
from hermes_upgrade.routines.floor_open import FLOOR_SCHEMA, declaration

from . import ddl_0_23_2, since_0_21_4, since_0_21_5, since_0_21_6, since_0_22_1, since_0_22_3, since_0_23_1
from .since_0_23_1 import cache_miss, cached_tables, reference
from .since_0_23_6 import variant
from .since_1_0_0 import variant as variant_1_0_0

__all__ = ("SCHEMAS", "VARIANTS", "cache_miss", "cached_tables", "reference")

_QUARANTINE = Deviation(
    "Q05", "Reserve the quarantine destination, including WAL, SHM and rollback-journal names.",
    "Do not overwrite earlier recovery evidence if a sidecar is already present.",
    "state-schema.md §3 state-declared-schema",
)
_CACHE_ACCESS = Deviation(
    "Q08", "Create no schema cache directory that would lack owner read or write (umask leaving 0500,"
    " 0400, 000 or 0300), write no cache file into another user's existing directory without read,"
    " and write no cache file whose creation mode would lack owner read.",
    "The engine cannot publish such a directory, read such a file back or sync another user's"
    " unlistable directory; Hermes re-derives the reference in memory and persists it only when"
    " permissions allow.",
    "state-schema.md §3 state-declared-schema",
)
_FRESH_MODE = Deviation(
    "Q09", "Publish a fresh floor state.db whose SQLite creation mode (0644 under the umask) lacks owner"
    " read with owner read added.",
    "The engine reads every stage back while settling, verifying and fingerprinting it.",
    "state-schema.md §3 state-declared-schema",
)

# The code move changed one comment in the hashed DDL, not the schema conversion.
# v0.23.3:persistence/sqlite/_schema_ddl.py:416; _schema.py:795-845.
_MOVED = ddl_0_23_2.SCHEMA_SQL.replace(
    "tools/delegate_tool_resumable.py", "persistence.authority.subagents", 1
)
# Copied from hermes-agent v1.0.0 persistence/sqlite/_schema_ddl.py:253-257; changes: splice column.
_PROJECT = _MOVED.replace(
    "    prompt_cache_clock TEXT,\n", "    prompt_cache_clock TEXT,\n    project_id TEXT,\n", 1
)

SCHEMAS = {
    "0.21.1": SCHEMA_0_21_1,
    **dict.fromkeys(("0.21.2", "0.21.3"), SCHEMA_0_21_2),
    "0.21.0": SCHEMA_0_21_0,
    "0.20.6": SCHEMA_0_20_6,
    **dict.fromkeys(("0.20.2", "0.20.3", "0.20.4", "0.20.5"), SCHEMA_0_20_2),
    "0.20.1": FLOOR_SCHEMA,
    "0.23.1": since_0_23_1.SCHEMA_SQL,
    "0.23.2": ddl_0_23_2.SCHEMA_SQL,
    **dict.fromkeys(("0.23.3", "0.23.4", "0.23.5"), _MOVED),
    "0.23.6": _MOVED,
    "1.0.0": _PROJECT,
    "1.0.1": _PROJECT,
    "1.0.2": _PROJECT,
}
SCHEMAS.update(dict.fromkeys(("0.22.6", "0.22.7", "0.23.0"), since_0_22_3.SCHEMA_SQL))
SCHEMAS.update(dict.fromkeys(("0.22.3", "0.22.4", "0.22.5"), since_0_22_3.SCHEMA_SQL))

SCHEMAS["0.22.1"] = since_0_22_1.SCHEMA_SQL

SCHEMAS.update(dict.fromkeys(("0.21.6", "0.21.7", "0.22.0", "0.22.2"), since_0_21_6.SCHEMA_SQL))

SCHEMAS["0.21.4"] = since_0_21_4.SCHEMA_SQL
SCHEMAS["0.21.5"] = since_0_21_5.SCHEMA_SQL

VARIANTS = (
    Variant(
        since_0_21_4.ROUTINE, since_0_21_4.SINCE, since_0_21_4.pending,
        phases={"base": since_0_21_4.run_base, "columns": since_0_21_4.run_columns,
                "deferred": since_0_21_4.run_deferred},
    ),
    Variant(
        since_0_21_5.ROUTINE, since_0_21_5.SINCE, since_0_21_5.pending,
        phases={"base": since_0_21_5.run_base, "columns": since_0_21_5.run_columns,
                "deferred": since_0_21_5.run_deferred},
    ),
    Variant(
        since_0_21_6.ROUTINE, since_0_21_6.SINCE, since_0_21_6.pending,
        phases={"base": since_0_21_6.run_base, "columns": since_0_21_6.run_columns,
                "deferred": since_0_21_6.run_deferred},
    ),
    Variant(
        since_0_22_1.ROUTINE, since_0_22_1.SINCE, since_0_22_1.pending,
        phases={"base": since_0_22_1.run_base, "columns": since_0_22_1.run_columns,
                "deferred": since_0_22_1.run_deferred},
    ),
    Variant(
        since_0_22_3.ROUTINE,
        since_0_22_3.SINCE,
        since_0_22_3.pending,
        phases={
            "base": since_0_22_3.run_base,
            "columns": since_0_22_3.run_columns,
            "deferred": since_0_22_3.run_deferred,
        },
    ),
    Variant(
        since_0_23_1.ROUTINE,
        since_0_23_1.SINCE,
        since_0_23_1.pending,
        phases={
            "base": since_0_23_1.run_base,
            "columns": since_0_23_1.run_columns,
            "deferred": since_0_23_1.run_deferred,
        },
    ),
    Variant(
        since_0_23_1.ROUTINE,
        "0.23.2",
        partial(since_0_23_1.pending, schema_sql=ddl_0_23_2.SCHEMA_SQL),
        phases={
            "base": partial(since_0_23_1.run_base, schema_sql=ddl_0_23_2.SCHEMA_SQL),
            "columns": partial(since_0_23_1.run_columns, schema_sql=ddl_0_23_2.SCHEMA_SQL),
            "deferred": since_0_23_1.run_deferred,
        },
    ),
    variant("0.23.6"),
    variant_1_0_0(_PROJECT),
)

_EARLY_DECLARATIONS = (
    declaration(),
    declaration("0.20.2", SCHEMA_0_20_2),
    declaration("0.20.6", SCHEMA_0_20_6),
    declaration("0.21.0", SCHEMA_0_21_0),
    declaration("0.21.1", SCHEMA_0_21_1, DEFERRED_INDEX_SQL),
    declaration("0.21.2", SCHEMA_0_21_2, DEFERRED_INDEX_SQL_212),
)
VARIANTS = tuple(
    replace(v, deviations=(*v.deviations, _QUARANTINE, _CACHE_ACCESS))
    for v in (*(replace(v, deviations=(*v.deviations, _FRESH_MODE)) for v in _EARLY_DECLARATIONS), *VARIANTS)
)
