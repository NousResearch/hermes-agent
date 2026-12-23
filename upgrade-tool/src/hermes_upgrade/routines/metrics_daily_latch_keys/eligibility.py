"""Recognize stored bases the tagged daily writers can select."""

import json
import re
import sqlite3
from collections.abc import Iterator
from functools import cache

from hermes_upgrade.lib import sqlitex
from hermes_upgrade.lib.release_data import defaults

from .contract import COUNTERS, EXTENSION_KIND_FAILURE_CLASSES, OMISSIONS

PREFIX = "daily_once:"
_IDENTIFIER = re.compile(r"[a-z0-9][a-z0-9._:/@+\-]*")
_NOT_SETTINGS = {("telemetry",), ("onboarding",), ("monitoring", "install_id")}
_REFERENCE = re.compile(r"\btelemetry_state\b", re.IGNORECASE)


# v1.0.2 shared_metrics_config_off_default.py:43-67 projects DEFAULT_CONFIG to setting paths.
# Original: project only the closed vocabulary, without needing the defaults' values.
def _settings(node: dict, prefix: tuple[str, ...] = ()) -> Iterator[str]:
    for key, value in node.items():
        if not isinstance(key, str) or key.startswith("_"):
            continue
        parts = (*prefix, key)
        path = ".".join(parts)
        if parts not in _NOT_SETTINGS and len(path) <= 96 and _IDENTIFIER.fullmatch(path):
            yield path
            if isinstance(value, dict):
                yield from _settings(value, parts)


# Original: cache the closed, release-owned DEFAULT_CONFIG key projection.
@cache
def _setting_paths(target: str) -> frozenset[str]:
    return frozenset(_settings(defaults(target)))


# Also shared_metrics_contract.py:1984-1995. Changes (key): validate the projected key, not a live
# resource; a missing surface can be supplied iff this metric has a nonempty surface enum. Never
# elide execution_surface.
# Copied from hermes-agent v1.0.2 hermes_cli/observability/shared_metrics_contract.py:1250-1277; changes: key.
def _valid(metric: str, dims: dict, target: str) -> bool:
    fields = COUNTERS[target][metric]
    if "surface" in dims or not dims.keys() <= fields.keys():
        return False
    missing = fields.keys() - dims.keys()
    if "surface" in missing and fields["surface"]:
        missing.remove("surface")
    if missing not in OMISSIONS.get(metric, (set(),)):
        return False
    for field, value in dims.items():
        if not isinstance(value, str):
            return False
        rule = fields[field]
        if isinstance(rule, int):
            if len(value) > rule or not _IDENTIFIER.fullmatch(value):
                return False
        elif value not in (_setting_paths(target) if rule is None else rule):
            return False
    if metric != "hermes.extension.install.count" or "failure_class" not in dims:
        return True
    kind, failure = dims["kind"], dims["failure_class"]
    return (
        failure in EXTENSION_KIND_FAILURE_CLASSES[kind]
        and (failure == "none") == (dims["outcome"] == "success")
        and (kind == "skill" or dims["registry"] == "none")
    )


# Original: invert the key generation at v1.0.2 shared_metrics.py:359-362,187-188 by round trip.
def old_base(key: str, target: str) -> bool:
    if not key.startswith(PREFIX):
        return False
    metric, _, suffix = key.removeprefix(PREFIX).partition(":")
    if metric not in COUNTERS.get(target, {}):
        return False
    try:
        dims = json.loads(suffix)
    except (ValueError, RecursionError):
        return False
    return (isinstance(dims, dict) and _valid(metric, dims, target)
            and suffix == json.dumps(dims, sort_keys=True, separators=(",", ":")))


# Original: leave observer-bearing stores to the real application, as for the schema carry.
def _observed(db: sqlite3.Connection) -> bool:
    for kind, table, sql in db.execute("SELECT type,tbl_name,sql FROM sqlite_schema WHERE sql IS NOT NULL"):
        if kind in ("view", "trigger") and (_REFERENCE.search(sql) or table.casefold() == "telemetry_state"):
            return True
        if kind == "table" and any(
            "telemetry_state" in (table.casefold(), row[2].casefold())
            for row in db.execute("SELECT * FROM pragma_foreign_key_list(?)", (table,))
        ):
            return True
    return False


# Original: scan only the old-key namespace; never select a dated-only dimension set.
def bases(db: sqlite3.Connection, target: str) -> Iterator[str]:
    if (sqlitex.table_exists(db, "telemetry_state")
            and {"key", "value"} <= sqlitex.columns(db, "telemetry_state").keys() and not _observed(db)):
        for (key,) in db.execute(
            "SELECT key FROM telemetry_state WHERE key COLLATE BINARY >= ? AND key COLLATE BINARY < ? "
            "ORDER BY key COLLATE BINARY",
            (PREFIX, "daily_once;"),
        ):
            if isinstance(key, str) and old_base(key, target):
                yield key
