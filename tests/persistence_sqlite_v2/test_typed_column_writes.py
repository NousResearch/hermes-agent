"""Every registered statement that writes a turn's payload or a receipt's result writes its typed columns with it
(spec 036, SC9 close, supervisor's ruling E).

``turns.payload_json`` carries six typed columns (:data:`TURN_TYPED`) and ``receipts.result_json`` eight
(:data:`RECEIPT_TYPED`), filled by the provider's Python from the same body. The parity test covers the verbs of the
suites it names; this one reads the text of every registered statement, so a write site outside them cannot write a
body without its typed columns. An ``INSERT`` naming the body column, an ``UPDATE ... SET`` assigning it (plain or
row-value) and an upsert's ``DO UPDATE SET`` assigning it each must name every typed column of its table. The scan
fails closed: a statement that writes one of the two tables and names its body column outside a ``RETURNING`` list,
in a form the scan does not parse, is a failure too. A statement exempted is named in :data:`EXEMPT` with the typed
columns it omits and why; it must omit exactly those.
"""

from __future__ import annotations

import importlib
import pkgutil
import re

import persistence.sqlite_v2 as v2
from persistence.sqlite_v2 import sql_registry
from persistence.sqlite_v2.ddl.state import RECEIPT_TYPED, TURN_TYPED

TABLES = {"turns": ("payload_json", TURN_TYPED), "receipts": ("result_json", RECEIPT_TYPED)}
#: statement name -> (the typed columns it omits, why)
EXEMPT = {
    "delete.tomb.runs": (
        set(RECEIPT_TYPED) - {"r_status"},
        "the run tombstone's body is built in the statement by json_object over the run's own fields (id, kind, "
        "status, generation, ...); of the typed paths only status is a member of it, so the seven others are NULL "
        "by the body's shape and the statement names r_status alone",
    ),
}
#: Writers the scan must find, so a pattern that stops matching fails here instead of passing on nothing.
KNOWN = {"admissions.admit.insert", "admissions.payload.set", "admissions.retarget", "runtime.receipt.put",
         "runtime.local.receipt.put", "bindings.receipt.set", "profile_identity.receipts.set", "delete.tomb.runs"}
_IGNORE = re.IGNORECASE


def _registry() -> dict[str, str]:
    for module in pkgutil.walk_packages(v2.__path__, v2.__name__ + "."):
        importlib.import_module(module.name)            # every module registers its statements on import
    return {statement.name: sql_registry.get(statement.name).sql for statement in sql_registry.all_statements()}


def _target(table: str) -> str:
    return rf"(?:\w+\.)?{table}\b(?:\s+AS\s+\w+)?"


def _assigned(sets: str) -> set[str]:
    """The columns a SET list assigns: ``a = ...`` items and ``(a, b) = (...)`` row-value items."""
    cols = set(re.findall(r"(?:^|,)\s*(?:\w+\.)?(\w+)\s*=", sets))
    for group in re.findall(r"(?:^|,)\s*\(([^()]*)\)\s*=", sets):
        cols |= {c.strip().split(".")[-1] for c in group.split(",")}
    return cols


def _writes(sql: str, table: str, body: str) -> tuple[list[set[str]], bool]:
    """(the column sets of each parsed write of ``table`` in ``sql`` that writes ``body``, whether ``sql`` writes
    ``table`` and names ``body`` outside RETURNING in a form not parsed)."""
    sql = " ".join(sql.split())
    found = [cols for m in re.finditer(rf"\bINTO\s+{_target(table)}\s*\(([^)]*)\)", sql, _IGNORE)
             if body in (cols := {c.strip() for c in m.group(1).split(",")})]
    sets = (rf"(?:\bUPDATE\s+(?:OR\s+\w+\s+)?{_target(table)}|\bINTO\s+{_target(table)}.*?\bDO\s+UPDATE)"
            r"\s+SET\s+(.*?)(?=\bWHERE\b|\bRETURNING\b|\bFROM\b|$)")
    found += [cols for m in re.finditer(sets, sql, _IGNORE) if body in (cols := _assigned(m.group(1)))]
    writes_table = re.search(rf"\b(?:INTO|UPDATE(?:\s+OR\s+\w+)?)\s+{_target(table)}", sql, _IGNORE)
    named = re.search(rf"\b{body}\b", re.split(r"\bRETURNING\b", sql, flags=_IGNORE)[0])
    return found, bool(writes_table and named and not found)


def _violations(statements: dict[str, str]) -> tuple[dict[str, set[str]], dict[str, list[str]], list[str]]:
    """(writer -> the typed columns it omits, offender -> the columns it lacks, the unparsed writers)."""
    writers: dict[str, set[str]] = {}
    missing: dict[str, list[str]] = {}
    unparsed = []
    for name, sql in statements.items():
        for table, (body, typed) in TABLES.items():
            found, opaque = _writes(sql, table, body)
            if opaque:
                unparsed.append(name)
            for cols in found:
                omitted = set(typed) - cols
                writers[name] = writers.get(name, set()) | omitted
                if omitted and name not in EXEMPT:
                    missing[name] = sorted(omitted)
    return writers, missing, unparsed


def test_every_write_of_a_typed_body_names_all_its_typed_columns():
    writers, missing, unparsed = _violations(_registry())
    assert not missing, f"statements writing a typed body without all its typed columns: {missing}"
    assert not unparsed, f"statements writing a typed body in a form the scan does not parse: {unparsed}"
    assert KNOWN <= set(writers), sorted(KNOWN - set(writers))
    for name, (omits, _why) in EXEMPT.items():
        assert writers.get(name) == omits, (name, sorted(writers.get(name, ())), sorted(omits))


def test_the_scan_catches_row_value_updates_aliased_inserts_and_unparsed_forms():
    _writers, missing, unparsed = _violations({
        "row_value": "UPDATE turns SET (payload_json, payload_digest) = (?1, ?2) WHERE id = ?3",
        "aliased": "INSERT INTO receipts AS r (key, kind, result_json, created_at) SELECT ?1, ?2, ?3, ?4",
        "opaque": "INSERT INTO turns SELECT * FROM staged WHERE staged.payload_json IS NOT NULL",
        "returning_only": "UPDATE turns SET status = 'started' WHERE id = ?1 RETURNING payload_json",
    })
    assert set(missing) == {"row_value", "aliased"}
    assert missing["row_value"] == sorted(TURN_TYPED) and missing["aliased"] == sorted(RECEIPT_TYPED)
    assert unparsed == ["opaque"]
