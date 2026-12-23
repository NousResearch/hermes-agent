"""Persist only boot's catch-up of receipt-unaware compression (PASS-BRIEF class (a)).

initialize_session_authority calls adopt_local_compressions before synchronous restore
(v0.22.3:gateway/session_authority.py:1391-1408), from 0.23.4 inside async preparation
(v0.23.4:gateway/session_local_startup.py:127-141; v1.0.2:gateway/session_local_startup.py:125-183).
At the target and at 1.0.2 restore and local transcript resolution read the advanced receipt;
the session store reads the independently advanced route. No live registry, epoch or scheduling.
Unknown launch namespace leaves both pointers intact for a live restore (G18); even a moved
profile can retry from 0.23.1. From 0.22.6 idle ended receipts need first touch; from 0.23.6
unadopted worker edges are no longer continuations (S06).
"""

import json
import sqlite3
from dataclasses import dataclass
from itertools import pairwise
from sqlite3 import Connection

from hermes_upgrade.lib import sqlitex
from hermes_upgrade.passes.owner_boot_memory import (
    LEGACY_PREFIX,
    POLICY_PREFIX,
    State,
    chain_step_sql,
    walk_chain,
)

from .identity import owned, source_profile

ROUTINE = "local-adopt-untracked-compression"


@dataclass(frozen=True, slots=True)
class Rules:
    selective: bool
    moved: bool
    typed: bool
    worker_guard: bool


# Copied from hermes-agent v0.22.6 hermes_state_mutation_retirement.py:16-16; changes: local name.
_CLOSE = "gateway.viewer_close.v1:"


# Original: the projection needs these columns and the preferred-step query forces the message index.
def _available(db: Connection, rules: Rules) -> bool:
    needed = {
        "sessions": {"id", "session_key", "chat_id", "user_id", "parent_session_id", "model_config",
                     "source", "end_reason", "ended_at", "started_at", "last_activity_at",
                     "runtime_revision"},
        "gateway_routing": {"scope", "session_key", "entry_json"},
        "state_meta": {"key", "value"},
        "messages": {"session_id", "timestamp"},
    }
    if rules.worker_guard:
        needed["sessions"].add("created_source")
    if rules.selective:
        needed["session_admissions"] = {"target_session_id", "status"}
    return all(sqlitex.columns(db, name).keys() >= cols for name, cols in needed.items()) and (
        sqlitex.index_exists(db, "idx_messages_session")
    )


# v0.22.3 gateway/session_local_recovery.py:354-357, v0.22.6 :448-453.
# v1.0.2 persistence/sqlite/authority/_local.py:210-225 uses an indexable GLOB.
# Copied from hermes-agent v0.22.6 gateway/session_local_recovery.py:405-411; changes: prefix predicate.
def _ids(db: Connection, rules: Rules, target: str) -> list[str]:
    if not rules.selective:
        rows = db.execute("SELECT key FROM state_meta WHERE key LIKE ?", (POLICY_PREFIX + "%",))
    else:
        start = len(POLICY_PREFIX) + 1
        predicate = "m.key LIKE ?"
        args = (POLICY_PREFIX + "%", start, _CLOSE, start)
        if rules.worker_guard and target in {"1.0.0", "1.0.1", "1.0.2"}:
            predicate = f"m.key GLOB '{POLICY_PREFIX}*'"
            args = (start, _CLOSE, start)
        rows = db.execute(
            "SELECT m.key FROM state_meta m LEFT JOIN sessions s "
            "ON s.id = CASE WHEN json_valid(m.value) THEN json_extract(m.value, '$.entry.session_id') END "
            f"WHERE {predicate} AND (s.ended_at IS NULL OR s.end_reason = 'compression' "
            "OR EXISTS (SELECT 1 FROM session_admissions a WHERE a.target_session_id = substr(m.key, ?) "
            "AND a.status IN ('queued','started','unknown')) "
            "OR EXISTS (SELECT 1 FROM state_meta c WHERE c.key = ? || substr(m.key, ?)))", args,
        )
    return [key[len(POLICY_PREFIX):] for (key,) in rows]


# Copied from hermes-agent v0.22.3 hermes_state_local.py:250-261; changes: extract DB read.
def _read(db: Connection, key: str) -> dict:
    row = db.execute("SELECT value FROM state_meta WHERE key=?", (key,)).fetchone()
    if not row or not isinstance(value := json.loads(row[0]), dict):
        raise ValueError("missing receipt")
    return value


# v1.0.2 gateway/session_local_recovery.py:80-88; persistence/authority/bindings.py:160-176. The stored policy
# is carried as it is: only the later restore reads its content, after this catch-up (v1.0.2 :161-185).
# Copied from hermes-agent v0.23.3 persistence/sqlite/authority/_local.py:132-143; changes: dict projection.
def _binding(receipt: dict) -> dict:
    fields = ("profile_id", "principal_id", "request_id", "session_id", "route", "entry", "policy")
    binding = {name: receipt[name] for name in fields}
    binding["lineage"] = tuple(receipt.get("lineage", [receipt["session_id"]]))
    if receipt.get("legacy_session_id") is not None:
        binding["legacy_session_id"] = receipt["legacy_session_id"]
    return binding


# Copied from hermes-agent v0.22.3 hermes_state_local_lineage.py:102-135; changes: shared batch walk.
def _steps(db: Connection, receipt: dict, sql: str) -> tuple[list[str], dict] | None:
    tip = receipt["entry"]["session_id"]
    seen = {*receipt.get("lineage", [receipt["session_id"]]), tip}
    children = []
    current = tip
    while batch := walk_chain(db, current, sql)[1:]:
        if seen.intersection(batch):
            return None
        seen.update(batch)
        children.extend(batch)
        current = batch[-1]
    if not children:
        return None
    identity = (receipt["route"], receipt["session_id"], receipt["principal_id"])
    for child in children:
        row = db.execute("SELECT session_key,chat_id,user_id FROM sessions WHERE id=?", (child,))
        if row.fetchone() != identity:
            return None
    # v0.22.3 hermes_state_local_lineage.py:55-59
    row = db.execute("SELECT entry_json FROM gateway_routing WHERE scope='' AND session_key = ?",
                     (receipt["route"],)).fetchone()
    routed = json.loads(row[0]) if row else None
    return (children, routed) if routed is not None and routed["session_id"] == tip else None


# v0.22.3 hermes_state_local_migration.py:93-102; nonlegacy identity checked by owned + expectation.
# Copied from hermes-agent v0.22.3 hermes_state_local_lineage.py:14-40; changes: positional, bool verdict.
def _valid(db: Connection, receipt: dict, sql: str) -> bool:
    root = receipt["session_id"]
    if "legacy_session_id" in receipt:
        fields = ("session_id", "profile_id", "principal_id", "legacy_session_id")
        if receipt["legacy_session_id"] != root:
            return False
        row = db.execute("SELECT value FROM state_meta WHERE key=?", (LEGACY_PREFIX + root,)).fetchone()
        if not row or json.loads(row[0]) != {name: receipt[name] for name in fields}:
            return False
    lineage = receipt["lineage"]
    if (len(set(lineage)) != len(lineage) or lineage[0] != root
            or lineage[-1] != receipt["entry"]["session_id"]):
        return False
    for parent, child in pairwise(lineage):
        row = db.execute("SELECT end_reason FROM sessions WHERE id=?", (parent,)).fetchone()
        link = db.execute(
            "SELECT parent_session_id,model_config FROM sessions WHERE id=?", (child,),
        ).fetchone()
        if not row or not link or link[0] != parent:
            return False
        if row[0] == "session_reset":
            if json.loads(link[1] or "{}").get("_reset_from") != parent:
                return False
        elif row[0] != "compression" or db.execute(sql, (parent,)).fetchone() != (child,):
            return False
    return db.execute(sql, (lineage[-1],)).fetchone() is None


# Copied from hermes-agent v0.22.3 hermes_state_runtime.py:51-57; changes: inputs already dictionaries.
def _encode(value: dict) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


# v0.22.3 hermes_state_local_lineage.py:138-164; v0.23.1 :138-170. No live epoch on stopped data.
# Copied from hermes-agent v0.23.3 persistence/sqlite/authority/_local.py:310-340; changes: return payload.
def _proposal(
    db: Connection, sid: str, receipt: dict, rules: Rules, sql: str, steps: tuple[list[str], dict],
) -> tuple[str, str] | None:
    children, routed = steps
    first = receipt["session_id"] if rules.moved else sid
    updated = dict(receipt, entry=dict(receipt["entry"], session_id=children[-1]),
                   lineage=[*receipt.get("lineage", [first]), *children])
    if not _valid(db, updated, sql):
        return None
    try:
        return _encode(dict(routed, session_id=children[-1])), _encode(updated)
    except (TypeError, ValueError):  # _json raises a caught runtime/authority refusal
        return None


# Copied from hermes-agent v0.22.3 hermes_state_local_lineage.py:62-67; changes: already serialized.
def _commit(db: Connection, route: str, sid: str, routed: str, policy: str) -> None:
    db.execute("UPDATE gateway_routing SET entry_json=? WHERE scope='' AND session_key = ?", (routed, route))
    db.execute("UPDATE state_meta SET value=? WHERE key=?", (policy, POLICY_PREFIX + sid))
    db.execute("UPDATE sessions SET runtime_revision=runtime_revision+1 WHERE id=?", (sid,))


# v0.23.3 persistence/sqlite/authority/_local.py:310-340 CAS and repeat check.
# v0.22.3 gateway/session_local_adoption.py:26-65; v1.0.2 persistence/sqlite/authority/_local.py:157-165.
# Copied from hermes-agent v1.0.2 gateway/session_local_adoption.py:35-76; changes: synchronous, no epoch.
def scan(db: Connection, state: State, rules: Rules, *, write: bool) -> bool:
    try:
        if not _available(db, rules):
            return False
        profile = source_profile(state)
        if profile is None:
            return False
        sql = chain_step_sql(worker_guard=rules.worker_guard)
        changed = False
        for sid in _ids(db, rules, state.target):
            try:
                saved = _read(db, POLICY_PREFIX + sid)
                expected = _binding(saved) if rules.typed else saved
                if not owned(db, expected, sid, state.invocation.profile_id, profile, moved=rules.moved):
                    continue
                steps = _steps(db, expected, sql)
                if not steps:
                    continue
            except (KeyError, TypeError, ValueError, AttributeError):
                continue  # _due: malformed receipt or route
            try:
                if write:
                    # Repeat the proof inside the slot's write group against the full raw receipt.
                    saved = _read(db, POLICY_PREFIX + sid)
                    try:
                        if (_binding(saved) if rules.typed else saved) != expected:
                            continue
                    except (AttributeError, TypeError, KeyError):  # binding_record refusal
                        continue
                    steps = _steps(db, saved, sql)
                    if not steps:
                        continue
                proposal = _proposal(db, sid, saved, rules, sql, steps)
            except (KeyError, TypeError, ValueError, AttributeError):
                # Unlike an explicit lineage refusal, decoding damage *inside* the writer
                # (legacy proof, reset metadata) is not wrapped by adopt_before_restore.
                if write:
                    state.stop("G18", "Local compression lineage could not be decoded.")
                continue
            if proposal is None:
                continue
            if not write:
                return True
            with sqlitex.savepoint(db):
                _commit(db, expected["route"], sid, *proposal)
            changed = True
        return changed
    except sqlite3.Error:
        if write:
            state.stop("G18", "Local compression adoption failed.")
        raise
