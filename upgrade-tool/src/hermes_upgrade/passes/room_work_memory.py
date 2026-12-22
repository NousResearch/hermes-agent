"""An existing hosted work-record family, and the tagged storage initializer shared by its variants.

The record rules (`validate` and helpers, constants) are identical text at every tag 0.22.1..1.0.2
(`gateway/hosted_room_work_records.py` through 0.23.2, `session_rules/hosted_rooms.py` from 0.23.3;
checked by w2/rooms/r6/work_funcs.py). The storage initializer has two forms: 0.22.1..1.0.0 (source and
pending tables, v2 authority trigger) and 1.0.1..1.0.2 (source only, v3 authority trigger).
"""

import hashlib
import json
import re
import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager, nullcontext
from dataclasses import dataclass

from hermes_upgrade.engine.api import StepContext
from hermes_upgrade.lib.sqlitex import savepoint, table_exists, transaction
from hermes_upgrade.passes.api import Member, PassState
from hermes_upgrade.passes.machine import Machine
from hermes_upgrade.passes.room_existing_memory import members as placements

SOURCE_TABLE = "hosted_room_work_records_source"
PENDING_TABLE = "hosted_room_work_records_pending"
INVALID_TABLE = "hosted_room_work_records_invalid"
FAMILY = (SOURCE_TABLE, PENDING_TABLE, INVALID_TABLE)


@dataclass(slots=True)
class Work:
    """`admitted`: a work-record table exists (EAGER.md: existing legacy work families only)."""

    admitted: bool
    unreadable: bool = False
    initialized: bool = False
    failure: sqlite3.Error | None = None


type State = PassState[Work]


@contextmanager
def open_work(ctx: StepContext, member: Member, write: bool, machine: Machine):
    home, key = member.home, member.key
    try:
        reader = home.store_reader(key)
        admitted = any(table_exists(reader, name) for name in FAMILY)
    except sqlite3.Error:
        with closing(sqlite3.connect(":memory:", autocommit=True)) as empty:
            yield empty, Work(False, unreadable=True)
        return
    yield home.store(key) if write and admitted else reader, Work(admitted)


def members(ctx: StepContext) -> Iterator[Member]:
    yield from placements(ctx, component=SOURCE_TABLE)


# ── record rules (identical 0.22.1..1.0.2) ────────────────────────────────────

# Copied from hermes-agent v0.22.1 gateway/hosted_room_work_records.py:14-36; changes: used names only.
VERSION = 1
MAX_TASKS = 128
MAX_RECEIPTS = 256
MAX_BYTES = 128 * 1024
MAX_STORE_BYTES = 4 * 1024 * 1024
MAX_STORE_ROWS = 512
LIMITATIONS = ["process_local_approvals_not_captured", "field_journals_not_captured",
               "external_effects_not_captured", "absent_record_is_not_non_admission",
               "not_execution_checkpoint"]
_PHASES = {"queued", "running", "indeterminate", "stopping", "deferred", "settled", "failed", "cancelled"}
_TASK_FIELDS = {
    "task_id", "thread_id", "turn_id", "source_event_seq", "payload_sha256", "member_id", "profile",
    "execution_generation", "cancel_generation", "phase", "settlement_id", "cancel_id"}
_RECEIPT_FIELDS = {
    "room_id", "home_install_id", "authority_gateway_id", "authority_epoch", "member_id", "target_install_id",
    "target_profile", "task_id", "execution_generation", "run_id", "session_id"}
_FIELDS = {"version", "room_id", "home_install_id", "authority", "roster_sha256", "history", "revision",
           "digest", "availability", "reason", "tasks", "receipts", "stop", "limitations"}
# Copied from hermes-agent v0.22.1 gateway/hosted_rooms_common.py:19; changes: none.
IDENTIFIER_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]*$")


# Copied from hermes-agent v0.22.1 gateway/hosted_room_work_records.py:38-40; changes: none.
class WorkRecordError(ValueError):
    """Controlled invalid or unavailable work evidence."""


# Copied from hermes-agent v0.22.1 gateway/hosted_rooms_common.py:23-32; changes: none.
def identifier(value, *, label, error, max_chars=128, pattern=IDENTIFIER_RE, invalid=None):
    if not isinstance(value, str):
        raise error(f"{label} must be a string")
    value = value.strip()
    if not value or len(value) > max_chars or (pattern is not None and not pattern.fullmatch(value)):
        raise error(invalid or f"invalid {label}")
    return value


# Copied from hermes-agent v0.22.1 gateway/hosted_room_work_records.py:54-55; changes: none.
def encode(value) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


# Copied from hermes-agent v0.22.1 gateway/hosted_room_work_records.py:58-59; changes: none.
def digest(value) -> str:
    return hashlib.sha256(encode(value).encode("utf-8")).hexdigest()


# Copied from hermes-agent v0.22.1 gateway/hosted_room_work_records.py:62-64; changes: none.
def _fields(value, fields):
    if not isinstance(value, dict) or set(value) != fields:
        raise WorkRecordError("work record fields are invalid")


# Copied from hermes-agent v0.22.1 gateway/hosted_room_work_records.py:67-69; changes: none.
def _integer(value, *, minimum=0):
    if type(value) is not int or not minimum <= value < 2**63:
        raise WorkRecordError("work record integer is invalid")


# Copied from hermes-agent v0.22.1 gateway/hosted_room_work_records.py:72-74; changes: none.
def _id(value):
    if identifier(value, label="record identity", error=WorkRecordError, max_chars=256) != value:
        raise WorkRecordError("work record identity is not canonical")


# Copied from hermes-agent v0.22.1 gateway/hosted_room_work_records.py:77-79; changes: none.
def _sha(value):
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise WorkRecordError("work record digest is invalid")


# Copied from hermes-agent v0.22.1 gateway/hosted_room_work_records.py:82-97; changes: none.
def _validate_tasks(record, tasks):
    task_ids = set()
    for task in tasks:
        _fields(task, _TASK_FIELDS)
        for name in ("task_id", "thread_id", "turn_id", "member_id", "profile"):
            _id(task[name])
        for name in ("settlement_id", "cancel_id"):
            if task[name] is not None:
                _id(task[name])
        for name in ("execution_generation", "cancel_generation"):
            _integer(task[name])
        _integer(task["source_event_seq"], minimum=1)
        _sha(task["payload_sha256"])
        if (task["source_event_seq"] > record["history"]["seq"] or task["phase"] not in _PHASES
                or task["task_id"] in task_ids):
            raise WorkRecordError("work record task conflicts")
        task_ids.add(task["task_id"])


# Copied from hermes-agent v0.22.1 gateway/hosted_room_work_records.py:100-115; changes: wrapping.
def _validate_receipts(record, receipts, v2):
    receipt_ids = set()
    for receipt in receipts:
        _fields(receipt, _RECEIPT_FIELDS)
        for name in _RECEIPT_FIELDS - {"authority_epoch", "execution_generation"}:
            _id(receipt[name])
        _integer(receipt["execution_generation"], minimum=1)
        _integer(receipt["authority_epoch"], minimum=1)
        if (receipt["room_id"] != record["room_id"]
                or receipt["authority_gateway_id"] != receipt["home_install_id"]
                or (not v2 and (receipt["home_install_id"] != record["home_install_id"]
                                or receipt["authority_epoch"] != 1))):
            raise WorkRecordError("work record receipt lineage conflicts")
        key = tuple(receipt[k] for k in sorted(_RECEIPT_FIELDS - {"run_id", "session_id"}))
        if key in receipt_ids:
            raise WorkRecordError("work record receipt is duplicated")
        receipt_ids.add(key)


# Copied from hermes-agent v0.22.1 gateway/hosted_room_work_records.py:118-127; changes: none.
def _validate_stop(record):
    _fields(record["stop"], {"closing", "revocation_complete", "seq", "cancel_id"})
    for key in ("closing", "revocation_complete"):
        if type(record["stop"][key]) is not bool:
            raise WorkRecordError("work record closing fact is invalid")
    _integer(record["stop"]["seq"])
    if record["stop"]["seq"] > record["history"]["seq"]:
        raise WorkRecordError("work record stop is beyond its prefix")
    if record["stop"]["cancel_id"] is not None:
        _id(record["stop"]["cancel_id"])


# Copied from hermes-agent v0.22.1 gateway/hosted_room_work_records.py:130-140; changes: wrapping.
def _validate_availability(record):
    if record["availability"] not in {"available", "unavailable"} or record["reason"] not in {
            None, "task_store_missing", "unsupported_task", "bounds_exceeded"}:
        raise WorkRecordError("work record availability is invalid")
    if (record["availability"] == "available") != (record["reason"] is None):
        raise WorkRecordError("work record availability conflicts")
    tasks, receipts = record["tasks"], record["receipts"]
    if (not isinstance(tasks, list) or len(tasks) > MAX_TASKS or not isinstance(receipts, list)
            or len(receipts) > MAX_RECEIPTS):
        raise WorkRecordError("work record list exceeds its bound")
    if record["availability"] == "unavailable" and (tasks or receipts):
        raise WorkRecordError("unavailable work record must not appear complete")


# Copied from hermes-agent v0.22.1 gateway/hosted_room_work_records.py:143-174; changes: wrapping.
def validate(record: dict) -> dict:
    v2 = isinstance(record, dict) and type(record.get("version")) is int and record["version"] == 2
    _fields(record, _FIELDS | {"lineage_sha256", "incompleteness"} if v2 else _FIELDS)
    if type(record["version"]) is not int or record["version"] not in {1, 2}:
        raise WorkRecordError("work record version is unsupported")
    _id(record["room_id"])
    _id(record["home_install_id"])
    _fields(record["authority"], {"gateway_id", "epoch"})
    _integer(record["authority"]["epoch"], minimum=1)
    if record["authority"]["gateway_id"] != record["home_install_id"] or (
            not v2 and record["authority"]["epoch"] != 1):
        raise WorkRecordError("work record authority is unsupported")
    if v2:
        _sha(record["lineage_sha256"])
        if record["incompleteness"] != ["prior_authority_work_unknown"]:
            raise WorkRecordError("work record incompleteness is required")
    _sha(record["roster_sha256"])
    _integer(record["revision"], minimum=1)
    _fields(record["history"], {"seq", "event_sha256"})
    _integer(record["history"]["seq"])
    _sha(record["history"]["event_sha256"])
    if record["limitations"] != LIMITATIONS:
        raise WorkRecordError("work record limitations are required")
    _validate_availability(record)
    _validate_tasks(record, record["tasks"])
    _validate_receipts(record, record["receipts"], v2)
    _validate_stop(record)
    _sha(record["digest"])
    if record["digest"] != digest({k: v for k, v in record.items() if k not in {"revision", "digest"}}):
        raise WorkRecordError("work record content digest conflicts")
    if len(encode(record).encode("utf-8")) > MAX_BYTES:
        raise WorkRecordError("work record exceeds its byte bound")
    return record


# ── storage (two forms) ───────────────────────────────────────────────────────


# Copied from hermes-agent v0.22.1 gateway/hosted_room_work_storage.py:183-189; changes: era switch.
# Final form: v1.0.1:session_rules/hosted_rooms.py:578-583 (delivery fields only on the invalid table).
def retained_fields(table, final):
    fields = ["room_id", "revision", "digest", "record_json"]
    fields += ["source_table"] if table == INVALID_TABLE else ["producer_gateway_id", "producer_epoch"]
    if table == INVALID_TABLE or (not final and table == PENDING_TABLE):
        fields += ["target_install_id", "route_generation", "status"]
    return fields


# Copied from hermes-agent v0.22.1 gateway/hosted_room_work_storage.py:192-195; changes: era argument.
def row_size_sql(table, final, prefix=""):
    # Reserve the longest bounded disposition up front so freezing/cleanup can
    # still run at capacity. Every original variable column is charged as bytes.
    return "20+" + "+".join(
        f"COALESCE(length(CAST({prefix}{k} AS BLOB)),0)" for k in retained_fields(table, final))


# Copied from hermes-agent v0.22.1 gateway/hosted_room_work_storage.py:198-200; changes: era argument.
def usage_sql(tables, final):
    return (" + ".join(f"(SELECT COALESCE(SUM({row_size_sql(t, final)}),0) FROM {t})" for t in tables),
            " + ".join(f"(SELECT COUNT(*) FROM {t})" for t in tables))


@dataclass(frozen=True, slots=True)
class Trigger:
    """One tagged guard statement: `replace` triggers are dropped and recreated on every initialization."""

    name: str
    sql: str
    replace: bool = False


# Copied from hermes-agent v0.22.1 gateway/hosted_room_work_storage.py:105-149; changes: statements returned.
# Final form: v1.0.1:persistence/sqlite/gateway/_hosted_work.py:123-164 (no pending key; v3 below).
def guards(tables, final) -> list[Trigger]:
    out = []
    total, count = usage_sql((*tables, INVALID_TABLE), final)
    for table in tables:
        for operation in ("INSERT", "UPDATE"):
            key = ("room_id=NEW.room_id AND producer_gateway_id=NEW.producer_gateway_id"
                   " AND producer_epoch=NEW.producer_epoch")
            if table == PENDING_TABLE:
                key += " AND target_install_id=NEW.target_install_id"
            old_size = (f"COALESCE((SELECT {row_size_sql(table, final)} FROM {table} WHERE {key}),0)"
                        if operation == "INSERT" else row_size_sql(table, final, "OLD."))
            new_size = row_size_sql(table, final, "NEW.")
            old_count = f"(SELECT COUNT(*) FROM {table} WHERE {key})" if operation == "INSERT" else "1"
            out.append(Trigger(f"trg_{table}_budget_v4_{operation.lower()}", (
                f'CREATE TRIGGER trg_{table}_budget_v4_{operation.lower()}\n'
                f'                BEFORE {operation} ON {table} WHEN (\n'
                f'                    (({new_size})>({old_size}) AND'
                f' ({total})-({old_size})+({new_size})>{MAX_STORE_BYTES})\n'
                f'                    OR ({old_count}=0 AND ({total}>{MAX_STORE_BYTES} OR'
                f' {count}+1>{MAX_STORE_ROWS})))\n'
                f"                BEGIN SELECT RAISE(ABORT, 'work record storage is full'); END"
            ), replace=True))
        out.append(Trigger(f"trg_{table}_immutable_v2", (
            f'CREATE TRIGGER IF NOT EXISTS trg_{table}_immutable_v2\n'
            f'            BEFORE UPDATE ON {table} WHEN\n'
            f'                NEW.room_id!=OLD.room_id OR'
            f' NEW.producer_gateway_id!=OLD.producer_gateway_id\n'
            f'                OR NEW.producer_epoch!=OLD.producer_epoch\n'
            f"                OR (OLD.disposition!='current' AND (NEW.record_json!=OLD.record_json OR"
            f' NEW.revision!=OLD.revision\n'
            f'                    OR NEW.digest!=OLD.digest OR NEW.disposition!=OLD.disposition))\n'
            f"            BEGIN SELECT RAISE(ABORT, 'historical work record is immutable'); END"
        )))
        out.append(Trigger(f"trg_{table}_delete_v2", (
            f'CREATE TRIGGER IF NOT EXISTS trg_{table}_delete_v2 BEFORE DELETE ON {table}\n'
            f"            WHEN OLD.disposition!='current' AND EXISTS (SELECT 1 FROM hosted_rooms\n"
            f'                WHERE room_id=OLD.room_id AND disbanded_at IS NULL)\n'
            f"            BEGIN SELECT RAISE(ABORT, 'historical work record is immutable'); END"
        )))
        extra = " AND p.target_install_id=NEW.target_install_id" if table == PENDING_TABLE else ""
        if final:
            out.append(Trigger(f"trg_{table}_replace_v2", (
                f'CREATE TRIGGER IF NOT EXISTS trg_{table}_replace_v2\n'
                f'            BEFORE INSERT ON {table} WHEN EXISTS (SELECT 1 FROM {table} p WHERE'
                f' p.room_id=NEW.room_id\n'
                f'                AND p.producer_gateway_id=NEW.producer_gateway_id AND'
                f' p.producer_epoch=NEW.producer_epoch\n'
                f"                AND p.disposition!='current')\n"
                f"            BEGIN SELECT RAISE(ABORT, 'historical work record is immutable'); END"
            )))
        else:
            out.append(Trigger(f"trg_{table}_replace_v2", (
                f'CREATE TRIGGER IF NOT EXISTS trg_{table}_replace_v2\n'
                f'            BEFORE INSERT ON {table} WHEN EXISTS (SELECT 1 FROM {table} p WHERE'
                f' p.room_id=NEW.room_id\n'
                f'                AND p.producer_gateway_id=NEW.producer_gateway_id AND'
                f' p.producer_epoch=NEW.producer_epoch\n'
                f"                {extra} AND p.disposition!='current')\n"
                f"            BEGIN SELECT RAISE(ABORT, 'historical work record is immutable'); END"
            )))
    return out


# Copied from hermes-agent v0.22.1 gateway/hosted_room_work_storage.py:136-149; changes: statements returned.
def pending_guards() -> list[Trigger]:
    return [
        Trigger("trg_work_pending_outcome_v2", (
            f'CREATE TRIGGER IF NOT EXISTS trg_work_pending_outcome_v2 BEFORE UPDATE ON'
            f' {PENDING_TABLE}\n'
            f"        WHEN OLD.disposition!='current' AND (NEW.status!=OLD.status OR"
            f' NEW.route_generation!=OLD.route_generation\n'
            f'            OR NEW.target_install_id!=OLD.target_install_id)\n'
            f"        BEGIN SELECT RAISE(ABORT, 'historical delivery outcome is immutable'); END"
        )),
        Trigger("trg_work_authority_transition_v2", (
            f'CREATE TRIGGER IF NOT EXISTS trg_work_authority_transition_v2\n'
            f'        AFTER UPDATE OF authority_gateway_id,authority_epoch ON hosted_rooms BEGIN\n'
            f"        UPDATE {SOURCE_TABLE} SET disposition='historical' WHERE room_id=NEW.room_id"
            f" AND disposition='current'\n"
            f'            AND (producer_gateway_id!=NEW.authority_gateway_id OR'
            f' producer_epoch!=NEW.authority_epoch);\n'
            f"        UPDATE {PENDING_TABLE} SET disposition=CASE WHEN status='acked' THEN"
            f" 'historical' ELSE 'superseded_authority' END\n"
            f"            WHERE room_id=NEW.room_id AND disposition='current'\n"
            f'            AND (producer_gateway_id!=NEW.authority_gateway_id OR'
            f' producer_epoch!=NEW.authority_epoch);\n'
            f'        END'
        )),
    ]


# Copied from hermes-agent v1.0.1 persistence/sqlite/gateway/_hosted_work.py:160-164; changes: returned.
AUTHORITY_V3 = Trigger("trg_work_authority_transition_v3", (
    f'CREATE TRIGGER IF NOT EXISTS trg_work_authority_transition_v3\n'
    f'        AFTER UPDATE OF authority_gateway_id,authority_epoch ON hosted_rooms BEGIN\n'
    f"        UPDATE {SOURCE_TABLE} SET disposition='historical' WHERE room_id=NEW.room_id"
    f" AND disposition='current'\n"
    f'            AND (producer_gateway_id!=NEW.authority_gateway_id OR'
    f' producer_epoch!=NEW.authority_epoch);\n'
    f'        END'
))


# Copied from hermes-agent v0.22.1 gateway/hosted_room_work_storage.py:240-247; changes: statements returned.
def invalid_guards() -> list[Trigger]:
    # There is no reviewed retirement grant in this runtime. Opaque evidence
    # cannot acquire a first-writer owner or be reclaimed by an ordinary writer.
    return [Trigger(f"trg_work_invalid_{operation.lower()}", (
        f'CREATE TRIGGER IF NOT EXISTS trg_work_invalid_{operation.lower()}\n'
        f'            BEFORE {operation} ON {INVALID_TABLE}\n'
        f"            BEGIN SELECT RAISE(ABORT, 'invalid work evidence is immutable'); END"
    ))
            for operation in ("INSERT", "UPDATE", "DELETE")]


# Original: what one tagged guard statement would still change (replace: text; IF NOT EXISTS: name).
def trigger_due(db: sqlite3.Connection, trigger: Trigger) -> bool:
    row = db.execute("SELECT type, sql FROM sqlite_master WHERE name=? COLLATE NOCASE",
                     (trigger.name,)).fetchone()
    if trigger.replace:
        return row is None or row[0] != "trigger" or row[1] != trigger.sql
    return row is None


# Original: the budget names every initialization drops before recreating v4 (v0.22.1:...storage.py:117-119).
def stale_budgets(db: sqlite3.Connection, tables) -> bool:
    names = [f"trg_{t}_budget_{v}_{o}" for t in tables for v in ("v2", "v3") for o in ("insert", "update")]
    marks = ",".join("?" * len(names))
    return db.execute(f"SELECT 1 FROM sqlite_master WHERE type='trigger' AND name IN ({marks})",
                      names).fetchone() is not None


# Copied from hermes-agent v0.22.1 gateway/hosted_room_work_storage.py:105-149; changes: list form.
def install(db: sqlite3.Connection, triggers: list[Trigger]) -> None:
    for trigger in triggers:
        if trigger.replace:
            stem = trigger.name.removesuffix("_insert").removesuffix("_update")
            operation = trigger.name.rsplit("_", 1)[1]
            for version in ("v2", "v3", "v4"):
                db.execute(f"DROP TRIGGER IF EXISTS {stem.replace('_v4', '_' + version)}_{operation}")
        db.execute(trigger.sql)


# Original: a legacy table predates the producer columns (v0.22.1:...storage.py:42-43).
def legacy(db: sqlite3.Connection, table: str) -> bool:
    columns = {r[1] for r in db.execute(f"PRAGMA table_info({table})")}
    return bool(columns) and "producer_gateway_id" not in columns


# Copied from hermes-agent v0.22.1 gateway/hosted_room_work_storage.py:34-38; changes: constant.
INVALID_DDL = (
    f'CREATE TABLE IF NOT EXISTS {INVALID_TABLE} (\n'
    f'        evidence_id INTEGER PRIMARY KEY, source_table TEXT NOT NULL,\n'
    f'        room_id TEXT NOT NULL, revision INTEGER NOT NULL, digest TEXT NOT NULL,'
    f' record_json TEXT NOT NULL,\n'
    f'        target_install_id TEXT, route_generation TEXT, status TEXT,\n'
    f"        disposition TEXT NOT NULL CHECK(disposition='invalid'))"
)


# Copied from hermes-agent v0.22.1 gateway/hosted_room_work_storage.py:50-55; changes: era switch.
# Final form: v1.0.1:persistence/sqlite/gateway/_hosted_work.py:78-83 (source only, no `{extra}` slot).
def table_ddl(table, final):
    if final:
        return (
            f'CREATE TABLE IF NOT EXISTS {table} (\n'
            f'            room_id TEXT NOT NULL, revision INTEGER NOT NULL, digest TEXT NOT NULL,'
            f' record_json TEXT NOT NULL,\n'
            f'            producer_gateway_id TEXT NOT NULL, producer_epoch INTEGER NOT NULL,\n'
            f'            disposition TEXT NOT NULL CHECK(disposition IN'
            f" ('current','superseded_authority','historical','invalid')),\n"
            f'            PRIMARY KEY(room_id,producer_gateway_id,producer_epoch),\n'
            f'            FOREIGN KEY(room_id) REFERENCES hosted_rooms(room_id) ON DELETE CASCADE)'
        )
    pending = table == PENDING_TABLE
    parent = "hosted_rooms"
    extra = ("target_install_id TEXT NOT NULL, route_generation TEXT NOT NULL, status TEXT NOT NULL,"
             if pending else "")
    key = ",target_install_id" if pending else ""
    return (
        f'CREATE TABLE IF NOT EXISTS {table} (\n'
        f'            room_id TEXT NOT NULL, revision INTEGER NOT NULL, digest TEXT NOT NULL,'
        f' record_json TEXT NOT NULL,\n'
        f'            producer_gateway_id TEXT NOT NULL, producer_epoch INTEGER NOT NULL,\n'
        f'            disposition TEXT NOT NULL CHECK(disposition IN'
        f" ('current','superseded_authority','historical','invalid')),\n"
        f'            {extra} PRIMARY KEY(room_id,producer_gateway_id,producer_epoch{key}),\n'
        f'            FOREIGN KEY(room_id) REFERENCES {parent}(room_id) ON DELETE CASCADE)'
    )


# Copied from hermes-agent v0.22.1 gateway/hosted_room_work_storage.py:89-99; changes: era switch.
# Final form: v1.0.1:persistence/sqlite/gateway/_hosted_work.py:111-120 (every mismatch is historical).
def scope_disposition(db, table, row, final):
    if row["disposition"] != "current":
        return row["disposition"]
    current = db.execute("SELECT authority_gateway_id,authority_epoch FROM hosted_rooms WHERE room_id=?",
                         (row["room_id"],)).fetchone()
    if current is None or tuple(current) == (row["producer_gateway_id"], row["producer_epoch"]):
        return "current"
    if not final and table == PENDING_TABLE and row["status"] != "acked":
        return "superseded_authority"
    return "historical"


# Copied from hermes-agent v0.22.1 gateway/hosted_room_work_storage.py:39-84; changes: one table, era switch.
# Final form: v1.0.1:persistence/sqlite/gateway/_hosted_work.py:66-104. A missing column of a legacy
# row raises IndexError from sqlite3.Row as in the release; only ValueError, TypeError and KeyError
# are classified.
def migrate(db: sqlite3.Connection, table: str, final: bool) -> None:
    pending = table == PENDING_TABLE
    parent = "hosted_rooms"
    old = legacy(db, table)
    reader = db.cursor()
    reader.row_factory = sqlite3.Row
    rows = reader.execute(f"SELECT * FROM {table}").fetchall() if old else []
    triggers = db.execute("SELECT sql FROM sqlite_master WHERE type='trigger' AND tbl_name=?",
                          (table,)).fetchall() if old else []
    if old:
        db.execute(f"DROP TABLE {table}")
    db.execute(table_ddl(table, final))
    for row in rows:
        if not db.execute(f"SELECT 1 FROM {parent} WHERE room_id=?", (row["room_id"],)).fetchone():
            fields = ["source_table", "room_id", "revision", "digest", "record_json", "disposition"]
            values = [table, row["room_id"], row["revision"], row["digest"], row["record_json"], "invalid"]
            if pending:
                fields += ["target_install_id", "route_generation", "status"]
                values += [row[k] for k in fields[-3:]]
            marks = ",".join("?" for _ in fields)
            db.execute(f"INSERT INTO {INVALID_TABLE} ({','.join(fields)}) VALUES ({marks})", values)
            continue
        producer, epoch, disposition = "", 0, "invalid"
        try:
            record = validate(json.loads(row["record_json"]))
            if (record["version"] != 1 or record["room_id"] != row["room_id"]
                    or record["revision"] != row["revision"] or record["digest"] != row["digest"]):
                raise WorkRecordError("legacy work scope conflicts")
            producer, epoch, disposition = record["home_install_id"], 1, "current"
        except (ValueError, TypeError, KeyError):
            pass  # Explicitly invalid, with original bytes and no invented producer.
        fields = ["room_id", "revision", "digest", "record_json", "producer_gateway_id", "producer_epoch",
                  "disposition"]
        values = [row[k] for k in fields[:4]] + [producer, epoch, disposition]
        if pending:
            fields += ["target_install_id", "route_generation", "status"]
            values += [row[k] for k in fields[-3:]]
        values[6] = scope_disposition(db, table, dict(zip(fields, values, strict=True)), final)
        marks = ",".join("?" for _ in fields)
        db.execute(f"INSERT INTO {table} ({','.join(fields)}) VALUES ({marks})", values)
    for trigger in triggers:
        db.execute(trigger[0])


# v1.0.2:persistence/sqlite/gateway/_hosted_work.py:45-55,59-105,123-164,204-210,349-375.
# The two final slots describe one initializer. Run its SQL under ONE local savepoint,
# then share its outcome with both slots. If either half fails, neither can publish;
# suppressed ends both for this invocation and the final probe reports only those still due.
def initialize_final(db: sqlite3.Connection, state: State) -> None:
    memory = state.extra
    if not memory.admitted or memory.initialized:
        return
    if memory.failure is None:
        # Do not catch failures of the tool's outer transaction. With no caller,
        # unwind that transaction too: committing after ROLLBACK TO alone would
        # publish an empty write (SQLite's change counter still advances).
        try:
            with nullcontext() if db.in_transaction else transaction(db):
                try:
                    with savepoint(db):
                        db.execute(INVALID_DDL)
                        migrate(db, SOURCE_TABLE, final=True)
                        install(db, guards((SOURCE_TABLE,), final=True))
                        db.execute("DROP TRIGGER IF EXISTS trg_work_authority_transition_v2")
                        install(db, [AUTHORITY_V3, *invalid_guards()])
                except sqlite3.Error as failure:
                    memory.failure = failure
                    raise
        except sqlite3.Error as failure:
            if failure is not memory.failure:
                raise
        else:
            memory.initialized = True
            return
    with state.suppressed(sqlite3.Error, source="v1.0.2:persistence/sqlite/gateway/_hosted_work.py:349-375"):
        raise memory.failure


# Original: earlier initializers and errors escaping the final capture boundary.
def stop(state: State, routine: str, failure: Exception) -> None:
    state.stop(routine, f"{state.key}: hosted room work records: {type(failure).__name__}: {failure}")
