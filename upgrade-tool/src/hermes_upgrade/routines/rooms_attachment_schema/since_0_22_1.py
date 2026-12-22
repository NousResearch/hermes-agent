import unicodedata
from sqlite3 import Connection, Error

from hermes_upgrade.passes.room_attachments_memory import State

from . import ddl

SINCE = "0.22.1"
ROUTINE = "rooms-attachment-schema"
TABLE = "hosted_room_attachments"
INDEXES = ("idx_hosted_room_attachments_room_state", "idx_hosted_room_attachments_expiry",
           "idx_hosted_room_attachments_event")


# Same body at v1.0.2:session_rules/hosted_attachments.py:154-160.
# Copied from hermes-agent v0.22.1 gateway/hosted_room_attachments.py:1357-1363; changes: none.
def fold_catalog_text(value: str) -> str:
    if value.isascii():
        return value.lower()
    return "".join(
        char for char in unicodedata.normalize("NFKD", value).casefold()
        if not unicodedata.combining(char)
    )


# Original: a table statement is a no-op on a same-named table or view, an index only on an index.
def _named(db: Connection, name: str, *kinds: str) -> bool:
    marks = ",".join("?" * len(kinds))
    return db.execute(f"SELECT 1 FROM sqlite_master WHERE name=? COLLATE NOCASE AND type IN ({marks})",
                      (name, *kinds)).fetchone() is not None


# Copied from hermes-agent v0.22.1 gateway/hosted_room_attachments.py:386-389; changes: helper.
def _columns(db: Connection) -> set[str]:
    return {str(row[1]) for row in db.execute(f"PRAGMA table_info({TABLE})")}


# Original: the read-only form of the tagged column test (v1.0.2 hosted_room_attachments.py:57-58,400-402).
def pending_columns(db: Connection, state: State) -> bool:
    if not state.extra.admitted:
        return state.extra.unreadable
    try:
        return (not _named(db, "hosted_room_attachment_blobs", "table", "view")
                or not _named(db, TABLE, "table", "view")
                or not {"viewer_access", "catalog_name"} <= _columns(db))
    except Error:
        return True


# Original: the fill runs only together with the first catalog_name addition.
def pending_fill(db: Connection, state: State) -> bool:
    if not state.extra.admitted:
        return False
    try:
        return _named(db, TABLE, "table") and "catalog_name" not in _columns(db)
    except Error:
        return True


# Original: the three tagged index names.
def pending_indexes(db: Connection, state: State) -> bool:
    if not state.extra.admitted:
        return False
    try:
        return not all(_named(db, name, "index") for name in INDEXES)
    except Error:
        return True


# Original: the release raises out of its BEGIN IMMEDIATE; the open is stopped and rolled back.
def _stop(state: State, failure: Exception) -> None:
    state.stop(ROUTINE, f"{state.key}: {TABLE}: {failure}")


# Copied from hermes-agent v0.22.1 gateway/hosted_room_attachments.py:354-396; changes: remember the add.
def columns(db: Connection, state: State) -> None:
    if state.extra.unreadable:
        state.stop(ROUTINE, f"{state.key}: cannot read hosted room attachment schema")
    if not state.extra.admitted:
        return
    try:
        db.execute(ddl.BLOBS)
        db.execute(ddl.ATTACHMENTS)
        present = _columns(db)
        if "viewer_access" not in present:
            db.execute(ddl.VIEWER_ACCESS)
        if "catalog_name" not in present:
            db.execute(ddl.CATALOG_NAME)
            state.extra.added = True
    except Error as failure:
        _stop(state, failure)


# Copied from hermes-agent v0.22.1 gateway/hosted_room_attachments.py:397-402; changes: tuple rows.
def first_add_fill(db: Connection, state: State) -> None:
    if not state.extra.added:
        return
    try:
        reader = db.execute(f"SELECT attachment_id, name FROM {TABLE}")
        while rows := reader.fetchmany(512):
            db.executemany(
                f"UPDATE {TABLE} SET catalog_name=? WHERE attachment_id=?",
                ((fold_catalog_text(str(row[1])), row[0]) for row in rows),
            )
    except Error as failure:
        _stop(state, failure)


# Copied from hermes-agent v0.22.1 gateway/hosted_room_attachments.py:403-414; changes: tuple.
def indexes(db: Connection, state: State) -> None:
    if not state.extra.admitted:
        return
    try:
        for statement in ddl.INDEXES:
            db.execute(statement)
    except Error as failure:
        _stop(state, failure)
