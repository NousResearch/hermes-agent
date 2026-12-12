"""Schema 25 external and inline search reconciliation."""

import re
from functools import cache
from sqlite3 import Connection, DatabaseError, OperationalError

from hermes_upgrade.lib import sqlitex
from hermes_upgrade.passes.state_open_memory import State, clear, cursor_value, meta, present, put

from . import early_fts_ddl as early
from . import floor_ddl as ddl

WORD, TRI, CJK = "messages_fts", "messages_fts_trigram", "messages_fts_cjk"
HIGH, PROGRESS, STALE = "fts_rebuild_high_water", "fts_rebuild_progress", "fts_stale"
FAMILIES = (WORD, TRI)


# Original: the release names only these three writer triggers per family.
def _triggers(table: str) -> tuple[str, ...]:
    return tuple(f"{table}_{verb}" for verb in ("insert", "delete", "update"))


# Original: release catalog reads use an exact object name and kind.
def _stored(db: Connection, name: str, kind: str) -> str:
    row = db.execute("SELECT sql FROM sqlite_master WHERE name=? AND type=?", (name, kind)).fetchone()
    return (row[0] or "") if row else ""


# Copied from hermes-agent v2026.8.13 hermes_state_schema.py:1191-1202; changes: immutable branch selection.
def _inline(db: Connection) -> bool:
    sql = _stored(db, WORD, "table")
    return bool(sql and "tool_name" not in sql)


# Copied from hermes-agent v2026.8.13 hermes_state_schema.py:129-139; changes: family partition.
def _gap(db: Connection, table: str) -> bool:
    return any(not _stored(db, trig, "trigger") for trig in _triggers(table))


# Original: compare trusted, release-owned definitions without instantiating virtual tables.
def _catalog_form(sql: str) -> str:
    from hermes_upgrade.routines.fts_reconcile_search_schema.layout import normalize

    sql = sql.strip()
    while sql.startswith("--") and "\n" in sql:
        sql = sql.split("\n", 1)[1].lstrip()
    sql = sql.replace(" IF NOT EXISTS ", " ", 1).rstrip(";")
    return normalize(sql)


# Original: index exact tagged declarations and the corresponding pre-narrowing UPDATE bodies.
@cache
def _recognized() -> dict[str, set[str]]:
    definitions = {}
    scripts = (
        early.FTS_CJK_TABLE_SQL,
        early.FTS_CJK_TRIGGER_SQL,
        *(
            sql
            for target in ("0.20.1", "0.21.1", "0.21.2")
            for inline in (False, True)
            for sql in _scripts(target, inline)
        ),
    )
    for script in scripts:
        for stmt in sqlitex.statements(script):
            canonical = _catalog_form(stmt)
            if match := re.match(r"CREATE (?:VIRTUAL TABLE|TRIGGER|VIEW) (\w+)", canonical):
                definitions.setdefault(match[1], set()).add(canonical)
                if match[1].endswith("_update"):
                    broad = re.sub(
                        r" AFTER UPDATE OF .*? ON messages\b", " AFTER UPDATE ON messages", canonical
                    )
                    definitions[match[1]].add(broad)
    return definitions


# Original: F04 name collision check covers every object touched by an early search statement.
def _unknown_search(db: Connection) -> bool:
    from hermes_upgrade.routines.fts_reconcile_search_schema import layout

    definitions = _recognized()
    shadows = {f"{name}_{suffix}": (name, suffix) for name in (*FAMILIES, CJK) for suffix in layout.SHADOWS}
    names = (*definitions, *shadows)
    marks = ",".join("?" for _ in names)
    rows = db.execute(
        f"SELECT name,type,sql FROM sqlite_master WHERE name COLLATE NOCASE IN ({marks})", names
    )
    for name, kind, sql in rows:
        if name in shadows:
            if kind != "table" or not layout.recognizable_shadow(db, *shadows[name]):
                return True
        elif _catalog_form(sql or "") not in definitions.get(name, ()) and not (
            kind == "table" and name in FAMILIES and layout.known(db, name)
        ):
            return True
    return False


# Original: unknown search data vetoes dependent publishers, not unrelated title/generation work.
def validate(db: Connection, state: State) -> bool:
    if not _unknown_search(db):
        return True
    state.extra.search_blocked = True
    state.hold("F04", "Unexpected search object; retained the existing index family.")
    return False


# Original: avoid staging repeated release churn on an unattainable tokenizer.
def search_pending(db: Connection, state: State) -> bool:
    if _unknown_search(db):
        return True
    if not sqlitex.table_exists(db, "messages"):
        return False
    if not state.extra.fts5:
        return any(_stored(db, trig, "trigger") for t in FAMILIES for trig in _triggers(t))
    return (
        present(db, STALE)
        or _gap(db, WORD)
        or (state.extra.trigram and _gap(db, TRI))
        or (not _inline(db) and not _stored(db, TRI + "_src", "view"))
    )


# Includes v2026.8.13 hermes_state_schema.py:120-128 for exact trigger names.
# Copied from hermes-agent v2026.8.13 hermes_state_schema.py:839-855; changes: local flags.
def detach(db: Connection, state: State) -> None:
    if not validate(db, state):
        return
    stale = present(db, STALE)
    if stale or not state.extra.fts5:
        for table in (*FAMILIES, CJK) if stale else FAMILIES:
            _detach(db, table)


# Copied from hermes-agent v2026.8.13 hermes_state_schema.py:120-128; changes: one family.
def _detach(db: Connection, table: str) -> None:
    for trig in _triggers(table):
        try:
            db.execute(f"DROP TRIGGER IF EXISTS {trig}")
        except OperationalError:
            continue


# Copied from hermes-agent v2026.8.13 hermes_state_schema.py:1206-1233; changes: injected capabilities.
def _scripts(target: str, inline: bool) -> tuple[str, str]:
    if target in ("0.21.1", "0.21.2", "0.21.3"):
        if inline:
            return early.LEGACY_FTS_SQL, early.LEGACY_FTS_TRIGRAM_SQL
        return early.FTS_SQL, early.FTS_TRIGRAM_SQL if target == "0.21.1" else early.FTS_TRIGRAM_SQL_212
    return (ddl.LEGACY_FTS_SQL, ddl.LEGACY_FTS_TRIGRAM_SQL) if inline else (ddl.FTS_SQL, ddl.FTS_TRIGRAM_SQL)


# Copied from hermes-agent v2026.8.13 hermes_state_schema.py:1206-1233; changes: injected capabilities.
def _install(db: Connection, state: State, table: str, *, inline: bool) -> bool:
    scripts = _scripts(state.target, inline)
    for stmt in sqlitex.statements(scripts[FAMILIES.index(table)]):
        if table == TRI and not state.extra.trigram and stmt.startswith("CREATE VIRTUAL TABLE"):
            return False
        try:
            db.execute(stmt)
        except OperationalError as error:
            if (
                "no such tokenizer: trigram" in str(error).lower()
                or "no such module: fts5" in str(error).lower()
            ):
                return False
            raise
    return True


# Copied from hermes-agent v2026.8.13 hermes_state_schema.py:276-331; changes: one family.
def _rebuild(db: Connection, table: str, *, inline: bool, delete_first: bool = True) -> None:
    if inline:
        if delete_first:
            db.execute(f"DELETE FROM {table}")
        db.execute(
            f"INSERT INTO {table}(rowid,content) SELECT id,COALESCE(content,'')||' '||"
            "COALESCE(tool_name,'')||' '||COALESCE(tool_calls,'') FROM messages"
        )
    else:
        db.execute(f"INSERT INTO {table}({table}) VALUES('rebuild')")


# Copied from hermes-agent v2026.8.13 hermes_state_schema.py:349-440; changes: offline savepoint.
def _stale(db: Connection, state: State, *, inline: bool, probe_trigram: bool = False) -> None:
    try:
        trigram = state.extra.trigram and bool(_stored(db, TRI, "table"))
        if probe_trigram and trigram:
            trigram = _probe_stale_trigram(db)
        with sqlitex.savepoint(db):
            if trigram:
                db.execute("DROP TABLE IF EXISTS messages_fts_trigram")
            db.execute("DROP VIEW IF EXISTS messages_fts_trigram_src")
            db.execute("DROP TABLE IF EXISTS messages_fts")
            tables = FAMILIES if trigram else (WORD,)
            for table in tables:
                _install(db, state, table, inline=inline)
                _rebuild(db, table, inline=inline, delete_first=table != WORD)
            if state.target in ("0.21.2", "0.21.3"):
                db.execute("DELETE FROM state_meta WHERE key IN ('fts_stale','fts_rebuild_deferral')")
            else:
                clear(db, STALE)
            if not inline:
                clear(db, HIGH, PROGRESS)
    except DatabaseError:
        state.extra.search_blocked = True
        state.hold("F04", "Stale FTS recovery failed; search writers remain detached.")


# Copied from hermes-agent v2026.8.31 hermes_state_schema.py:387-422; changes: known catalog entry.
def _probe_stale_trigram(db: Connection) -> bool:
    # Structural failures still get a rebuild attempt (lines 518-524).
    try:
        db.execute("SELECT * FROM messages_fts_trigram LIMIT 0")
    except UnicodeDecodeError:
        return False
    except OperationalError as error:
        text = str(error).lower()
        return not any(
            x in text
            for x in ("decode to utf-8", "no such table", "no such tokenizer", "no such module: fts5")
        )
    except DatabaseError:
        return True
    return True


# 0.20.6 gap split: v2026.8.27 hermes_state_schema.py:1370-1478; private copy has rebuild authority.
# Copied from hermes-agent v2026.8.13 hermes_state_schema.py:1191-1248; changes: stopped-store dispatch.
def ensure(
    db: Connection, state: State, *, enabled_gap_only: bool = False, probe_trigram: bool = False
) -> None:
    if state.extra.search_blocked or not state.extra.fts5 or not sqlitex.table_exists(db, "messages"):
        return
    inline = _inline(db)
    try:
        if present(db, STALE):
            _stale(db, state, inline=inline, probe_trigram=probe_trigram)
            return
        repaired = state.extra.orphan_families or ()
        word_gap = _gap(db, WORD) or state.extra.early_word_gap or WORD in repaired
        trigram_gap = _gap(db, TRI) or TRI in repaired
        if _install(db, state, WORD, inline=inline):
            trigram = _install(db, state, TRI, inline=inline)
            if word_gap or (trigram_gap and (trigram or not enabled_gap_only)):
                if state.target in ("0.21.1", "0.21.2", "0.21.3"):
                    high = db.execute("SELECT COALESCE(MAX(id), 0) FROM messages").fetchone()[0]
                    put(db, early.FTS_TOOL_FULL_CONTENT_HIGH_WATER_KEY, str(high))
                for table in FAMILIES if trigram else (WORD,):
                    _rebuild(db, table, inline=inline)
                if not inline:
                    clear(db, HIGH, PROGRESS)
    except DatabaseError:
        state.stop("F04", "Search declaration or rebuild failed; open stopped.")


# Original: CJK's offline branch never creates a substitute tokenizer.
def cjk_pending(db: Connection, state: State) -> bool:
    return bool(
        state.extra.fts5
        and not state.extra.search_blocked
        and not present(db, STALE)
        and not _inline(db)
        and _stored(db, WORD, "table")
        and _stored(db, CJK, "table")
        and any(_stored(db, t, "trigger") for t in _triggers(CJK))
    )


# Copied from hermes-agent v2026.8.13 hermes_state.py:3398-3437; changes: unavailable branch only.
def _detach_native(db: Connection) -> None:
    if not _stored(db, CJK, "table"):
        return
    live = [name for name in _triggers(CJK) if _stored(db, name, "trigger")]
    if live:
        put(db, "fts_cjk_stale", "1")
        for name in live:
            db.execute(f"DROP TRIGGER IF EXISTS {name}")


# Copied from hermes-agent v2026.8.13 hermes_state.py:3404-3437; changes: tokenizer is unavailable offline.
def cjk(db: Connection, state: State, *, fail_open: bool = False) -> None:
    if cjk_pending(db, state):
        try:
            _detach_native(db)
        except OperationalError:
            if fail_open:
                raise
            state.stop("F04", "Cannot detach native CJK search writers; open stopped.")


# Copied from hermes-agent v2026.8.31 hermes_state.py:5533-5581; changes: offline branch only.
def cjk_21_0(db: Connection, state: State) -> None:
    with state.suppressed(OperationalError, source="v2026.8.31:hermes_state.py:5533-5581"):
        cjk(db, state, fail_open=True)


# Copied from hermes-agent v2026.8.13 hermes_state_schema.py:140-150; changes: none.
def _needs_narrowing(sql: str) -> bool:
    compact = " ".join(sql.upper().split())
    return "AFTER UPDATE OF " not in compact and "AFTER UPDATE ON " in compact


# Copied from hermes-agent v2026.8.13 hermes_state_schema.py:152-187; changes: read-only selection.
def _broad(db: Connection) -> tuple[str, ...]:
    tables = FAMILIES if _inline(db) else (*FAMILIES, CJK)
    return tuple(t for t in tables if _needs_narrowing(_stored(db, t + "_update", "trigger")))


# Copied from hermes-agent v2026.8.13 hermes_state_schema.py:224-235; changes: stage guarded fallback.
def _quarantine_cjk_update(db: Connection, state: State) -> None:
    with state.suppressed(Exception, source="v2026.8.13:hermes_state_schema.py:224-231"):
        put(db, "fts_cjk_stale", "1")
    with state.suppressed(Exception, source="v2026.8.13:hermes_state_schema.py:232-235"):
        db.execute("DROP TRIGGER IF EXISTS messages_fts_cjk_update")


# Original: exclude the detached stale branch from the trigger-only rewrite.
def narrow_pending(db: Connection, state: State) -> bool:
    return bool(state.extra.fts5 and _stored(db, WORD, "table") and not present(db, STALE) and _broad(db))


# Copied from hermes-agent v2026.8.13 hermes_state_schema.py:152-235; changes: offline native quarantine.
def narrow(db: Connection, state: State) -> None:
    if state.extra.search_blocked or not narrow_pending(db, state):
        return
    try:
        broad = _broad(db)
        for t in broad:
            db.execute(f"DROP TRIGGER IF EXISTS {t}_update")
        for table in FAMILIES:
            _install(db, state, table, inline=_inline(db))
        if CJK in broad:
            try:
                _detach_native(db)
            except Exception as error:
                if not isinstance(error, OperationalError) or state.target not in (
                    "0.21.0", "0.21.1", "0.21.2", "0.21.3"
                ):
                    _quarantine_cjk_update(db, state)
                    raise
                with state.suppressed(OperationalError, source="v2026.9.7:hermes_state_fts.py:239-245"):
                    raise error
            if not _stored(db, CJK + "_update", "trigger"):
                _quarantine_cjk_update(db, state)
    except DatabaseError:
        state.stop("F04", "Cannot narrow search writers; open stopped.")


# Original: only externally indexed, usable families can drain claims.
def finish_pending(db: Connection, state: State) -> bool:
    return bool(
        state.extra.fts5
        and not state.extra.search_blocked
        and not _inline(db)
        and not present(db, STALE)
        and present(db, HIGH)
        and _stored(db, WORD, "table")
    )


# Claim projection also at v2026.8.13 hermes_state_search.py:309-330.
# Copied from hermes-agent v2026.8.13 hermes_state_search.py:142-170; changes: common projection.
def _insert(db: Connection, state: State, low: int, high: int, *, sweep: bool) -> None:
    for table in FAMILIES:
        if table == TRI and (not state.extra.trigram or not _stored(db, TRI, "table")):
            continue
        role = " AND m.role <> 'tool'" if table == TRI else ""
        missing = f" AND NOT EXISTS (SELECT 1 FROM {table}_docsize d WHERE d.id=m.id)" if sweep else ""
        db.execute(
            f"INSERT INTO {table}(rowid,content,tool_name,tool_calls) "
            "SELECT m.id,m.content,m.tool_name,m.tool_calls FROM messages m "
            "WHERE m.id>? AND m.id<=?" + role + missing,
            (low, high),
        )


# Copied from hermes-agent v2026.8.13 hermes_state_search.py:322-343; changes: bound retry offline.
def chunk_failed(state: State, error: OperationalError) -> None:
    with state.suppressed(OperationalError, source="v2026.8.13:hermes_state_search.py:336-340"):
        raise error
    state.hold("F06", "Unsettled FTS frontier; retained the last committed progress.")


# Copied from hermes-agent v2026.8.13 hermes_state_search.py:277-347; changes: drain offline.
def finish(db: Connection, state: State) -> None:
    if not finish_pending(db, state):
        return
    try:
        high = cursor_value(db, HIGH)
        low = cursor_value(db, PROGRESS) if present(db, PROGRESS) else 0
        if high > low and not present(db, PROGRESS):
            raise ValueError("Missing search progress")
        while low < high:
            upper = min(low + 500, high)
            try:
                with sqlitex.savepoint(db):
                    _insert(db, state, low, upper, sweep=False)
                    db.execute("UPDATE state_meta SET value=? WHERE key=?", (str(upper), PROGRESS))
            except OperationalError as error:
                chunk_failed(state, error)
                return
            low = upper
        if high <= 0:
            # This worker's status returns None for zero/negative high water (no sweep).
            state.hold("F06", "Unsettled FTS frontier; retained the last committed progress.")
            return
        with sqlitex.savepoint(db):
            _insert(db, state, high - 1000, high + 1000, sweep=True)
            db.execute("DELETE FROM state_meta WHERE key IN (?,?)", (HIGH, PROGRESS))
    except DatabaseError:
        state.stop("F06", "FTS rebuild SQL failed; open stopped after the last committed progress.")
    except ValueError, TypeError, OverflowError:
        state.hold("F06", "Unsettled FTS frontier; retained the last committed progress.")


# Copied from hermes-agent v2026.8.13 hermes_state_schema.py:1101-1124; changes: immutable probe.
def layout_pending(db: Connection, state: State, *, desired: int = 1) -> bool:
    if (
        not state.extra.fts5
        or not sqlitex.table_exists(db, "state_meta")
        or version_absent(db)
        or _inline(db)
        or (desired == 2 and "tool_calls" in _stored(db, TRI, "table").lower())
    ):
        return False
    if (
        present(db, HIGH)
        or db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name GLOB 'fts_v22_trash_*'"
        ).fetchone()
    ):
        return False
    if (
        sqlitex.table_exists(db, WORD + "_docsize")
        and db.execute("SELECT 1 FROM messages LIMIT 1").fetchone()
        and not db.execute("SELECT 1 FROM messages_fts_docsize LIMIT 1").fetchone()
    ):
        return False
    stamp = meta(db, "fts_storage_version")
    return stamp != str(desired) and not (
        isinstance(stamp, str) and stamp.isdecimal() and int(stamp) > desired
    )


# Original: the layout stamp belongs to the existing-version branch.
def version_absent(db: Connection) -> bool:
    return (
        not sqlitex.table_exists(db, "schema_version")
        or db.execute("SELECT 1 FROM schema_version LIMIT 1").fetchone() is None
    )


# Copied from hermes-agent v2026.8.13 hermes_state_schema.py:1122-1124; changes: avoid later stamp downgrade.
def stamp(db: Connection, state: State, *, desired: int = 1) -> None:
    if (
        not state.extra.search_blocked
        and not state.extra.floor_fresh
        and layout_pending(db, state, desired=desired)
    ):
        put(db, "fts_storage_version", str(desired))
