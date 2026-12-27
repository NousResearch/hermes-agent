"""Arabic harakat must not hide a message from search.

unicode61 treats the marks (Unicode category Mn) as token separators, so a stored «مرجّح» indexed as written is
the two tokens «مرج» «ح», and a query typed without marks, which is how Arabic is normally typed, missed it.
Two invariants: no search path lets marks hide a message, and no history of a store (upgrade, damage, a release
before storage v4 working on it) leaves an index that disagrees with what it reads.
"""
import contextlib
from typing import Callable, NamedTuple

import pytest

from persistence.conversation.messages import NewMessage
from persistence.conversation.sessions import SessionOrder, SessionQuery, SessionWindow
from persistence.sqlite._holder import StoreHolder
from persistence.sqlite._schema import _index_healed_rows_for_trigram
from persistence.sqlite._schema_ddl import (
    _FTS_TRIGGERS, FTS_SOURCE_VIEWS, FTS_SQL_V3, FTS_STALE_KEY, FTS_STORAGE_VERSION, FTS_TRIGRAM_SQL_V3,
    LEGACY_FTS_TRIGRAM_SQL, fts_layout_drift,
)
from persistence.sqlite._state.dbfile import collect_state_db_stats
from persistence.sqlite.admin._maintenance import _FtsStorageOptimizer
from persistence.sqlite.conversation._store.messages import append_message
from persistence.sqlite.conversation._store.search import fts_rebuild_status, search_messages
from persistence.sqlite.conversation._store.sessions import create_session
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_seed import seed_messages, seed_session

TABLES = ("messages_fts", "messages_fts_trigram")
SHADDA = "هذا البند مرجّح وليس محسوماً"
ARTICLE = "الطَّاقة متجددة"
LATER = "قرار مُرجَّح"
# session id: (content, the other fields of its message)
DOCS = {
    "shadda": (SHADDA, {}),
    "damma": ("الحالة مُثبت بالاختبار", {}),
    "vocalised": ("كتب مُحَمَّدٌ الرسالة", {}),
    "plain": ("القرار مرجح عند الفريق", {}),
    "dagger": ("هٰذا التقرير", {}),
    "persian": ("یک گُل سرخ", {}),
    "article": (ARTICLE, {}),
    "lookalike": ("مرج أخضر، وحرف ح وحده", {}),
    "prefixed": ("قول الحقِّ أولى", {}),
    "cjk": ("中文中 مُكتمل", {}),
    "cjk-fragment": ("الحقِّ 中文中", {}),
    "joined": ("中文مرجّح", {}),
    "named": ("called", {"role": "assistant", "tool_name": "أداة_مُختَصّة"}),
    "tool": ("x " * 200 + "الحالة مُسجَّل بالقياس", {"role": "tool"}),
    "mixed": ("ملف Logالمُشروع جاهز", {"role": "tool"}),
}


@pytest.fixture(autouse=True)
def no_process_scan(monkeypatch):
    """optimize-storage scans every process on the machine for other holders of the store; these tests are about
    the indexes."""
    monkeypatch.setattr(StoreHolder, "_foreign_state_db_holders", lambda self: [])


def _add(holder, name, text, role="user", **fields):
    create_session(holder, session_id=name, source="cli", model="m")
    return append_message(holder, name, role=role, content=text, **fields)


def found(holder, query, **kwargs):
    return {m["session_id"] for m in search_messages(holder, query, **kwargs)}


def _integrity(holder):
    """FTS5 compares each external-content index with the view it reads: raises when they disagree."""
    for table in TABLES:
        holder._conn.execute(f"INSERT INTO {table}({table}, rank) VALUES('integrity-check', 1)")


@contextlib.contextmanager
def opened(path):
    with contextlib.closing(StoreHolder(db_path=path)) as db:
        if not db._trigram_available:
            pytest.skip("trigram tokenizer unavailable in this SQLite build")
        yield db


@pytest.fixture
def holder(backend, scope_a):
    h = backend.open(scope_a).holder()
    for name, (text, fields) in DOCS.items():
        _add(h, name, text, **fields)
    return h


# ── no search path lets marks hide a message ──

def q(query, expected, how=""):
    """*how*: "" the indexed search, "tool" an explicit tool-role search, "stale" the scan while FTS is detached."""
    return pytest.param(query, set(expected), how, id=f"{how or 'indexed'}:{query}")


@pytest.mark.parametrize("query, expected, how", [
    q("مرجح", {"shadda", "plain"}),
    q("مرجّح", {"shadda", "plain"}),
    q("مثبت", {"damma"}),
    q("محمد", {"vocalised"}),
    q("گل", {"persian"}),
    q("هذا", {"shadda", "dagger"}),
    q('"البند مرجح"', {"shadda"}),
    q("مرج*", {"shadda", "plain", "lookalike"}),
    q("مرجح*", {"shadda", "plain"}),
    q("مُحَم*", {"vocalised"}),
    q("البند مرجح", {"shadda"}),
    q("محمد OR مثبت", {"vocalised", "damma"}),
    q("مرجح NOT البند", {"plain"}),
    q("مرجح NOT ّ", {"shadda", "plain"}),  # a mark with no letter is no operand
    q("مرجح xylophone", {"shadda", "plain"}),  # the any-term retry
    q("طاقة", {"article"}),  # the substring retry, on the trigram index
    q("مُختَصّة", {"named"}),  # tool_name is indexed mark-free too
    q("مختصة", {"named"}),
    q("中文中 مكتمل", {"cjk"}),
    q("中文مرجح", {"joined"}),
    q("中文مرجّح", {"joined"}),
    # two letters once unmarked: below the trigram minimum, so the rows are scanned, every term required
    q("حقِّ", {"prefixed", "cjk-fragment"}),
    q('"حقِّ"', {"prefixed", "cjk-fragment"}),
    q("中文中 حقِّ", {"cjk-fragment"}),
    q("中文中 AND حقِّ", {"cjk-fragment"}),
    *(q(word, ()) for word in ("مرح", "مرجع", "مثبط", "محمل", "ّ", "ٰ")),  # another word, or a bare mark
    q("مسجل", {"tool"}, "tool"),
    q("مثبط", (), "tool"),
    q("logالمشروع", {"mixed"}, "tool"),  # ASCII case folds as LIKE does
    q("مرجح", {"shadda", "plain", "joined"}, "stale"),  # the scan matches substrings
    q("مرجح NOT البند", {"plain", "joined"}, "stale"),
    q('"البند مرجح"', {"shadda"}, "stale"),
    q("مرح", (), "stale"),
])
def test_marks_do_not_hide_a_message(holder, query, expected, how):
    holder._fts_stale = how == "stale"
    assert found(holder, query, **({"role_filter": ["tool"]} if how == "tool" else {})) == expected


def test_other_surfaces_ignore_marks_and_messages_keep_them(holder, tmp_path):
    [hit] = [m for m in search_messages(holder, "مرجح") if m["session_id"] == "shadda"]
    assert ">>>مرجح<<<" in hit["snippet"]
    [hit] = search_messages(holder, "مسجل", role_filter=["tool"])
    assert "مسجل" in hit["snippet"]
    assert holder._conn.execute("SELECT content FROM messages WHERE session_id = 'shadda'").fetchone()[0] == SHADDA
    _integrity(holder)
    with open_persistence(profile_scope(home=tmp_path), eager=True) as db:
        for sid in ("a", "b"):
            seed_session(db, sid, "cli")
            seed_messages(db, sid, {"role": "user", "content": SHADDA + " قول الحقِّ أولى"})
            db.messages.compact(sid, [NewMessage(role="assistant", content="summary")])
        for query in ("مرجح", "حقِّ"):
            hits = db.search.search_messages(query, compacted_in_session=["a", "b"])
            assert [h.session_id for h in hits] == ["a", "b"], query
        for sid, title in (("marked", "مراجعة البند المرجّح"), ("other", "مرج أخضر"), ("رقم-مَرّة", "x")):
            seed_session(db, sid, "cli")
            db.sessions.set_title(sid, title)
            seed_messages(db, sid, {"role": "user", "content": "hello"})

        def listed(text):
            query = SessionQuery(search_text=text, order=SessionOrder.LAST_ACTIVE)
            return [e.session.session_id for e in db.sessions.list_sessions(query, SessionWindow(limit=10))]

        assert listed("المرجح") == ["marked"]
        assert listed("رقم-مَرّة") == ["رقم-مَرّة"]  # a session id is matched as typed


# ── no history of a store leaves an index that disagrees with what it reads ──

def _install_v3(holder, tables=TABLES):
    """Replace *tables* with the index a release before v4 builds, exactly as it builds it."""
    ddl = dict(zip(TABLES, (FTS_SQL_V3, FTS_TRIGRAM_SQL_V3)))
    for table in tables:
        holder._conn.executescript(
            "".join(f"DROP TRIGGER IF EXISTS {name};" for name in _FTS_TRIGGERS
                    if ("_trigram_" in name) == (table == "messages_fts_trigram"))
            + f"DROP TABLE IF EXISTS {table};" + ddl[table] + f"INSERT INTO {table}({table}) VALUES('rebuild');")
    if tables == TABLES:
        holder._conn.executescript(
            "".join(f"DROP VIEW IF EXISTS {view};" for view in FTS_SOURCE_VIEWS if view.endswith("_v4"))
            + "DELETE FROM state_meta WHERE key = 'fts_storage_version';")
    holder._conn.commit()


def _drop_substring_index(db):
    db._conn.executescript("".join(f"DROP TRIGGER {n};" for n in _FTS_TRIGGERS if "_trigram_" in n)
                           + "DROP TABLE messages_fts_trigram;")


class _Killed(BaseException):
    pass


def _killed(*args, **kwargs):
    raise _Killed


def on_store(change):
    """A history that happens inside one open of the store."""
    def happens(path, monkeypatch):
        with opened(path) as db:
            change(db)
    return happens


def recreated_trigger(trigger):
    def change(db):
        db._conn.execute(f"DROP TRIGGER {trigger}")
        db._conn.executescript(FTS_SQL_V3 + FTS_TRIGRAM_SQL_V3)  # what an older release's repair runs
        _add(db, "foreign", LATER)
    return on_store(change)


def death_during_repair(damage):
    def happens(path, monkeypatch):
        with opened(path) as db:
            if damage == "missing-trigram":
                db._conn.execute("DROP TRIGGER messages_fts_trigram_insert")
            else:
                db._conn.execute("DROP TRIGGER messages_fts_insert")
                if damage == "foreign":
                    db._conn.executescript(FTS_SQL_V3 + FTS_TRIGRAM_SQL_V3)
            _add(db, "during", LATER)
        with monkeypatch.context() as patched:
            patched.setattr("persistence.sqlite._schema._rebuild_fts_indexes", _killed)
            with pytest.raises(_Killed):
                StoreHolder(db_path=path)
    return happens


def tables_lost_to_recover(db):
    db._conn.execute("PRAGMA writable_schema=ON")
    db._conn.execute("DELETE FROM sqlite_master WHERE type = 'table' AND name IN (?, ?)", TABLES)
    db._conn.execute("PRAGMA writable_schema=RESET")
    db._conn.commit()


def rebuild_from_scratch_due(db):
    db.set_meta("fts_tool_full_content_high_water", "0")  # the marker only a release before storage v3 writes
    _drop_substring_index(db)


def one_index_on_v3(table):
    def change(db):
        _add(db, "article", ARTICLE)
        _install_v3(db, tables=(table,))
    return on_store(change)


def demoted(then=lambda db: None):
    """An optimize stopped before its first chunk, followed by *then*."""
    def change(db):
        _add(db, "second", LATER)
        _FtsStorageOptimizer(db)._demote_legacy_fts_to_trash()
        then(db)
    return on_store(change)


def unseen_by_older_releases(db):
    # what such a release reads before it resumes a backfill with unstripped inserts
    assert db.get_meta("fts_rebuild_high_water") is None and db.get_meta("fts_rebuild_progress") is None
    assert fts_rebuild_status(db)["pending"] and collect_state_db_stats(db.db_path)["fts_rebuild_pending"]
    assert found(db, "مرجح") == {"shadda", "second"}  # incomplete indexes: answered from the messages


def claimed_by_older_release(db):
    db.set_meta("fts_rebuild_high_water", "1")  # it takes the empty index for a lost one and stops
    db.set_meta("fts_rebuild_progress", "0")


def written_by_older_release(rows):
    def then(db):
        db._conn.execute("INSERT INTO messages_fts(rowid, content, tool_name, tool_calls) "
                         f"SELECT id, content, tool_name, tool_calls FROM messages WHERE {rows}")
        db._conn.commit()
    return then


def trigram_written_by_older_release(rows):
    """The same row, written only into the substring index (the release that owns a v4 base can be older for it)."""
    def then(db):
        db._conn.execute("INSERT INTO messages_fts_trigram(rowid, content, tool_name) "
                         f"SELECT id, content, tool_name FROM messages WHERE {rows}")
        db._conn.commit()
    return then


def healed_rows(db):
    db._execute_write(lambda conn: _index_healed_rows_for_trigram(db, conn.cursor(), ["shadda"]))


def older_optimize(leftover_trash):
    def happens(path, monkeypatch):
        with opened(path) as db:  # demotes, creates its own raw indexes, stops before the first chunk
            db._execute_write(lambda conn: _FtsStorageOptimizer(db)._demote_fts_tables(conn, "fts_v22_trash_"))
            db._conn.executescript(
                "UPDATE state_meta SET key = replace(key, 'fts_v4_', 'fts_') WHERE key LIKE 'fts_v4_rebuild%';"
                + FTS_SQL_V3 + FTS_TRIGRAM_SQL_V3)
            if leftover_trash:  # an earlier demote left shadow tables under the fixed prefix
                db._conn.execute("CREATE TABLE IF NOT EXISTS fts_v22_trash_messages_fts_data(x)")
                db._conn.commit()
        with opened(path) as db:
            assert found(db, "مرجح") == {"shadda"}  # from the messages while the older backfill is pending
    return happens


def reports_drift(db):
    assert fts_layout_drift(db._conn.cursor()) == list(TABLES)  # what raises the notice to run optimize-storage


def stray_delegate_marker(db):
    """#109073: the triggers keep such a session out of the substring index until an open heals it."""
    create_session(db, session_id="live", source="telegram", model="m", model_config={"_reset_from": "old"},
                   session_key="agent:main:telegram:dm:1", chat_id="1", chat_type="dm")
    db._conn.execute("UPDATE sessions SET model_config = json_set(model_config, '$._delegate_from', 'old') "
                     "WHERE id = 'live'")
    append_message(db, "live", role="assistant", content=ARTICLE, tool_name="أداة_مُختَصّة")


class History(NamedTuple):
    happens: Callable = on_store(lambda db: None)
    start: str = "v4"
    optimize: bool = False  # run optimize-storage after the history
    layout: object = "v4"  # of the indexes afterwards: one for both, or per table
    finds: dict = {"مرجح": {"shadda"}}
    untouched: bool = False  # the next open changes and rebuilds nothing


AS_TYPED = {"مرجّح": {"shadda"}, "مرجح": set()}  # what a v3 index keeps doing
BOTH = {"مرجح": {"shadda", "second"}}
HISTORIES = {
    "healthy v4": History(untouched=True),
    # a marked fragment still matches the marked substring index only
    "healthy v3": History(on_store(lambda db: _add(db, "man", "خرج الرجل")), "v3", layout="v3",
                          finds={**AS_TYPED, "رجّ": {"shadda"}}, untouched=True),
    "v3 optimized": History(on_store(reports_drift), "v3", optimize=True),
    "v3 triggers repaired": History(
        on_store(lambda db: db._conn.executescript(
            "DROP TRIGGER messages_fts_insert; DROP TRIGGER messages_fts_trigram_delete;")),
        "v3", layout="v3", finds=AS_TYPED),
    "older release recreates a word trigger": History(
        recreated_trigger("messages_fts_insert"), finds={"مرجح": {"shadda", "foreign"}}),
    "older release recreates a substring trigger": History(
        recreated_trigger("messages_fts_trigram_delete"), finds={"مرجح": {"shadda", "foreign"}}),
    "older release recreates a table": History(  # it keeps its projection, and gets the triggers that match it
        on_store(lambda db: db._conn.executescript(
            "DROP TABLE messages_fts;" + FTS_SQL_V3 + "INSERT INTO messages_fts(messages_fts) VALUES('rebuild');")),
        layout={"messages_fts": "v3", "messages_fts_trigram": "v4"}),
    "death repairing foreign triggers": History(death_during_repair("foreign"), finds={"مرجح": {"shadda", "during"}}),
    "death repairing a missing trigger": History(death_during_repair("missing"), finds={"مرجح": {"shadda", "during"}}),
    "death repairing a missing trigram trigger": History(
        death_during_repair("missing-trigram"), finds={"مرجح": {"shadda", "during"}}),
    "tables lost to sqlite .recover": History(on_store(tables_lost_to_recover), "v3"),
    "index missing from a v3 store": History(
        on_store(_drop_substring_index), "v3",
        layout={"messages_fts": "v3", "messages_fts_trigram": "v4"}, finds={"مرجّح": {"shadda"}}),
    "v3 store rebuilt from scratch": History(on_store(rebuild_from_scratch_due), "v3"),
    # each index is queried in the form it was built in: a marked word, then a marked substring
    **{f"only {table} on v3": History(
        one_index_on_v3(table), layout={**dict.fromkeys(TABLES, "v4"), table: "v3"},
        finds={"مرجح": {"shadda"}, "الطَّاقة": {"article"}, "طَّاقة": {"article"}}) for table in TABLES},
    "unfinished v4 backfill": History(demoted(unseen_by_older_releases), "v3", True, finds=BOTH),
    "older release claims a current index": History(demoted(claimed_by_older_release), "v3", True, finds=BOTH),
    "older release writes one row into a v4 backfill": History(
        demoted(written_by_older_release("id = 1")), "v3", True, finds=BOTH),
    "older release writes one row into a v4 backfill's substring index": History(
        demoted(trigram_written_by_older_release("id = 1")), "v3", True, finds=BOTH),
    "older release fills a v4 backfill": History(demoted(written_by_older_release("1")), "v3", True, finds=BOTH),
    "heal while a backfill is pending": History(demoted(healed_rows), "v3", True, finds=BOTH),
    "trigger lost while a backfill is pending": History(  # the repair indexes every row: no marker survives it
        demoted(lambda db: db._conn.execute("DROP TRIGGER messages_fts_insert")), "v3", finds=BOTH),
    "optimize an older release started": History(older_optimize(False), "v3", True),
    "older release's optimize over old trash": History(older_optimize(True), "v3", True),
    "stray delegate marker healed": History(
        on_store(stray_delegate_marker), finds={"مرجح": {"shadda"}, "طَّاقة": {"live"}}),
}


def _layouts(holder):
    rows = holder._conn.execute("SELECT name, sql FROM sqlite_master WHERE type = 'table' AND name IN (?, ?)", TABLES)
    return {name: "v4" if "_src_v4" in sql else "v3" for name, sql in rows}


def _schema(holder):
    return [tuple(r) for r in holder._conn.execute(
        "SELECT name, sql FROM sqlite_master WHERE name LIKE 'messages_fts%' ORDER BY name")]


@pytest.mark.parametrize("name", list(HISTORIES))
def test_no_history_of_a_store_leaves_its_indexes_wrong(tmp_path, monkeypatch, name):
    history, path = HISTORIES[name], tmp_path / "state.db"
    with opened(path) as db:
        _add(db, "shadda", SHADDA)
        if history.start == "v3":
            _install_v3(db)
    history.happens(path, monkeypatch)
    if history.untouched:
        with contextlib.closing(StoreHolder(db_path=path)) as db:
            before = _schema(db)
        monkeypatch.setattr("persistence.sqlite._schema._rebuild_fts_indexes",
                            lambda *a, **k: pytest.fail("a healthy store was rebuilt"))
    with opened(path) as db:
        if history.untouched:
            assert _schema(db) == before
        if history.optimize:
            assert _FtsStorageOptimizer(db).optimize_fts_storage(vacuum=False)["ok"] is True
            assert db.get_meta("fts_storage_version") == str(FTS_STORAGE_VERSION)
        _integrity(db)
        for query, expected in history.finds.items():
            assert found(db, query) == expected, query
        assert fts_rebuild_status(db) is None and db.get_meta(FTS_STALE_KEY) is None
        # and it stays that way through writes
        _add(db, "later", LATER)
        _add(db, "gone", LATER)
        db._conn.execute("DELETE FROM messages WHERE session_id = 'gone'")
        db._conn.execute("UPDATE messages SET content = content || ' مُكمّل'")
        db._conn.commit()
        _integrity(db)
        layout = history.layout
        assert _layouts(db) == (layout if isinstance(layout, dict) else dict.fromkeys(TABLES, layout))
        assert "later" in found(db, "مُرجَّح") and "gone" not in found(db, "مُرجَّح")


@pytest.mark.parametrize("version, ddl", [
    (22, LEGACY_FTS_TRIGRAM_SQL),
    (10, "CREATE VIRTUAL TABLE messages_fts_trigram USING fts5("
         "content, content=messages, content_rowid=id, tokenize='trigram');"),
], ids=["inline", "over-messages"])
def test_a_pre_v23_substring_index_without_its_word_index_still_opens(tmp_path, version, ddl):
    path = tmp_path / "state.db"
    with opened(path) as db:
        _add(db, "shadda", SHADDA)
        db._conn.executescript(
            "".join(f"DROP TRIGGER IF EXISTS {n};" for n in _FTS_TRIGGERS)
            + "DROP TABLE messages_fts_trigram; DROP TABLE messages_fts;"
            + "".join(f"DROP VIEW IF EXISTS {view};" for view in FTS_SOURCE_VIEWS) + ddl
            + f"UPDATE schema_version SET version = {version};"
            + "DELETE FROM state_meta WHERE key = 'fts_storage_version';")
        db._conn.commit()
    with opened(path) as db:
        assert db._conn.execute("SELECT count(*) FROM messages").fetchone()[0] == 1
