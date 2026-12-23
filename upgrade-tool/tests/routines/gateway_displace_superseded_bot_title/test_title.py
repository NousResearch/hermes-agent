"""Independent, minimal routing and conversation projections of the boot fixtures."""

import json
import sqlite3
from contextlib import closing
from unittest.mock import Mock

import pytest

from hermes_upgrade.engine.api import HomeView, StepContext
from hermes_upgrade.passes.api import PassState, StopMember
from hermes_upgrade.passes.machine import Machine
from hermes_upgrade.passes.owner_boot_memory import Boot, Memory
from hermes_upgrade.routines.gateway_displace_superseded_bot_title import VARIANTS, unresolved_title

ROUTE = "agent:main:telegram:dm:42"
SCOPE = "/abs/home/sessions"


# Original: a parseable, origin-less legacy routing entry.
def entry(sid="R", **changes):
    row = dict(session_key=ROUTE, session_id=sid, created_at="2026-01-01", updated_at="2026-01-02")
    return json.dumps(row | changes)


# Original: the registry's three membership boundaries.
@pytest.fixture(params=[0, 1, 2])
def variant(request):
    return VARIANTS[request.param]


# Original: the proof uses no variable machine facts.
@pytest.fixture(scope="module")
def machine():
    return Machine.current()


# Original: the held title and the tip deliberately name different keys.
def fill(db):
    db.execute("PRAGMA synchronous=OFF")  # disposable, file-backed test DB only
    db.execute("""CREATE TABLE sessions(
        id TEXT PRIMARY KEY, title TEXT, title_source TEXT, hidden INTEGER, created_source TEXT,
        source TEXT, session_key TEXT, parent_session_id TEXT, end_reason TEXT, ended_at REAL,
        started_at REAL, last_activity_at REAL, model_config TEXT, archived INTEGER, auto_archived INTEGER)
    """)
    db.execute("CREATE UNIQUE INDEX idx_sessions_title_unique ON sessions(title) WHERE title NOTNULL")
    db.execute("CREATE TABLE messages(session_id TEXT, timestamp REAL)")
    db.execute("CREATE INDEX idx_messages_session ON messages(session_id)")
    db.execute("CREATE TABLE state_meta(key TEXT PRIMARY KEY, value TEXT)")
    db.execute("CREATE TABLE gateway_routing(scope TEXT, session_key TEXT, entry_json TEXT)")
    db.execute("INSERT INTO gateway_routing VALUES (?,?,?)", (SCOPE, ROUTE, entry()))
    db.execute("""INSERT INTO sessions(
                  id,title,title_source,hidden,created_source,source,session_key,end_reason)
                  VALUES ('S','Bot Chat','auto',1,'gui','telegram','previous','compression')""")
    db.execute("INSERT INTO sessions(id,parent_session_id,session_key,source) VALUES ('T','S',?,'telegram')",
               (ROUTE,))
    db.execute("INSERT INTO sessions(id,title,session_key) VALUES ('R','other',?)", (ROUTE,))


# Original: the root home is its own launch home.
@pytest.fixture
def state(db, variant, machine):
    fill(db)
    home = Mock(spec=HomeView, is_root=True)
    home.location.return_value = SCOPE
    home.exists.return_value = False
    home.info.return_value = None
    return PassState(variant.since, home, "state.db", Memory(), Mock(spec=StepContext), machine,
                     invocation=Boot(True, "default", "/abs/home"))


# Original: verify all unrelated rows, exact CAS result, and a silent second invocation.
def displaced(db, state, variant, title="Bot Chat (telegram S)"):
    others = db.execute("SELECT * FROM sessions WHERE title IS NOT 'Bot Chat'").fetchall()
    count = db.total_changes
    assert variant.pending(db, state)
    variant.run(db, state)
    row = db.execute("SELECT title,title_source,hidden FROM sessions WHERE created_source='gui'")
    assert row.fetchone() == (title, "user", 0)
    assert not variant.pending(db, state)
    variant.run(db, state)
    assert db.total_changes == count + 1
    assert db.execute("SELECT * FROM sessions WHERE created_source IS NOT 'gui'").fetchall() == others


# Original: verify the entire image, including routing, not just the canonical title.
def untouched(db, state, variant):
    before = db.serialize(), db.total_changes
    assert not variant.pending(db, state)
    variant.run(db, state)
    assert (db.serialize(), db.total_changes) == before


# Original: catalogue positive, retaining the stored spelling even after the receipt-set switch.
@pytest.mark.parametrize("label", ["telegram", " TELEGRAM ", "irc-platform"])
def test_displace(db, state, variant, label):
    db.execute("UPDATE sessions SET source=? WHERE id='S'", (label,))
    displaced(db, state, variant, f"Bot Chat ({label} S)")


# Original: exercise both ends of each vocabulary cell, including the receipt-set switch.
@pytest.mark.parametrize(("variant", "target", "yuanbao", "feishu"), [
    (0, "0.22.6", True, True), (0, "0.23.0", True, True), (1, "0.23.1", False, True),
    (1, "0.23.3", False, True), (1, "0.23.5", False, True), (2, "0.23.6", False, False),
    (2, "1.0.2", False, False),
], indirect=["variant"])
def test_lanes(db, state, variant, target, yuanbao, feishu):
    state.target = target
    for label, accepted in [("yuanbao", yuanbao), ("feishu", feishu), (" TELEGRAM ", True)]:
        db.execute("UPDATE sessions SET title='Bot Chat',source=? WHERE id='S'", (label,))
        if accepted:
            displaced(db, state, variant, f"Bot Chat ({label} S)")
        else:
            untouched(db, state, variant)


# Original: only the tagged final two characters replace the overlong suffix.
@pytest.mark.parametrize("size", [80, 81, 140])
def test_limit(db, state, variant, size):
    sid = "é" * size
    db.execute("UPDATE sessions SET id=? WHERE id='S'", (sid,))
    db.execute("UPDATE sessions SET parent_session_id=? WHERE id='T'", (sid,))
    title = f"Bot Chat (telegram {sid})"
    displaced(db, state, variant, title if size == 80 else "Bot Chat (telegram " + "é" * 79 + "…)")


# Original: archived canonical lookup changes independently from platform membership.
@pytest.mark.parametrize(("auto", "end"), [(0, None), (1, None), (0, "agent_close")])
def test_archive(db, state, variant, auto, end):
    db.execute("UPDATE sessions SET archived=1, auto_archived=? WHERE id='S'", (auto,))
    db.execute("UPDATE sessions SET end_reason=? WHERE id='T'", (end,))
    if auto or end or variant.since == "0.22.6":
        displaced(db, state, variant)
    else:
        untouched(db, state, variant)


# Original: until 0.23.6 the newest worker child wins; after that the route of T wins.
def test_worker_tip(db, state, variant):
    db.execute("""INSERT INTO sessions(id,created_source,parent_session_id,session_key,started_at)
                  VALUES ('W','subagent','S','wrong',100)""")
    if variant.since == "0.23.6":
        displaced(db, state, variant)
    else:
        untouched(db, state, variant)


# Original: unserved, ambiguous placement, incomplete schema, malformed data and false identities.
@pytest.mark.parametrize("sql", [
    "INSERT INTO gateway_routing VALUES ('/abs/home/sessions','bad','{')",
    "UPDATE sessions SET parent_session_id='missing' WHERE id='S'",
    "UPDATE sessions SET end_reason='compression' WHERE id='R'",
    "DROP TABLE sessions", "DROP TABLE messages", "DROP TABLE gateway_routing", "DROP TABLE state_meta",
    "ALTER TABLE sessions DROP COLUMN hidden", "ALTER TABLE gateway_routing DROP COLUMN scope",
    "DROP INDEX idx_messages_session", "DELETE FROM gateway_routing", "DELETE FROM sessions WHERE id='R'",
    "UPDATE gateway_routing SET scope=''", "UPDATE gateway_routing SET scope='/elsewhere/sessions'",
    "INSERT INTO gateway_routing SELECT * FROM gateway_routing",
    "UPDATE sessions SET title='User name' WHERE id='S'", "UPDATE sessions SET created_source='telegram'",
    "UPDATE sessions SET source='api_server'", "UPDATE sessions SET source='unregistered'",
    "UPDATE sessions SET source='local'", "UPDATE sessions SET session_key=NULL WHERE id='T'",
    "UPDATE sessions SET end_reason='session_switch',model_config='{\"_delegate_from\":\"S\"}' WHERE id='R'",
    "UPDATE sessions SET end_reason='' WHERE id='R'", "UPDATE sessions SET end_reason='idle' WHERE id='R'",
    "UPDATE sessions SET parent_session_id='S' WHERE id='R'",
    "UPDATE sessions SET parent_session_id='R' WHERE id='R'",
    "UPDATE sessions SET parent_session_id='S' WHERE id='S'",
    "UPDATE sessions SET parent_session_id='missing' WHERE id='R'",
    "UPDATE gateway_routing SET entry_json='bad'", "UPDATE gateway_routing SET entry_json='[]'",
    "INSERT INTO state_meta VALUES ('gateway.retired_session.v1.R','{}')",
])
def test_leave(db, state, variant, sql):
    db.execute(sql)
    untouched(db, state, variant)


# Original: SessionEntry.from_dict must succeed, and the key must belong to this launch store.
@pytest.mark.parametrize("changes", [
    {"session_id": "T"}, {"session_id": "S"}, {"session_id": "../R"}, {"created_at": "bad"},
    {"updated_at": None}, {"origin": {}}, {"origin": {"chat_id": 1, "platform": "unregistered"}},
    {"metadata": 7}, {"session_key": "different"}, {"platform": 1},
])
def test_entry(db, state, variant, changes):
    db.execute("UPDATE gateway_routing SET entry_json=?", (entry(**changes),))
    untouched(db, state, variant)


# Original: the same session ID in a secondary's store is not ownership evidence.
def test_secondary(db, state, variant):
    route = "agent:main~:telegram:dm:42"
    db.execute("UPDATE sessions SET session_key=?", (route,))
    db.execute("UPDATE gateway_routing SET session_key=?,entry_json=?", (route, entry(session_key=route)))
    untouched(db, state, variant)


# Original: without a start, or for a secondary whose serving home is not known, nothing is proved.
def test_boot(db, state, variant):
    state.invocation = Boot(False, "default", "/abs/home")
    untouched(db, state, variant)
    state.invocation = Boot(True, "named", "/abs/home/profiles/named", launch=False)
    state.home.is_root = False
    untouched(db, state, variant)


def _reroute(db, route):
    db.execute("UPDATE sessions SET session_key=? WHERE id IN ('T','R')", (route,))
    db.execute("UPDATE gateway_routing SET session_key=?,entry_json=?", (route, entry(session_key=route)))


# Original: a standalone named gateway is its own launch home: its keys carry no foreign namespace.
@pytest.mark.parametrize(("name", "route", "due"), [
    ("work", "agent:main:telegram:dm:42", True), ("work", "agent:work:telegram:dm:42", True),
    ("work", "telegram:42", True), ("work", "agent:other:telegram:dm:42", False),
    ("main", "agent:main~:telegram:dm:42", True),
])
def test_standalone_named(db, state, variant, name, route, due):
    state.home.is_root, state.home.profile = False, name
    state.invocation = Boot(True, name, "/abs/home", process=state.home)
    _reroute(db, route)
    if due:
        displaced(db, state, variant)
    else:
        untouched(db, state, variant)


# v1.0.2 gateway/session.py:945-953; gateway/session_authority.py:1885-1890: own store, launch index.
# Original: the secondary's own index and mirror are never consulted; the launch store is only read.
@pytest.mark.parametrize("case", ["served", "main", "foreign", "own-index", "ended", "mirror", "absent"])
def test_served_secondary(db, state, variant, case):
    route = {"main": "agent:main:telegram:dm:42", "foreign": "agent:other:telegram:dm:42"}.get(
        case, "agent:work:telegram:dm:42")
    _reroute(db, route)
    launch = Mock(spec=HomeView, is_root=True, id="root")
    launch.location.return_value = SCOPE
    launch.exists.return_value = False
    launch.info.return_value = None
    launch.store_exists.return_value = case != "absent"
    state.home.is_root, state.home.profile, state.home.id = False, "work", "profile:work"
    state.home.read_bytes.side_effect = AssertionError("the secondary's own mirror is not the index")
    state.invocation = Boot(True, "work", "/abs/home/profiles/work", False, launch)
    if case == "ended":
        db.execute("UPDATE sessions SET end_reason='idle' WHERE id='R'")
    if case == "mirror":
        launch.info.side_effect = lambda name, **kw: (
            Mock(kind="file", mode=0o644) if name == "sessions/sessions.json" else None)
        other = json.loads(entry("T", session_key=route))
        launch.read_bytes.return_value = json.dumps({route: other}).encode()
    with closing(sqlite3.connect(":memory:", autocommit=True)) as index:
        index.execute("CREATE TABLE gateway_routing(scope TEXT, session_key TEXT, entry_json TEXT)")
        if case != "own-index":
            index.execute("INSERT INTO gateway_routing VALUES (?,?,?)",
                          (SCOPE, route, entry(session_key=route)))
            db.execute("DELETE FROM gateway_routing")
        index.execute("PRAGMA query_only=ON")
        launch.store_reader.return_value = index
        if case == "served":
            displaced(db, state, variant)
        else:
            untouched(db, state, variant)


# Original: a launch home whose files are the given documents, the rest absent.
def _launch(files=(), *, is_root=True, broken=()):
    files = dict(files)
    home = Mock(spec=HomeView, is_root=is_root, id="root")
    home.location.return_value = SCOPE
    home.exists.side_effect = home.is_file.side_effect = lambda name: name in files

    def info(name, **kw):
        if ("info", name) in broken:
            raise OSError(5, "injected")
        return Mock(kind="file", mode=0o644) if name in files else None

    def read(name):
        if ("read", name) in broken:
            raise OSError(5, "injected")
        return files[name] if isinstance(files[name], bytes) else json.dumps(files[name]).encode()

    home.info.side_effect, home.read_bytes.side_effect = info, read
    return home


NOW = 1_800_000_000.0


def _unresolved(db, target="0.23.1", home=None, process=None):
    home = home or _launch()
    return unresolved_title(db, home, lambda: process or home, target, NOW)


def _mirror(sid="R", **changes):
    return {"sessions/sessions.json": {ROUTE: json.loads(entry(sid, **changes))}}


LANE = {"platform": "yuanbao", "chat_id": "42"}
_PLATFORM = ("UPDATE gateway_routing SET entry_json=json_set(entry_json,'$.origin',"
             "json('{\"platform\":\"not_installed\",\"chat_id\":\"42\"}')")


# A lane that needs a registration at the target: the rename an earlier target left is not retried.
# Original: G09's title-only residual, on the launch scope's own evidence.
@pytest.mark.parametrize(("sql", "due"), [
    ("SELECT 1", True), ("UPDATE sessions SET source='telegram' WHERE id='S'", False),
    ("UPDATE sessions SET source='cli' WHERE id='S'", False),
    ("UPDATE sessions SET source='example_lane' WHERE id='S'", False),  # never a lane: nothing changed
    ("UPDATE sessions SET title='Mine' WHERE id='S'", False),
    ("UPDATE sessions SET created_source='yuanbao' WHERE id='S'", False),
    ("DELETE FROM gateway_routing", False), ("UPDATE gateway_routing SET entry_json='bad'", False),
    ("DROP TABLE gateway_routing", False), ("ALTER TABLE gateway_routing DROP COLUMN scope", False),
    ("UPDATE gateway_routing SET scope='/elsewhere/sessions'", False),
    ("UPDATE gateway_routing SET scope=''", False),
    ("INSERT INTO gateway_routing SELECT * FROM gateway_routing", False),
    ("INSERT INTO gateway_routing SELECT '/elsewhere', session_key, 'bad' FROM gateway_routing", True),
    ("INSERT INTO gateway_routing VALUES ('/abs/home/sessions','other','bad')", True),
    ("UPDATE gateway_routing SET entry_json=json_set(entry_json,'$.session_id','T')", False),
    ("UPDATE gateway_routing SET entry_json=json_set(entry_json,'$.session_id','S')", False),
    ("UPDATE sessions SET end_reason='idle' WHERE id='R'", False),
    ("DELETE FROM sessions WHERE id='R'", False),
    # An unresolved receipt of the same conversation is reported as itself.
    ("INSERT INTO state_meta SELECT 'gateway.local_policy.v1:O', "
     "json_object('entry',json_object('session_id','T'),'route','old','lineage',json_array('S','T'))", False),
])
def test_unresolved_title(db, sql, due):
    fill(db)
    db.execute("UPDATE sessions SET source='yuanbao' WHERE id IN ('S','T')")
    db.execute(sql)
    before = db.serialize()
    assert _unresolved(db) == ("S" if due else None)
    assert unresolved_title(db, _launch(), lambda: None, "0.23.1", NOW) is None  # no known serving process
    assert _unresolved(db, "0.23.0") is None  # still a built-in lane: retried
    assert db.serialize() == before


# v0.23.5 gateway/session_persistence.py:419-423,482-485,531-560.
# Original: the mirror fills a key the launch scope's rows lack, and only that.
@pytest.mark.parametrize(("sql", "files", "due"), [
    ("DELETE FROM gateway_routing", _mirror(origin=LANE), True),
    ("DELETE FROM gateway_routing", _mirror(), True),
    ("DROP TABLE gateway_routing", _mirror(), True),
    ("UPDATE gateway_routing SET scope='/elsewhere/sessions',entry_json='bad'", _mirror(), True),
    ("SELECT 1", _mirror("T"), True),  # the row is primary
    ("SELECT 1", {"sessions/sessions.json": b"{"}, True),
    ("UPDATE gateway_routing SET entry_json=json_set(entry_json,'$.session_id','T')", _mirror(), False),
    ("DELETE FROM gateway_routing", _mirror("T"), False),
    ("DELETE FROM gateway_routing", _mirror("S"), False),
    ("DELETE FROM gateway_routing", _mirror(origin={"platform": "cli", "chat_id": "1"}), False),
    ("DELETE FROM gateway_routing", _mirror(updated_at="bad"), False),
    ("DELETE FROM gateway_routing", {"sessions/sessions.json": b"{"}, False),
    # A row the loader rejects is in neither index: the mirror decides, and only an admitted entry of it.
    ("UPDATE gateway_routing SET entry_json='bad'", _mirror(), True),
    ("UPDATE gateway_routing SET entry_json='[1]'", _mirror(), True),
    ("UPDATE gateway_routing SET entry_json=X'FF'", _mirror(), True),
    ("UPDATE gateway_routing SET entry_json=json_remove(entry_json,'$.session_id')", _mirror(), True),
    ("UPDATE gateway_routing SET entry_json=json_set(entry_json,'$.session_id','../R')", _mirror(), True),
    ("UPDATE gateway_routing SET entry_json=json_set(entry_json,'$.created_at',5)", _mirror(), True),
    ("UPDATE gateway_routing SET entry_json=json_set(entry_json,'$.metadata',5)", _mirror(), True),
    ("UPDATE gateway_routing SET entry_json=json_set(entry_json,'$.origin',json('{}'))", _mirror(), True),
    ("UPDATE gateway_routing SET entry_json='bad'", _mirror("S"), False),
    ("UPDATE gateway_routing SET entry_json='bad'", _mirror(updated_at="bad"), False),
    # Broken beside its unknown platform is rejected too; broken in the platform alone is held, no claim.
    (_PLATFORM + ",'$.updated_at','bad')", _mirror(), True),
    (_PLATFORM + ",'$.session_id','')", _mirror(), True),
    (_PLATFORM + ")", _mirror(), False), (_PLATFORM + ",'$.session_id','T')", _mirror(), False),
    # v0.23.0 (this lane's last loader) holds nothing: a missing label is no plugin's and is rejected.
    ("UPDATE gateway_routing SET entry_json=json_set(entry_json,'$.origin',json('{\"chat_id\":1}'))",
     _mirror(), True),
    # Admitted, but it names no usable session: still the primary copy.
    ("UPDATE gateway_routing SET entry_json=json_set(entry_json,'$.session_id',NULL)", _mirror(), False),
    # The entry is filed under its outer key; the embedded one is not compared.
    ("UPDATE gateway_routing SET entry_json=json_set(entry_json,'$.session_key','other')", {}, True),
    # What ends the tagged load, on whichever row, leaves the whole index unknown.
    ("INSERT INTO gateway_routing VALUES ('/abs/home/sessions','other',5)", {}, True),  # TEXT: rejected
    ("INSERT INTO gateway_routing VALUES ('/abs/home/sessions','other',NULL)", {}, False),
    ("INSERT INTO gateway_routing VALUES ('/abs/home/sessions','other',CAST(X'FF' AS TEXT))", {}, False),
    ("INSERT INTO gateway_routing VALUES ('/abs/home/sessions','other',"
     "replace(hex(zeroblob(100000)),'00','['))", {}, False),
    ("DELETE FROM gateway_routing", {"sessions/sessions.json": b"\xff"}, False),
    ("DELETE FROM gateway_routing", {"sessions/sessions.json": {"other": 1}}, False),
    ("DELETE FROM gateway_routing", {**_mirror(), "gateway.json": {"sessions_dir": "/other"}}, False),
])
def test_unresolved_title_mirror(db, sql, files, due):
    fill(db)
    db.execute("UPDATE sessions SET source='yuanbao' WHERE id IN ('S','T')")
    db.execute(sql)
    assert _unresolved(db, home=_launch(files)) == ("S" if due else None)


# v0.23.5 persistence/sqlite/gateway/_routes.py:62-101.
# Original: a launch route's fence counts only in a store without that session.
@pytest.mark.parametrize(("key", "due"), [
    ("gateway.retired_session.v1.R", False), ("gateway.retired_route.v1.main:R", True),
    ("gateway.retired_session.v1.other", True),
])
def test_unresolved_title_ignores_a_retired_mirror_route(db, key, due):
    fill(db)
    db.execute("UPDATE sessions SET source='yuanbao' WHERE id IN ('S','T')")
    db.execute("DELETE FROM gateway_routing")
    db.execute("INSERT INTO state_meta VALUES (?,'{}')", (key,))
    assert _unresolved(db, home=_launch(_mirror())) == ("S" if due else None)


# The last release that handled the title's lane reads the index: yuanbao was a plugin's already at 0.23.5.
# Original: a second departed lane in the row is held there.
def test_unresolved_title_reads_with_the_lanes_last_release(db):
    fill(db)
    db.execute("UPDATE sessions SET source='feishu' WHERE id IN ('S','T')")
    for platform, due in (("feishu", "S"), (" Feishu ", "S"), ("local", "S"), ("yuanbao", None)):
        db.execute("UPDATE gateway_routing SET entry_json=?",
                   (entry(origin={"platform": platform, "chat_id": "42"}),))
        assert _unresolved(db, "1.0.2") == due


# Original: evidence that cannot be inspected is unknown: no claim, no rename, no error.
@pytest.mark.parametrize("broken", [
    ("info", "sessions"), ("info", "gateway.json"), ("info", "sessions/sessions.json"),
    ("read", "gateway.json"), ("read", "sessions/sessions.json"),
])
def test_uninspectable_evidence(db, state, variant, broken):
    home = _launch({**_mirror(), "gateway.json": {}}, broken=[broken])
    state.home = home
    untouched(db, state, variant)
    db.execute("DELETE FROM gateway_routing")
    db.execute("UPDATE sessions SET source='yuanbao' WHERE id IN ('S','T')")
    assert _unresolved(db, home=home) is None
    assert _unresolved(db, home=_launch({**_mirror(), "gateway.json": {}})) == "S"


# Original: a served secondary's route is the launch home's to name; its own rows are another scope's.
def test_unresolved_title_of_a_served_secondary(db):
    fill(db)
    route = "agent:work:yuanbao:dm:42"
    _reroute(db, route)
    db.execute("UPDATE sessions SET source='yuanbao' WHERE id IN ('S','T')")
    home, launch = _launch(is_root=False), _launch()
    home.id, home.profile = "profile:work", "work"
    with closing(sqlite3.connect(":memory:", autocommit=True)) as index:
        index.execute("CREATE TABLE gateway_routing(scope TEXT, session_key TEXT, entry_json TEXT)")
        launch.store_reader.return_value = index
        assert _unresolved(db, home=home, process=launch) is None
        index.execute("INSERT INTO gateway_routing VALUES (?,?,?)", (SCOPE, route, entry(session_key=route)))
        assert _unresolved(db, home=home, process=launch) == "S"
        launch.store_reader.side_effect = OSError(13, "injected")
        assert _unresolved(db, home=home, process=launch) is None


# Original: legacy mirror may agree but is never sufficient on its own.
@pytest.mark.parametrize("case", ["agree", "other", "invalid", "only", "link", "unreadable", "dir", "custom"])
def test_overlay(db, state, variant, case):
    home = state.home
    path = "gateway.json" if case == "custom" else "sessions/sessions.json"
    if case == "dir":
        path = "sessions"
    info = Mock(kind="symlink" if case in ("link", "dir") else "file",
                mode=0 if case == "unreadable" else 0o644)
    home.info.side_effect = lambda name, **kw: info if name == path else None
    home.exists.side_effect = lambda name: name == path
    home.is_file.return_value = True
    doc = {ROUTE: json.loads(entry("T" if case == "other" else "R"))}
    if case == "custom":
        doc = {"sessions_dir": "/other"}
    home.read_bytes.return_value = b"{" if case == "invalid" else json.dumps(doc).encode("utf-8-sig")
    if case == "only":
        db.execute("DELETE FROM gateway_routing")
    if case == "agree":
        displaced(db, state, variant)
    else:
        untouched(db, state, variant)


# Original: a supplied title must be looked up again after the preceding slot.
def test_recheck(db, state, variant):
    db.execute("UPDATE sessions SET title=NULL WHERE id='S'")
    assert not variant.pending(db, state)
    db.execute("UPDATE sessions SET title='Bot Chat' WHERE id='S'")
    variant.run(db, state)
    assert db.execute("SELECT title FROM sessions WHERE id='S'").fetchone() == ("Bot Chat (telegram S)",)


# Original: a previous segment must not be renamed when a withdrawn platform owns its receipt.
@pytest.mark.parametrize("variant", [1, 2], indirect=True)
def test_unresolved_handoff(db, state, variant):
    db.execute("INSERT INTO sessions(id,source,session_key) VALUES('X','yuanbao','new')")
    policy = json.dumps({"entry": {"session_id": "X"}, "route": "old", "lineage": ["S", "X"]})
    db.execute("INSERT INTO state_meta VALUES ('gateway.local_policy.v1:O',?)", (policy,))
    untouched(db, state, variant)


# Original: a second compression tree and a conflicting blank scope must not veto a proved route.
def test_distinct_ancestor(db, state, variant):
    db.execute("INSERT INTO sessions(id,end_reason) VALUES ('P','compression')")
    db.execute("UPDATE sessions SET parent_session_id='P' WHERE id='R'")
    db.execute("INSERT INTO gateway_routing VALUES ('',?,?)", (ROUTE, entry("T")))
    db.execute("UPDATE gateway_routing SET entry_json=? WHERE scope=?",
               (entry(origin={"platform": "telegram", "chat_id": "42"}), SCOPE))
    displaced(db, state, variant)


# Original: an absent uniqueness index does not prove which of two title owners to select.
def test_multiple_holders(db, state, variant):
    db.execute("DROP INDEX idx_sessions_title_unique")
    db.execute("UPDATE sessions SET title='Bot Chat' WHERE id='R'")
    untouched(db, state, variant)


# Original: the unhandled write failure stops the member and exposes no private stored values.
@pytest.mark.parametrize("collision", [True, False])
def test_failure(db, state, variant, collision):
    if collision:
        db.execute("UPDATE sessions SET title='Bot Chat (telegram S)' WHERE id='R'")
    else:
        db.execute("CREATE TRIGGER fail BEFORE UPDATE ON sessions BEGIN SELECT RAISE(ABORT,'detail'); END")
    assert variant.pending(db, state)
    before = db.serialize()
    with pytest.raises(StopMember):
        variant.run(db, state)
    assert db.serialize() == before
    state.ctx.owe.assert_called_once_with("damaged", "G10: Could not displace the superseded Bot Chat title.")
