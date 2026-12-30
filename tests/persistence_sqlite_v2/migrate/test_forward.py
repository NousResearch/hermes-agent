"""The forward steps on the legacy shapes fixture: what lands in each sqlite-v2 table, and that the set-based part
encoding is the provider's own."""

from __future__ import annotations

import json
import sqlite3
from contextlib import ExitStack, closing
from pathlib import Path

import pytest

import persistence_assembly
from persistence import SessionId
from persistence.conversation.messages import NewMessage, TranscriptRead, TranscriptView
from persistence.conversation.sessions import SessionQuery, SessionWindow
from persistence.sqlite_v2.conversation._parts import PREVIEW_CHARS, SPILL_BYTES, parts_from_cells
from persistence.sqlite_v2.migrate._check_sides import Api

from . import conftest, legacy_fixture

_JSONISH = ("json", "hermes.tool_fields", "hermes.tool_call_uids", "hermes.absorbed_message_uids")


def _rows(path, sql, args=()):
    with closing(sqlite3.connect(path)) as conn:
        conn.row_factory = sqlite3.Row
        return conn.execute(sql, args).fetchall()


def _payload(layout, sha):
    [row] = _rows(layout.staged("payloads.db"), "SELECT data, media_type FROM payloads WHERE sha256 = ?", (sha,))
    return bytes(row["data"]).decode("utf-8"), row["media_type"]


def test_every_session_lands_whole_and_foreign_keys_hold(migrated):
    backup, layout = migrated
    state = layout.staged("state.db")
    legacy = {r[0] for r in _rows(backup, "SELECT id FROM sessions")}
    assert {r[0] for r in _rows(state, "SELECT id FROM sessions")} == legacy
    assert _rows(state, "SELECT COUNT(*) FROM sqlite_schema WHERE name = 'session_aliases'")[0][0] == 0
    for name in ("state.db", "projections.db", "payloads.db"):
        assert _rows(layout.staged(name), "PRAGMA foreign_key_check") == []


def test_a_delegate_marker_links_delegation_and_a_bare_parent_continuation(migrated):
    """A _delegate_from child links 'delegation'; a child naming only its parent (a compression continuation
    among them) links 'continuation'; branch and reset markers keep their kinds."""
    _backup, layout = migrated
    links = {r["session_id"]: (r["kind"], r["from_session_id"])
             for r in _rows(layout.staged("state.db"), "SELECT * FROM links")}
    assert links["lin-delegate"] == ("delegation", "lin-root")
    assert links["lin-branch"] == ("branch", "lin-root")
    assert links["lin-reset"] == ("reset", "lin-root")
    for child, parent in (("fold-b", "fold-a"), ("c-k1", "c-root"), ("c-k2", "c-root"), ("d-k", "d-root"),
                          ("e-k", "e-root")):
        assert links[child] == ("continuation", parent), child


def test_the_link_kinds_read_back_as_the_legacy_lineage(migrated):
    backup, layout = migrated
    with ExitStack() as stack:
        api = Api(backup, layout.staged("state.db"), stack)
        for sid in ("lin-delegate", "lin-branch", "lin-reset", "fold-b", "c-k1"):
            old, new = api.legacy.sessions.get(SessionId(sid)), api.v2.sessions.get(SessionId(sid))
            assert (new.parent_session_id, new.lineage_kind) == (old.parent_session_id, old.lineage_kind), sid


def _normal(fmt, body):
    if body is not None and fmt in _JSONISH:
        try:
            return json.loads(body)
        except ValueError:
            return body
    return body


def _stored_parts(layout, message_id):
    out = {}
    for row in _rows(layout.staged("state.db"), "SELECT * FROM parts WHERE message_id = ?", (message_id,)):
        body = row["body"]
        if row["blob_sha256"] is not None:
            assert body == _payload(layout, row["blob_sha256"])[0][:PREVIEW_CHARS]
            body = _payload(layout, row["blob_sha256"])[0]
        out[row["ordinal"]] = (row["kind"], row["format"], row["audience"], row["call_id"], row["tool_name"],
                               row["effect"], _normal(row["format"], body))
    return out


def _prune_twins(backup) -> dict[int, int]:
    """Legacy prune twin id -> the row it was pruned from (an archived row in an earlier row's own slot, same uid,
    time and role, another stored identity)."""
    return {r[0]: r[1] for r in _rows(backup, """
        SELECT t.id, o.id FROM messages t JOIN messages o ON o.id = t.display_order AND o.display_order = o.id
        WHERE t.active = 0 AND t.compacted = 1 AND o.id < t.id AND o.session_id = t.session_id
          AND (o.active = 1 OR o.compacted = 1) AND t.message_uid IS NOT NULL AND o.message_uid = t.message_uid
          AND o.timestamp IS t.timestamp AND o.role = t.role AND o.display_identity IS NOT t.display_identity""")}


def test_the_set_based_parts_are_what_the_provider_writes_for_the_same_message(migrated):
    """Every migrated row's parts equal ``parts_from_cells`` of the legacy row read back as a message (the provider's
    own encoder), slot for slot, spilled bodies read whole; a row a prune rewrote holds its earliest twin's cells (its
    first version, the edits carry the rest) and a twin is no row of its own."""
    backup, layout = migrated
    twins = _prune_twins(backup)
    first_twin = {owner: min(t for t, o in twins.items() if o == owner) for owner in twins.values()}
    compared = 0
    with ExitStack() as stack:
        api = Api(backup, layout.staged("state.db"), stack)
        for (sid,) in _rows(backup, "SELECT id FROM sessions ORDER BY id"):
            every = api.legacy.messages.read_transcript(SessionId(sid), TranscriptRead(view=TranscriptView.ALL))
            by_id = {int(r.id): r for r in every}
            old = [by_id.get(first_twin.get(int(r.id)), r) for r in every if int(r.id) not in twins]
            ids = [r[0] for r in _rows(layout.staged("state.db"), "SELECT id FROM messages WHERE session_id = ? AND"
                                       " kind IN ('message', 'observation', 'compaction') ORDER BY seq", (sid,))]
            assert len(ids) == len(old), sid
            shown = {int(r.id) for r in api.v2.messages.read_transcript(
                SessionId(sid), TranscriptRead(view=TranscriptView.DISPLAY))}
            for row, message_id in zip(old, ids):
                expected = {p.ordinal: (p.kind, p.format, p.audience, p.call_id, p.tool_name, p.effect,
                                        _normal(p.format, p.text))
                            for p in parts_from_cells(NewMessage.from_live(row.as_wire_row()))}
                stored = _stored_parts(layout, message_id)
                if stored[4][2] == "model" and expected[4][2] != "model":
                    # the display hide stamp: only on a row the sqlite-v2 display does not show
                    assert message_id not in shown, (sid, row.message_uid)
                    stored[4] = (*stored[4][:2], expected[4][2], *stored[4][3:])
                assert stored == expected, (sid, row.message_uid)
                compared += 1
    assert compared > 40


def test_display_metadata_is_ordinal_7_annotation_json_inline_and_spilled(migrated):
    _backup, layout = migrated
    rows = _rows(layout.staged("state.db"),
                 "SELECT p.* FROM parts p JOIN messages m ON m.id = p.message_id"
                 " WHERE m.session_id = 'meta' AND p.ordinal = 7 ORDER BY m.seq")
    assert [(r["kind"], r["format"], r["audience"]) for r in rows] == [("annotation", "json", "display")] * 2
    small, big = rows
    assert small["blob_sha256"] is None and json.loads(small["body"]) == {"gateway_input_owner": "owner-a"}
    assert big["blob_sha256"] is not None and len(big["body"]) == PREVIEW_CHARS
    text, media = _payload(layout, big["blob_sha256"])
    assert len(text.encode()) > SPILL_BYTES and media == "application/json"
    assert json.loads(text)["gateway_input_owner"] == "owner-b"


def test_a_spilled_tool_result_keeps_its_call_and_preview(migrated):
    _backup, layout = migrated
    [row] = _rows(layout.staged("state.db"),
                  "SELECT p.*, m.seq FROM parts p JOIN messages m ON m.id = p.message_id"
                  " WHERE m.session_id = 'meta' AND p.kind = 'tool_result'")
    [call] = _rows(layout.staged("state.db"),
                   "SELECT m.seq FROM parts p JOIN messages m ON m.id = p.message_id"
                   " WHERE m.session_id = 'meta' AND p.kind = 'tool_call'")
    assert row["call_id"] == "call-huge" and row["call_seq"] == call["seq"] < row["seq"]
    assert row["body"] == legacy_fixture.HUGE_TEXT[:PREVIEW_CHARS]
    assert _payload(layout, row["blob_sha256"]) == (legacy_fixture.HUGE_TEXT, "text/plain")


def test_the_gateway_input_owner_reads_back_inline_and_spilled(migrated):
    backup, layout = migrated
    with ExitStack() as stack:
        api = Api(backup, layout.staged("state.db"), stack)
        for owner in ("owner-a", "owner-b"):
            old = api.legacy.messages.gateway_input_owner_row(SessionId("meta"), owner)
            new = api.v2.messages.gateway_input_owner_row(SessionId("meta"), owner)
            assert old is not None and new is not None, owner
            [old_uid] = _rows(backup, "SELECT message_uid FROM messages WHERE id = ?", (int(old),))
            [new_uid] = _rows(layout.staged("state.db"), "SELECT legacy_uid FROM messages WHERE id = ?", (int(new),))
            assert old_uid[0] == new_uid[0], owner


def test_the_state_meta_families_land_where_sqlite_v2_reads_them(migrated):
    backup, layout = migrated
    state = layout.staged("state.db")
    meta = dict((r[0], r[1]) for r in _rows(state, "SELECT key, value FROM state_meta"))
    legacy = dict((r[0], r[1]) for r in _rows(backup, "SELECT key, value FROM state_meta"))
    for prefix in ("gateway.local_legacy.v1:", "gateway.history_control.v1.", "gateway.retired_route.v1."):
        carried = {k: v for k, v in legacy.items() if k.startswith(prefix)}
        assert {k: meta.get(k) for k in carried} == carried, prefix
    assert any(k.startswith("gateway.history_control.v1.") for k in meta)
    assert any(k.startswith("gateway.local_legacy.v1:") for k in meta)
    receipts = {r["key"]: r["kind"] for r in _rows(state, "SELECT key, kind FROM receipts")}
    assert any(k.startswith("turn_tombstone:") for k in receipts)
    assert any(k.startswith("create:") and kind == "create" for k, kind in receipts.items())
    assert meta.get("some.unknown.key") == "kept verbatim"


@pytest.fixture(scope="module")
def forked(tmp_path_factory):
    """The fixture with ``lin-branch`` forked after its first row (``_fork_after_row_id``, a legacy id) and a user
    turn after the fork."""
    root = tmp_path_factory.mktemp("forked")
    home = root / "home"
    legacy_fixture.build(home)
    with persistence_assembly.open_persistence(persistence_assembly.profile_scope(home=home), eager=True) as h:
        h.messages.append(SessionId("lin-branch"), NewMessage(role="user", content="linbranch after the fork"))
    persistence_assembly.close_all_stores()
    with closing(sqlite3.connect(home / "state.db")) as conn:
        fork = conn.execute("SELECT MIN(id) FROM messages WHERE session_id = 'lin-branch'").fetchone()[0]
        config = json.dumps({"_branched_from": "lin-root", "_fork_after_row_id": fork})
        conn.execute("UPDATE sessions SET model_config = ? WHERE id = 'lin-branch'", (config,))
        conn.commit()
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        conn.execute("PRAGMA journal_mode = DELETE")
    backup, layout = conftest.stage(home)
    return backup, layout, fork


def test_the_fork_marker_names_the_migrated_id_of_the_same_row(forked):
    backup, layout, fork = forked
    [uid] = _rows(backup, "SELECT message_uid FROM messages WHERE id = ?", (fork,))
    [new_id] = _rows(layout.staged("state.db"), "SELECT id FROM messages WHERE legacy_uid = ? AND session_id ="
                     " 'lin-branch'", (uid[0],))
    assert new_id[0] != fork, "the fixture must move the row's id for the remap to be observable"
    [prefix] = _rows(layout.staged("state.db"),
                     "SELECT p.model_config_json FROM messages m JOIN prefixes p ON p.sha256 = m.prefix_sha256"
                     " WHERE m.session_id = 'lin-branch' AND m.kind = 'prefix'")
    assert json.loads(prefix[0])["_fork_after_row_id"] == new_id[0]


def test_the_first_branch_message_reads_back_after_the_remap(forked):
    backup, layout, _fork = forked
    with ExitStack() as stack:
        api = Api(backup, layout.staged("state.db"), stack)
        entries = [{str(e.session.session_id): e.first_branch_message
                    for e in api_side.sessions.list_sessions(SessionQuery(), SessionWindow(limit=None))}
                   for api_side in (api.legacy, api.v2)]
    assert entries[0]["lin-branch"] == "linbranch after the fork"
    assert entries[1]["lin-branch"] == entries[0]["lin-branch"]


def test_a_store_holding_an_uncarried_family_is_refused_before_anything_is_written(tmp_path, monkeypatch):
    from persistence.sqlite_v2.migrate import _stage
    from persistence.sqlite_v2.migrate._fwd_families import UNSUPPORTED_KEY_FAMILIES

    monkeypatch.setitem(UNSUPPORTED_KEY_FAMILIES, "gateway.test_family.v1.", "test_family")
    home = conftest.legacy_home(tmp_path)
    with closing(sqlite3.connect(home / "state.db")) as conn:
        conn.execute("INSERT INTO state_meta(key, value) VALUES ('gateway.test_family.v1.x', '{}')")
        conn.commit()
    assert _stage.unsupported(Path(home / "state.db")) == ["test_family"]


def test_the_projections_are_built_by_p4_alone(tmp_path, monkeypatch):
    """No background job runner runs on the staged store while P4 folds and feeds (a second feeder would move the
    search cursor under P4's and stop its feed short of the head)."""
    from persistence.sqlite_v2.migrate import _stage
    from persistence.sqlite_v2.projections import runner, search_feeder

    home = conftest.legacy_home(tmp_path)
    backup = home / "backup" / "state.db"
    backup.parent.mkdir()
    backup.write_bytes((home / "state.db").read_bytes())
    layout = conftest.Layout(home)
    layout.work.mkdir(parents=True)
    _stage.create_files(layout, backup, now=conftest.NOW)
    _stage.migrate(layout, backup, now=conftest.NOW)
    seen = []
    feed = search_feeder.feed_now

    def watched(holder, *args, **kwargs):
        seen.append(runner.running(holder.db_path))
        return feed(holder, *args, **kwargs)

    monkeypatch.setattr(search_feeder, "feed_now", watched)
    _stage.project(layout, now=conftest.NOW)
    assert seen == [False]


def test_every_connection_writing_the_staged_wal_files_sets_the_writers_journal_limit(tmp_path, monkeypatch):
    """P4 and P5 open the staged files directly (WAL switch, fold stamp, optimize, checkpoint): each such connection
    sets the provider writers' journal_size_limit before it writes."""
    import sqlite3 as sqlite

    from persistence.sqlite_v2._holder import JOURNAL_SIZE_LIMIT
    from persistence.sqlite_v2.migrate import _engine, _stage

    home = conftest.legacy_home(tmp_path)
    backup = home / "backup" / "state.db"
    backup.parent.mkdir()
    backup.write_bytes((home / "state.db").read_bytes())
    layout = conftest.Layout(home)
    layout.work.mkdir(parents=True)
    _stage.create_files(layout, backup, now=conftest.NOW)
    _stage.migrate(layout, backup, now=conftest.NOW)
    traces: list[tuple[str, list[str]]] = []
    real = sqlite.connect

    def traced(database, *args, **kwargs):
        conn = real(database, *args, **kwargs)
        seen: list[str] = []
        conn.set_trace_callback(seen.append)
        traces.append((str(database), seen))
        return conn

    monkeypatch.setattr(sqlite, "connect", traced)
    _stage.project(layout, now=conftest.NOW)
    _engine._finalize(layout)
    writes = ("journal_mode = WAL", "UPDATE rollup_state", "PRAGMA optimize", "wal_checkpoint")
    direct = [(db, seen) for db, seen in traces
              if str(layout.staged_dir) in db and any(w in sql for sql in seen for w in writes)]
    assert len(direct) >= 7, [db for db, _ in traces]
    limit = f"PRAGMA journal_size_limit = {JOURNAL_SIZE_LIMIT}"

    def limited_first(seen: list[str]) -> bool:
        first_write = next(i for i, sql in enumerate(seen) if any(w in sql for w in writes))
        return any(limit in sql for sql in seen[:first_write])

    assert all(limited_first(seen) for _db, seen in direct), direct


@pytest.fixture(scope="module")
def structured(tmp_path_factory):
    """The fixture with structured (list and dict) content appended through the legacy provider, which stores it
    behind its NUL-led ``json:`` marker."""
    home = tmp_path_factory.mktemp("structured") / "home"
    legacy_fixture.build(home)
    with persistence_assembly.open_persistence(persistence_assembly.profile_scope(home=home), eager=True) as h:
        h.messages.append(SessionId("lin-root"), NewMessage(role="user", content=[{"type": "text", "text": "y"}]))
        h.messages.append(SessionId("lin-root"), NewMessage(role="assistant", content={"answer": "z"}))
    persistence_assembly.close_all_stores()
    with closing(sqlite3.connect(home / "state.db")) as conn:
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        conn.execute("PRAGMA journal_mode = DELETE")
    return conftest.stage(home)


def test_structured_content_reads_back_as_the_legacy_value(structured):
    backup, layout = structured
    with ExitStack() as stack:
        api = Api(backup, layout.staged("state.db"), stack)
        read = TranscriptRead(view=TranscriptView.ALL)
        old, new = (side.messages.read_transcript(SessionId("lin-root"), read) for side in (api.legacy, api.v2))
    assert [r.content for r in old][-2:] == [[{"type": "text", "text": "y"}], {"answer": "z"}]
    assert [r.content for r in new] == [r.content for r in old]


def test_the_recent_route_and_usage_read_back_as_the_legacy_ones(migrated):
    backup, layout = migrated
    with ExitStack() as stack:
        api = Api(backup, layout.staged("state.db"), stack)
        old, new = (side.usage.recent_route(SessionId("us")) for side in (api.legacy, api.v2))
        assert old is not None and new == old
        aux = [side.usage.auxiliary_usage_by_task(SessionId("us")) for side in (api.legacy, api.v2)]
        assert aux[0] and aux[1] == aux[0]
        totals = [side.sessions.get(SessionId("us")) for side in (api.legacy, api.v2)]
        assert (totals[1].input_tokens, totals[1].api_call_count, totals[1].estimated_cost_usd) == (
            totals[0].input_tokens, totals[0].api_call_count, totals[0].estimated_cost_usd)


def test_prune_rewrite_with_equal_api_content_migrates_without_ordinal_collision(tmp_path):
    from contextlib import closing
    import sqlite3
    from persistence.sqlite._holder import StoreHolder as LegacyHolder
    from persistence.sqlite_v2.migrate import _stage
    from persistence.sqlite_v2.migrate._layout import Layout

    home = tmp_path / "home"
    home.mkdir()
    legacy_db = home / "state.db"
    LegacyHolder(legacy_db).close()
    with closing(sqlite3.connect(str(legacy_db), isolation_level=None)) as conn:
        conn.execute("INSERT INTO sessions (id, source, started_at) VALUES ('s1', 'cli', 1000.0)")
        conn.execute(
            "INSERT INTO messages (id, session_id, role, content, api_content, timestamp, active, compacted, "
            "message_uid, display_order, display_identity) "
            "VALUES (1, 's1', 'user', 'pruned body', 'pruned body', 1001.0, 1, 0, 'u1', 1, X'01')"
        )
        conn.execute(
            "INSERT INTO messages (id, session_id, role, content, api_content, timestamp, active, compacted, "
            "message_uid, display_order, display_identity) "
            "VALUES (2, 's1', 'user', 'original body', 'original body', 1001.0, 0, 1, 'u1', 1, X'02')"
        )
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    layout = Layout(home)
    _stage.create_files(layout, legacy_db, now=2000.0)
    _stage.migrate(layout, legacy_db, now=2000.0)
    with ExitStack() as stack:
        api = Api(legacy_db, layout.staged("state.db"), stack)
        rows = api.v2.messages.read_transcript(SessionId("s1"), TranscriptRead(view=TranscriptView.ACTIVE))
    assert len(rows) == 1 and rows[0].content == "pruned body" and rows[0].api_content == "pruned body"


@pytest.mark.parametrize(("marker", "kind"), [("_branched_from", "branch"), ("_delegate_from", "delegation")])
def test_a_compressed_branch_or_worker_stays_one_conversation(tmp_path, marker, kind):
    """A compression copied the chat's marker to the next session; it names the chat's origin, not that parent."""
    home = conftest.legacy_home(tmp_path)
    config = json.dumps({marker: "cb-a"})
    with closing(sqlite3.connect(home / "state.db")) as conn:
        conn.executemany("INSERT INTO sessions(id, source, started_at, parent_session_id, model_config, ended_at,"
                         " end_reason) VALUES (?, 'cli', ?, ?, ?, ?, ?)",
                         [("cb-a", 1.0, None, None, None, None), ("cb-b", 2.0, "cb-a", config, 3.0, "compression"),
                          ("cb-c", 3.0, "cb-b", config, 4.0, "compression"), ("cb-d", 4.0, "cb-c", config, None, None)])
        conn.executemany("INSERT INTO messages(session_id, role, content, timestamp) VALUES (?, 'user', ?, ?)",
                         [(sid, f"question in {sid}", at) for sid, at in (("cb-b", 2.0), ("cb-c", 3.0), ("cb-d", 4.0))])
        conn.commit()
    backup, layout = conftest.stage(home)
    links = _rows(layout.staged("state.db"), "SELECT session_id, kind, from_session_id FROM links"
                                             " WHERE session_id LIKE 'cb-%' ORDER BY 1")
    assert [tuple(row) for row in links] == [("cb-b", kind, "cb-a"), ("cb-c", "continuation", "cb-b"),
                                             ("cb-d", "continuation", "cb-c")]
    with ExitStack() as stack:
        api = Api(backup, layout.staged("state.db"), stack)
        whole = TranscriptRead(view=TranscriptView.DISPLAY, include_lineage=True)
        old, new = ([row.content for row in side.messages.read_transcript(SessionId("cb-d"), whole)]
                    for side in (api.legacy, api.v2))
    assert new == old == ["question in cb-b", "question in cb-c", "question in cb-d"]
