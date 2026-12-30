"""The usage anchor and context route on the session's runtime row (spec 036 P2 row C2, task p3-anchor).

``_usage_anchor`` and ``_context_route`` live in ``session_runtime.sidecars_json`` instead of the prefix config: a
provider response writes no ``prefixes`` row and no prefix entry, and every reader of a session's config sees the same
dict as before (the in-memory reference backend is the yardstick). A prefix that still holds the keys (a migrated
store, or a config passed at create) reads as before and loses them only when a write needs it. Admin salvage and the
profile move carry the stored set.
"""

from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any, Callable

import pytest

from persistence import SessionId
from persistence.conversation.messages import NewMessage
from persistence.conversation.sessions import NewSession, ReplaceSessionConfig
from persistence.sqlite_v2.admin import V2StoreAdmin
from persistence.sqlite_v2.admin.profile_repair import V2ProfileRepairAdmin
from tests.contracts._reference import open_reference_backend
from tests.contracts._scopes import profile_scope
from tests.persistence_sqlite_v2.test_stmt_budgets import _traced_connections, measuring, store

ANCHOR, ROUTE = "_usage_anchor", "_context_route"
KEYS = (ANCHOR, ROUTE, "yolo_mode", "provider", "_worktrees")


def _anchor(n: int) -> dict[str, Any]:
    return {"prompt_tokens": 1000 + n, "fingerprints": [f"f{n}", f"g{n}"], "messages": n}


def _route(n: int, *, window: bool = True) -> dict[str, Any]:
    route = {"model": f"m{n}", "provider": "p", "base_url": "https://example.invalid/v1"}
    return {**route, "context_length": 128_000} if window else route


def _response(sessions: Any, sid: SessionId, n: int, **route: Any) -> None:
    """What ``persist_usage_anchor`` writes beside one provider reading."""
    sessions.patch_model_config(sid, {ANCHOR: _anchor(n), ROUTE: _route(n, **route)})


def _db(handle: Any) -> Path:
    return Path(handle.holder().db_path)


def _raw(db: Path, sql: str, params: Any = ()) -> list[tuple]:
    with closing(sqlite3.connect(f"file:{db}?mode=ro", uri=True)) as conn:
        return conn.execute(sql, params).fetchall()


def _prefix_rows(db: Path) -> tuple[int, int]:
    """``(prefixes rows, prefix entries)`` of the store."""
    return (_raw(db, "SELECT COUNT(*) FROM prefixes")[0][0],
            _raw(db, "SELECT COUNT(*) FROM messages WHERE kind = 'prefix'")[0][0])


def _reads(handle: Any, sid: SessionId) -> dict[str, Any]:
    """Every config reader of the contract, as plain values."""
    s = handle.sessions
    record = s.get(sid)
    out: dict[str, Any] = {"config": dict(record.model_config) if record is not None else None}
    for key in KEYS:
        out[f"value:{key}"] = s.get_model_config_value(sid, key, "absent")
        out[f"ids:{key}"] = [str(i) for i in s.session_ids_with_model_config_key(key)]
        out[f"recent:{key}"] = [str(i) for i in s.recent_model_config_key_ids(key, 10)]
    return out


_STEPS: list[tuple[str, Callable[[Any, SessionId], None]]] = [
    ("response 1", lambda s, sid: _response(s, sid, 1)),
    ("response 2", lambda s, sid: _response(s, sid, 2)),
    ("response without a window", lambda s, sid: _response(s, sid, 3, window=False)),
    ("yolo", lambda s, sid: s.set_yolo(sid, True)),
    ("response 4", lambda s, sid: _response(s, sid, 4)),
    ("a non-sidecar patch", lambda s, sid: s.patch_model_config(sid, {"provider": "q", "_worktrees": ["w"]})),
    ("clear the anchor", lambda s, sid: s.patch_model_config(sid, {ANCHOR: None})),
    ("response 5 at the tip", lambda s, sid: s.patch_model_config_at_tip(sid, {ANCHOR: _anchor(5), ROUTE: _route(5)})),
    ("update_model", lambda s, sid: s.update_model(sid, "m-next", "p2", base_url="https://other.invalid")),
    ("replace with sidecars", lambda s, sid: s.replace_session_config(
        sid, ReplaceSessionConfig({"provider": "r", ANCHOR: _anchor(6)}))),
    ("response 7", lambda s, sid: _response(s, sid, 7)),
    ("replace without sidecars", lambda s, sid: s.replace_session_config(sid, ReplaceSessionConfig({"provider": "z"}))),
    ("response 8", lambda s, sid: _response(s, sid, 8)),
    ("clear both", lambda s, sid: s.patch_model_config(sid, {ANCHOR: None, ROUTE: None})),
]


def test_every_config_reader_returns_the_reference_dict_with_and_without_sidecars(store: Any):
    """Each step on sqlite-v2 and on the reference backend, then every reader of the config compared, for a session
    taking sidecar writes and for one that never does."""
    with open_reference_backend() as backend:
        ref: Any = backend.open(profile_scope("ref"))
        for handle in (store, ref):
            handle.sessions.create(NewSession(SessionId("anchored"), "cli", model="m0", model_config={"provider": "p"}))
            handle.sessions.create(NewSession(SessionId("plain"), "cli", model="m0", model_config={"provider": "p"}))
            handle.sessions.create(NewSession(SessionId("bare"), "cli", model="m0"))
        assert _reads(store, SessionId("anchored")) == _reads(ref, SessionId("anchored"))
        for label, step in _STEPS:
            for handle in (store, ref):
                step(handle.sessions, SessionId("anchored"))
                step(handle.sessions, SessionId("bare"))
                handle.sessions.set_yolo(SessionId("plain"), label.startswith("response"))
            for sid in ("anchored", "plain", "bare"):
                assert _reads(store, SessionId(sid)) == _reads(ref, SessionId(sid)), (label, sid)


def test_a_provider_response_writes_no_prefix_row_and_no_prefix_entry(store: Any):
    sid = SessionId("resp")
    store.sessions.create(NewSession(sid, "cli", model="m0", model_config={"provider": "p"}))
    _response(store.sessions, sid, 0)
    db = _db(store)
    before = _prefix_rows(db)
    for n in range(1, 6):
        with measuring(store) as window:
            _response(store.sessions, sid, n)
        assert window.count == 2, window.listing()               # the row read and the sidecar upsert
    assert _prefix_rows(db) == before
    assert store.sessions.get_model_config_value(sid, ANCHOR) == _anchor(5)
    assert store.sessions.get(sid).model_config == {"provider": "p", ANCHOR: _anchor(5), ROUTE: _route(5)}
    stored = _raw(db, "SELECT model_config_json FROM prefixes")
    assert all(ANCHOR not in (text or "") and ROUTE not in (text or "") for (text,) in stored)


def test_an_unchanged_reading_writes_nothing(store: Any):
    sid = SessionId("same")
    store.sessions.create(NewSession(sid, "cli", model="m0"))
    _response(store.sessions, sid, 1)
    with measuring(store) as window:
        _response(store.sessions, sid, 1)
    assert window.count == 1, window.listing()                   # the row read alone


def test_a_session_that_never_held_a_sidecar_key_reads_and_writes_its_text_as_before(store: Any):
    sid = SessionId("text")
    store.sessions.create(NewSession(sid, "cli", model="m0", model_config={"b": 1, "a": 2}))
    store.sessions.set_yolo(sid, True)
    assert store.sessions.get(sid).model_config_json == '{"b": 1, "a": 2, "yolo_mode": true}'
    assert _raw(_db(store), "SELECT COUNT(*) FROM session_runtime WHERE sidecars_json IS NOT NULL") == [(0,)]


def test_a_prefix_that_still_holds_the_keys_reads_them_and_is_stripped_only_when_a_write_needs_it(store: Any):
    """A config passed at create keeps the keys in the prefix, as a migrated store's prefixes do."""
    sid = SessionId("migrated")
    old = {"provider": "p", ANCHOR: _anchor(0), ROUTE: _route(0)}
    store.sessions.create(NewSession(sid, "cli", model="m0", model_config=old))
    db = _db(store)
    text = _raw(db, "SELECT model_config_json FROM prefixes")[0][0]
    assert store.sessions.get(sid).model_config_json == text                # read verbatim
    assert store.sessions.get_model_config_value(sid, ROUTE) == _route(0)
    before = _prefix_rows(db)
    _response(store.sessions, sid, 1)                                        # shadows the prefix copy: no prefix row
    assert _prefix_rows(db) == before
    assert store.sessions.get(sid).model_config == {"provider": "p", ANCHOR: _anchor(1), ROUTE: _route(1)}
    assert store.sessions.get(sid).model_config_json.index(ANCHOR) < store.sessions.get(sid).model_config_json.index(ROUTE)
    store.sessions.patch_model_config(sid, {ANCHOR: None})                   # a clear the prefix still holds: stripped
    assert _prefix_rows(db) == (before[0] + 1, before[1] + 1)
    latest = _raw(db, "SELECT x.model_config_json FROM messages m JOIN prefixes x ON x.sha256 = m.prefix_sha256 "
                      "WHERE m.session_id = ? AND m.kind = 'prefix' ORDER BY m.seq DESC LIMIT 1", (sid,))[0][0]
    assert ANCHOR not in latest and ROUTE not in latest
    assert store.sessions.get(sid).model_config == {"provider": "p", ROUTE: _route(1)}   # the route carried
    assert store.sessions.get_model_config_value(sid, ANCHOR) is None


def test_an_unrelated_config_write_over_a_prefix_holding_the_keys_carries_them(store: Any):
    sid = SessionId("carry")
    store.sessions.create(NewSession(sid, "cli", model="m0", model_config={ANCHOR: _anchor(0), ROUTE: _route(0)}))
    store.sessions.set_yolo(sid, True)
    assert store.sessions.get(sid).model_config == {ANCHOR: _anchor(0), ROUTE: _route(0), "yolo_mode": True}
    assert store.sessions.get_model_config_value(sid, ANCHOR) == _anchor(0)


def test_a_clear_and_a_replace_behave_as_today(store: Any):
    sid = SessionId("cr")
    store.sessions.create(NewSession(sid, "cli", model="m0", model_config={"provider": "p"}))
    _response(store.sessions, sid, 1)
    store.sessions.patch_model_config(sid, {ANCHOR: None})
    assert store.sessions.get(sid).model_config == {"provider": "p", ROUTE: _route(1)}
    store.sessions.replace_session_config(sid, ReplaceSessionConfig({"x": 1, ANCHOR: _anchor(9)}, model="m9"))
    record = store.sessions.get(sid)
    assert record.model_config == {"x": 1, ANCHOR: _anchor(9)} and record.model == "m9"
    store.sessions.replace_session_config(sid, ReplaceSessionConfig({"x": 2}))
    assert store.sessions.get(sid).model_config == {"x": 2}
    assert store.sessions.get_model_config_value(sid, ANCHOR) is None
    assert _raw(_db(store), "SELECT sidecars_json FROM session_runtime WHERE session_id = ?", (sid,)) == [(None,)]


def test_a_compaction_patch_naming_a_sidecar_key_lands_on_the_runtime_row(store: Any):
    sid = SessionId("cmp")
    store.sessions.create(NewSession(sid, "cli", model="m0", model_config={"provider": "p"}))
    store.messages.append_batch(sid, [NewMessage("user", "a"), NewMessage("assistant", "b")])
    _response(store.sessions, sid, 1)
    store.messages.compact(sid, [NewMessage("user", "summary")],
                           model_config_patch={ANCHOR: None, "_proactive_prune_cold_credit": 3})
    assert store.sessions.get(sid).model_config == {"provider": "p", ROUTE: _route(1),
                                                    "_proactive_prune_cold_credit": 3}
    store.messages.compact(sid, [NewMessage("user", "summary 2")], model_config_patch={ANCHOR: _anchor(2)})
    assert store.sessions.get_model_config_value(sid, ANCHOR) == _anchor(2)


def test_admin_salvage_carries_the_sidecars(store: Any, tmp_path: Path):
    sid = SessionId("salvaged")
    store.sessions.create(NewSession(sid, "cli", model="m0", model_config={"provider": "p"}))
    _response(store.sessions, sid, 1)
    db = _db(store)
    out = tmp_path / "out" / "state.db"
    out.parent.mkdir()
    V2StoreAdmin(db).recover_transcripts(db, out)
    stored = _raw(out, "SELECT sidecars_json FROM session_runtime WHERE session_id = ?", (sid,))
    assert stored == _raw(db, "SELECT sidecars_json FROM session_runtime WHERE session_id = ?", (sid,))
    assert stored[0][0] is not None
    assert _raw(out, "SELECT COUNT(*) FROM session_runtime WHERE sidecars_json IS NULL") == [(0,)]


def test_profile_move_carries_the_sidecars(store: Any, tmp_path: Path):
    sid = SessionId("moved")
    store.sessions.create(NewSession(sid, "cli", model="m0", model_config={"provider": "p"}))
    store.messages.append_batch(sid, [NewMessage("user", "a")])
    _response(store.sessions, sid, 1)
    db = _db(store)
    payload = V2ProfileRepairAdmin(db).export_session_for_move(str(sid))
    assert payload is not None
    target = tmp_path / "target" / "state.db"
    target.parent.mkdir()
    from persistence.sqlite_v2._holder import StoreHolder
    StoreHolder(target).close()
    assert V2ProfileRepairAdmin(target, read_only=False).import_moved_session(payload, profile_name="work") == "imported"
    moved = _raw(target, "SELECT sidecars_json FROM session_runtime WHERE session_id = ?", (sid,))
    assert moved == _raw(db, "SELECT sidecars_json FROM session_runtime WHERE session_id = ?", (sid,))
    assert moved[0][0] is not None
    legacy_payload = {**payload, "tables": {k: v for k, v in payload["tables"].items() if k != "session_runtime"}}
    other = tmp_path / "other" / "state.db"
    other.parent.mkdir()
    StoreHolder(other).close()
    assert V2ProfileRepairAdmin(other, read_only=False).import_moved_session(legacy_payload, profile_name="work") == "imported"
    assert _raw(other, "SELECT COUNT(*) FROM session_runtime") == [(0,)]


@pytest.mark.parametrize("key", [ANCHOR, ROUTE])
def test_the_key_scans_answer_from_the_runtime_row(store: Any, key: str):
    s = store.sessions
    for sid in ("k1", "k2", "k3"):
        s.create(NewSession(SessionId(sid), "cli", model="m0"))
    _response(s, SessionId("k1"), 1)
    _response(s, SessionId("k3"), 3)
    s.patch_model_config(SessionId("k3"), {key: None})
    assert [str(i) for i in s.session_ids_with_model_config_key(key)] == ["k1"]
    assert [str(i) for i in s.recent_model_config_key_ids(key, 5)] == ["k1"]


def test_a_compaction_patch_naming_a_sidecar_key_adds_one_statement(store: Any):
    """The runtime set rides the prefix read the patch already runs: only the upsert is added."""
    counts = {}
    for label, patch in (("prune key", {"_proactive_prune_cold_credit": 1}),
                         ("sidecar key", {"_proactive_prune_cold_credit": 1, ANCHOR: _anchor(1)})):
        sid = SessionId(f"budget-{label.split()[0]}")
        store.sessions.create(NewSession(sid, "cli", model="m0", model_config={"provider": "p"}))
        store.messages.append_batch(sid, [NewMessage("user", "a"), NewMessage("assistant", "b")])
        _response(store.sessions, sid, 0)
        with measuring(store) as window:
            store.messages.compact(sid, [NewMessage("user", "summary")], model_config_patch=patch)
        counts[label] = window.count
    assert counts["sidecar key"] == counts["prune key"] + 1, counts


def test_a_sidecar_key_replaced_with_null_reads_as_null_in_every_reader(store: Any):
    """A JSON null in the stored set shadows a prefix copy of the key in every reader, the key scans included."""
    with open_reference_backend() as backend:
        ref: Any = backend.open(profile_scope("ref"))
        old = {"provider": "p", ANCHOR: _anchor(0), ROUTE: _route(0)}
        for handle in (store, ref):
            handle.sessions.create(NewSession(SessionId("nulled"), "cli", model="m0", model_config=old))
            handle.sessions.replace_session_config(
                SessionId("nulled"), ReplaceSessionConfig({"provider": "p", ANCHOR: None, ROUTE: _route(1)}))
        assert _reads(store, SessionId("nulled")) == _reads(ref, SessionId("nulled"))
        assert store.sessions.recent_model_config_key_ids(ANCHOR, 10) == ()


def test_a_non_object_prefix_config_is_replaced_by_the_first_sidecar_write_as_today(store: Any):
    """A prefix config that is JSON but not an object reads as {}; today's first patch over it replaced it, so after
    the keys are cleared again the config reads "{}" , never the old text."""
    sid, sha = SessionId("odd"), "0d" * 32
    store.sessions.create(NewSession(sid, "cli", model="m0", model_config={"provider": "p"}))
    store.holder().write(lambda conn: (
        conn.execute("INSERT INTO prefixes(sha256, model, model_config_json, created_at) VALUES (?, 'm0', '[1]', 0)", (sha,)),
        conn.execute("INSERT INTO messages(session_id, seq, kind, created_at, prefix_sha256, prefix_cause) "
                     "SELECT 'odd', COALESCE(MAX(seq), 0) + 1, 'prefix', 0, ?1, 'config' FROM messages "
                     "WHERE session_id = 'odd'", (sha,))))
    assert store.sessions.get(sid).model_config == {}
    _response(store.sessions, sid, 1)
    assert store.sessions.get(sid).model_config == {ANCHOR: _anchor(1), ROUTE: _route(1)}
    store.sessions.patch_model_config(sid, {ANCHOR: None, ROUTE: None})
    record = store.sessions.get(sid)
    assert record.model_config == {} and record.model_config_json == "{}"


def test_a_compaction_patch_on_a_session_without_a_prefix_entry_keeps_the_stored_set(store: Any):
    sid = SessionId("bare-cmp")
    store.sessions.create(NewSession(sid, "cli"))
    store.messages.append_batch(sid, [NewMessage("user", "a"), NewMessage("assistant", "b")])
    _response(store.sessions, sid, 1)
    assert _raw(_db(store), "SELECT COUNT(*) FROM messages WHERE session_id = ? AND kind = 'prefix'", (sid,)) == [(0,)]
    store.messages.compact(sid, [NewMessage("user", "summary")], model_config_patch={ANCHOR: _anchor(2)})
    assert store.sessions.get(sid).model_config == {ANCHOR: _anchor(2), ROUTE: _route(1)}


def test_a_compaction_patch_keeps_a_stored_null_of_another_sidecar_key(store: Any):
    """A JSON null the runtime set holds (a replace that set the key to null) stays through a compaction or prune patch
    of the other key, shadowing a prefix copy, as the reference backend keeps it."""
    with open_reference_backend() as backend:
        ref: Any = backend.open(profile_scope("ref"))
        for handle in (store, ref):
            for sid, config in (("held", {"provider": "p", ANCHOR: _anchor(0), ROUTE: _route(0)}),
                                ("clean", {"provider": "p"})):
                handle.sessions.create(NewSession(SessionId(sid), "cli", model="m0", model_config=config))
                handle.messages.append_batch(SessionId(sid), [NewMessage("user", "a"), NewMessage("assistant", "b")])
                handle.sessions.replace_session_config(
                    SessionId(sid), ReplaceSessionConfig({"provider": "p", ANCHOR: None, ROUTE: _route(1)}))
                handle.messages.compact(SessionId(sid), [NewMessage("user", "summary")],
                                        model_config_patch={ROUTE: _route(2)})
                handle.messages.rewrite_pruned_rows(SessionId(sid), [], model_config_patch={ROUTE: _route(3)})
        for sid in ("held", "clean"):
            assert _reads(store, SessionId(sid)) == _reads(ref, SessionId(sid)), sid

def test_salvage_of_a_source_without_a_readable_runtime_table_loses_only_the_sidecars(store: Any, tmp_path: Path):
    sid = SessionId("no-runtime")
    store.sessions.create(NewSession(sid, "cli", model="m0", model_config={"provider": "p"}))
    _response(store.sessions, sid, 1)
    store.holder().write(lambda conn: conn.execute("DROP TABLE session_runtime"))
    out = tmp_path / "out" / "state.db"
    out.parent.mkdir()
    V2StoreAdmin(_db(store)).recover_transcripts(_db(store), out)
    assert _raw(out, "SELECT COUNT(*) FROM session_runtime") == [(0,)]
    assert _raw(out, "SELECT COUNT(*) FROM sessions WHERE id = ?", (sid,)) == [(1,)]


def test_a_sidecar_or_prefix_value_changing_only_its_json_type_is_written(store: Any):
    """``true`` and ``1`` are equal in Python and different JSON: each change reaches the store (review R1 F1)."""
    sid = SessionId("typed")
    store.sessions.create(NewSession(sid, "cli", model="m0", model_config={"flag": True}))
    store.sessions.patch_model_config(sid, {ANCHOR: True, ROUTE: [1, True]})
    store.sessions.patch_model_config(sid, {ANCHOR: 1, ROUTE: [1, 1]})
    store.sessions.patch_model_config(sid, {"flag": 1})
    record = store.sessions.get(sid)
    assert record.model_config_json is not None
    assert '"_usage_anchor": 1' in record.model_config_json and '"_context_route": [1, 1]' in record.model_config_json
    assert '"flag": 1' in record.model_config_json
    assert store.sessions.get_model_config_value(sid, ANCHOR) is not True


def test_an_emptied_config_stays_empty_for_a_later_create_as_today(store: Any):
    """A session created without a config whose sidecar keys are cleared again reads "{}", so a later create of the
    same id keeps it empty rather than filling a never-set config (review R1 F2)."""
    with open_reference_backend() as backend:
        ref: Any = backend.open(profile_scope("ref"))
        for handle in (store, ref):
            handle.sessions.create(NewSession(SessionId("emptied"), "cli", model="m0"))
            _response(handle.sessions, SessionId("emptied"), 1)
            handle.sessions.patch_model_config(SessionId("emptied"), {ANCHOR: None, ROUTE: None})
            handle.sessions.create(NewSession(SessionId("emptied"), "cli", model="m0", model_config={"provider": "q"}))
        assert _reads(store, SessionId("emptied")) == _reads(ref, SessionId("emptied"))
    assert store.sessions.get(SessionId("emptied")).model_config_json == "{}"


def test_a_response_over_a_non_object_prefix_config_writes_no_prefix_row(store: Any):
    """The first reading over a prefix whose config is JSON but not an object writes the runtime row only; a later
    clear writes today's "{}" (review R1 F4)."""
    sid, sha = SessionId("odd2"), "0e" * 32
    store.sessions.create(NewSession(sid, "cli", model="m0", model_config={"provider": "p"}))
    store.holder().write(lambda conn: (
        conn.execute("INSERT INTO prefixes(sha256, model, model_config_json, created_at) VALUES (?, 'm0', '[1]', 0)", (sha,)),
        conn.execute("INSERT INTO messages(session_id, seq, kind, created_at, prefix_sha256, prefix_cause) "
                     "SELECT 'odd2', COALESCE(MAX(seq), 0) + 1, 'prefix', 0, ?1, 'config' FROM messages "
                     "WHERE session_id = 'odd2'", (sha,))))
    db = _db(store)
    before = _prefix_rows(db)
    for n in (1, 2):
        _response(store.sessions, sid, n)
    assert _prefix_rows(db) == before
    store.sessions.patch_model_config(sid, {ANCHOR: None, ROUTE: None})
    assert store.sessions.get(sid).model_config_json == "{}"


def test_a_compaction_patch_on_a_session_without_a_prefix_entry_adds_one_statement(store: Any):
    """The runtime set rides messages.rewrite.prefix even where the session has no prefix entry (review R1 F5)."""
    counts = {}
    for label, patch in (("prune", {"_proactive_prune_cold_credit": 1}),
                         ("sidecar", {"_proactive_prune_cold_credit": 1, ANCHOR: _anchor(1)})):
        sid = SessionId(f"bare-budget-{label}")
        store.sessions.create(NewSession(sid, "cli"))
        store.messages.append_batch(sid, [NewMessage("user", "a"), NewMessage("assistant", "b")])
        _response(store.sessions, sid, 0)
        with measuring(store) as window:
            store.messages.compact(sid, [NewMessage("user", "summary")], model_config_patch=patch)
        counts[label] = window.count
    assert counts["sidecar"] == counts["prune"] + 1, counts


def test_the_overlay_reads_only_the_relocated_keys(store: Any):
    """A runtime set holding any other key (nothing writes one) never reaches the config (review R1 F3)."""
    sid = SessionId("foreign")
    store.sessions.create(NewSession(sid, "cli", model="m0", model_config={"provider": "p"}))
    store.holder().write(lambda conn: conn.execute(
        "INSERT INTO session_runtime(session_id, sidecars_json, updated_at) VALUES (?, ?, 0)",
        (sid, '{"provider": "q", "_usage_anchor": 7}')))
    assert store.sessions.get(sid).model_config == {"provider": "p", ANCHOR: 7}
    assert store.sessions.get_model_config_value(sid, "provider") == "p"
