"""The sqlite-v2 routing repository: the routing index and its fences, routing peers, orphan repair, never-active
pruning and the Telegram DM topic tables, with their statement budgets (G1). Sessions are created through the sessions
repository; retirements and creation receipts are seeded as raw rows (their writers are other tasks'). The plan gate
(G2) covers every statement the module declares.
"""

from __future__ import annotations

import json
import time
from itertools import pairwise
from typing import Any

import pytest

from persistence import Conflict, PermanentStoreError, SessionId, SessionRowMissing
from persistence.conversation.messages import NewMessage
from persistence.conversation.sessions import DeleteManyOutcome, NewSession, SessionLineageKind
from persistence.conversation.usage import TokenCounts, UsageDelta
from persistence.gateway.routing import (
    END_REASON_SUPERSEDED_BY_REPAIR, TOPIC_SCHEMA_META_KEY, NeverActivePrune, RoutingRepository, TopicAlreadyLinked,
)
from persistence.sqlite_v2.gateway import routing as routing_module
from tests.contracts._waiting import wait_past
from tests.persistence_sqlite_v2.test_stmt_budgets import (
    _traced_connections, assert_independent_of_n, assert_within, measuring, store, write_targets,
)
from persistence.sqlite_v2.ddl.state import RECEIPT_TYPED, receipt_typed, receipt_typed_text

# The typed receipt columns a raw-SQL seed fills from its body (P2 A2).
TYPED = ", ".join(RECEIPT_TYPED)
TYPED_SLOTS = ", ".join("?" * len(RECEIPT_TYPED))
TYPED_SET = ", ".join(f"{c} = ?" for c in RECEIPT_TYPED)

__all__ = ["_traced_connections", "store"]

HORIZON_S = 7 * 86400
SRC = "telegram"


def entry(session_id: Any, **extra: Any) -> str:
    return json.dumps({"session_id": session_id, **extra})


def create(store: Any, sid: str, source: str = SRC, **kwargs: Any) -> SessionId:
    return store.sessions.create(NewSession(SessionId(sid), source, **kwargs))


def keyed(store: Any, sid: str, key: str, **kwargs: Any) -> SessionId:
    created = create(store, sid, session_key=key, **kwargs)
    wait_past(time.time())
    return created


def raw(store: Any, sql: str, params: tuple = ()) -> list[tuple]:
    return store.holder().write(lambda conn: conn.execute(sql, params).fetchall())


def retire(store: Any, sid: str) -> None:
    raw(store, "INSERT INTO receipts(key, kind, session_id, created_at) VALUES (?, 'retired_session', ?, ?)",
        (f"retired_session:{sid}", sid, time.time()))


def route_rows(store: Any) -> dict[tuple[str, str], tuple]:
    return {(scope, key): (text, ref, at, rowid) for scope, key, text, ref, at, rowid in raw(
        store, "SELECT route_scope, session_key, entry_text, session_ref, updated_at, rowid FROM routes")}


def writes(window: Any) -> list[str]:
    return [sql for sql, _many in window.statements if write_targets(sql)]


def test_the_module_is_implemented_and_satisfies_the_protocol(store: Any):
    assert not getattr(routing_module, "__stub__", False)
    assert isinstance(store.routing, RoutingRepository)


# ── routing index ─────────────────────────────────────────────────────────────


def test_upsert_keeps_the_text_names_its_session_and_partitions_by_scope(store: Any):
    odd = '{"session_id":"s1",  "z": 1}'
    store.routing.upsert_routing_entry("k1", odd)
    store.routing.upsert_routing_entry("k1", entry("s-other"), routing_scope="/srv/b")
    store.routing.upsert_routing_entry("k2", "[1,2]")
    store.routing.upsert_routing_entry("k3", entry(5))
    store.routing.upsert_routing_entry("", entry("x"))
    store.routing.upsert_routing_entry("k4", "")
    assert store.routing.load_routing_entries() == {"k1": odd, "k2": "[1,2]", "k3": entry(5)}
    assert store.routing.load_routing_entries(routing_scope="/srv/b") == {"k1": entry("s-other")}
    rows = route_rows(store)
    # Only a text session id is a reference: an array or a number names no session.
    assert {key: ref for (scope, key), (_t, ref, _a, _r) in rows.items() if scope == ""} == \
        {"k1": "s1", "k2": None, "k3": None}
    store.routing.upsert_routing_entry("k1", entry("s1b"))
    assert route_rows(store)[("", "k1")][1] == "s1b"
    assert store.routing.routing_entry_for_session("s1") is None
    assert store.routing.routing_entry_for_session("s1b") == {"session_id": "s1b"}
    assert store.routing.routing_entry_for_session("5") is None


def test_malformed_entry_text_raises_and_writes_nothing(store: Any):
    store.routing.upsert_routing_entry("keep", entry("s"), routing_scope="r")
    with pytest.raises(PermanentStoreError, match="malformed JSON"):
        store.routing.upsert_routing_entry("agent:work:x", "not json")
    with pytest.raises(PermanentStoreError, match="malformed JSON"):
        store.routing.replace_routing_entries({"a": "x{", "b": entry("s")}, routing_scope="r")
    with pytest.raises(PermanentStoreError, match="malformed JSON"):
        store.routing.route_retired("k", "nope")
    assert store.routing.load_routing_entries(routing_scope="r") == {"keep": entry("s")}


def test_replace_writes_only_the_difference(store: Any, monkeypatch: pytest.MonkeyPatch):
    store.routing.replace_routing_entries({"a": entry("sa"), "b": entry("sb"), "c": entry("sc")}, routing_scope="r")
    store.routing.upsert_routing_entry("q", entry("sq"), routing_scope="other")
    before = route_rows(store)
    later = time.time() + 1000
    monkeypatch.setattr(time, "time", lambda: later)
    # An identical save touches no row: every stamp and rowid stays.
    with measuring(store) as window:
        assert store.routing.replace_routing_entries(
            {"a": entry("sa"), "b": entry("sb"), "c": entry("sc")}, routing_scope="r") == set()
    assert route_rows(store) == before
    assert_within(window, 3, "an identical whole-index save")
    total = raw(store, "SELECT total_changes()")
    store.routing.replace_routing_entries({"a": entry("sa"), "b": entry("sb"), "c": entry("sc")}, routing_scope="r")
    assert raw(store, "SELECT total_changes()") == total
    # A mixed save: the changed key is rewritten, the absent key goes, the new key lands, the unchanged keys stay as
    # they were, and the other scope is untouched.
    store.routing.replace_routing_entries({"a": entry("sa"), "b": entry("sb2"), "d": entry("sd")}, routing_scope="r")
    after = route_rows(store)
    assert after[("r", "a")] == before[("r", "a")]
    assert after[("r", "b")][:3] == (entry("sb2"), "sb2", later)
    assert ("r", "c") not in after and after[("r", "d")][:3] == (entry("sd"), "sd", later)
    assert after[("other", "q")] == before[("other", "q")]
    assert store.routing.replace_routing_entries({"": entry("x"), "e": "", "k": entry("s")}, routing_scope="z") == set()
    assert store.routing.load_routing_entries(routing_scope="z") == {"k": entry("s")}


def test_replace_statement_count_is_independent_of_the_route_count(store: Any):
    small = {f"k{i}": entry(f"s{i}") for i in range(3)}
    large = {f"k{i}": entry(f"s{i}") for i in range(300)}
    with measuring(store) as few:
        store.routing.replace_routing_entries(small, routing_scope="a")
    with measuring(store) as many:
        store.routing.replace_routing_entries(large, routing_scope="b")
    assert_independent_of_n(few, many, "replace_routing_entries")
    assert_within(many, 3, "a one-batch whole-index save")


def test_upsert_is_one_statement(store: Any):
    # Ruling (V) of 2026-12-15 approved G9's read-first skip: a changed entry is the reader's probe plus the upsert (2
    # statements); an unchanged one is the probe alone and takes no writer.
    store.routing.upsert_routing_entry("agent:main:telegram:dm:1", entry("s"))
    with measuring(store) as window:
        store.routing.upsert_routing_entry("agent:main:telegram:dm:1", entry("s", turn_active=True))
    assert_within(window, 2, "a changed routing upsert (ruling V: probe + upsert)")
    with measuring(store) as same:
        store.routing.upsert_routing_entry("agent:main:telegram:dm:1", entry("s", turn_active=True))
    assert_within(same, 1, "an unchanged routing upsert (ruling V: the probe alone)")


# ── route fences and retirement ───────────────────────────────────────────────


def test_fences_drop_routes_by_namespace_and_judge_saves(store: Any):
    create(store, "live")
    store.routing.upsert_routing_entry("agent:main:telegram:dm:1", entry("gone"))
    store.routing.upsert_routing_entry("agent:work:telegram:dm:1", entry("gone"), routing_scope="other")
    store.routing.upsert_routing_entry("agent:main:telegram:dm:2", entry("live"))
    store.routing.upsert_routing_entry("agent:work:telegram:dm:2", entry("live"))
    store.routing.upsert_routing_entry("plain-key", entry("live"))
    store.routing.fence_retired_routes(["gone", "live", ""], namespace="work", expiring=["live"])
    assert store.routing.load_routing_entries() == {"agent:main:telegram:dm:2": entry("live"),
                                                    "plain-key": entry("live")}
    assert store.routing.load_routing_entries(routing_scope="other") == {}
    assert set(json.loads(store.state_meta.get("gateway.retired_route.v1.work:gone"))) == {"retired_at"}
    assert set(json.loads(store.state_meta.get("gateway.retired_route.v1.main:gone"))) == {"retired_at"}
    assert json.loads(store.state_meta.get("gateway.retired_route.v1.work:live"))["expires"] is True
    assert store.state_meta.get("gateway.retired_route.v1.main:live") is None
    cases = {("agent:main:x:y", "gone"): True, ("agent:work:x:y", "gone"): True, ("agent:main:x:y", "live"): False,
             ("agent:work:x:y", "live"): True, ("agent:other:x:y", "gone"): False}
    for (key, sid), retired in cases.items():
        assert store.routing.route_retired(key, entry(sid)) is retired, (key, sid)
    store.routing.upsert_routing_entry("agent:work:a:b", entry("gone"))
    skipped = store.routing.replace_routing_entries(
        {"agent:work:a:b": entry("gone"), "agent:main:a:b": entry("live"), "plain": "[1]"}, routing_scope="z")
    assert skipped == {"agent:work:a:b"}
    assert store.routing.load_routing_entries(routing_scope="z") == {"agent:main:a:b": entry("live"), "plain": "[1]"}


def test_a_main_fence_never_covers_a_session_this_store_holds(store: Any):
    store.routing.fence_retired_routes(["later"], namespace="work")
    assert store.routing.route_retired("agent:main:x", entry("later")) is True
    create(store, "later")
    assert store.routing.route_retired("agent:main:x", entry("later")) is False
    assert store.routing.route_retired("agent:work:x", entry("later")) is True


def test_a_sweep_fence_ages_out_and_never_shortens_a_permanent_one(store: Any, monkeypatch: pytest.MonkeyPatch):
    store.routing.fence_retired_routes(["swept"], namespace="work", expiring=["swept"])
    store.routing.fence_retired_routes(["deleted"], namespace="work")
    store.routing.fence_retired_routes(["deleted"], namespace="work", expiring=["deleted"])
    later = time.time() + HORIZON_S + 60
    monkeypatch.setattr(time, "time", lambda: later)
    assert store.routing.route_retired("agent:work:a:b", entry("swept")) is False
    assert store.routing.route_retired("agent:work:a:b", entry("deleted")) is True
    store.routing.fence_retired_routes(["", None], namespace="work")
    assert store.state_meta.get("gateway.retired_route.v1.work:swept") is not None
    store.routing.fence_retired_routes(["other"], namespace="work")
    assert store.state_meta.get("gateway.retired_route.v1.work:swept") is None
    assert store.state_meta.get("gateway.retired_route.v1.main:swept") is None
    assert store.state_meta.get("gateway.retired_route.v1.work:deleted") is not None


def test_a_malformed_stored_fence_still_fences(store: Any):
    store.state_meta.set("gateway.retired_route.v1.work:odd", "not json")
    assert store.routing.route_retired("agent:work:a", entry("odd")) is True
    store.routing.fence_retired_routes(["x"], namespace="work")          # the reclaim skips the malformed value
    assert store.state_meta.get("gateway.retired_route.v1.work:odd") == "not json"


def test_this_stores_own_retirement_fences_only_its_main_routes(store: Any):
    retire(store, "mine")
    assert store.routing.route_retired("agent:main:q:r", entry("mine")) is True
    assert store.routing.route_retired("plain", entry("mine")) is True
    assert store.routing.route_retired("agent:work2:q:r", entry("mine")) is False
    store.routing.upsert_routing_entry("agent:main:telegram:dm:1", entry("mine"))
    store.routing.upsert_routing_entry("agent:work2:telegram:dm:1", entry("mine"))
    assert store.routing.load_routing_entries() == {"agent:work2:telegram:dm:1": entry("mine")}


def test_fence_statement_count_is_independent_of_the_id_count(store: Any):
    for i in range(40):
        store.routing.upsert_routing_entry(f"agent:work:t:{i}", entry(f"f{i}"))
    with measuring(store) as few:
        store.routing.fence_retired_routes(["f0", "f1"], namespace="work", expiring=["f1"])
    with measuring(store) as many:
        store.routing.fence_retired_routes([f"f{i}" for i in range(2, 40)], namespace="work",
                                           expiring=[f"f{i}" for i in range(2, 40, 2)])
    assert_independent_of_n(few, many, "fence_retired_routes")
    assert store.routing.load_routing_entries() == {}


def test_sweep_counts_every_scope_and_writes_nothing_without_a_match(store: Any):
    store.routing.upsert_routing_entry("k1", entry("gr-sw"), routing_scope="a")
    store.routing.upsert_routing_entry("k2", entry("gr-sw"), routing_scope="b")
    store.routing.upsert_routing_entry("k3", entry("gr-keep"), routing_scope="a")
    with measuring(store) as none:
        assert store.routing.sweep_routing_entries_for_sessions(["nobody"]) == 0
    assert not writes(none)
    assert store.routing.sweep_routing_entries_for_sessions(["gr-sw", "ghost"]) == 2
    assert store.routing.load_routing_entries(routing_scope="a") == {"k3": entry("gr-keep")}
    assert store.routing.sweep_routing_entries_for_sessions([]) == 0


# ── routing peers ─────────────────────────────────────────────────────────────


def test_record_peer_inserts_a_missing_row_beside_its_retirement(store: Any):
    retire(store, "gr-heal")
    store.routing.record_session_peer("gr-heal", source=SRC, session_key="telegram:7", user_id="u7", chat_id="7",
                                      chat_type="dm", display_name="Seven", origin_json=json.dumps({"scope_id": "T7"}))
    row = store.sessions.get(SessionId("gr-heal"))
    assert (row.source, row.created_source, row.session_key, row.user_id, row.chat_id, row.chat_type, row.thread_id) \
        == (SRC, SRC, "telegram:7", "u7", "7", "dm", None)
    assert (row.display_name, row.origin) == ("Seven", {"scope_id": "T7"})
    assert row.profile_name == store.sessions.store_owner()
    assert raw(store, "SELECT count(*) FROM receipts WHERE key = 'retired_session:gr-heal'") == [(1,)]
    store.routing.record_session_peer("", source=SRC, session_key="k")
    store.routing.record_session_peer("o", source=SRC, session_key="")
    assert store.sessions.get(SessionId("o")) is None


def test_record_peer_replaces_identity_keeps_unset_facets_and_skips_an_equal_stamp(store: Any):
    create(store, "gr-rep", source="cli", user_id="old", chat_id="old", thread_id="t-old")
    peer = {"source": SRC, "session_key": "telegram:8", "user_id": "u8", "chat_id": "8", "chat_type": "dm"}
    store.routing.record_session_peer("gr-rep", **peer, display_name="Eight", origin_json='{"a": 1}')
    row = store.sessions.get(SessionId("gr-rep"))
    assert (row.source, row.session_key, row.user_id, row.chat_id, row.chat_type, row.thread_id) == \
        (SRC, "telegram:8", "u8", "8", "dm", None)
    with measuring(store) as window:
        store.routing.record_session_peer("gr-rep", **peer)
    assert not writes(window) and window.count <= 2, window.listing()
    store.routing.record_session_peer("gr-rep", **peer, display_name="Otto")
    row = store.sessions.get(SessionId("gr-rep"))
    assert (row.display_name, row.origin) == ("Otto", {"a": 1})
    with measuring(store) as changed:
        store.routing.record_session_peer("gr-rep", **{**peer, "user_id": "u9"})
    assert_within(changed, 4, "a changed peer stamp")


def test_record_peer_with_ancestors_stamps_the_compression_chain_only(store: Any):
    create(store, "gr-a0")
    store.sessions.end(SessionId("gr-a0"), "compression")
    create(store, "gr-a1", parent_session_id=SessionId("gr-a0"))
    store.sessions.end(SessionId("gr-a1"), "compression")
    create(store, "gr-a2", parent_session_id=SessionId("gr-a1"))
    create(store, "gr-fork", parent_session_id=SessionId("gr-a1"), lineage_kind=SessionLineageKind.BRANCH)
    create(store, "gr-plain", parent_session_id=SessionId("gr-a2"))
    store.routing.record_session_peer("gr-a2", source=SRC, session_key="telegram:anc", chat_id="9",
                                      include_compression_ancestors=True)
    for sid in ("gr-a0", "gr-a1", "gr-a2"):
        row = store.sessions.get(SessionId(sid))
        assert (row.session_key, row.chat_id) == ("telegram:anc", "9"), sid
    for sid in ("gr-fork", "gr-plain"):
        assert store.sessions.get(SessionId(sid)).session_key != "telegram:anc", sid
    store.routing.record_session_peer("gr-fork", source=SRC, session_key="telegram:forked",
                                      include_compression_ancestors=True)
    assert store.sessions.get(SessionId("gr-a1")).session_key == "telegram:anc"
    store.routing.record_session_peer("gr-absent", source=SRC, session_key="x", include_compression_ancestors=True)
    assert store.sessions.get(SessionId("gr-absent")) is None


def test_record_peer_stamps_every_part_of_a_chat_split_more_than_64_times(store: Any):
    parts = [SessionId(f"part-{n}") for n in range(67)]
    create(store, parts[0], source="cli")
    for parent, sid in pairwise(parts):
        store.sessions.end(parent, "compression")
        create(store, sid, source="cli", parent_session_id=parent)
    # The first part names the last as its parent: the walk ends on a loop.
    raw(store, "INSERT INTO links(session_id, kind, from_session_id, created_at) VALUES (?, 'continuation', ?, 1.0)",
        (parts[0], parts[-1]))
    store.sessions.end(parts[-1], "compression")
    store.routing.record_session_peer(parts[-1], source=SRC, session_key="telegram:long", chat_id="9",
                                      include_compression_ancestors=True)
    assert [sid for sid in parts if store.sessions.get(sid).session_key != "telegram:long"] == []


def _local_conversation(store: Any, owner: str, target: str, route: str) -> None:
    """A local conversation: ``owner``'s creation receipt naming ``target`` as current target under ``route``."""
    receipt = {"session_id": owner, "lineage": [owner, target], "entry": {"session_id": target}, "route": route}
    raw(store, f"INSERT INTO receipts(key, kind, session_id, result_json, created_at, {TYPED}) "
               f"VALUES (?, 'create', ?, ?, ?, {TYPED_SLOTS})",
        (f"create:{owner}", owner, json.dumps(receipt), time.time(), *receipt_typed(receipt)))


def test_a_messaging_lane_stamp_hands_the_moved_conversation_off(store: Any):
    create(store, "own", source="cli", session_key="local:own")
    store.sessions.end(SessionId("own"), "session_reset")
    create(store, "seg-2", source="cli", session_key="local:own", parent_session_id=SessionId("own"),
           lineage_kind=SessionLineageKind.RESET)
    store.sessions.set_title(SessionId("own"), "Named chat")
    _local_conversation(store, "own", "seg-2", "local:own")
    peer = {"source": SRC, "session_key": "agent:main:telegram:dm:1", "chat_id": "1",
            "include_compression_ancestors": True}
    store.routing.record_session_peer("seg-2", **peer)
    assert raw(store, "SELECT count(*) FROM receipts WHERE key = 'create:own'") == [(1,)]
    assert store.sessions.get(SessionId("own")).session_key == "local:own"
    store.state_meta.set("gateway.local_legacy.v1:own", "{}")
    store.routing.record_session_peer("seg-2", **peer, messaging_lane=True)
    assert raw(store, "SELECT count(*) FROM receipts WHERE key = 'create:own'") == [(0,)]
    assert store.state_meta.get("gateway.local_legacy.v1:own") is None
    owner_row = store.sessions.get(SessionId("own"))
    assert (owner_row.session_key, owner_row.source, owner_row.chat_id) == ("agent:main:telegram:dm:1", SRC, "1")
    assert store.sessions.get(SessionId("seg-2")).title == "Named chat"
    assert owner_row.title is None


def test_the_hand_off_moves_the_title_to_the_head_behind_compressions(store: Any):
    create(store, "h-own", source="cli", session_key="local:h")
    store.sessions.end(SessionId("h-own"), "session_reset")
    for previous, sid in (("h-own", "h-mid"), ("h-mid", "h-tip")):
        kind = SessionLineageKind.RESET if previous == "h-own" else SessionLineageKind.NONE
        create(store, sid, source="cli", session_key="local:h", parent_session_id=SessionId(previous),
               lineage_kind=kind)
    store.sessions.end(SessionId("h-mid"), "compression")
    store.sessions.set_title(SessionId("h-own"), "Long chat")
    receipt = {"session_id": "h-own", "lineage": ["h-own", "h-mid", "h-tip"], "entry": {"session_id": "h-tip"},
               "route": "local:h"}
    raw(store, f"INSERT INTO receipts(key, kind, session_id, result_json, created_at, {TYPED}) "
               f"VALUES (?, 'create', ?, ?, ?, {TYPED_SLOTS})",
        ("create:h-own", "h-own", json.dumps(receipt), time.time(), *receipt_typed(receipt)))
    with measuring(store) as window:
        store.routing.record_session_peer("h-tip", source=SRC, session_key="agent:main:telegram:dm:3",
                                          include_compression_ancestors=True, messaging_lane=True)
    # The head is the first row of the target's /new segment: back through the compression behind it.
    assert store.sessions.get(SessionId("h-mid")).title == "Long chat"
    assert store.sessions.get(SessionId("h-tip")).title is None
    assert sum(1 for sql, _ in window.statements if "json_each" in sql and "end_reason" in sql) == 1
    for sid in ("h-own", "h-mid", "h-tip"):
        assert store.sessions.get(SessionId(sid)).session_key == "agent:main:telegram:dm:3", sid


def test_a_receipt_still_on_its_route_stays_local(store: Any):
    create(store, "own2", source="cli", session_key="agent:main:telegram:dm:5")
    _local_conversation(store, "own2", "own2", "agent:main:telegram:dm:5")
    store.routing.record_session_peer("own2", source=SRC, session_key="agent:main:telegram:dm:5",
                                      include_compression_ancestors=True, messaging_lane=True)
    assert raw(store, "SELECT count(*) FROM receipts WHERE key = 'create:own2'") == [(1,)]


# ── peer recovery and origins ─────────────────────────────────────────────────


def test_latest_for_peer_prefers_messages_then_recency_and_reads_the_full_row(store: Any):
    keyed(store, "p-old", "telegram:p")
    keyed(store, "p-new", "telegram:p")
    found = store.routing.latest_session_for_peer(source=SRC, session_key="telegram:p")
    assert found.session.session_id == "p-new" and found.has_messages is False
    store.messages.append(SessionId("p-old"), NewMessage("user", "x"))
    found = store.routing.latest_session_for_peer(source=SRC, session_key="telegram:p")
    assert (found.session.session_id, found.has_messages, found.session.message_count) == ("p-old", True, 1)
    store.messages.append(SessionId("p-new"), NewMessage("user", "y"))
    store.sessions.touch_activity(SessionId("p-old"), time.time() + 60)
    assert store.routing.latest_session_for_peer(source=SRC, session_key="telegram:p").session.session_id == "p-old"
    with measuring(store) as window:
        store.routing.latest_session_for_peer(source=SRC, session_key="telegram:p")
    assert_within(window, 2, "a peer recovery read (exact arm)")
    assert store.routing.latest_session_for_peer(source=SRC, session_key="") is None


def test_latest_for_peer_admits_recoverable_rows_and_is_fenced_by_a_later_reset(store: Any):
    keyed(store, "f-closed", "telegram:f")
    store.sessions.end(SessionId("f-closed"), "compression")
    assert store.routing.latest_session_for_peer(source=SRC, session_key="telegram:f") is None
    keyed(store, "f-cand", "telegram:f")
    store.sessions.end(SessionId("f-cand"), "agent_close")
    assert store.routing.latest_session_for_peer(source=SRC, session_key="telegram:f").session.session_id == "f-cand"
    keyed(store, "f-boundary", "telegram:f")
    store.sessions.end(SessionId("f-boundary"), "daily")
    assert store.routing.latest_session_for_peer(source=SRC, session_key="telegram:f") is None
    keyed(store, "f-after", "telegram:f")
    assert store.routing.latest_session_for_peer(source=SRC, session_key="telegram:f").session.session_id == "f-after"


def test_the_exact_arm_is_fenced_by_a_durable_peer_boundary(store: Any):
    keyed(store, "b-cand", "telegram:b")
    store.messages.append(SessionId("b-cand"), NewMessage("user", "x"))
    keyed(store, "b-reset", "telegram:b")
    store.sessions.end(SessionId("b-reset"), "daily")
    assert store.routing.latest_session_for_peer(source=SRC, session_key="telegram:b") is None
    # The boundary row moving to another key leaves the peer's boundary in place.
    store.routing.record_session_peer("b-reset", source=SRC, session_key="telegram:elsewhere")
    assert store.routing.latest_session_for_peer(source=SRC, session_key="telegram:b") is None


def test_latest_for_peer_never_lands_on_a_delegate_child(store: Any):
    keyed(store, "d-parent", "telegram:d")
    store.sessions.end(SessionId("d-parent"), "idle")
    create(store, "d-child", session_key="telegram:d", parent_session_id=SessionId("d-parent"),
           lineage_kind=SessionLineageKind.DELEGATE)
    create(store, "d-sub", source="subagent", session_key="telegram:d")
    raw(store, "UPDATE session_origins SET source = ? WHERE session_id = 'd-sub'", (SRC,))
    assert store.routing.latest_session_for_peer(source=SRC, session_key="telegram:d") is None


def owned_by(monkeypatch: pytest.MonkeyPatch, owner: str) -> None:
    """The store as one inside the profile tree, owned by ``owner`` (a tmp store derives no owner)."""
    monkeypatch.setattr(routing_module, "own_profile_name", lambda _path: owner)


def test_latest_for_peer_tuple_arm_needs_chat_messages_and_the_owners_rows(store: Any,
                                                                          monkeypatch: pytest.MonkeyPatch):
    keyed(store, "t-1", "telegram:old", user_id="u", chat_id="42", chat_type="dm")
    assert store.routing.latest_session_for_peer(source=SRC, session_key="telegram:new", user_id="u") is None
    tuple_query = {"source": SRC, "session_key": "telegram:new", "user_id": "u", "chat_id": "42", "chat_type": "dm"}
    assert store.routing.latest_session_for_peer(**tuple_query) is None
    store.messages.append(SessionId("t-1"), NewMessage("user", "x"))
    assert store.routing.latest_session_for_peer(**tuple_query).session.session_id == "t-1"
    assert store.routing.latest_session_for_peer(**tuple_query, thread_id="9") is None
    keyed(store, "t-foreign", "telegram:tf", chat_id="77", chat_type="dm", profile_name="someone-else")
    store.messages.append(SessionId("t-foreign"), NewMessage("user", "x"))
    foreign = {"source": SRC, "session_key": "telegram:tf-new", "chat_id": "77", "chat_type": "dm"}
    assert store.routing.latest_session_for_peer(**foreign).session.session_id == "t-foreign"   # no owner: no fence
    owned_by(monkeypatch, "default")
    assert store.routing.latest_session_for_peer(**foreign) is None
    keyed(store, "t-own", "telegram:to", chat_id="77", chat_type="dm")
    store.messages.append(SessionId("t-own"), NewMessage("user", "x"))
    assert store.routing.latest_session_for_peer(**foreign).session.session_id == "t-own"
    # A sibling profile's reset boundary does not fence this profile's row.
    keyed(store, "t-foreign-reset", "telegram:tfr", chat_id="77", chat_type="dm", profile_name="someone-else")
    store.sessions.end(SessionId("t-foreign-reset"), "session_reset")
    assert store.routing.latest_session_for_peer(**foreign).session.session_id == "t-own"
    assert store.routing.latest_session_for_peer(source=SRC, session_key="telegram:tf").session.session_id == \
        "t-foreign"                                                     # the exact-key arm carries no fence
    keyed(store, "t-nochat", "telegram:nc", chat_type="dm")
    store.messages.append(SessionId("t-nochat"), NewMessage("user", "x"))
    found = store.routing.latest_session_for_peer(source=SRC, session_key="telegram:nc-new", chat_id="",
                                                  chat_type="dm")
    assert found.session.session_id == "t-nochat"


def test_session_for_origin_folds_ascii_filters_threads_and_disambiguates_senders(store: Any):
    keyed(store, "o-1", "telegram:o", chat_id="100", user_id="alice")
    create(store, "o-unkeyed", chat_id="100")
    assert store.routing.session_for_origin(platform="Telegram", chat_id="100") == "o-1"
    keyed(store, "o-um", "telegram:um", source="Ärger", chat_id="500")
    assert store.routing.session_for_origin(platform="äRGER", chat_id="500") is None
    assert store.routing.session_for_origin(platform="ÄRGER", chat_id="500") == "o-um"
    keyed(store, "o-t1", "telegram:t1", chat_id="200", thread_id="t1")
    keyed(store, "o-t2", "telegram:t2", chat_id="200", thread_id="t2")
    keyed(store, "o-none", "telegram:o3", chat_id="201")
    assert store.routing.session_for_origin(platform=SRC, chat_id="200", thread_id="t1") == "o-t1"
    assert store.routing.session_for_origin(platform=SRC, chat_id="201", thread_id="") == "o-none"
    assert store.routing.session_for_origin(platform=SRC, chat_id="200") == "o-t2"
    keyed(store, "o-a", "telegram:oa", chat_id="300", user_id="alice")
    keyed(store, "o-b", "telegram:ob", chat_id="300", user_id="bob")
    assert store.routing.session_for_origin(platform=SRC, chat_id="300") is None
    assert store.routing.session_for_origin(platform=SRC, chat_id="300", user_id="alice") == "o-a"
    assert store.routing.session_for_origin(platform=SRC, chat_id="300", user_id="carol") is None
    store.sessions.end(SessionId("o-b"), "idle")
    assert store.routing.session_for_origin(platform=SRC, chat_id="300", user_id="carol") == "o-a"
    with measuring(store) as window:
        store.routing.session_for_origin(platform=SRC, chat_id="300")
    assert_within(window, 1, "session_for_origin")


# ── orphans ───────────────────────────────────────────────────────────────────


def test_orphans_by_lineage_contiguity_and_contested_donors(store: Any):
    now = time.time()
    keyed(store, "gr-d", "telegram:d", chat_id="1", chat_type="dm", user_id="u1")
    store.messages.append(SessionId("gr-d"), NewMessage("user", "x", timestamp=now))
    store.sessions.end(SessionId("gr-d"), "idle")
    create(store, "gr-o", parent_session_id=SessionId("gr-d"))
    store.messages.append(SessionId("gr-o"), NewMessage("user", "x", timestamp=now + 5))
    create(store, "gr-silent")
    create(store, "gr-tool", source="tool")
    store.messages.append(SessionId("gr-tool"), NewMessage("user", "x"))
    create(store, "gr-branch", parent_session_id=SessionId("gr-d"), lineage_kind=SessionLineageKind.BRANCH)
    store.messages.append(SessionId("gr-branch"), NewMessage("user", "x"))
    (report,) = store.routing.orphaned_sessions()
    assert (report.orphan_id, report.donor_id, report.session_key, report.evidence, report.adoptable) == \
        ("gr-o", "gr-d", "telegram:d", "lineage", True)
    assert (report.message_count, report.last_active) == (1, now + 5)
    wait_past(time.time())
    create(store, "gr-o2", parent_session_id=SessionId("gr-d"))
    store.messages.append(SessionId("gr-o2"), NewMessage("user", "x"))
    reports = store.routing.orphaned_sessions()
    assert [r.orphan_id for r in reports] == ["gr-o", "gr-o2"]
    assert all(not r.adoptable and r.reason == "ambiguous: more than one unkeyed session claims this predecessor"
               for r in reports)


def test_orphan_contiguity_window(store: Any):
    now = time.time()
    keyed(store, "c-d", "telegram:cd", user_id="u1")
    store.messages.append(SessionId("c-d"), NewMessage("user", "x", timestamp=now + 1))
    keyed(store, "c-other-user", "telegram:cx", user_id="u2")
    store.messages.append(SessionId("c-other-user"), NewMessage("user", "x", timestamp=now + 1))
    create(store, "c-o", user_id="u1")
    store.messages.append(SessionId("c-o"), NewMessage("user", "x", timestamp=now + 30))
    (report,) = store.routing.orphaned_sessions()
    assert (report.donor_id, report.evidence, report.adoptable) == ("c-d", "contiguity", True)
    (report,) = store.routing.orphaned_sessions(max_gap_s=0)
    assert report.reason == "no keyed predecessor fell quiet within 0s of this session's start"
    keyed(store, "c-d2", "telegram:cd2")
    store.messages.append(SessionId("c-d2"), NewMessage("user", "x", timestamp=now + 2))
    report = next(r for r in store.routing.orphaned_sessions() if r.orphan_id == "c-o")
    assert report.reason == "ambiguous: more than one keyed predecessor matches this window"


def test_orphan_scan_statement_count_is_independent_of_the_orphan_count(store: Any):
    keyed(store, "n-d", "telegram:nd")
    for i in range(2):
        create(store, f"n-a{i}")
        store.messages.append(SessionId(f"n-a{i}"), NewMessage("user", "x"))
    with measuring(store) as few:
        store.routing.orphaned_sessions()
    for i in range(20):
        create(store, f"n-b{i}", parent_session_id=SessionId("n-d") if i % 2 else None)
        store.messages.append(SessionId(f"n-b{i}"), NewMessage("user", "x"))
    with measuring(store) as many:
        store.routing.orphaned_sessions()
    assert_independent_of_n(few, many, "orphaned_sessions")


def test_adopt_orphan_stamps_links_and_retires_the_donor_or_refuses(store: Any, monkeypatch: pytest.MonkeyPatch):
    keyed(store, "a-d", "telegram:ad", chat_id="1", chat_type="dm", user_id="u1", display_name="Donor")
    create(store, "a-o", chat_id="own-chat")
    store.messages.append(SessionId("a-o"), NewMessage("user", "x"))
    keyed(store, "a-foreign", "telegram:af", profile_name="someone-else")
    create(store, "a-discord", source="discord")
    assert store.routing.adopt_orphan("a-o", "a-o") is False
    assert store.routing.adopt_orphan("a-o", "ghost") is False
    assert store.routing.adopt_orphan("a-o", "a-discord") is False
    owned_by(monkeypatch, "default")
    assert store.routing.adopt_orphan("a-o", "a-foreign") is False
    assert store.sessions.get(SessionId("a-o")).session_key is None
    assert store.routing.adopt_orphan("a-o", "a-d") is True
    orphan = store.sessions.get(SessionId("a-o"))
    assert (orphan.session_key, orphan.chat_id, orphan.chat_type, orphan.user_id, orphan.display_name,
            orphan.parent_session_id) == ("telegram:ad", "own-chat", "dm", "u1", "Donor", "a-d")
    donor = store.sessions.get(SessionId("a-d"))
    assert donor.ended_at is not None and donor.end_reason == END_REASON_SUPERSEDED_BY_REPAIR
    assert store.routing.adopt_orphan("a-o", "a-d") is False                  # the orphan is keyed now


def test_adopt_orphan_fills_a_parent_its_edge_lost(store: Any):
    create(store, "ap-gone")
    create(store, "ap-o", parent_session_id=SessionId("ap-gone"))
    store.messages.append(SessionId("ap-o"), NewMessage("user", "x"))
    raw(store, "UPDATE links SET from_session_id = NULL WHERE session_id = 'ap-o'")   # what deleting the parent does
    assert store.sessions.get(SessionId("ap-o")).parent_session_id is None
    keyed(store, "ap-d", "telegram:ap")
    assert store.routing.adopt_orphan("ap-o", "ap-d") is True
    assert store.sessions.get(SessionId("ap-o")).parent_session_id == "ap-d"
    # An edge that still names its parent keeps it.
    create(store, "ap-p")
    create(store, "ap-o2", parent_session_id=SessionId("ap-p"))
    keyed(store, "ap-d2", "telegram:ap2")
    assert store.routing.adopt_orphan("ap-o2", "ap-d2") is True
    assert store.sessions.get(SessionId("ap-o2")).parent_session_id == "ap-p"


# ── never-active rows ─────────────────────────────────────────────────────────


def test_never_active_lists_only_silent_keyed_open_rows(store: Any):
    keyed(store, "na-1", "telegram:na1", chat_id="1", chat_type="dm", user_id="u")
    keyed(store, "na-2", "telegram:na2")
    create(store, "na-unkeyed")
    keyed(store, "na-msg", "telegram:na3")
    store.messages.append(SessionId("na-msg"), NewMessage("user", "x"))
    keyed(store, "na-usage", "telegram:na4")
    store.usage.queue_usage(SessionId("na-usage"), UsageDelta(api_call_count=1))
    assert store.usage.flush_usage()
    keyed(store, "na-title", "telegram:na5")
    store.sessions.set_title(SessionId("na-title"), "kept")
    keyed(store, "na-pinned", "telegram:na6")
    store.sessions.set_pinned(SessionId("na-pinned"), True)
    keyed(store, "na-archived", "telegram:na7")
    store.sessions.set_archived(SessionId("na-archived"), True)
    keyed(store, "na-ended", "telegram:na8")
    store.sessions.end(SessionId("na-ended"), "idle")
    keyed(store, "na-active", "telegram:na9")
    store.sessions.touch_activity(SessionId("na-active"), time.time())
    keyed(store, "na-aux", "telegram:na10")
    store.usage.record_auxiliary_usage(SessionId("na-aux"), "summary", tokens=TokenCounts(input_tokens=10))
    wait_past(time.time())
    rows = store.routing.never_active_keyed_sessions(older_than_days=0)
    # Auxiliary calls stay off the session counters, so they are no evidence of a turn.
    assert [r.session_id for r in rows] == ["na-1", "na-2", "na-aux"]
    assert (rows[0].session_key, rows[0].source, rows[0].chat_id, rows[0].chat_type, rows[0].user_id) == \
        ("telegram:na1", SRC, "1", "dm", "u")
    assert store.routing.never_active_keyed_sessions(older_than_days=1) == ()
    with pytest.raises(ValueError, match=r"older_than_days must be >= 0, got -0\.5"):
        store.routing.never_active_keyed_sessions(older_than_days=-0.5)


def test_prune_skips_local_reset_tips_counts_routes_and_reports_the_delete(store: Any, monkeypatch: pytest.MonkeyPatch,
                                                                         tmp_path: Any):
    keyed(store, "pr-1", "telegram:pr1")
    keyed(store, "pr-2", "telegram:pr2")
    keyed(store, "pr-lease", "telegram:pr3")
    keyed(store, "pr-tip", "telegram:pr4", chat_id="pr-own")
    create(store, "pr-own", source="cli")
    _local_conversation(store, "pr-own", "pr-tip", "local:pr-own")
    store.routing.upsert_routing_entry("telegram:pr1", entry("pr-1"), routing_scope="ns-a")
    store.routing.upsert_routing_entry("telegram:pr2", entry("pr-2"), routing_scope="ns-b")
    store.routing.upsert_routing_entry("telegram:pr3", entry("pr-lease"), routing_scope="ns-a")
    wait_past(time.time())
    asked: list[Any] = []

    def delete_many(ids: Any, **kwargs: Any) -> DeleteManyOutcome:
        asked.append((list(ids), kwargs))
        return DeleteManyOutcome(2, (SessionId("pr-lease"),), (SessionId("pr-2"), SessionId("pr-1")))
    monkeypatch.setattr(store.sessions, "delete_many", delete_many)
    removed: list[Any] = []

    class Artifacts:
        def remove_for(self, ids: Any) -> None:
            removed.extend(ids)
    result = store.routing.prune_never_active(older_than_days=0, artifacts=Artifacts(), media_root="/m")
    assert asked == [(["pr-1", "pr-2", "pr-lease"], {"skip_guarded": True, "media_root": "/m"})]
    both = (SessionId("pr-1"), SessionId("pr-2"))
    assert result == NeverActivePrune(2, 2, 1, both, both)
    assert removed == ["pr-2", "pr-1"]


def test_prune_against_the_delete_engine(store: Any):
    from tests.persistence_sqlite_v2.conftest import require_implemented

    require_implemented("housekeeping.delete_engine")
    keyed(store, "pe-1", "telegram:pe1")
    store.routing.upsert_routing_entry("telegram:pe1", entry("pe-1"), routing_scope="ns")
    wait_past(time.time())
    result = store.routing.prune_never_active(older_than_days=0, media_root=str(store.store_path.parent / "media"))
    assert (result.sessions_deleted, result.routing_entries_deleted, result.deleted_ids) == (1, 1, ("pe-1",))
    assert store.routing.load_routing_entries(routing_scope="ns") == {}


def test_prune_reads_are_independent_of_the_candidate_count(store: Any, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(store.sessions, "delete_many",
                        lambda ids, **_kw: DeleteManyOutcome(len(ids), (), tuple(SessionId(i) for i in ids)))
    for i in range(2):
        keyed(store, f"pn-a{i}", f"telegram:pna{i}")
    wait_past(time.time())
    with measuring(store) as few:
        store.routing.prune_never_active(older_than_days=0, media_root="/m")
    for i in range(25):
        keyed(store, f"pn-b{i}", f"telegram:pnb{i}")
    wait_past(time.time())
    with measuring(store) as many:
        store.routing.prune_never_active(older_than_days=0, media_root="/m")
    assert_independent_of_n(few, many, "prune_never_active reads")


# ── Telegram DM topics ────────────────────────────────────────────────────────


def test_topic_storage_preparation_writes_once(store: Any):
    create(store, "s")
    assert store.routing.is_topic_mode_enabled(chat_id="c", user_id="u") is False
    assert store.routing.delete_topic_binding(chat_id="c", thread_id="t") == 0
    store.routing.disable_topic_mode(chat_id="c")
    assert store.state_meta.get(TOPIC_SCHEMA_META_KEY) is None
    store.routing.prepare_topic_storage()
    assert store.state_meta.get(TOPIC_SCHEMA_META_KEY) == "3"
    with measuring(store) as window:
        store.routing.prepare_topic_storage()
    assert not writes(window) and window.count == 1


def test_topic_modes_and_bindings_round_trip(store: Any):
    for sid in ("s1", "s2", "s3"):
        create(store, sid)
    store.routing.enable_topic_mode(chat_id="c", user_id="u1", has_topics_enabled=True,
                                    allows_users_to_create_topics=False)
    assert store.routing.is_topic_mode_enabled(chat_id="c", user_id="u1") is True
    assert store.routing.is_topic_mode_enabled(chat_id="c", user_id="u2") is False
    store.routing.enable_topic_mode(chat_id="c", user_id="u", profile_name=" work ")
    assert store.routing.is_topic_mode_enabled(chat_id="c", user_id="u", profile_name="work") is True
    store.routing.bind_topic(chat_id="c", thread_id="t1", user_id="u", session_key="k1", session_id="s1")
    first = store.routing.get_topic_binding(chat_id="c", thread_id="t1")
    assert (first.profile_name, first.session_id, first.managed_mode) == ("default", "s1", "auto")
    assert store.routing.get_topic_binding_for_session(session_id="s1") == first
    assert store.routing.is_session_linked_to_topic(session_id="s1") is True
    wait_past(first.updated_at)
    store.routing.bind_topic(chat_id="c", thread_id="t1", user_id="u2", session_key="k2", session_id="s1",
                             managed_mode="restored")
    again = store.routing.get_topic_binding(chat_id="c", thread_id="t1")
    assert (again.linked_at, again.user_id, again.managed_mode) == (first.linked_at, "u2", "restored")
    with pytest.raises(TopicAlreadyLinked) as caught:
        store.routing.bind_topic(chat_id="c", thread_id="t2", user_id="u", session_key="k", session_id="s1")
    assert isinstance(caught.value, Conflict) and isinstance(caught.value, ValueError)
    assert store.routing.bind_topic(chat_id="c", thread_id="t2", user_id="u", session_key="k", session_id="s1",
                                    move_session=True) is True
    assert store.routing.get_topic_binding(chat_id="c", thread_id="t1") is None
    with pytest.raises(TopicAlreadyLinked):
        store.routing.bind_topic(chat_id="c", thread_id="t1", user_id="u", session_key="k", session_id="s1",
                                 profile_name="work", move_session=True)
    store.routing.bind_topic(chat_id="c", thread_id="t3", user_id="u", session_key="k3", session_id="s3")
    assert [b.thread_id for b in store.routing.list_topic_bindings_for_chat(chat_id="c")] == ["t3", "t2"]
    assert store.routing.bind_topic(chat_id="c", thread_id="t3", user_id="u", session_key="k3", session_id="s2",
                                    expected_session_id="s1") is False
    assert store.routing.bind_topic(chat_id="c", thread_id="t3", user_id="u", session_key="k3", session_id="s2",
                                    expected_session_id="s3") is True
    assert store.routing.is_session_linked_to_topic(session_id="s3") is False
    assert store.routing.delete_topic_binding(chat_id="c", thread_id="t3") == 1
    assert store.routing.is_topic_mode_enabled(chat_id="c", user_id="u1") is True
    assert store.routing.delete_topic_binding(chat_id="c", thread_id="t2") == 1
    assert store.routing.is_topic_mode_enabled(chat_id="c", user_id="u1") is False
    assert store.routing.is_topic_mode_enabled(chat_id="c", user_id="u", profile_name="work") is True


def test_bind_needs_a_session_row_and_disable_clears_on_request(store: Any):
    with pytest.raises(SessionRowMissing):
        store.routing.bind_topic(chat_id="c", thread_id="t", user_id="u", session_key="k", session_id="ghost")
    assert store.state_meta.get(TOPIC_SCHEMA_META_KEY) == "3"
    for sid in ("s1", "s2"):
        create(store, sid)
    store.routing.bind_topic(chat_id="c1", thread_id="t", user_id="u", session_key="k1", session_id="s1")
    store.routing.bind_topic(chat_id="c2", thread_id="t", user_id="u", session_key="k2", session_id="s2")
    store.routing.disable_topic_mode(chat_id="c1")
    assert store.routing.list_topic_bindings_for_chat(chat_id="c1") == ()
    store.routing.disable_topic_mode(chat_id="c2", clear_bindings=False)
    assert [b.session_id for b in store.routing.list_topic_bindings_for_chat(chat_id="c2")] == ["s2"]


def test_topic_reads_are_one_statement(store: Any):
    create(store, "s")
    store.routing.bind_topic(chat_id="c", thread_id="t", user_id="u", session_key="k", session_id="s")
    for read in (lambda: store.routing.get_topic_binding(chat_id="c", thread_id="t"),
                 lambda: store.routing.get_topic_binding_for_session(session_id="s"),
                 lambda: store.routing.is_session_linked_to_topic(session_id="s"),
                 lambda: store.routing.list_topic_bindings_for_chat(chat_id="c"),
                 lambda: store.routing.is_topic_mode_enabled(chat_id="c", user_id="u"),
                 lambda: store.routing.routing_entry_for_session("s"),
                 lambda: store.routing.route_retired("k", entry("s"))):
        with measuring(store) as window:
            read()
        assert_within(window, 1, "a routing read")
