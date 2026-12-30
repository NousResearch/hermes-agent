"""Legacy tests of main's session, listing and search changes, ported to the sqlite-v2 provider (spec 036, port L5).

Each test names the legacy test it stands in for. They drive the store through the persistence protocols.
"""

from __future__ import annotations

import threading
from typing import Any

from persistence import SessionId
from persistence.conversation.sessions import NewSession
from persistence.conversation.usage import TokenCounts, UsageDelta
from persistence.core import answering

# The store fixture comes with the budget helpers.
from tests.persistence_sqlite_v2.test_stmt_budgets import _traced_connections, store  # noqa: F401


def _queued(store: Any, sid: str) -> SessionId:
    session = SessionId(sid)
    store.sessions.create(NewSession(session, "cli"))
    store.usage.queue_usage(session, UsageDelta(tokens=TokenCounts(input_tokens=17), api_call_count=1))
    return session


def _in_worker(call: Any) -> Any:
    """``call`` on a worker thread (no event loop runs there), its result returned."""
    out: list[Any] = []
    worker = threading.Thread(target=lambda: out.append(call()))
    worker.start()
    worker.join()
    return out[0]


def test_a_read_answering_a_waiting_client_takes_the_committed_totals(store: Any):
    """Stands in for ``tests/gateway/test_resume_omit_messages.py::test_a_waiting_client_never_waits_for_queued_token_totals``
    and ``test_only_reads_skip_the_token_barrier_and_only_until_the_resume_is_answered`` (main 7874de0556b,
    7c17ae4b645, 181d05cd43c): a read made to answer a waiting client takes the committed totals, never draining the
    queued usage; the same read outside the request drains it."""
    session = _queued(store, "answer")

    def answered() -> int:
        with answering.answering_client():
            return store.sessions.get(session).input_tokens

    assert _in_worker(answered) == 0                     # the queued delta is not waited for
    assert _in_worker(lambda: store.sessions.get(session).input_tokens) == 17


# ------------------------------------------------------------------ item 21: recall scope (main ea9c2ef4d3f, a542a1031ed)

import pytest  # noqa: E402

from persistence_assembly import open_persistence, profile_scope  # noqa: E402
from tests.tools import test_session_search_sender_scope as _sender_scope  # noqa: E402

# The legacy tests of ``tests/tools/test_session_search_sender_scope.py``, run on a sqlite-v2 store: the fixture
# below stands in for that module's ``db`` (the same seeded sessions), so each test reads through the v2 search and
# recent browse.
from tests.tools.test_session_search_sender_scope import (  # noqa: E402,F401
    _no_ambient_turn, test_browse_hides_an_out_of_scope_compression_root_title,
    test_caller_row_without_chat_type_keeps_the_live_group_scope, test_group_caller_cannot_select_another_profile,
    test_group_member_recall_is_limited_to_their_own_sessions, test_operator_listed_sender_also_recalls_their_own_dms_only,
    test_shared_thread_scopes_to_the_live_actor_not_the_session_owner,
    test_unparseable_config_does_not_reopen_shared_group_recall,
)


@pytest.fixture
def db(tmp_path):
    (tmp_path / "config.yaml").write_text("persistence:\n  provider: sqlite-v2\n", encoding="utf-8")
    with open_persistence(profile_scope(home=tmp_path), eager=True) as handle:
        assert type(handle.sessions).__module__.startswith("persistence.sqlite_v2"), type(handle.sessions)
        for sid, user, chat in (("alice_group", "111", _sender_scope.GROUP), ("bob_group", "222", _sender_scope.GROUP),
                                ("anon_group", None, _sender_scope.GROUP),
                                ("alice_dm", "111", {"chat_id": "111", "chat_type": "dm"}),
                                ("bob_dm", "222", {"chat_id": "222", "chat_type": "dm"})):
            _sender_scope.seed_session(handle, sid, "telegram", user_id=user, **chat)
            _sender_scope.seed_messages(handle, sid, {"role": "user", "content": f"{sid} private budget figure"},
                                        {"role": "assistant", "content": f"noted the budget for {sid}"})
        _sender_scope.seed_session(handle, "bob_now", "telegram", user_id="222", **_sender_scope.GROUP)
        handle.search.feed_now()                          # v2 answers from what the feeder indexed
        yield handle


# ------------------------------------------------------------------ item 33: voice chats, listing side (main 4881d8cfe1f,
# ac029582040, dc5882876c0)

from persistence.conversation.sessions import SessionQuery, SessionWindow  # noqa: E402
from persistence.sqlite_v2.projections import rollup  # noqa: E402


def _listed(store: Any, floor: int = 1) -> set[str]:
    """The ids a listing with message floor ``floor`` shows, unbounded and through the bounded recency walk."""
    unbounded = store.sessions.list_sessions(SessionQuery(min_message_count=floor), SessionWindow(limit=None))
    bounded = store.sessions.list_sessions(SessionQuery(min_message_count=floor), SessionWindow(limit=5))
    ids = {str(e.session.session_id) for e in unbounded}
    assert ids == {str(e.session.session_id) for e in bounded}
    return ids


@pytest.mark.parametrize("folded", [False, True])
def test_a_voice_chat_clears_only_the_one_message_floor_and_only_with_a_true_marker(store: Any, folded: bool):
    """Stands in for ``tests/tui_gateway/test_voice_chat_listing.py::test_the_voice_chat_clears_only_the_one_message_floor``,
    ``test_only_a_true_marker_lists_an_empty_chat`` and ``test_voice_chat_is_titled_derived_and_listed_with_no_message``
    (the listing side; the rename that marks the row is another lane's)."""
    store.sessions.create(NewSession(SessionId("voice"), "desktop", model_config={"_voice_chat": True}))
    store.sessions.create(NewSession(SessionId("not-voice"), "desktop", model_config={"_voice_chat": "yes"}))
    store.sessions.create(NewSession(SessionId("empty"), "desktop"))
    if folded:                                            # the bounded walk then reads the rollup's floor in SQL
        rollup.fold_now(store.holder())
    assert _listed(store) == {"voice"}
    assert _listed(store, floor=5) == set()
    assert {str(e.session.session_id) for e in store.sessions.list_sessions(
        SessionQuery(min_message_count=1), SessionWindow(limit=5))} == {"voice"}


def test_an_ended_voice_chat_is_never_counted_as_an_empty_chat(store: Any):
    """Stands in for ``tests/tui_gateway/test_voice_chat_listing.py::test_an_ended_voice_chat_keeps_its_name_and_is_never_swept_as_empty``
    (``count_empty``; the sweep itself and the name rule are another lane's)."""
    store.sessions.create(NewSession(SessionId("voice"), "desktop", model_config={"_voice_chat": True}))
    store.sessions.create(NewSession(SessionId("abandoned"), "desktop"))
    for sid in ("voice", "abandoned"):
        store.sessions.end(SessionId(sid), "tui_close")
    assert store.sessions.count_empty() == 1


# ------------------------------------------------------------------ item 23: a chat's subagent rows (main 8d45b280fdd,
# 8699aff6c44, e31109918bc)

import time  # noqa: E402

from persistence.conversation.lineage import CompressionChild  # noqa: E402
from persistence.conversation.messages import NewMessage  # noqa: E402
from persistence.conversation.sessions import SessionOrder  # noqa: E402

ROUTE = dict(user_id="u1", session_key="agent:main:telegram:dm:42", chat_id="42", chat_type="dm")


def _session(store: Any, sid: str, source: str, *, said: bool = True, **fields: Any) -> None:
    store.sessions.create(NewSession(SessionId(sid), source, **fields))
    if said:
        store.messages.append_batch(SessionId(sid), [NewMessage("user", f"{sid} says x")])


def _worker_row(store: Any, parent: str, sid: str, *, relabel: bool = False, said: bool = True) -> None:
    """A markerless row a subagent created under ``parent``, holding its own transcript."""
    _session(store, sid, "subagent", said=said, parent_session_id=SessionId(parent))
    if relabel:                     # the peer stamp rewrites ``source``; ``created_source`` keeps the provenance
        store.routing.record_session_peer(sid, source="telegram", **ROUTE)


def _compress(store: Any, parent: str, child: str, source: str) -> None:
    store.lineage.publish_compression_child(SessionId(parent), CompressionChild(SessionId(child), source,
                                                                                system_prompt="p"),
                                            [NewMessage("user", "summary")], require_compression_lease=False)


def _resume(store: Any, sid: str) -> str:
    return str(store.lineage.resolve_resume_target(SessionId(sid)))


@pytest.mark.parametrize("relabel", [False, True])
def test_a_chat_resumes_itself_not_its_markerless_worker_row(store: Any, relabel: bool):
    """Stands in for ``tests/persistence_sqlite/conversation/test_resume_skips_subagent_rows.py``
    ``::test_a_chat_resumes_itself_not_its_markerless_worker_row`` and
    ``::test_a_chat_resumes_itself_after_interrupted_compression``."""
    _session(store, "chat", "telegram", **ROUTE)
    _worker_row(store, "chat", "worker", relabel=relabel)
    assert _resume(store, "chat") == "chat"
    store.sessions.end(SessionId("chat"), "compression")
    assert str(store.lineage.tip(SessionId("chat"))) == "chat"
    assert _resume(store, "chat") == "chat"


def test_the_resume_walk_skips_a_chats_worker_rows_and_keeps_a_workers_own(store: Any):
    """Stands in for the rest of ``TestForwardWalkSkipsSubagentRows`` (empty head, compressed chat, own continuation,
    nested worker, a worker's own chain, an adopted row)."""
    _session(store, "empty", "telegram", said=False, **ROUTE)
    _worker_row(store, "empty", "empty-worker")
    assert _resume(store, "empty") == "empty"
    _session(store, "chat", "telegram", said=False, **ROUTE)
    _compress(store, "chat", "chat-c1", "telegram")
    _worker_row(store, "chat-c1", "late-worker")
    assert _resume(store, "chat") == "chat-c1"
    _session(store, "own", "telegram", said=False, **ROUTE)
    _session(store, "cont", "telegram", parent_session_id=SessionId("own"))
    time.sleep(0.01)
    _worker_row(store, "own", "newer-worker")
    assert _resume(store, "own") == "cont"
    _session(store, "worker", "subagent")
    _worker_row(store, "worker", "nested")
    assert _resume(store, "worker") == "worker"
    _session(store, "w2", "subagent", said=False)
    _compress(store, "w2", "w2-c1", "subagent")
    _compress(store, "w2-c1", "w2-c2", "subagent")
    assert _resume(store, "w2") == "w2-c2"
    _session(store, "adopter", "telegram", said=False, **ROUTE)
    _session(store, "adopted", "subagent", parent_session_id=SessionId("adopter"),
             model_config={"_chat_adopted": True})
    assert _resume(store, "adopter") == "adopted"


@pytest.mark.parametrize("relabel", [False, True])
def test_resuming_a_worker_row_does_not_rekey_the_chat(store: Any, relabel: bool):
    """Stands in for ``TestRoutingLineageSkipsSubagentRows::test_resuming_a_worker_row_does_not_rekey_the_chat`` and
    ``::test_a_workers_own_segments_stay_one_lineage``."""
    _session(store, "chat", "telegram", **ROUTE)
    _worker_row(store, "chat", "worker", relabel=relabel)
    store.sessions.end(SessionId("chat"), "compression")
    store.routing.record_session_peer("worker", source="cli", user_id="u", session_key="cli:worker", chat_id="worker",
                                      chat_type="dm", include_compression_ancestors=True)
    assert store.sessions.get(SessionId("worker")).session_key == "cli:worker"
    assert store.sessions.get(SessionId("chat")).session_key == ROUTE["session_key"]
    _session(store, "w", "subagent", said=False)
    _compress(store, "w", "w-c1", "subagent")
    store.routing.record_session_peer("w-c1", source="cli", user_id="u", session_key="cli:w", chat_id="w",
                                      chat_type="dm", include_compression_ancestors=True)
    assert store.sessions.get(SessionId("w")).session_key == "cli:w"


def test_a_compression_parent_with_only_a_markerless_worker_child_reopens(store: Any):
    """Stands in for ``tests/persistence_sqlite/conversation_store/test_compression_lineage_guard.py`` (main
    8699aff6c44): a chat's markerless worker row is no published continuation."""
    _session(store, "chat", "telegram", **ROUTE)
    _worker_row(store, "chat", "worker")
    store.sessions.end(SessionId("chat"), "compression")
    assert store.lineage.reopen_orphaned_compression(SessionId("chat"))


def test_the_picker_neither_matches_nor_ranks_by_a_chats_worker_rows(store: Any):
    """Stands in for ``tests/persistence_sqlite/conversation_store/test_compression_chain_projection.py``
    ``::test_search_only_matches_the_chats_own_segments`` and ``::test_new_worker_activity_does_not_promote_the_chat``."""
    _session(store, "chat", "telegram", **ROUTE)
    _compress(store, "chat", "chat-c1", "telegram")
    _session(store, "other", "telegram")
    _worker_row(store, "chat", "worker")
    store.sessions.set_title(SessionId("worker"), "side job")
    now = time.time()
    for sid, age in (("chat", 40), ("chat-c1", 30), ("other", 20), ("worker", 10)):
        store.sessions.touch_activity(SessionId(sid), at=now - age)

    def listed(**query: Any) -> list[str]:
        rows = store.sessions.list_sessions(SessionQuery(order=SessionOrder.LAST_ACTIVE, **query), SessionWindow(limit=5))
        return [str(e.session.session_id) for e in rows]

    assert listed(id_query="worker") == [] and listed(search_text="side job") == []
    assert listed()[0] == "other"
