"""``resolve_resume_session_id``'s forward walk and the routing lineage CTE never step from a chat onto a row its
subagent created. The compression chain step already refuses that (``_SUBAGENT_CHILD_CLAUSE``), but the forward walk
recognised a subagent child only by its ``_delegate_from`` marker, so a markerless one (a reserved row that lost the
marker, or any row the v33 backfill skips) became the chat's "continuation": resuming the chat opened the subagent,
which the gateway mounts read-only, so every turn failed. The routing CTE had the same gap, so resuming such a row
with ``include_compression_ancestors`` re-keyed the chat's rows onto the subagent's peer."""

import pytest

from persistence.sqlite.conversation._store.compression import publish_compression_child
from persistence.sqlite.conversation._store.messages import append_message, resolve_resume_session_id
from persistence.sqlite.conversation._store.sessions import get_session
from persistence_assembly import open_persistence, open_persistence_reader, profile_scope
from tests.fixtures.storage_holder import raw_holder
from tests.fixtures.storage_seed import seed_session

ROUTE = dict(user_id="u1", session_key="agent:main:telegram:dm:42", chat_id="42", chat_type="dm")


@pytest.fixture
def store(backend, scope_a):
    return backend.open(scope_a)


@pytest.fixture
def db(store):
    return store.holder()


def _say(db, sid, text="x"):
    append_message(db, sid, role="user", content=text)


def _compress(db, parent, child, source):
    publish_compression_child(db, parent_session_id=parent, child_session_id=child, source=source, system_prompt="p",
                              messages=[{"role": "user", "content": "summary"}], require_compression_lease=False)


def _worker_row(store, db, parent, sid, *, relabel=False):
    """A markerless row a subagent created under *parent*, holding its own transcript."""
    seed_session(store, sid, "subagent", parent_session_id=parent)
    if relabel:  # the peer stamp rewrites ``source``; ``created_source`` keeps the provenance
        store.routing.record_session_peer(sid, source="telegram", **ROUTE)
    _say(db, sid, "subagent work")


class TestForwardWalkSkipsSubagentRows:
    @pytest.mark.parametrize("relabel", [False, True])
    def test_a_chat_resumes_itself_not_its_markerless_worker_row(self, store, db, relabel):
        seed_session(store, "chat", "telegram", **ROUTE)
        _say(db, "chat")
        _worker_row(store, db, "chat", "worker", relabel=relabel)
        assert "_delegate_from" not in (get_session(db, "worker").get("model_config") or "")
        assert resolve_resume_session_id(db, "chat") == "chat"

    def test_a_chat_resumes_itself_after_interrupted_compression(self, store, db):
        seed_session(store, "chat", "telegram", **ROUTE)
        _say(db, "chat")
        _worker_row(store, db, "chat", "worker", relabel=True)
        store.sessions.end("chat", "compression")
        assert store.lineage.tip("chat") == "chat"
        assert store.lineage.resolve_resume_target("chat") == "chat"

    def test_an_empty_chat_head_does_not_resume_into_its_worker_row(self, store, db):
        seed_session(store, "chat", "telegram", **ROUTE)
        _worker_row(store, db, "chat", "worker")
        assert resolve_resume_session_id(db, "chat") == "chat"

    def test_a_compressed_chat_resumes_its_tip_not_a_newer_worker_row_under_it(self, store, db):
        seed_session(store, "chat", "telegram", **ROUTE)
        _compress(db, "chat", "chat-c1", "telegram")
        _worker_row(store, db, "chat-c1", "worker")
        assert resolve_resume_session_id(db, "chat") == "chat-c1"

    def test_the_chats_own_continuation_wins_over_a_newer_worker_row(self, store, db):
        seed_session(store, "chat", "telegram", **ROUTE)
        seed_session(store, "cont", "telegram", parent_session_id="chat")
        _say(db, "cont")
        _worker_row(store, db, "chat", "worker")
        db._write_sql("UPDATE sessions SET started_at = started_at + 100 WHERE id = 'worker'")
        assert resolve_resume_session_id(db, "chat") == "cont"

    def test_the_walk_itself_follows_a_workers_own_compression_segments(self, store, db, monkeypatch):
        # The tip lookup normally reaches worker-c1 first; with it failing, the forward walk must not stop at the
        # worker parent (a compression-ended worker's own continuation is exempt from the subagent rule).
        from persistence.sqlite.conversation._store import compression

        seed_session(store, "worker", "subagent")
        _compress(db, "worker", "worker-c1", "subagent")
        _say(db, "worker-c1")

        def _no_tip(*_args):
            raise RuntimeError("tip lookup unavailable")
        monkeypatch.setattr(compression, "get_compression_tip", _no_tip)
        assert resolve_resume_session_id(db, "worker") == "worker-c1"

    def test_a_worker_resumes_itself_not_its_own_markerless_subagent(self, store, db):
        seed_session(store, "worker", "subagent")
        _say(db, "worker")
        _worker_row(store, db, "worker", "nested")
        assert resolve_resume_session_id(db, "worker") == "worker"

    def test_a_workers_own_compression_chain_still_resolves(self, store, db):
        seed_session(store, "worker", "subagent")
        _compress(db, "worker", "worker-c1", "subagent")
        _compress(db, "worker-c1", "worker-c2", "subagent")
        _say(db, "worker-c2")
        assert resolve_resume_session_id(db, "worker") == "worker-c2"

    def test_a_worker_row_the_chat_adopted_is_still_walked(self, store, db):
        seed_session(store, "chat", "telegram", **ROUTE)
        seed_session(store, "adopted", "subagent", parent_session_id="chat", model_config={"_chat_adopted": True})
        _say(db, "adopted")
        assert resolve_resume_session_id(db, "chat") == "adopted"

    def test_a_reader_on_a_store_without_created_source_still_walks(self, tmp_path, monkeypatch):
        with open_persistence(profile_scope(home=tmp_path)) as writer:
            seed_session(writer, "root", "cli")
            seed_session(writer, "cont", "cli", parent_session_id="root")
            _say(raw_holder(writer), "cont")
            raw_holder(writer)._execute_write(lambda conn: (
                conn.execute("DROP INDEX IF EXISTS idx_sessions_local_created_started"),
                conn.execute("ALTER TABLE sessions DROP COLUMN created_source")))
        with open_persistence_reader(tmp_path / "state.db") as reader:
            assert resolve_resume_session_id(raw_holder(reader), "root") == "cont"


class TestRoutingLineageSkipsSubagentRows:
    @pytest.mark.parametrize("relabel", [False, True])
    def test_resuming_a_worker_row_does_not_rekey_the_chat(self, store, db, relabel):
        from persistence.sqlite.gateway import _routes as gateway_mod

        seed_session(store, "chat", "telegram", **ROUTE)
        _worker_row(store, db, "chat", "worker", relabel=relabel)
        store.sessions.end("chat", "compression")
        sql = gateway_mod._COMPRESSION_LINEAGE_CTE + " SELECT id FROM compression_lineage"
        with db._read_ctx() as conn:
            assert sorted(r[0] for r in conn.execute(sql, ("worker",)).fetchall()) == ["worker"]

        store.routing.record_session_peer("worker", source="cli", user_id="u", session_key="cli:worker",
                                          chat_id="worker", chat_type="dm", include_compression_ancestors=True)
        assert get_session(db, "worker")["session_key"] == "cli:worker"
        assert get_session(db, "chat")["session_key"] == ROUTE["session_key"]

    def test_a_workers_own_segments_stay_one_lineage(self, store, db):
        from persistence.sqlite.gateway import _routes as gateway_mod

        seed_session(store, "worker", "subagent")
        _compress(db, "worker", "worker-c1", "subagent")
        sql = gateway_mod._COMPRESSION_LINEAGE_CTE + " SELECT id FROM compression_lineage"
        with db._read_ctx() as conn:
            assert sorted(r[0] for r in conn.execute(sql, ("worker-c1",)).fetchall()) == ["worker", "worker-c1"]
