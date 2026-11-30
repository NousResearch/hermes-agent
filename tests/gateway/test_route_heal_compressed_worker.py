"""A stale route naming a subagent row whose run compressed is healed off the continuation, not onto it.

The route self-heal follows a compressed row to its tip before it acts, so the ownership check must read
the tip: compression copies ``created_source`` (and a delegate's ``_delegate_from``) onto it, and a route
left on the worker would otherwise land the next message in the worker's transcript. Real
``SessionStore`` + the store it opens through the storage interface.
"""

from dataclasses import replace

import pytest

from gateway.config import GatewayConfig, Platform
from gateway.session import SessionSource, SessionStore
from persistence.conversation.lineage import CompressionChild
from persistence.conversation.messages import NewMessage
from tests.fixtures.storage_seed import seed_messages, seed_session

_SOURCE = SessionSource(platform=Platform.TELEGRAM, user_id="1", chat_id="1", chat_type="dm")


def _compress(db, sid: str, model_config: dict) -> str:
    tip = sid + "-c1"
    assert db.coordination.try_acquire_compression_lock(session_id=sid, holder="holder", ttl_seconds=60)
    db.lineage.publish_compression_child(
        sid, CompressionChild(session_id=tip, source="subagent", system_prompt="p", model_config=model_config),
        [NewMessage.from_live({"role": "user", "content": "summary"})], compression_lock_holder="holder")
    return tip


@pytest.mark.parametrize("marked", [False, True], ids=["markerless", "marked"])
def test_a_worker_that_compressed_under_a_stale_route_never_keeps_the_chat(tmp_path, marked):
    store = SessionStore(tmp_path / "sessions", GatewayConfig())
    db = store.persistence
    try:
        entry = store.get_or_create_session(_SOURCE)
        parent = entry.session_id
        seed_messages(db, parent, {"role": "user", "content": "host apps on the cluster"})
        worker = parent + "-worker"
        config = {"_delegate_from": parent} if marked else {}
        seed_session(db, worker, "subagent", parent_session_id=parent, model_config=config)
        with store._lock:  # the capture: the route names the worker, written without switch_session
            store._entries[entry.session_key] = replace(entry, session_id=worker)
            store._save()

        tip = _compress(db, worker, config)

        assert db.sessions.get(tip).created_source == "subagent"
        assert store.get_or_create_session(_SOURCE).session_id == parent
    finally:
        db.close()


def test_a_worker_the_chat_adopted_keeps_its_compression_tip(tmp_path):
    store = SessionStore(tmp_path / "sessions", GatewayConfig())
    db = store.persistence
    try:
        entry = store.get_or_create_session(_SOURCE)
        worker = entry.session_id + "-worker"
        seed_session(db, worker, "subagent", parent_session_id=entry.session_id)
        assert store.switch_session(entry.session_key, worker) is not None

        tip = _compress(db, worker, {"_chat_adopted": True})

        assert store.get_or_create_session(_SOURCE).session_id == tip
    finally:
        db.close()


def test_a_named_profiles_worker_tip_is_checked_in_that_profiles_store(tmp_path, monkeypatch):
    """The tip is not in the route index yet, so only the route key names the store that holds it."""
    from hermes_cli.profiles import get_profile_dir

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("HERMES_BASE_HOME", str(tmp_path))
    import gateway.run as gw
    monkeypatch.setattr(gw, "_hermes_home", tmp_path)
    home = get_profile_dir("alpha")
    home.mkdir(parents=True)
    (home / "config.yaml").write_text("{}\n")
    store = SessionStore(tmp_path / "sessions", GatewayConfig(multiplex_profiles=True))
    source = replace(_SOURCE, profile="alpha")
    try:
        entry = store.get_or_create_session(source)
        db = store._persistence_for_key(entry.session_key)
        assert db is not None and db is not store.persistence
        parent = entry.session_id
        seed_messages(db, parent, {"role": "user", "content": "host apps on the cluster"})
        worker = parent + "-worker"
        seed_session(db, worker, "subagent", parent_session_id=parent)
        with store._lock:
            store._entries[entry.session_key] = replace(entry, session_id=worker)
            store._save()

        _compress(db, worker, {})

        assert store.get_or_create_session(source).session_id == parent
    finally:
        store.close_all_db_handles()
