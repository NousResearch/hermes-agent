"""A turn's writes to its routing entry persist without blocking routing lookups (#158204)."""

import threading
from types import SimpleNamespace

import pytest

import hermes_constants
from gateway.config import GatewayConfig, Platform
from gateway.session import SessionSource, SessionStore
from gateway.session_terminal_cwd import persist_turn_cwd
from tools.terminal_tool import clear_session_cwd, record_session_cwd


@pytest.fixture
def cwd_turn(tmp_path, monkeypatch):
    monkeypatch.setattr(hermes_constants, "get_hermes_home", lambda: tmp_path)
    config = GatewayConfig(write_sessions_json=False)
    sessions_dir = tmp_path / "sessions"
    store = SessionStore(sessions_dir, config)
    entry = store.get_or_create_session(
        SessionSource(platform=Platform.LOCAL, chat_id="s0", chat_type="dm")
    )
    cwd = tmp_path / "workspace"
    cwd.mkdir()
    record_session_cwd(entry.session_key, str(cwd))
    try:
        yield store, entry, cwd
    finally:
        clear_session_cwd(entry.session_key)
        store.close_all_db_handles()


def _restarted_entry(store, entry):
    store.close_all_db_handles()
    restarted = SessionStore(store.sessions_dir, store.config)
    try:
        with restarted._lock:
            return restarted._entry_locked(entry.session_key)
    finally:
        restarted.close_all_db_handles()


def _terminal_cwd(store, entry, cwd):
    persist_turn_cwd(SimpleNamespace(session_store=store), entry.session_key, entry.created_at)
    return lambda saved: saved.metadata.get("terminal_cwd") == str(cwd)


def _room_silence_decision(store, entry, cwd):
    store.set_session_metadata(entry.session_key, "room_silence_decision", {"silent": True})
    return lambda saved: saved.metadata.get("room_silence_decision") == {"silent": True}


def _clear_resume_pending(store, entry, cwd):
    assert store.clear_resume_pending(entry.session_key)
    return lambda saved: not saved.resume_pending


# Each write runs with the routing write held and returns the check a restarted store must pass.
_TURN_WRITES = {
    "terminal_cwd": (None, _terminal_cwd),
    "room_silence_decision": (None, _room_silence_decision),
    "clear_resume_pending": (
        lambda store, entry: store.mark_resume_pending(entry.session_key), _clear_resume_pending),
}


@pytest.mark.parametrize("write", sorted(_TURN_WRITES))
def test_store_lock_is_available_during_turn_write(cwd_turn, monkeypatch, write):
    store, entry, cwd = cwd_turn
    prepare, turn_write = _TURN_WRITES[write]
    if prepare is not None:
        prepare(store, entry)
    routing = store.persistence.routing
    entered = threading.Event()
    release = threading.Event()

    def hold_write(write):
        def wrapped(*args, **kwargs):
            if not entered.is_set():
                entered.set()
                if not release.wait(timeout=10):
                    raise TimeoutError("test did not release the routing write")
            return write(*args, **kwargs)

        return wrapped

    monkeypatch.setattr(
        routing, "upsert_routing_entry", hold_write(routing.upsert_routing_entry)
    )
    monkeypatch.setattr(
        routing, "replace_routing_entries", hold_write(routing.replace_routing_entries)
    )
    outcome = {}

    def run():
        try:
            outcome["check"] = turn_write(store, entry, cwd)
        except BaseException as exc:  # surfaced by the assertion below
            outcome["error"] = exc

    worker = threading.Thread(target=run, daemon=True)
    worker.start()
    try:
        assert entered.wait(timeout=5), "turn write did not reach the routing write"
        assert store._lock.acquire(timeout=2), "turn routing write held the session-store lock"
        store._lock.release()
    finally:
        release.set()
        worker.join(timeout=5)
        assert not worker.is_alive(), "turn write did not finish"
    assert "error" not in outcome, outcome.get("error")
    assert outcome["check"](_restarted_entry(store, entry))


def test_turn_cwd_survives_store_restart(cwd_turn):
    store, entry, cwd = cwd_turn
    check = _terminal_cwd(store, entry, cwd)
    assert check(_restarted_entry(store, entry))
    assert not (store.sessions_dir / "sessions.json").exists()
