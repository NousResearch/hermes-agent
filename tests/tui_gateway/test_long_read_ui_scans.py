"""``session.list``, ``session.most_recent``, ``insights.get`` and a cold resume's transcript read serve their scans
from ``open_long_read``'s side reader, so none of them waits on the gateway store's writer mutex, and each frees its
long-read slot when it returns."""

from __future__ import annotations

import threading

import pytest

import persistence_assembly
from hermes_constants import reset_hermes_home_override, set_hermes_home_override
from persistence.sqlite._state import readpool
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_holder import raw_holder
from tests.fixtures.storage_seed import seed_messages, seed_session
from tui_gateway import server
from tui_gateway.session_registry import _load_resume_transcript


@pytest.fixture
def store(tmp_path, monkeypatch):
    home = tmp_path / "hermes-home"
    home.mkdir()
    token = set_hermes_home_override(home)
    db = open_persistence(profile_scope(home=home), eager=True)
    monkeypatch.setattr(server, "_hermes_home", home)
    monkeypatch.setattr(server, "_db", db)
    monkeypatch.setattr(server, "_db_error", None)
    try:
        seed_session(db, "s1", "cli")
        seed_messages(db, "s1", {"role": "user", "content": "hello"})
        yield db
    finally:
        db.close()
        reset_hermes_home_override(token)


@pytest.fixture
def reader_opens(monkeypatch):
    opens = []
    real = persistence_assembly.open_persistence_reader

    def counting(*args, **kwargs):
        opens.append(kwargs)
        return real(*args, **kwargs)

    monkeypatch.setattr(persistence_assembly, "open_persistence_reader", counting)
    return opens


def _long_reads_held(db) -> int:
    path = persistence_assembly.store_location(db.scope)
    assert path is not None
    return readpool._read_budget_for(path).long_reads()


def _while_writer_mutex_held(db, monkeypatch, read):
    holder = raw_holder(db)
    monkeypatch.setattr(holder, "_checkout_read_conn", lambda: None)
    held, read_done, timed_out = threading.Event(), threading.Event(), threading.Event()

    def hold_writer():
        with holder._lock:
            held.set()
            if not read_done.wait(10):
                timed_out.set()

    writer = threading.Thread(target=hold_writer, daemon=True)
    writer.start()
    try:
        assert held.wait(10)
        result = read()
    finally:
        read_done.set()
        writer.join(10)
    assert not timed_out.is_set(), "the read waited for the writer mutex"
    return result


def _call(method, params=None):
    response = server._methods[method](1, params or {})
    assert "error" not in response, response.get("error")
    return response["result"]


@pytest.mark.requires_wal
def test_session_list_reads_while_the_writer_mutex_is_held(store, monkeypatch, reader_opens):
    result = _while_writer_mutex_held(store, monkeypatch, lambda: _call("session.list"))
    assert [row["id"] for row in result["sessions"]] == ["s1"]
    assert len(reader_opens) == 1
    assert _long_reads_held(store) == 0


@pytest.mark.requires_wal
def test_session_most_recent_reads_while_the_writer_mutex_is_held(store, monkeypatch, reader_opens):
    result = _while_writer_mutex_held(store, monkeypatch, lambda: _call("session.most_recent"))
    assert result["session_id"] == "s1"
    assert len(reader_opens) == 1
    assert _long_reads_held(store) == 0


@pytest.mark.requires_wal
def test_insights_get_reads_while_the_writer_mutex_is_held(store, monkeypatch, reader_opens):
    result = _while_writer_mutex_held(store, monkeypatch, lambda: _call("insights.get"))
    assert (result["sessions"], result["messages"]) == (1, 1)
    assert len(reader_opens) == 1
    assert _long_reads_held(store) == 0


@pytest.mark.requires_wal
@pytest.mark.parametrize("model_history_only", [False, True], ids=["full", "model-only"])
def test_resume_transcript_reads_while_the_writer_mutex_is_held(store, monkeypatch, reader_opens, model_history_only):
    seed_session(store, "r1", "cli")
    seed_messages(store, "r1", {"role": "user", "content": "asked"}, {"role": "assistant", "content": "answer"},
                  {"role": "user", "content": "never drained", "display_metadata": {"_queued_prompt": 1}})
    assert store.sessions.retire_undrained_queue_rows("r1") == 1

    raw, display, prefix = _while_writer_mutex_held(
        store, monkeypatch, lambda: _load_resume_transcript(store, "r1", model_history_only=model_history_only))

    assert [m["content"] for m in raw] == ["asked", "answer"]
    assert [m["content"] for m in display] == ([] if model_history_only else ["asked", "answer"])
    assert prefix == []
    assert len(reader_opens) == 1
    assert _long_reads_held(store) == 0
