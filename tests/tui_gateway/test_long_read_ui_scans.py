"""``session.list``, ``session.most_recent``, ``insights.get``, a cold resume's transcript read and a synchronous cold
resume's history read serve their scans from ``open_long_read``'s side reader, so none of them waits on the gateway
store's writer mutex, and each frees its long-read slot when it returns."""

from __future__ import annotations

import pytest

from hermes_constants import reset_hermes_home_override, set_hermes_home_override
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_holder import count_reader_opens, long_reads_held, while_writer_mutex_held
from tests.fixtures.storage_seed import seed_messages, seed_session
from tui_gateway import resume, server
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
    return count_reader_opens(monkeypatch)


def _call(method, params=None):
    response = server._methods[method](1, params or {})
    assert "error" not in response, response.get("error")
    return response["result"]


@pytest.mark.requires_wal
def test_session_list_reads_while_the_writer_mutex_is_held(store, monkeypatch, reader_opens):
    result = while_writer_mutex_held(store, monkeypatch, lambda: _call("session.list"))
    assert [row["id"] for row in result["sessions"]] == ["s1"]
    assert len(reader_opens) == 1
    assert long_reads_held(store) == 0


@pytest.mark.requires_wal
def test_session_most_recent_reads_while_the_writer_mutex_is_held(store, monkeypatch, reader_opens):
    result = while_writer_mutex_held(store, monkeypatch, lambda: _call("session.most_recent"))
    assert result["session_id"] == "s1"
    assert len(reader_opens) == 1
    assert long_reads_held(store) == 0


@pytest.mark.requires_wal
def test_insights_get_reads_while_the_writer_mutex_is_held(store, monkeypatch, reader_opens):
    result = while_writer_mutex_held(store, monkeypatch, lambda: _call("insights.get"))
    assert (result["sessions"], result["messages"]) == (1, 1)
    assert len(reader_opens) == 1
    assert long_reads_held(store) == 0


@pytest.mark.requires_wal
@pytest.mark.parametrize("model_history_only", [False, True], ids=["full", "model-only"])
def test_resume_transcript_reads_while_the_writer_mutex_is_held(store, monkeypatch, reader_opens, model_history_only):
    seed_session(store, "r1", "cli")
    seed_messages(store, "r1", {"role": "user", "content": "asked"}, {"role": "assistant", "content": "answer"},
                  {"role": "user", "content": "never drained", "display_metadata": {"_queued_prompt": 1}})
    assert store.sessions.retire_undrained_queue_rows("r1") == 1

    raw, display, prefix = while_writer_mutex_held(
        store, monkeypatch, lambda: _load_resume_transcript(
            store, "r1", max_resume_messages=20_000, model_history_only=model_history_only))

    assert [m["content"] for m in raw] == ["asked", "answer"]
    assert [m["content"] for m in display] == ([] if model_history_only else ["asked", "answer"])
    assert prefix == []
    assert len(reader_opens) == 1
    assert long_reads_held(store) == 0


@pytest.mark.requires_wal
@pytest.mark.parametrize("omit_messages", [False, True], ids=["full", "omit-messages"])
def test_resume_history_reads_while_the_writer_mutex_is_held(store, monkeypatch, reader_opens, omit_messages):
    seed_session(store, "r1", "cli")
    seed_messages(store, "r1", {"role": "user", "content": "asked"}, {"role": "assistant", "content": "answer"},
                  {"role": "user", "content": "never drained", "display_metadata": {"_queued_prompt": 1}})
    assert store.sessions.retire_undrained_queue_rows("r1") == 1
    retirements = []
    monkeypatch.setattr(type(store.sessions), "retire_undrained_queue_rows",
                        lambda self, sid: retirements.append((self is store.sessions, sid, len(reader_opens))) or 0)

    raw, display, prefix = while_writer_mutex_held(
        store, monkeypatch, lambda: resume.read_history(store, "r1", omit_messages=omit_messages))

    assert [m["content"] for m in raw] == ["asked", "answer"]
    assert [m["content"] for m in display] == ([] if omit_messages else ["asked", "answer"])
    assert prefix == []
    assert retirements == [(True, "r1", 0)]
    assert len(reader_opens) == 1
    assert long_reads_held(store) == 0
