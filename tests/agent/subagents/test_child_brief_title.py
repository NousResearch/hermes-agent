"""Subagent children are titled from their brief at creation (derived provenance, D4)."""
import json
import threading
from types import SimpleNamespace

import pytest

from tests.fixtures.storage_read import session_row


class _Sessions:
    def __init__(self, existing=()):
        self.calls = []
        self.existing = set(existing)

    def set_auto_title(self, session_id, title, *, source):
        self.calls.append((str(session_id), title, source))
        if title in self.existing:
            raise ValueError(f"Title '{title}' is already in use by session other")
        self.existing.add(title)
        return True


def _child(sessions, session_id="abc123def456"):
    return SimpleNamespace(persistence=SimpleNamespace(sessions=sessions), session_id=session_id)


def test_brief_title_is_first_line_collapsed_and_truncated():
    from agent.subagents.child_run import _title_child_transcript

    sessions = _Sessions()
    _title_child_transcript(_child(sessions, "s1"), "\n  First   line\t of brief  \nsecond line")
    assert sessions.calls[0][1] == "First line of brief"

    sessions = _Sessions()
    _title_child_transcript(_child(sessions, "s2"), "x" * 150)
    title = sessions.calls[0][1]
    assert len(title) == 100 and title == "x" * 100

    from persistence.conversation.sessions import TitleSource

    assert sessions.calls[0][2] is TitleSource.DERIVED


def test_no_brief_text_keeps_today_untitled_behavior():
    from agent.subagents.child_run import _title_child_transcript

    for brief in (None, "", "   \n\t \n"):
        sessions = _Sessions()
        _title_child_transcript(_child(sessions), brief)
        assert sessions.calls == []


def test_collision_retries_with_first_six_of_session_id():
    from agent.subagents.child_run import _title_child_transcript

    sessions = _Sessions(existing={"Shared brief"})
    _title_child_transcript(_child(sessions, "abc123def456"), "Shared brief")
    assert [c[1] for c in sessions.calls] == ["Shared brief", "Shared brief (abc123)"]


def test_collision_suffix_stays_within_max_title_length():
    from agent.subagents.child_run import _title_child_transcript

    long_brief = "y" * 120
    sessions = _Sessions(existing={"y" * 100})
    _title_child_transcript(_child(sessions, "zz9999"), long_brief)
    assert len(sessions.calls[0][1]) == 100
    assert sessions.calls[1][1].endswith(" (zz9999)")
    assert len(sessions.calls[1][1]) <= 100


def test_user_title_precedence_is_left_alone():
    """set_auto_title returns False (no exception) when a higher-authority title holds the row."""

    class _Held(_Sessions):
        def set_auto_title(self, session_id, title, *, source):
            self.calls.append((str(session_id), title, source))
            return False

    from agent.subagents.child_run import _title_child_transcript

    sessions = _Held()
    _title_child_transcript(_child(sessions), "Brief")
    assert len(sessions.calls) == 1, "a held title is not retried with a suffix"


def _parent(db, session_id, on_progress):
    return SimpleNamespace(
        _session_db=db,
        session_id=session_id,
        provider="custom",
        base_url="http://127.0.0.1:9/v1",
        api_key="synthetic-unused-key",
        model="synthetic-model",
        api_mode="chat_completions",
        platform="cli",
        providers_allowed=None,
        providers_ignored=None,
        providers_order=None,
        provider_sort=None,
        _delegate_depth=0,
        _active_children=[],
        _active_children_lock=threading.Lock(),
        _print_fn=None,
        thinking_callback=None,
        request_overrides={},
        reasoning_config=None,
        prefill_messages=None,
        enabled_toolsets=["file"],
        disabled_toolsets=[],
        tool_progress_callback=on_progress,
    )


@pytest.fixture
def offline_children(monkeypatch):
    monkeypatch.setattr("agent.model_metadata.get_model_context_length", lambda *a, **kw: 128000)
    monkeypatch.setattr("agent.context_compressor.get_model_context_length", lambda *a, **kw: 128000)

    def no_model_call(*args, **kwargs):
        pytest.fail("A child-title test must not call a model")

    monkeypatch.setattr("openai.resources.chat.completions.Completions.create", no_model_call)


@pytest.mark.asyncio
async def test_child_row_is_titled_from_brief_at_creation(tmp_path, monkeypatch, offline_children):
    from tests.gateway.test_stored_history_mount import _connect
    from agent.subagents.spawn import _build_child_agent

    connection, parent_ref = await _connect(tmp_path, monkeypatch, "sub-1")
    parent = _parent(connection.authority.persistence, parent_ref.session_id, lambda *a, **k: None)
    child = _build_child_agent(
        task_index=0,
        goal="Audit the router table\nand report the slow paths",
        context=None,
        toolsets=["file"],
        model=None,
        max_iterations=2,
        task_count=1,
        parent_agent=parent,
    )
    row = session_row(connection.authority.persistence, child.session_id)
    assert row["source"] == "subagent"
    assert row["title"] == "Audit the router table"
    assert row["title_source"] == "derived"
    assert row["display_name"] is None, "display_name is messaging identity and must stay untouched"
    assert json.loads(row["model_config"]) == {"_delegate_from": parent_ref.session_id}
