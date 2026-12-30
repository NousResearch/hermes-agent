"""H1: optional mission prefix (HERMES_CHILD_TITLE_PREFIX) on brief-derived child titles."""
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


def test_prefix_is_prepended_to_the_brief_title(monkeypatch):
    from agent.subagents.child_run import _title_child_transcript

    monkeypatch.setenv("HERMES_CHILD_TITLE_PREFIX", "mission demo — ")
    sessions = _Sessions()
    _title_child_transcript(_child(sessions, "s1"), "\n  First   line\t of brief  \nsecond line")
    assert sessions.calls[0][1] == "mission demo — First line of brief"


def test_default_is_byte_identical_to_the_unprefixed_title(monkeypatch):
    from agent.subagents.child_run import _title_child_transcript

    for value in (None, "", "   "):
        if value is None:
            monkeypatch.delenv("HERMES_CHILD_TITLE_PREFIX", raising=False)
        else:
            monkeypatch.setenv("HERMES_CHILD_TITLE_PREFIX", value)
        sessions = _Sessions()
        _title_child_transcript(_child(sessions), "First line of brief")
        assert sessions.calls[0][1] == "First line of brief"


def test_prefix_and_brief_share_the_head_cut(monkeypatch):
    from agent.subagents.child_run import _title_child_transcript

    monkeypatch.setenv("HERMES_CHILD_TITLE_PREFIX", "mission demo — ")
    sessions = _Sessions()
    _title_child_transcript(_child(sessions, "s2"), "x" * 150)
    title = sessions.calls[0][1]
    assert len(title) == 100
    assert title.startswith("mission demo — xxx")


def test_no_brief_children_stay_untitled_even_with_prefix(monkeypatch):
    from agent.subagents.child_run import _title_child_transcript

    monkeypatch.setenv("HERMES_CHILD_TITLE_PREFIX", "mission demo — ")
    for brief in (None, "", "   \n\t \n"):
        sessions = _Sessions()
        _title_child_transcript(_child(sessions), brief)
        assert sessions.calls == []


def test_collision_suffix_keeps_prefix_and_length(monkeypatch):
    from agent.subagents.child_run import _title_child_transcript

    monkeypatch.setenv("HERMES_CHILD_TITLE_PREFIX", "mission demo — ")
    sessions = _Sessions(existing={"mission demo — Shared brief"})
    _title_child_transcript(_child(sessions, "abc123def456"), "Shared brief")
    assert [c[1] for c in sessions.calls] == [
        "mission demo — Shared brief",
        "mission demo — Shared brief (abc123)",
    ]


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
async def test_child_row_carries_the_mission_prefix_at_creation(tmp_path, monkeypatch, offline_children):
    from tests.gateway.test_stored_history_mount import _connect
    from agent.subagents.spawn import _build_child_agent

    monkeypatch.setenv("HERMES_CHILD_TITLE_PREFIX", "mission demo — ")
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
    assert row["title"] == "mission demo — Audit the router table"
    assert row["title_source"] == "derived"
    assert row["display_name"] is None, "display_name is messaging identity and must stay untouched"
    assert json.loads(row["model_config"]) == {"_delegate_from": parent_ref.session_id}
