"""Explicit discovery of Kanban worker transcripts (#158373)."""

import json
from types import SimpleNamespace

import pytest

from agent.inline_tool_executors import INLINE_TOOL_EXECUTORS, InlineToolContext
from persistence_assembly import open_persistence, open_persistence_reader, profile_scope
from tests.fixtures.storage_seed import seed_messages, seed_session
from tools.session_search_tool import session_search


@pytest.fixture
def db(tmp_path):
    with open_persistence(profile_scope(home=tmp_path), eager=True) as handle:
        yield handle


@pytest.fixture
def persistence(tmp_path, db):
    with open_persistence_reader(tmp_path) as handle:
        yield handle


def test_kanban_discovery_scopes_titles_messages_and_retry(db, persistence):
    for source in ("kanban", "cli", "subagent", "tool"):
        seed_session(db, source, source, title=f"{source} notebook")
        seed_messages(db, source, {"role": "assistant", "content": "Freezer audit scheduled."})

    def hits(query, **kwargs):
        result = json.loads(session_search(query=query, persistence=persistence, **kwargs))
        assert result["success"]
        return [row["session_id"] for row in result["results"]]

    assert hits("freezer") == ["cli"]
    assert hits("kanban notebook") == []
    assert hits("freezer", kanban_only=True) == ["kanban"]
    assert hits("kanban notebook", kanban_only=True) == ["kanban"]
    assert hits("cli notebook", kanban_only=True) == []
    assert hits("When is the freezer audit or inspection?", kanban_only=True) == ["kanban"]
    assert hits("freezer", kanban_only=True, exclude_session_ids=["kanban"]) == []
    assert hits("freezer", kanban_only=True, current_session_id="kanban") == []


def test_kanban_discovery_filters_before_scan_limit(db, persistence):
    seed_session(db, "work", "kanban")
    seed_messages(db, "work", {"role": "assistant", "content": "Rollout plan"})
    seed_session(db, "chat", "cli")
    seed_messages(db, "chat", *({"role": "user", "content": "Rollout"} for _ in range(305)))
    agent = SimpleNamespace(_get_session_db_for_recall=lambda: db, persistence=persistence, session_id="live")
    ctx = InlineToolContext(effective_task_id="task", tool_call_id="call")
    result = json.loads(INLINE_TOOL_EXECUTORS["session_search"](
        agent, {"query": "rollout", "sort": "newest", "limit": 1, "kanban_only": True}, ctx))
    assert [row["session_id"] for row in result["results"]] == ["work"]


def test_kanban_only_requires_discovery(persistence):
    for args in ({}, {"session_id": "chat"}, {"session_id": "chat", "query": "audit"}):
        result = json.loads(session_search(persistence=persistence, kanban_only=True, **args))
        assert not result["success"] and "kanban_only" in result["error"]
