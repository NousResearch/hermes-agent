"""The count toward the next skill review belongs to the chat, not to the agent object serving it.

Real ``AIAgent``, real store and real review forks; the model is a loopback HTTP server.
"""

from __future__ import annotations

import json
import os
import sqlite3
import threading
import time
from contextlib import closing
from pathlib import Path

import pytest

import hermes_yaml as yaml
from persistence.conversation.lineage import CompressionChild
from persistence.conversation.messages import NewMessage
from persistence_assembly import open_persistence, profile_scope
from tests.fakes.fake_llm_provider import FakeLLMServer, Text, ToolCall
from tests.fixtures.storage_read import conversation

SKILL_REVIEW = "the skill library should change"


@pytest.fixture(autouse=True)
def _due_at_the_interval_alone(monkeypatch):
    """These tests are about the count itself, so a user's reply does not bring the review forward."""
    monkeypatch.setattr("agent.review_signals._ANSWERED_SHARE", 1)


class _Chat:
    """One stored chat, a skill review due every 3 model calls. Every ``say`` is a new agent, as after exit and resume."""

    def __init__(self, server, *, interval=3, reviews=True):
        self.server, self.sid, self.store = server, "chat", open_persistence(profile_scope())
        (Path(os.environ["HERMES_HOME"]) / "config.yaml").write_text(yaml.safe_dump({
            "skills": {"creation_nudge_interval": interval},
            "auxiliary": {"background_review": {"enabled": reviews}, "title_generation": {"enabled": False}},
        }), encoding="utf-8")

    def resume(self):
        from run_agent import AIAgent
        self.agent = AIAgent(api_key="k", base_url=self.server.base_url, model="fake-model", quiet_mode=True,
                             skip_context_files=True, skip_memory=True, enabled_toolsets=["skills"],
                             persistence=self.store, session_id=self.sid)

    def say(self, calls, *, fresh=True, tool="skills_list", args=None):
        """One turn of ``calls`` model calls; returns how many skill reviews it started."""
        if fresh:
            self.resume()
        before = self.reviews()
        self.server.push(*[ToolCall(tool, args or {"category": f"c{i}"}) for i in range(calls - 1)], Text("ok"))
        self.agent.run_conversation("go", conversation_history=conversation(self.store, self.sid))
        for thread in threading.enumerate():
            if thread.name == "bg-review":
                thread.join(30)
        return self.reviews() - before

    def reviews(self):
        return sum(SKILL_REVIEW in json.dumps(r["messages"][-1]) for r in self.server.main_requests())

    def rows(self):
        return {e.key: e.value for e in self.store.state_meta.list_prefix("skill_review.")}


@pytest.fixture
def server():
    with FakeLLMServer(default_text="Nothing to save.") as running:
        yield running


def test_a_chat_resumed_before_every_turn_is_reviewed_on_the_same_turns_as_one_left_open(server):
    turns = [2, 2, 1, 1, 1, 4, 1]
    resumed = _Chat(server)
    assert [resumed.say(calls) for calls in turns] == [0, 1, 0, 0, 1, 1, 0]
    left_open = _Chat(server)
    left_open.sid = "open"
    assert [left_open.say(calls, fresh=n == 0) for n, calls in enumerate(turns)] == [0, 1, 0, 0, 1, 1, 0]
    assert resumed.rows() == {"skill_review.count.v1.chat": "1", "skill_review.count.v1.open": "1"}


def test_the_count_follows_a_compacted_chat_but_not_a_new_one_and_goes_with_the_chat(server):
    chat = _Chat(server)
    assert chat.say(2) == 0
    chat.store.lineage.publish_compression_child(
        "chat", CompressionChild(session_id="tip", source="cli"), [NewMessage("user", "summary")], require_compression_lease=False)
    chat.sid = "tip"
    assert chat.say(1) == 1
    assert chat.say(2) == 0
    # /new on the same agent: the old chat's two calls stay with the old chat.
    chat.sid = chat.agent.session_id = "new"
    chat.agent.reset_session_state()
    assert chat.say(1, fresh=False) == 0
    assert chat.rows() == {"skill_review.count.v1.chat": "2", "skill_review.count.v1.new": "1"}
    chat.store.sessions.delete("new", media_root=Path(os.environ["HERMES_HOME"]))
    assert list(chat.rows()) == ["skill_review.count.v1.chat"]


def test_a_busy_store_does_not_hold_the_turn_and_the_restart_is_kept(server):
    from agent.review_signals import load_skill_review_count, restart_skill_review_count

    chat = _Chat(server)
    assert chat.say(2) == 0
    load_skill_review_count(chat.agent)
    with closing(sqlite3.connect(Path(os.environ["HERMES_HOME"]) / "state.db", isolation_level=None)) as other:
        other.execute("BEGIN IMMEDIATE")
        started = time.monotonic()
        restart_skill_review_count(chat.agent)
        waited = time.monotonic() - started
        assert chat.rows() == {"skill_review.count.v1.chat": "2"}
        other.execute("ROLLBACK")
    assert waited < 10  # the store's own patience is 20 s
    assert chat.say(2, fresh=False) == 0
    assert chat.rows() == {"skill_review.count.v1.chat": "2"}
    assert chat.say(1) == 1


def test_a_skill_write_restarts_the_count_for_the_next_resume(server):
    chat = _Chat(server)
    assert chat.say(2) == 0
    # The first of these two calls writes a skill (refused: no such skill), so one call counts.
    assert chat.say(2, tool="skill_manage", args={"operations": [
        {"name": "missing", "action": "patch", "old_string": "a", "new_string": "b"}]}) == 0
    assert chat.say(1) == 0
    assert chat.say(1) == 1


@pytest.mark.parametrize("off", [{"interval": 0}, {"reviews": False}])
def test_reviews_turned_off_store_nothing(server, off):
    chat = _Chat(server, **off)
    assert [chat.say(2) for _ in range(3)] == [0, 0, 0]
    assert chat.rows() == {}
