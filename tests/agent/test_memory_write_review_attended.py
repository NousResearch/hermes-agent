"""The review initiator is shared by all writes in a review, including model-selected edits.

These tests supply a bound manager to exercise the memory executor and the metadata a
provider receives. Delivery from a detached review fork depends on the mirror in #164161.
"""
from __future__ import annotations

import json
import os
import sys
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import agent.background_review as bg
from agent.inline_tool_executors import INLINE_TOOL_EXECUTORS, InlineToolContext
from agent.memory_manager import MemoryManager
from agent.memory_provider import MemoryProvider
from approval import write_approval
from tools.skill_provenance import (
    reset_current_write_origin,
    reset_review_attended,
    set_current_write_origin,
    set_review_attended,
)

FACT = "Works at Acme as a platform engineer."


class _RecordingProvider(MemoryProvider):
    """External provider that records the ``on_memory_write`` calls it receives."""

    def __init__(self) -> None:
        self.calls: list[dict] = []

    @property
    def name(self) -> str:
        return "recording"

    def is_available(self) -> bool:
        return True

    def initialize(self, session_id: str, **kwargs) -> None:
        pass

    def get_tool_schemas(self):
        return []

    def shutdown(self) -> None:
        pass

    def on_memory_write(self, action, target, content, metadata=None):
        self.calls.append({"action": action, "target": target, "metadata": dict(metadata or {})})


def _agent(**attrs):
    """Memory-tool agent stub; ``_memory_write_origin`` and ``_review_attended`` are what a review fork sets."""
    agent = SimpleNamespace(**{"session_id": "s1", "_parent_session_id": "", "platform": "cli", **attrs})
    agent._build_memory_write_metadata = lambda **kw: bg.build_memory_write_metadata(agent, **kw)
    return agent


def _review_agent(attended: bool, **attrs):
    return _agent(_memory_write_origin="background_review", _memory_write_context="background_review",
                  _review_attended=attended, **attrs)


@contextmanager
def _review_turn(attended: bool):
    """The per-turn context ``turn_context`` binds for a review fork: origin and attendedness."""
    origin = set_current_write_origin("background_review")
    attendedness = set_review_attended(attended)
    try:
        yield
    finally:
        reset_review_attended(attendedness)
        reset_current_write_origin(origin)


def _memory(agent, args):
    return INLINE_TOOL_EXECUTORS["memory"](agent, args, InlineToolContext(effective_task_id=""))


@pytest.fixture
def store(tmp_path, monkeypatch):
    from tools.memory_tool_store import MemoryStore

    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    monkeypatch.setattr("tools.memory_tool.get_memory_dir", lambda: tmp_path)
    memory_store = MemoryStore(memory_char_limit=500, user_char_limit=300)
    memory_store.load_from_disk()
    memory_store.add("memory", FACT)
    return memory_store


class TestMetadata:
    def test_a_foreground_write_carries_no_review_attended(self):
        metadata = bg.build_memory_write_metadata(_agent(_memory_write_origin="assistant_tool"))
        assert metadata["write_origin"] == "assistant_tool"
        assert "review_attended" not in metadata

    @pytest.mark.parametrize("attended", [True, False])
    def test_a_review_write_says_whether_the_user_started_the_review(self, attended):
        metadata = bg.build_memory_write_metadata(_review_agent(attended))
        assert metadata["write_origin"] == metadata["execution_context"] == "background_review"
        assert metadata["review_attended"] is attended

    def test_a_review_fork_without_the_mark_reads_as_unattended(self):
        # A fork no one marked attended (the curator's, say) is an automatic review.
        metadata = bg.build_memory_write_metadata(_agent(_memory_write_origin="background_review"))
        assert metadata["review_attended"] is False


class TestReviewWriteNotifications:
    def test_a_removal_in_a_review_the_user_started_reaches_the_provider_marked_attended(self, store):
        manager, provider = MemoryManager(), _RecordingProvider()
        manager.add_provider(provider)
        manager.initialize_all("s1")  # after HERMES_HOME: bound, so a dropped notification would show
        agent = _review_agent(True, _memory_store=store, _memory_manager=manager)
        with _review_turn(attended=True):
            _memory(agent, {"action": "remove", "target": "memory", "old_text": "Acme"})
        assert [call["action"] for call in provider.calls] == ["remove"]
        metadata = provider.calls[0]["metadata"]
        assert metadata["write_origin"] == "background_review"
        assert metadata["review_attended"] is True
        assert metadata["previous_content"] == FACT

    def test_an_automatic_review_add_reaches_the_provider_marked_unattended(self, store):
        manager, provider = MemoryManager(), _RecordingProvider()
        manager.add_provider(provider)
        manager.initialize_all("s1")
        agent = _review_agent(False, _memory_store=store, _memory_manager=manager)
        with _review_turn(attended=False):
            _memory(agent, {"action": "add", "target": "memory", "content": "Uses Python at work."})
        assert [call["action"] for call in provider.calls] == ["add"]
        metadata = provider.calls[0]["metadata"]
        assert metadata["write_origin"] == "background_review"
        assert metadata["review_attended"] is False

    def test_an_automatic_review_removal_is_held_back_and_never_reaches_the_provider(self, store):
        manager, provider = MemoryManager(), _RecordingProvider()
        manager.add_provider(provider)
        manager.initialize_all("s1")  # after HERMES_HOME: bound, so a dropped notification would show
        agent = _review_agent(False, _memory_store=store, _memory_manager=manager)
        with _review_turn(attended=False):
            result = json.loads(_memory(agent, {"action": "remove", "target": "memory", "old_text": "Acme"}))
        assert result["staged"] is True
        pending = write_approval.get_pending(write_approval.MEMORY, result["pending_id"])
        assert pending is not None and pending["payload"]["old_text"] == "Acme"
        assert provider.calls == []
        assert FACT in store.memory_entries
