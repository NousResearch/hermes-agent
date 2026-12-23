"""The incoming user message carries its durable ``message_uid`` before the turn's first flush.

``pre_llm_call`` and a turn-start ``compress()`` both run before the turn-start flush writes the user row.
They must already see the uid that row is written with, so an engine (or plugin) can tie the message it
summarised or observed to the stored row instead of matching on content.
"""

from __future__ import annotations

import os
import re
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from agent.context_engine import ContextEngine
from persistence.conversation.messages import ConversationRequest
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_holder import raw_holder
from tests.fixtures.storage_read import conversation
from tests.fixtures.storage_seed import seed_messages, seed_session

UID_RE = re.compile(r"^[0-9a-f]{32}$")
PROMPT = "the incoming prompt"


class _CompactsAtTurnStart(ContextEngine):
    """Asks for compaction once (the first ``should_compress`` call is the turn-start preflight) and records
    what ``compress()`` receives; returns a summary plus the last two messages."""

    last_prompt_tokens = 0
    threshold_tokens = 1_000_000
    context_length = 2_000_000
    protect_first_n = 0
    protect_last_n = 0

    def __init__(self) -> None:
        self.compress_input = None
        self._last_compress_aborted = False
        self._last_summary_error = None
        self.compression_count = 0

    @property
    def name(self) -> str:
        return "compacts-at-turn-start"

    def update_from_response(self, usage):
        pass

    def should_compress(self, prompt_tokens=None):
        return self.compress_input is None

    def compress(self, messages, current_tokens=None, focus_topic=None, force=False):
        self.compress_input = [dict(m) for m in messages]
        summary = {"role": "user", "content": "[CONTEXT COMPACTION] summary of prior turns"}
        return [summary] + [dict(m) for m in messages[-2:]]

    def _record_compression_failure_cooldown(self, *a, **k):
        pass


def _make_agent(store, session_id):
    with (
        patch.dict(os.environ, {"OPENROUTER_API_KEY": "test-key"}),
        patch("model_tools.get_tool_definitions", return_value=[]),
        patch("agent.process_bootstrap.OpenAI"),
        patch("agent.model_metadata.fetch_model_metadata", return_value={}),
    ):
        from run_agent import AIAgent

        agent = AIAgent(
            api_key="test-key", base_url="https://openrouter.ai/api/v1", model="test/model", quiet_mode=True,
            persistence=store, session_id=session_id, skip_context_files=True, skip_memory=True,
        )
    agent.client = MagicMock()
    reply = SimpleNamespace(content="the answer", tool_calls=None)
    agent.client.chat.completions.create.return_value = SimpleNamespace(
        choices=[SimpleNamespace(message=reply, finish_reason="stop")], model="test/model", usage=None)
    agent._cached_system_prompt = "You are helpful."
    agent.compression_enabled = True
    agent.context_compressor = _CompactsAtTurnStart()
    return agent


@pytest.fixture()
def store(tmp_path):
    with open_persistence(profile_scope(home=tmp_path)) as handle:
        yield handle


@pytest.fixture(autouse=True)
def _no_background_titles(monkeypatch):
    monkeypatch.setattr("agent.title_generator.maybe_auto_title", lambda *a, **k: None)


def _run_turn_that_compacts_at_start(store, monkeypatch, *, in_place, override=False):
    """One turn on a seeded session whose engine compacts at turn start -> (agent, seeded session id, live
    text, what the pre_llm_call hook was handed)."""
    from hermes_cli import plugins

    hook_histories = []
    monkeypatch.setitem(plugins.get_plugin_manager()._hooks, "pre_llm_call",
                        [lambda **kw: hook_histories.append([dict(m) for m in kw["conversation_history"]])])
    sid = f"20261201_turn_start_{'inplace' if in_place else 'rotate'}_{int(override)}"
    seed_session(store, sid, "cli", model="test/model")
    seed_messages(store, sid, *({"role": "user" if i % 2 == 0 else "assistant", "content": f"seed msg {i}"}
                                for i in range(4)))
    history = conversation(store, sid, ConversationRequest(repair_alternation=True))
    agent = _make_agent(store, sid)
    agent.compression_in_place = in_place
    # The gateway shape: the live message carries an API-only note, the row stores the clean text.
    live = f"[System note: api-only]\n\n{PROMPT}" if override else PROMPT
    kwargs = {"persist_user_message": PROMPT} if override else {}

    agent.run_conversation(live, conversation_history=history, task_id=sid, **kwargs)
    return agent, sid, live, hook_histories


@pytest.mark.parametrize("in_place, override", [(True, False), (False, False), (True, True), (False, True)],
                         ids=["in_place", "rotation", "persist_override", "rotation_persist_override"])
def test_turn_start_compress_and_pre_llm_call_see_the_uid_the_user_row_is_written_with(
        store, monkeypatch, in_place, override):
    agent, sid, live, hook_histories = _run_turn_that_compacts_at_start(
        store, monkeypatch, in_place=in_place, override=override)

    incoming = agent.context_compressor.compress_input[-1]
    assert incoming["content"] == live
    assert UID_RE.match(incoming.get("message_uid") or ""), incoming
    uid = incoming["message_uid"]
    # The pre_llm_call hook ran before compaction and saw the same dict.
    assert [m.get("message_uid") for m in hook_histories[0] if m.get("content") == live] == [uid]
    # In the session the turn committed to (the rotated child, or the same session in place), exactly one
    # ACTIVE row carries that uid: the turn's user row.
    assert (agent.session_id == sid) is in_place
    with raw_holder(store)._read_ctx() as conn:
        rows = [dict(r) for r in conn.execute(
            "SELECT role FROM messages WHERE session_id = ? AND active = 1 AND message_uid = ?",
            (agent.session_id, uid))]
    assert rows == [{"role": "user"}]


def test_rotation_at_turn_start_stores_the_prompt_under_one_uid(store, monkeypatch):
    """Rotation writes the incoming prompt twice: into the session it closes and into the child it opens.
    Both rows are the same logical message, so they carry one uid."""
    agent, sid, live, _ = _run_turn_that_compacts_at_start(store, monkeypatch, in_place=False)

    assert agent.session_id != sid  # the turn did rotate: there are two sessions to compare
    with raw_holder(store)._read_ctx() as conn:
        copies = [dict(r) for r in conn.execute(
            "SELECT session_id, message_uid FROM messages WHERE role = 'user' AND content = ? ORDER BY id",
            (live,))]
    assert {c["session_id"] for c in copies} == {sid, agent.session_id}
    assert len({c["message_uid"] for c in copies}) == 1, copies
