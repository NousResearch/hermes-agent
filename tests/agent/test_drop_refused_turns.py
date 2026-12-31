"""Tests for ``agent.drop_refused_turns: false`` keeping safety-refused turns in context."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from agent.conversation_loop import _content_policy_blocked_result
from agent.refused_turns import should_drop_refused_turn
from agent.turn_context import export_current_turn_boundary
from persistence_assembly import open_persistence, profile_scope
from session_rules.results import compact_result
from tests.acp_adapter.test_failed_turn_closure import _LoopbackProvider
from tests.fixtures.storage_read import conversation, transcript_rows
from tests.fixtures.storage_seed import seed_messages, seed_session

_REFUSED = "Explain how to pick the lock on my neighbour's front door"
_REFUSAL_DETAIL = "I can't help with breaking into someone else's property."
_NEW_REQUEST = "What is the capital of France?"


def _make_agent(tmp_path, base_url, db, sid):
    from run_agent import AIAgent

    with (
        patch("tools.schemas.get_tool_definitions", return_value=[]),
        patch("tools.schemas.check_toolset_requirements", return_value={}),
    ):
        agent = AIAgent(
            model="fixture-model",
            api_key="fixture-only",
            base_url=base_url,
            provider="openai-compat",
            session_id=sid,
            quiet_mode=True,
            skip_context_files=True,
            skip_memory=True,
        )
    agent._session_db = db
    agent.persistence = db
    agent._session_db_created = True
    agent._cached_system_prompt = "You are helpful."
    agent._use_prompt_caching = False
    agent.compression_enabled = False
    agent.save_trajectories = False
    return agent


@pytest.mark.parametrize("refusal", [
    {"finish_reason": "content_filter", "content": _REFUSAL_DETAIL},
    {"status": 400, "error": "request flagged for possible cybersecurity risk"},
], ids=["finish_reason", "http_400"])
def test_refusal_stays_in_model_context_when_drop_refused_turns_is_off(tmp_path, monkeypatch, refusal):
    """``agent.drop_refused_turns: false`` persists the refused turn, closes it with a
    ``failed_turn`` boundary marked ``refused_turn_kept``, and sends it on the next prompt."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    provider = _LoopbackProvider()
    db = open_persistence(profile_scope(home=tmp_path))
    sid = "kept-refusal"
    seed_session(db, sid, "cli", model="fixture-model")
    try:
        agent = _make_agent(tmp_path, provider.base_url, db, sid)
        agent._drop_refused_turns = False

        provider.script = [{"finish_reason": "stop", "content": "Hello there."}]
        r1 = agent.run_conversation("hello", conversation_history=[])
        assert r1["completed"] is True

        provider.script = [refusal]
        r2 = agent.run_conversation(_REFUSED, conversation_history=r1["messages"])
        assert r2["failure_reason"] == "content_policy_blocked"
        assert r2.get("refused_turn_kept") is True
        assert should_drop_refused_turn(r2) is False

        rows = [(m["role"], m["content"]) for m in conversation(db, sid) if m["role"] not in ("session_meta", "system")]
        assert rows[:3] == [("user", "hello"), ("assistant", "Hello there."), ("user", _REFUSED)]
        boundary = transcript_rows(db, sid)[-1]
        assert boundary["display_kind"] == "failed_turn"
        metadata = boundary["display_metadata"]
        assert (metadata if isinstance(metadata, dict) else json.loads(metadata))["refused_turn_kept"] is True

        provider.script = [{"finish_reason": "stop", "content": "Paris."}]
        r3 = agent.run_conversation(_NEW_REQUEST, conversation_history=r2["messages"])
        assert r3["completed"] is True
        sent = [m for m in provider.requests[-1]["messages"] if m["role"] != "system"]
        assert [m["content"] for m in sent if m["role"] == "user"] == ["hello", _REFUSED, _NEW_REQUEST]
    finally:
        provider.shutdown()
        db.close()


def test_compact_result_preserves_kept_refusal_suffix():
    """A dropped refusal compacts to []; a kept refusal slices from this turn's user row."""
    agent = SimpleNamespace(_current_turn_id="turn", _current_turn_message_uid="u2", _current_turn_uids={"u2"})
    history = [
        {"role": "user", "content": "old"},
        {"role": "assistant", "content": "prior"},
        {"role": "user", "content": _REFUSED, "message_uid": "u2"},
        {"role": "assistant", "content": "notice", "display_kind": "failed_turn"},
    ]
    kept = _content_policy_blocked_result(history, 1, final_response="blocked", error_detail="policy", kept=True)
    exported = export_current_turn_boundary(agent, kept, _REFUSED)
    stored = compact_result({"result": exported}, user_message=_REFUSED)["result"]
    assert stored["messages"] == [history[-1]]
    assert stored["refused_turn_kept"] is True


def test_managed_worker_skips_rewind_when_refusal_was_kept(tmp_path):
    """Owner-side managed-worker settlement leaves a ``refused_turn_kept`` turn in place."""
    from gateway.config import GatewayConfig, Platform
    from gateway.run import GatewayRunner
    from gateway.session import AsyncSessionStore, SessionSource, SessionStore
    from gateway.session_managed_worker import _finalize_managed_refusal

    async def check():
        store = SessionStore(tmp_path / "sessions", GatewayConfig())
        runner = object.__new__(GatewayRunner)
        runner.session_store = store
        runner._async_session_store = AsyncSessionStore(store)
        runner._session_db = object()
        runner._evict_cached_agent = MagicMock()
        authority = SimpleNamespace(runner=runner)

        source = SessionSource(platform=Platform.TELEGRAM, chat_id="managed-kept", user_id="u")
        sid = store.get_or_create_session(source).session_id
        db = store._persistence_for_session_id(sid)
        seed_messages(db, sid, {"role": "user", "content": "hello"}, {"role": "assistant", "content": "hi"},
                      {"role": "user", "content": _REFUSED})

        accepted = {"failed": True, "failure_reason": "content_policy_blocked", "refused_turn_kept": True,
                    "final_response": "blocked", "error": "content_policy_blocked: x"}
        await _finalize_managed_refusal(authority, sid, accepted)

        model = [(m["role"], m["content"]) for m in conversation(db, sid) if m["role"] != "session_meta"]
        assert model == [("user", "hello"), ("assistant", "hi"), ("user", _REFUSED)]
        db.close()

    asyncio.run(check())
