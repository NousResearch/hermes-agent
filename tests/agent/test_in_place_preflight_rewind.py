"""In-place compaction's positional rewind must land on the carried tail's own originals.

``archive_and_compact`` flags the newest ``tail_count`` durable rows as the carried tail's superseded originals
(``active=0, compacted=0``: hidden from display and search). The CLI and the gateway persist a turn's user row
only after the turn-start preflight, so that row rides in the tail with no durable original of its own.
"""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from agent.compaction.modes.manual import compress_now, parse_compress_args
from persistence.conversation.messages import ConversationRequest, NewMessage
from tests.fixtures.storage_read import conversation


def _aux_llm(**kwargs):
    text = "## Goal\nNumbered steps.\n## Progress\nEarly ones done." if kwargs.get("task") == "compression" else "Title"
    message = SimpleNamespace(content=text, tool_calls=None)
    return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason="stop")], model="aux", usage=None)


def _reply(content, prompt_tokens):
    message = SimpleNamespace(content=content, tool_calls=None)
    response = SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason="stop")], model="test/model")
    response.usage = SimpleNamespace(
        prompt_tokens=prompt_tokens, completion_tokens=100, total_tokens=prompt_tokens + 100)
    return response


@pytest.fixture
def session(tmp_path, monkeypatch):
    from persistence_assembly import open_persistence, profile_scope
    from run_agent import AIAgent

    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    monkeypatch.setattr("agent.compaction.context_compressor.call_llm", _aux_llm)
    monkeypatch.setattr("agent.title_generator.call_llm", _aux_llm)
    db = open_persistence(profile_scope(home=tmp_path))
    with patch("agent.process_bootstrap.OpenAI"):
        agent = AIAgent(api_key="test-key-1234567890", base_url="https://openrouter.ai/api/v1", model="test/model",
                        quiet_mode=True, persistence=db, session_id="sid", skip_context_files=True, skip_memory=True)
    agent.client, agent.tool_delay, agent.save_trajectories = MagicMock(), 0, False
    agent._skill_nudge_interval = 0  # only the main model is faked: a review would dial out and outlive the test
    assert agent.compression_in_place is True
    yield db, agent
    db.close()


def _turn(db, agent, cli, surface, n, prompt_tokens):
    """One turn exactly as the classic CLI (staged dict, history[:-1]) or the gateway (transcript reload) runs it."""
    # These rewind tests need compaction on this turn, not a valid deferral while the previous turn's
    # prepared summary is still running.
    pending = agent.context_compressor.prepared_compaction._pending
    if pending is not None:
        assert pending.done.wait(20)
    text = f"U{n} please continue with the next step"
    agent.client.chat.completions.create.side_effect = [_reply(f"A{n} " + "lorem ipsum dolor " * 300, prompt_tokens)]
    if surface == "gateway":
        from gateway.run import _build_gateway_agent_history

        history = _build_gateway_agent_history(conversation(db, "sid", ConversationRequest(repair_alternation=True)))[0]
        agent.run_conversation(user_message=text, conversation_history=history, task_id="sid", persist_user_message=text)
        return
    from hermes_cli.cli_chat_turn_mixin import CLIChatTurnMixin

    CLIChatTurnMixin._chat_stage_user_message(cli, agent, text)
    result = agent.run_conversation(
        user_message=text, conversation_history=cli.conversation_history[:-1], task_id="sid", persist_user_message=None)
    cli.conversation_history = result.get("messages", cli.conversation_history)


def _resume(db):
    """The model and display histories a resume of ``sid`` loads, as replay dicts."""
    resumed = db.messages.read_resume_conversations("sid")
    return [m.as_openai_message() for m in resumed.model], [m.as_openai_message() for m in resumed.display]


def _replies_displayed(db):
    return {m["content"].split(" ")[0] for m in _resume(db)[1]
            if m.get("role") == "assistant" and isinstance(m.get("content"), str)}


@pytest.mark.parametrize("surface", ["cli", "gateway"])
def test_turn_start_compaction_hides_no_summarized_turn(session, surface):
    db, agent = session
    cli = SimpleNamespace(conversation_history=[])
    for n in range(1, 14):
        _turn(db, agent, cli, surface, n, 5_000)
    _turn(db, agent, cli, surface, 14, 200_000)  # real usage over the threshold: the next turn compacts first
    shown = _replies_displayed(db)
    assert {f"A{n}" for n in range(1, 15)} <= shown

    _turn(db, agent, cli, surface, 15, 20_000)

    assert getattr(agent, "_last_compaction_in_place", None) is True
    assert {f"A{n}" for n in range(1, 16)} <= _replies_displayed(db)


def test_manual_compress_between_turns_rewinds_every_carried_original(session):
    """Between turns the turn anchor is the last turn's, and a gateway reload is durable but unmarked: counting its
    rows as unflushed would leave carried originals at compacted=1, so each shows (and is recalled) twice."""
    db, agent = session
    cli = SimpleNamespace(conversation_history=[])
    for n in range(1, 15):
        _turn(db, agent, cli, "gateway", n, 5_000)
    assert agent._persist_user_message_idx is not None

    from gateway.run import _build_gateway_agent_history

    history = _build_gateway_agent_history(conversation(db, "sid", ConversationRequest(repair_alternation=True)))[0]
    assert compress_now(agent, history, parse_compress_args(""), system_message="").status == "compressed"

    model_history, display_history = _resume(db)
    live = [m["content"] for m in model_history if isinstance(m.get("content"), str)]
    carried = live[next(i for i, c in enumerate(live) if "Numbered steps" in c) + 1:]
    assert carried
    display = [m["content"] for m in display_history if isinstance(m.get("content"), str)]
    assert [display.count(content) for content in carried] == [1] * len(carried)


@pytest.mark.parametrize("timestamps", [False, True])
def test_in_place_compaction_keeps_gateway_timestamp_out_of_transcript(session, timestamps):
    from gateway.run import _build_gateway_agent_history

    db, agent = session
    cli = SimpleNamespace(conversation_history=[])
    for n in range(1, 15):
        _turn(db, agent, cli, "gateway", n, 5_000)

    asks = (
        "Please check the latest log",
        "[2026-04-27T15:54:44+02:00] Copy this timestamp exactly",
    )
    for ask in asks:
        db.messages.append("sid", NewMessage(role="user", content=ask, timestamp=1_800_000_000.0))
        db.messages.append("sid", NewMessage(role="assistant", content="Understood."))

    stored, _ = _resume(db)
    history, _ = _build_gateway_agent_history(stored, inject_timestamps=timestamps)
    last_asks_before = [m.get("api_content", m["content"]) for m in history if m["role"] == "user"][-2:]
    assert (last_asks_before != list(asks)) == timestamps
    assert compress_now(agent, history, parse_compress_args(""), system_message="").status == "compressed"

    stored, shown = _resume(db)
    assert [m["content"] for m in stored if m["role"] == "user"][-2:] == list(asks)
    assert [m["content"] for m in shown if m["role"] == "user"][-2:] == list(asks)
    replayed, _ = _build_gateway_agent_history(stored, inject_timestamps=timestamps)
    assert [m.get("api_content", m["content"]) for m in replayed if m["role"] == "user"][-2:] == last_asks_before


def test_preflight_compaction_stores_the_current_ask_without_its_timestamp(session):
    from gateway.message_timestamps import render_user_content_with_timestamp
    from gateway.run import _build_gateway_agent_history

    db, agent = session
    cli = SimpleNamespace(conversation_history=[])
    for n in range(1, 15):
        _turn(db, agent, cli, "gateway", n, 5_000)
    _turn(db, agent, cli, "gateway", 15, 200_000)  # the next turn compacts before its own row is written

    ask, ts = "Please check the latest log", 1_800_000_000.0
    sent = render_user_content_with_timestamp(ask, ts)
    history, _ = _build_gateway_agent_history(_resume(db)[0], inject_timestamps=True)
    agent.client.chat.completions.create.side_effect = [_reply("Done.", 20_000)]
    agent.run_conversation(user_message=sent, conversation_history=history, task_id="sid",
                           persist_user_message=ask, persist_user_timestamp=ts)

    assert agent._last_compaction_in_place is True
    stored = [m for m in _resume(db)[0] if m["role"] == "user"][-1]
    assert (stored["content"], stored.get("api_content")) == (ask, sent)


def test_compaction_stores_a_folded_user_anchor_without_its_rendered_timestamp():
    from agent.compaction.transcript_anchors import _insert_real_user_anchor
    from agent.compaction.persistence.store import (
        GATEWAY_TIMESTAMP_RENDERING,
        compaction_storage_message,
    )
    from gateway.message_timestamps import render_user_content_with_timestamp

    ask = "Please check the latest log"
    sent = render_user_content_with_timestamp(ask, 1_800_000_000.0)
    anchor = {
        "role": "user",
        "content": sent,
        GATEWAY_TIMESTAMP_RENDERING: (sent, ask),
    }
    scaffold = {"role": "user", "content": "[todo snapshot]"}
    compressed = [scaffold]

    assert _insert_real_user_anchor(compressed, anchor) == "merged"
    assert len(compressed) == 1
    stored = compaction_storage_message(compressed[0])
    assert stored["content"] == f"{ask}\n\n[todo snapshot]"
    assert stored["api_content"] == f"{sent}\n\n[todo snapshot]"
