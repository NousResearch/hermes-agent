"""In-place compaction's positional rewind must land on the carried tail's own originals.

``archive_and_compact`` flags the newest ``tail_count`` durable rows as the carried tail's superseded originals
(``active=0, compacted=0``: hidden from display and search). The CLI and the gateway persist a turn's user row
only after the turn-start preflight, so that row rides in the tail with no durable original of its own.
"""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from agent.conversation_compression_manual import compress_now, parse_compress_args
from persistence.conversation.messages import ConversationRequest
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
    monkeypatch.setattr("agent.context_compressor.call_llm", _aux_llm)
    monkeypatch.setattr("agent.title_generator.call_llm", _aux_llm)
    db = open_persistence(profile_scope(home=tmp_path))
    with patch("agent.process_bootstrap.OpenAI"):
        agent = AIAgent(api_key="test-key-1234567890", base_url="https://openrouter.ai/api/v1", model="test/model",
                        quiet_mode=True, persistence=db, session_id="sid", skip_context_files=True, skip_memory=True)
    agent.client, agent.tool_delay, agent.save_trajectories = MagicMock(), 0, False
    assert agent.compression_in_place is True
    yield db, agent
    db.close()


def _turn(db, agent, cli, surface, n, prompt_tokens):
    """One turn exactly as the classic CLI (staged dict, history[:-1]) or the gateway (transcript reload) runs it."""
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


def test_in_place_compaction_aligns_carried_tail_around_dropped_blank_echo_and_keeps_head_first(session):
    """Identity-resolved carried tail fixes positional tail_count under-count when a blank echo is
    dropped inside the tail span, while leaving protected head rows un-rewound so head stays BEFORE
    summarized middle in DISPLAY (regression for #155151)."""
    from agent.conversation_compression import compress_context
    from persistence.conversation.messages import TranscriptRead, TranscriptView
    from tests.fixtures.storage_read import transcript_rows
    from tests.fixtures.storage_seed import seed_messages, seed_session

    db, agent = session
    seed_session(db, "sid", "cli")
    seed_messages(
        db, "sid",
        {"role": "user", "content": "head_u1", "timestamp": 100.0},
        {"role": "assistant", "content": "head_a1", "timestamp": 101.0},
        {"role": "user", "content": "head_u2", "timestamp": 102.0},
        {"role": "assistant", "content": "mid_a2 " + ("detail " * 400), "timestamp": 103.0},
        {"role": "user", "content": "mid_u3 " + ("detail " * 400), "timestamp": 104.0},
        {"role": "assistant", "content": "mid_a3 " + ("detail " * 400), "timestamp": 105.0},
        {"role": "user", "content": "tail_u4", "timestamp": 200.0},
        {"role": "assistant", "content": "", "timestamp": 201.0},  # blank echo dropped by compress()
        {"role": "assistant", "content": "tail_a4", "timestamp": 202.0},
        {"role": "user", "content": "tail_u5", "timestamp": 203.0},
        {"role": "assistant", "content": "tail_a5", "timestamp": 204.0},
    )
    agent.context_compressor.protect_first_n = 3
    agent.context_compressor.protect_last_n = 4
    agent.context_compressor.tail_mode = "legacy"
    agent.context_compressor.tail_token_budget = None
    agent.context_compressor.min_tail_user_messages = 2

    held = conversation(db, "sid", ConversationRequest(include_row_ids=True))
    compress_context(agent, held, system_message="", force=True)

    # Protected head stays BEFORE summarized middle in DISPLAY; earliest tail row (tail_u4) is rewound to (0,0).
    display = db.messages.read_transcript("sid", TranscriptRead(view=TranscriptView.DISPLAY))
    visible = [r.content for r in display if not r.compressed_summary]
    assert visible.index("head_u1") < visible.index("head_a1") < visible.index("head_u2") < visible.index("mid_a2 " + ("detail " * 400))
    assert visible.index("mid_a3 " + ("detail " * 400)) < visible.index("tail_u4") < visible.index("tail_a5")
    assert visible.count("tail_u4") == 1
    assert visible.count("head_u1") == 1

    all_rows = transcript_rows(db, "sid", TranscriptRead(view=TranscriptView.ALL))
    tail_u4_copies = [r for r in all_rows if r["content"] == "tail_u4"]
    assert sorted((r["active"], r["compacted"]) for r in tail_u4_copies) == [(0, 0), (1, 0)]
    head_u1_copies = [r for r in all_rows if r["content"] == "head_u1"]
    assert sorted((r["active"], r["compacted"]) for r in head_u1_copies) == [(0, 1), (1, 0)]


def test_collect_in_place_carried_excludes_summary_carriers_and_restated_inflight_rows():
    """Summary carriers and restated in-flight user turns (#121064) must never enter carried_messages."""
    from agent.context_compressor import _INFLIGHT_TASK_REPLAY_HEADER, SUMMARY_PREFIX, _SUMMARY_END_MARKER
    from agent.conversation_compression_archive import collect_in_place_carried

    head = {"role": "user", "content": "protected head", "_row_id": 1}
    merged_summary = {
        "role": "user",
        "content": f"{SUMMARY_PREFIX}\n## Goal\nwork\n\n{_SUMMARY_END_MARKER}\n\ntail ask",
        "_compressed_summary": True,
        "_row_id": 5,
    }
    restated = {
        "role": "user",
        "content": f"{_INFLIGHT_TASK_REPLAY_HEADER}\noriginal request",
        "message_uid": "u-inflight",
    }
    tail_a = {"role": "assistant", "content": "tail reply", "_row_id": 6}
    verbatim = {"role": "user", "content": "kept exchange", "_row_id": 7}

    compressed = [head, merged_summary, restated, tail_a]
    tagged_ids = {id(merged_summary), id(restated), id(tail_a)}
    carried = collect_in_place_carried(compressed, tagged_ids, verbatim_tail=[verbatim])

    assert carried == [tail_a, verbatim]
