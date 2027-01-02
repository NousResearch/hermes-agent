"""In-flight user task stays single-copy and live across repeated mid-turn compactions (#181382).

When a long agentic turn triggers compaction (inline, prepared ahead, fallback, or with an active
todo snapshot), the in-flight request restated after ``_SUMMARY_END_MARKER`` must neither be
duplicated into the summary's deterministic sections nor dropped on subsequent compactions.
"""

from __future__ import annotations

import json
from unittest.mock import patch

from agent.compaction.context_compressor import (
    _INFLIGHT_TASK_REPLAY_HEADER,
    _SUMMARY_END_MARKER,
    ContextCompressor,
)
from session_rules.summary_markers import live_text_start
from tests.fakes.fake_llm_provider import Text, ToolCall


def _make_compressor(*, protect_first_n: int = 2) -> ContextCompressor:
    with patch("agent.compaction.context_compressor.get_model_context_length", return_value=65_536):
        comp = ContextCompressor(
            model="qwen4-35b-a3b",
            threshold_percent=0.5,
            protect_first_n=protect_first_n,
            protect_last_n=4,
            quiet_mode=True,
        )
    comp.context_length = 65_536
    comp.threshold_tokens = 32_768
    comp.tail_token_budget = 600
    comp.tail_mode = "lean"
    comp._call_summary_llm = lambda messages, started, data_use=frozenset(): (
        "## Historical Task Snapshot\nUser asked: old task\n\n## Goal\nCheck configs.\n\n## Completed Actions\n1. Read files."
    )
    return comp


def _tool_round(idx: int, body_chars: int = 2400) -> list[dict]:
    cid = f"call_{idx}"
    return [
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": cid,
                    "type": "function",
                    "function": {"name": "read_file", "arguments": json.dumps({"path": f"/repo/f{idx}.yaml"})},
                }
            ],
        },
        {"role": "tool", "tool_call_id": cid, "content": f"file {idx} " + ("x" * body_chars)},
    ]


def _total_occurrences(messages: list[dict], marker: str) -> int:
    return sum(str(m.get("content", "")).count(marker) for m in messages if m.get("role") == "user")


def _live_occurrences(messages: list[dict], marker: str) -> int:
    return sum(
        str(m.get("content", ""))[live_text_start(str(m.get("content", ""))) or 0:].count(marker)
        for m in messages
        if m.get("role") == "user"
    )


def _agent(fake_llm, session_id: str):
    from run_agent import AIAgent

    agent = AIAgent(
        model="qwen4-35b-a3b",
        provider="custom",
        base_url=fake_llm.base_url,
        api_key="fake-key",
        quiet_mode=True,
        skip_context_files=True,
        skip_memory=True,
        enabled_toolsets=["file"],
        session_id=session_id,
        platform="local",
    )
    agent.context_compressor.context_length = 65_536
    agent.context_compressor.threshold_tokens = 32_768
    agent.context_compressor.protect_first_n = 3
    agent.context_compressor.tail_token_budget = 600
    return agent


def test_repeated_inline_compactions_do_not_duplicate_restated_inflight_request():
    """Compacting a carrier that already restates the in-flight request must not re-quote it
    into Historical Task Snapshot or User Messages alongside the new restatement."""
    trigger = "Yes, let's pin v1.3.2 for now"
    comp = _make_compressor(protect_first_n=2)
    msgs = [
        {"role": "system", "content": "You are Hermes."},
        {"role": "user", "content": "Initial older request about repo setup", "message_uid": "u0"},
        {"role": "assistant", "content": "Done setting up."},
        {"role": "user", "content": "Second older request", "message_uid": "u1"},
        {"role": "assistant", "content": "Second done."},
        {"role": "user", "content": trigger, "message_uid": "u_trigger", "timestamp": 1700000000.0},
    ]
    for r in range(1, 12):
        msgs.extend(_tool_round(r))
        if r % 2 == 0:
            msgs = comp.compress(msgs, current_tokens=50_000)
            for m in msgs:
                m["_db_persisted"] = True
            assert _total_occurrences(msgs, trigger) == 1, f"round={r} duplicated trigger in summary"
            assert _live_occurrences(msgs, trigger) == 1, f"round={r} lost live trigger"
            for m in msgs:
                if m.get("role") == "user":
                    text = str(m.get("content", ""))
                    if (end := live_text_start(text)) is not None:
                        assert _INFLIGHT_TASK_REPLAY_HEADER not in text[:end], (
                            f"round={r} quoted replay header inside summary body"
                        )


def test_force_user_leading_merged_inflight_request_survives_next_compactions():
    """When a compaction merges its summary in front of the live user request (no replay header),
    later compactions in the same turn must still detect and restate it exactly once."""
    trigger = "Yes, let's pin v1.3.2 for now"
    comp = _make_compressor(protect_first_n=0)
    msgs = [
        {"role": "system", "content": "You are Hermes."},
        {"role": "user", "content": "Initial older request about repo setup", "message_uid": "u0"},
        {"role": "assistant", "content": "Done setting up."},
        {"role": "user", "content": "Second older request", "message_uid": "u1"},
        {"role": "assistant", "content": "Second done."},
        {"role": "user", "content": trigger, "message_uid": "u_trigger", "timestamp": 1700000000.0},
    ]
    for r in range(1, 10):
        msgs.extend(_tool_round(r))
        if r % 2 == 0:
            msgs = comp.compress(msgs, current_tokens=50_000)
            for m in msgs:
                m["_db_persisted"] = True
            assert _live_occurrences(msgs, trigger) == 1, f"round={r} dropped live trigger"
            assert _total_occurrences(msgs, trigger) == 1, f"round={r} duplicated trigger"


def test_static_fallback_summary_does_not_duplicate_inflight_request():
    """Deterministic fallback summaries must also exclude the restated in-flight request."""
    trigger = "Yes, let's pin v1.3.2 for now"
    comp = _make_compressor(protect_first_n=0)
    comp._call_summary_llm = lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("timeout"))
    comp.abort_on_summary_failure = False
    msgs = [
        {"role": "system", "content": "You are Hermes."},
        {"role": "user", "content": "Initial older request about repo setup", "message_uid": "u0"},
        {"role": "assistant", "content": "Done setting up."},
        {"role": "user", "content": "Second older request", "message_uid": "u1"},
        {"role": "assistant", "content": "Second done."},
        {"role": "user", "content": trigger, "message_uid": "u_trigger", "timestamp": 1700000000.0},
    ]
    for r in range(1, 10):
        msgs.extend(_tool_round(r))
        if r % 2 == 0:
            msgs = comp.compress(msgs, current_tokens=50_000)
            assert _live_occurrences(msgs, trigger) == 1, f"round={r} lost live trigger in fallback"
            assert _total_occurrences(msgs, trigger) == 1, f"round={r} duplicated trigger in fallback"


def test_prepared_post_tool_compaction_keeps_inflight_request_once_in_wire_payload(fake_llm, tmp_path):
    """End-to-end: prepare_ahead (default on) spliced during post_tool compaction must not quote
    the in-flight user message into the summary body in addition to the post-marker restatement."""
    for n in range(22):
        (tmp_path / f"f{n}.txt").write_text(f"file {n}\n" + ("data line content " * 40 + "\n") * 120)
    steps = 20
    script = [ToolCall("read_file", {"path": str(tmp_path / f"f{n}.txt"), "limit": 200}) for n in range(steps)] + [
        Text("All checked.")
    ]
    fake_llm.reset(
        script=script,
        aux=lambda _r: Text(
            "## Historical Task Snapshot\nUser asked: old\n\n## Goal\nAudit configs.\n\n## Completed Actions\n1. Read files."
        ),
        prompt_tokens_fn=lambda body: len(json.dumps(body["messages"])) // 4 + 25_000,
    )
    agent = _agent(fake_llm, "local-prepared-181382")
    history = []
    for k in range(20):
        history.append({"role": "user", "content": f"Prior question {k} " + ("abc " * 40), "message_uid": f"prior_u_{k}"})
        history.append({"role": "assistant", "content": f"Prior answer {k} " + ("def " * 40)})
    trigger = "Yes, let's pin v1.3.2 for now and check all configs"
    result = agent.run_conversation(trigger, conversation_history=history)

    assert result["final_response"] == "All checked."
    assert agent.context_compressor.compression_count >= 2
    for idx, body in enumerate(fake_llm.main_requests()):
        msgs = body["messages"]
        assert _live_occurrences(msgs, trigger) == 1, f"req[{idx}] lost live trigger"
        assert _total_occurrences(msgs, trigger) == 1, f"req[{idx}] duplicated trigger in model context"


def test_post_tool_compaction_with_active_todo_snapshot_keeps_inflight_request_after_summary(fake_llm, tmp_path):
    """End-to-end: a synthetic todo snapshot merged onto the summary carrier must not suppress
    in-flight restatement or misplace the active request ahead of an older turn's reply."""
    for n in range(22):
        (tmp_path / f"f{n}.txt").write_text(f"file {n}\n" + ("data line content " * 40 + "\n") * 120)
    steps = 20
    script = [ToolCall("read_file", {"path": str(tmp_path / f"f{n}.txt"), "limit": 200}) for n in range(steps)] + [
        Text("All checked.")
    ]
    fake_llm.reset(
        script=script,
        aux=lambda _r: Text(
            "## Historical Task Snapshot\nUser asked: old\n\n## Goal\nAudit configs.\n\n## Completed Actions\n1. Read files."
        ),
        prompt_tokens_fn=lambda body: len(json.dumps(body["messages"])) // 4 + 25_000,
    )
    agent = _agent(fake_llm, "local-todo-181382")
    agent._todo_store.write([{"id": "1", "content": "Pin v1.3.2", "status": "in_progress"}])
    history = []
    for k in range(20):
        history.append({"role": "user", "content": f"Prior question {k} " + ("abc " * 40), "message_uid": f"prior_u_{k}"})
        history.append({"role": "assistant", "content": f"Prior answer {k} " + ("def " * 40)})
    trigger = "Yes, let's pin v1.3.2 for now and check all configs"
    result = agent.run_conversation(trigger, conversation_history=history)

    assert result["final_response"] == "All checked."
    assert agent.context_compressor.compression_count >= 2
    for idx, body in enumerate(fake_llm.main_requests()):
        msgs = body["messages"]
        assert _live_occurrences(msgs, trigger) == 1, f"req[{idx}] lost live trigger"
        assert _total_occurrences(msgs, trigger) == 1, f"req[{idx}] duplicated trigger in model context"
        summary_idx = next(
            (i for i, m in enumerate(msgs) if _SUMMARY_END_MARKER in str(m.get("content", ""))),
            None,
        )
        if summary_idx is not None:
            trigger_indices = [i for i, m in enumerate(msgs) if m.get("role") == "user" and trigger in str(m.get("content", ""))]
            assert trigger_indices and min(trigger_indices) >= summary_idx, (
                f"req[{idx}] placed active trigger before summary: {trigger_indices} vs {summary_idx}"
            )


def test_earlier_same_text_turn_is_preserved_when_inflight_stays_in_tail():
    """When an earlier answered turn has the same text as an in-flight turn that stays in the
    protected tail, the earlier turn must remain in the summarized window's sections."""
    comp = _make_compressor(protect_first_n=0)
    msgs = [
        {"role": "system", "content": "You are Hermes."},
        {"role": "user", "content": "yes"},
        {"role": "assistant", "content": "Confirmed step 1. " + ("detail " * 80)},
        {"role": "user", "content": "Second step " + ("more " * 80)},
        {"role": "assistant", "content": "Confirmed step 2. " + ("detail " * 80)},
        {"role": "user", "content": "yes"},
        *_tool_round(1, body_chars=100),
    ]
    out = comp.compress(msgs, current_tokens=50_000)
    summary_msg = next(m for m in out if _SUMMARY_END_MARKER in str(m.get("content", "")))
    summary_body = str(summary_msg["content"]).split(_SUMMARY_END_MARKER)[0]
    assert "> yes" in summary_body
    assert _live_occurrences(out, "yes") == 1
