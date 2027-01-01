"""Tool results carry a model-only ``Wall time`` header (port of MoonshotAI/kimi-code#3966).

Invariants: the executor records the measured duration as ``duration_ms`` (its own DB column,
absent for synthetic/blocked results; display_metadata untouched) and ``build_api_messages``
renders it into the wire copy only — persisted content stays the raw tool output.
"""

import logging
from types import SimpleNamespace
from unittest.mock import MagicMock

from agent.message_metadata import append_message
from agent.model_metadata import estimate_messages_tokens_rough
from agent.tool_dispatch_helpers import make_tool_result_message
from agent.tool_executor import _ToolCallRef, _commit_tool_result
from agent.transports.video_read import VIDEO_READ_TOOL
from agent.turn_context import build_api_messages
from tools.results import BudgetConfig


def _commit(agent, messages, result, *, blocked, duration, name="terminal"):
    ref = _ToolCallRef(name, {"command": "ls"}, "task-1", f"call-{len(messages)}", [])
    return _commit_tool_result(
        agent, messages, ref, result, budget=BudgetConfig(), tool_duration=duration,
        is_error=False, blocked=blocked, effect_disposition="none" if blocked else None, observed=True,
    )


def test_executor_records_duration_ms_but_not_for_blocked_calls():
    agent = MagicMock()
    agent.verbose_logging = False
    agent._append_guardrail_observation = lambda name, args, result, **kwargs: result
    agent._tool_result_content_for_active_model = lambda name, result: result
    agent.tool_result_metadata_callback = lambda call_id, name, args, result: {"inline_diff": "x"}
    agent._flush_messages_to_session_db = lambda messages: True
    agent._subdirectory_hints.check_tool_call.return_value = ""
    messages: list = []

    assert _commit(agent, messages, "exit_code=0\nok", blocked=False, duration=2.3456) is not None
    real = messages[-1]
    assert real["content"] == "exit_code=0\nok"  # persisted content is the raw output
    assert real["duration_ms"] == 2346
    assert real["display_metadata"] == {"inline_diff": "x"}  # display sidecar untouched

    _commit(agent, messages, '{"error": "blocked by policy"}', blocked=True, duration=0.5)
    assert "duration_ms" not in messages[-1]
    denied = '{"output": "", "exit_code": -1, "error": "Denied", "status": "blocked"}'  # refused inside the tool
    _commit(agent, messages, denied, blocked=False, duration=30.0)
    assert "duration_ms" not in messages[-1]
    # The Responses adapter parses this result into a typed item, so no text line may precede it.
    _commit(agent, messages, '{"duration_seconds": 12.0}', blocked=False, duration=0.5, name=VIDEO_READ_TOOL)
    assert "duration_ms" not in messages[-1]


def test_wire_copy_carries_wall_time_header_and_stays_byte_stable():
    agent = SimpleNamespace(
        _current_turn_timestamp=1_000_000.0, ephemeral_system_prompt="", provider="openai", model="m",
        _copy_reasoning_content_for_api=lambda msg, api_msg: None, _should_sanitize_tool_calls=lambda: False,
    )
    messages: list = []
    append_message(messages, {"role": "user", "content": "run it"})
    append_message(messages, {"role": "assistant", "content": "", "tool_calls": [
        {"id": c, "type": "function", "function": {"name": "t", "arguments": "{}"}} for c in ("c1", "c2", "c3")
    ]})
    timed = make_tool_result_message("terminal", "hello", "c1")
    timed["duration_ms"] = 2346
    multimodal = make_tool_result_message(
        "browser_exec", [{"type": "text", "text": "shot"}, {"type": "image_url", "image_url": {"url": "data:x"}}], "c2")
    multimodal["duration_ms"] = 42
    synthetic = make_tool_result_message("terminal", "[Tool execution cancelled]", "c3")
    for m in (timed, multimodal, synthetic):
        append_message(messages, m)

    kwargs = dict(current_turn_user_idx=0, ext_prefetch_cache=None, plugin_user_context=None,
                  active_system_prompt="sys")
    api, _ = build_api_messages(agent, messages, **kwargs)
    wire = {m["tool_call_id"]: m for m in api if m.get("role") == "tool"}

    assert wire["c1"]["content"] == "Wall time: 2.346 seconds\nhello"
    assert wire["c2"]["content"][0] == {"type": "text", "text": "Wall time: 0.042 seconds\nshot"}
    assert wire["c2"]["content"][1]["type"] == "image_url"
    assert wire["c3"]["content"] == "[Tool execution cancelled]"
    assert all("duration_ms" not in m for m in wire.values())
    # Persisted rows untouched; a second build sends identical bytes (prompt-cache prefix).
    assert timed["content"] == "hello" and multimodal["content"][0]["text"] == "shot"
    assert build_api_messages(agent, messages, **kwargs)[0] == api
    # The estimate prices the header, also when the same text was priced without one before.
    untimed = {k: v for k, v in timed.items() if k != "duration_ms"}
    assert estimate_messages_tokens_rough([untimed]) < estimate_messages_tokens_rough([timed])


def test_measured_time_survives_resume_and_an_unmigrated_store_stays_readable(tmp_path):
    """A resumed session replays the same header; a store an older gateway still owns reads without one."""
    import sqlite3
    from contextlib import closing

    from persistence_assembly import open_persistence, open_persistence_reader, profile_scope
    from tests.fixtures import storage_read
    from tests.fixtures.storage_seed import seed_messages, seed_session

    path = tmp_path / "state.db"
    with open_persistence(profile_scope(home=tmp_path)) as store:
        seed_session(store, "timed", "cli")
        seed_messages(store, "timed", {"role": "user", "content": "run"}, {
            "role": "assistant", "content": "", "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "t", "arguments": "{}"}}]},
            {"role": "tool", "content": "ok", "tool_call_id": "c1", "tool_name": "t", "duration_ms": 0})
    with open_persistence_reader(path) as reader:
        assert storage_read.conversation(reader, "timed")[-1]["duration_ms"] == 0
    with closing(sqlite3.connect(path)) as conn:
        conn.execute("ALTER TABLE messages DROP COLUMN duration_ms")
        conn.commit()
    with open_persistence_reader(path) as reader:
        row = storage_read.conversation(reader, "timed")[-1]
    assert row["content"] == "ok" and "duration_ms" not in row


def test_copied_and_selected_rows_send_the_same_bytes_as_the_original():
    """/branch, the gateway's own writes and a context engine returning stored rows keep the header."""
    from agent.conversation_loop import _apply_context_engine_selection
    from gateway.session_transcript import transcript_append_kwargs
    from gateway.slash_commands_session import _branch_message
    from hermes_cli.cli_commands_mixin import _BRANCH_COPY_KEYS

    row = {**make_tool_result_message("terminal", "ok", "c1"), "duration_ms": 2346}
    assert _branch_message(row).duration_ms == transcript_append_kwargs("s", row)["duration_ms"] == 2346
    assert "duration_ms" in _BRANCH_COPY_KEYS

    class Engine:
        context_length = 1000

        def select_context(self, api_messages, *, conversation_messages, **_kwargs):
            return conversation_messages

    sent = _apply_context_engine_selection(
        SimpleNamespace(context_compressor=Engine()), [], [row], None, logger=logging.getLogger("t"))
    assert sent[0]["content"] == "Wall time: 2.346 seconds\nok" and row["content"] == "ok"
