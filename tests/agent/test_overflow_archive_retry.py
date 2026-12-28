"""A provider overflow can be resolved by archiving tool output alone (#170560)."""

import json
import time
from pathlib import Path
from unittest.mock import Mock, patch

import pytest

from agent.compaction.ui import display as compaction_events
from agent.context_compressor import ContextCompressor
from agent.turn_overflow import _recover_context_length
from agent.turn_retry_state import TurnRetryState
from persistence.conversation.messages import ConversationRequest
from tests.agent.test_overflow_stop_and_safe_exhaustion import _recovery
from tests.fixtures.storage_read import conversation
from tests.fixtures.storage_seed import seed_messages, seed_session
from tests.gateway.fixtures.storage_handles import close_storage_handles, storage_handle


@pytest.fixture
def overflow(tmp_path, monkeypatch):
    rows = [{"role": "user", "content": "Sum the record counts in these four reports."}]
    for i in range(4):
        call = {"id": f"c{i}", "type": "function", "function": {"name": "read_file", "arguments": '{"path":"report"}'}}
        rows.append({"role": "assistant", "content": "", "tool_calls": [call]})
        rows.append({"role": "tool", "tool_call_id": call["id"], "content": "a" * 41000 + str(i) + "b" * 41000})
    return _seed_recovery(tmp_path, monkeypatch, rows)


def _seed_recovery(tmp_path, monkeypatch, rows):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr("agent.turn_interrupt_exit.COMPRESSION_RETRY_PAUSE_S", 0)
    db = storage_handle(tmp_path)
    seed_session(db, "s", "cli")
    seed_messages(db, "s", *rows)
    messages = conversation(db, "s", ConversationRequest(include_row_ids=True))
    st = _recovery(attempts=0, messages=messages)
    st.agent._adopt_nous_key_before_expiry = lambda: None
    with patch("agent.context_compressor.get_model_context_length", return_value=65536):
        compressor = ContextCompressor(model="test", quiet_mode=True, config_context_length=65536)
    compressor.bind_session_state(session_db=db, session_id="s", persistence=db)
    st.agent.context_compressor = compressor
    st.agent.tools = [{"type": "function", "function": {"name": "read_file"}}]
    st.agent.valid_tool_names = {"read_file"}
    st.agent._compress_context = Mock(return_value=([rows[0]], "sys"))
    return st, db, rows


@pytest.mark.parametrize("spent", [0, 1])
def test_overflow_retries_with_recoverable_results_before_summarizing(overflow, monkeypatch, spent):
    st, db, rows = overflow
    st.compression_attempts = spent
    retry = TurnRetryState()
    events = []
    monkeypatch.setattr(compaction_events, "compaction_target_available", lambda *a, **kw: True)
    monkeypatch.setattr(compaction_events, "emit_compaction_mark", lambda sid, name, data, **kw: events.append(data) or True)

    verdict = _recover_context_length(st, retry, "prompt is too long: 82000 tokens")

    assert st.agent._compress_context.call_count == 0
    assert verdict.action == "break" and retry.restart_with_compressed_messages
    assert verdict.provider_overflow_recovery_pending
    assert verdict.compression_attempts == spent + 1
    event, = events
    assert (event["method"], event["trigger"], event["overflow_reason"]) == (
        "deterministic_prune", "overflow", "context_overflow",
    )
    stored = conversation(db, "s")
    assert len(stored) == len(verdict.messages) == len(rows)
    for original, live, saved in zip(rows, verdict.messages, stored):
        assert live["content"] == saved["content"]
        if original["role"] == "tool":
            path = Path(live["content"].rsplit("full result: ", 1)[1]).expanduser()
            assert path.read_bytes() == original["content"].encode()
            assert live["tool_call_id"] == original["tool_call_id"]

    _recover_context_length(st, TurnRetryState(), "prompt is too long: 82000 tokens")
    st.agent._compress_context.assert_called_once()


@pytest.mark.parametrize("folder", ["AgentHome", "Agent Home"])
def test_followup_compaction_keeps_the_original_read_accessible(tmp_path, monkeypatch, folder):
    """A summary can omit every pointer. The archived read must survive even if its source changes."""
    from tests.agent.test_compaction_archive_once import _no_pointer_summary, _transcript
    from tools.builtin.files.tool import read_file_tool
    from tools.results import pruned_archive_refs

    monkeypatch.setenv("TERMINAL_ENV", "local")
    home = tmp_path / folder
    home.mkdir()
    source = tmp_path / "report.txt"
    source.write_text("line of data\n" * 900 + "RECORDS=381\n" + "line of data\n" * 899)
    rows = _transcript(n=24, chars=14000)
    rows[4]["tool_calls"][0]["function"]["arguments"] = json.dumps({"path": str(source)})
    rows[5]["content"] = read_file_tool(str(source), task_id="original-read")
    source.write_text("RECORDS=999\n")
    st, _, _ = _seed_recovery(home, monkeypatch, rows)
    engine = st.agent.context_compressor
    engine.protect_first_n, engine.protect_last_n = 2, 4
    _recover_context_length(st, TurnRetryState(), "prompt is too long: 88000 tokens")
    assert st.agent._compress_context.call_count == 0
    target, = pruned_archive_refs([st.messages[5]])
    refs = pruned_archive_refs(st.messages)
    with _no_pointer_summary() as summarize:
        compacted = engine.compress(st.messages, current_tokens=engine.threshold_tokens + 1, force=True)
    assert summarize.called and len(compacted) < len(st.messages)
    assert refs <= pruned_archive_refs(compacted)
    # Use the path the summary actually gave the model, including any spaces in the home.
    path, = (line.removeprefix("- ") for m in compacted if m["role"] != "tool"
             for line in m["content"].splitlines() if line.startswith("- ") and line.endswith(target))
    recovered = read_file_tool(path, task_id="archive-read")
    assert "RECORDS=381" in recovered and "RECORDS=999" not in recovered


@pytest.mark.parametrize("reason", [
    "archive", "checkpoint", "system", "tools", "output", "no_read", "last_attempt", "one_left", "structural_backoff", "breaker",
])
def test_overflow_falls_back_without_committing_an_unusable_prune(overflow, reason, monkeypatch):
    st, db, _ = overflow
    st.max_compression_attempts = 1 if reason == "last_attempt" else 3
    st.compression_attempts = 2 if reason == "one_left" else 0
    st.agent.compression_checkpoint_required = reason == "checkpoint"
    st.agent.max_tokens = 65535 if reason == "output" else 0
    if reason == "structural_backoff":
        st.agent.context_compressor._structural_no_op_backoff_until = time.monotonic() + 60
    if reason == "breaker":
        st.agent.context_compressor._ineffective_compression_count = 2
    if reason == "archive":
        monkeypatch.setattr("tools.results.write_pruned_original", lambda *args: None)
    if reason == "system":
        st.api_messages = [{"role": "system", "content": "s" * 300000}, *st.messages]
    if reason == "tools":
        st.agent.tools[0]["function"]["description"] = "x" * 300000
    if reason == "no_read":
        st.agent.valid_tool_names = set()
        st.agent.tools = []
    before = conversation(db, "s")

    _recover_context_length(st, TurnRetryState(), "prompt is too long: 82000 tokens")

    st.agent._compress_context.assert_called_once()
    assert conversation(db, "s") == before


def test_later_compaction_does_not_archive_the_unread_excerpt_again(tmp_path, monkeypatch):
    from tests.agent.test_compaction_archive_once import _no_pointer_summary, _transcript
    from tools.results import pruned_archive_refs

    monkeypatch.setenv("TERMINAL_ENV", "local")
    history = _transcript(n=24)
    rows = history[:10]
    for row in rows:
        if row["role"] == "tool":
            row["content"] *= 7
    path = "reports/quarterly/" * 28 + "data.txt"
    rows[-2]["tool_calls"][0]["function"]["arguments"] = json.dumps({"path": path})
    rows[-1]["content"] += "\nRECORDS=381"
    st, _, _ = _seed_recovery(tmp_path, monkeypatch, rows)
    _recover_context_length(st, TurnRetryState(), "prompt is too long: 82000 tokens")
    st.agent._compress_context.assert_not_called()
    unread = st.messages[-1]
    assert "RECORDS=381" in unread["content"]
    original, = pruned_archive_refs([unread])
    assert (tmp_path / original).read_bytes() == rows[-1]["content"].encode()

    # After the model has answered, the excerpt can fall inside the next summary window.
    engine = st.agent.context_compressor
    engine.protect_first_n, engine.protect_last_n = 2, 4
    messages = st.messages + history[10:]
    with _no_pointer_summary() as summarize:
        compacted = engine.compress(messages, current_tokens=engine.threshold_tokens + 1, force=True)
    assert summarize.called
    assert original in pruned_archive_refs(compacted)


@pytest.mark.parametrize("notice", ["runtime", "iterations", "both"])
def test_budget_notices_keep_the_original_archive_through_the_next_window(tmp_path, monkeypatch, notice):
    import time
    from types import SimpleNamespace

    from agent.conversation_loop import _maybe_inject_run_budget_wrapup
    from agent.turn_iteration_prep import _maybe_inject_iteration_budget_warning
    from tests.agent.test_compaction_archive_once import _compressor, _transcript
    from tools.results import pruned_archive_refs

    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "Agent Home"))
    monkeypatch.setenv("TERMINAL_ENV", "local")
    engine = _compressor()
    messages = _transcript(n=1)[:4]
    rows, _, written, _ = engine._offload_window_results(messages, 2, 4)
    original, = written
    assert Path(original).read_bytes() == messages[-1]["content"].encode()

    # Without a store the shortened result can still receive either one-shot notice.
    agent = SimpleNamespace(run_budget_seconds=60, _run_budget_started_at=time.time() - 55,
                            budget_warning_ratio=0.8, iteration_budget=SimpleNamespace(used=9, max_total=10))
    if notice != "iterations":
        assert _maybe_inject_run_budget_wrapup(agent, rows)
    if notice != "runtime":
        assert _maybe_inject_iteration_budget_warning(agent, rows)
    assert rows[-1]["content"].count("[SYSTEM NOTICE") == (2 if notice == "both" else 1)

    again, _, copies, _ = engine._offload_window_results(rows, 2, 4)
    assert not copies
    assert pruned_archive_refs(again) == {f"cache/pruned/{Path(original).name}"}


@pytest.mark.parametrize("body", [
    "log line\n" * 400 + " — full result: ~/cache/pruned/quoted.txt",
    "example — full result: ~/Agent Home/cache/pruned/quoted.txt\nRECORDS=381",
    "example — full result: see the file at ~/Agent Home/cache/pruned/quoted.txt",
])
def test_tool_output_quoting_an_archive_path_still_gets_its_own_archive(tmp_path, monkeypatch, body):
    from tools.results import archive_pruned_originals

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("TERMINAL_ENV", "local")
    rows, written, reverted = archive_pruned_originals(
        [{"role": "tool", "content": body}], [{"role": "tool", "content": "[terminal]"}], "s",
    )
    assert not reverted and len(written) == 1
    assert Path(written[0]).read_bytes() == body.encode()
    assert Path(written[0]).name in rows[0]["content"]


@pytest.mark.parametrize("prefix", ["", "\u754c" * 6000], ids=["preview", "link-past-scan-limit"])
def test_overflow_keeps_an_unflushed_spill_reachable_after_cleanup(tmp_path, monkeypatch, prefix):
    import os
    from persistence.conversation.messages import NewMessage
    from tools.results import cleanup_spillover_cache, extract_persisted_path, maybe_persist_tool_result, pruned_archive_refs

    monkeypatch.setenv("TERMINAL_ENV", "local")
    st, db, _ = _seed_recovery(tmp_path, monkeypatch, [{"role": "user", "content": "Count the entries."}])
    source = "line\n" * 22000 + "RECORDS=381"
    preview = maybe_persist_tool_result(source, "terminal", "c0", threshold=1000)
    original = Path(extract_persisted_path(preview))
    for i, body in enumerate([prefix + preview] + ["x" * 80000 + str(n) for n in range(4)]):
        call = {"id": f"c{i}", "type": "function", "function": {"name": "terminal", "arguments": "{}"}}
        st.messages.append({"role": "assistant", "content": "", "tool_calls": [call]})
        st.messages.append({"role": "tool", "tool_call_id": call["id"], "content": body})

    verdict = _recover_context_length(st, TurnRetryState(), "prompt is too long: 82000 tokens")
    st.agent._compress_context.assert_not_called()
    # Only the rewritten suffix reaches the first flush. No archived database row holds the preview.
    db.messages.append_batch("s", [NewMessage.from_live(row) for row in verdict.messages[1:]])
    orphan = original.with_name("orphan.txt")
    orphan.write_text("unreferenced", encoding="utf-8")
    for path in (original, orphan):
        os.utime(path, (1, 1))
    cleanup_spillover_cache(max_age_hours=1)
    assert not orphan.exists()
    assert original.read_bytes() == source.encode()
    saved = conversation(db, "s")[2]
    if prefix:
        assert saved["content"] == prefix + preview
    else:
        ref, = pruned_archive_refs([saved])
        assert (tmp_path / ref).read_bytes() == preview.encode()


def test_output_reservation_is_counted_once(overflow):
    st, _, _ = overflow
    engine = st.agent.context_compressor
    st.agent.max_tokens = engine.max_tokens = 40000
    engine.threshold_tokens = engine._compute_threshold_tokens(engine.context_length, engine.threshold_percent, engine.max_tokens)

    verdict = _recover_context_length(st, TurnRetryState(), "prompt is too long: 82000 tokens")

    assert st.agent._compress_context.call_count == 0
    assert verdict.provider_overflow_recovery_pending


def test_archive_pointers_must_fit_before_rewriting_the_session(overflow, tmp_path):
    from agent.model_metadata import estimate_messages_tokens_rough as cost

    st, db, _ = overflow
    engine = st.agent.context_compressor
    plan, count = engine._prune_old_tool_results(st.messages, engine.protect_last_n, engine.tail_token_budget)
    assert count == 4
    # The bare stubs just fit. Their read-back paths push the retry over threshold.
    engine.threshold_tokens = st.request_tokens() - cost(st.messages) + cost(plan) + 1
    before = conversation(db, "s")

    _recover_context_length(st, TurnRetryState(), "prompt is too long: 82000 tokens")

    st.agent._compress_context.assert_called_once()
    assert conversation(db, "s") == before
    assert not list((tmp_path / "cache" / "pruned").iterdir())


@pytest.mark.parametrize("reject_retry", [False, True])
def test_retry_rebuilds_the_request_in_the_turn_loop(tmp_path, monkeypatch, reject_retry):
    from unittest.mock import MagicMock

    from agent.compaction.stubs import prune_for_overflow
    from run_agent import AIAgent
    from tests.agent.test_proactive_prune_loop_wiring import _make_tool_defs, _tool_response, _stop_response

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr("agent.turn_interrupt_exit.COMPRESSION_RETRY_PAUSE_S", 0)
    db = storage_handle(tmp_path)
    seed_session(db, "overflow", "cli")
    with (
        patch("tools.schemas.get_tool_definitions", return_value=_make_tool_defs("read_file")),
        patch("tools.schemas.check_toolset_requirements", return_value={}),
        patch("agent.process_bootstrap.OpenAI"),
    ):
        agent = AIAgent(
            api_key="test-key", base_url="https://openrouter.ai/api/v1", model="test/model",
            quiet_mode=True, skip_memory=True, skip_context_files=True, session_id="overflow", persistence=db,
        )
    agent.client = MagicMock()
    agent._disable_streaming = True
    agent._cached_system_prompt = "Test"
    agent._use_prompt_caching = False
    agent.save_trajectories = False
    agent.tool_delay = 0
    agent.context_compressor.update_model(model="test/model", context_length=256000)
    calls = [_tool_response(i) for i in range(4)]
    for i, response in enumerate(calls):
        fn = response.choices[0].message.tool_calls[0].function
        fn.name = "read_file"
        fn.arguments = json.dumps({"path": f"report{i}.txt"})
    error = Exception("This model's maximum context length is 65536 tokens. However, your messages resulted in 82000 tokens.")
    error.status_code = 400
    send = agent.client.chat.completions.create
    send.side_effect = [*calls, error, error if reject_retry else _stop_response()]
    originals = [f"file{i} " + "x" * 78000 for i in range(4)]
    with (
        patch("tools.calls.handle_function_call", side_effect=originals) as dispatch,
        patch("agent.compaction.stubs.prune_for_overflow", wraps=prune_for_overflow) as archive,
        patch.object(agent, "_compress_context", side_effect=lambda rows, system, **kw: (rows, system)) as summarize,
        patch.object(agent, "_cleanup_task_resources"),
    ):
        result = agent.run_conversation("Read all four reports.")
    assert archive.call_count == 1
    assert summarize.call_count == int(reject_retry)
    assert result["completed"] is not reject_retry, str(result.get("error"))[:300]
    assert dispatch.call_count == 4
    assert send.call_count == 6
    rejected = [m["content"] for m in send.call_args_list[-2].kwargs["messages"] if m["role"] == "tool"]
    retry = [m["content"] for m in send.call_args.kwargs["messages"] if m["role"] == "tool"]
    assert len(retry) == len(rejected) == 4
    assert all(len(content) > 70000 for content in rejected)
    assert sum(map(len, retry)) < 10000
    for body, full in zip(retry, rejected):
        path = Path(body.rsplit("full result: ", 1)[1]).expanduser()
        assert path.read_bytes() == full.encode()
    assert [m["content"] for m in conversation(db, "overflow") if m["role"] == "tool"] == retry
