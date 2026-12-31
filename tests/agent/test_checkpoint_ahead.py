"""The server checkpoint asked for ahead of the trigger (``compression.prepare_ahead`` on the Codex subscription).

* the background request is the chat's last request byte for byte plus the trigger item, over the HTTP client, and
  the chat keeps going meanwhile; at the trigger the checkpoint sits on the row that answered that request, so
  parallel tool calls stay with their results and every later row stays verbatim;
* one request per approach to the trigger, also after a failure; a compaction while it runs waits for it;
* anything it no longer matches asks again inline, and callers that need fewer rows still get a summary;
* Stop closes it, and a closed chat hands it to the session's next agent and keeps nothing.
"""
from __future__ import annotations

import copy
import json
import threading
from types import SimpleNamespace

import pytest

from agent.compaction.modes import prepared as pc
from tests.fixtures.storage_seed import seed_session
from tests.gateway.fixtures.storage_handles import close_storage_handles, storage_handle
from tests.waiting import wait_until

_CODEX = "https://chatgpt.com/backend-api/codex"


class _Server:
    """``client.responses.create``: answers every checkpoint request, the first one only once ``gate`` opens."""

    def __init__(self, fail: bool = False) -> None:
        self.asked, self.closed, self.fail = [], 0, fail
        self.gate = threading.Event()
        self.gate.set()
        self.responses = self

    def create(self, **kwargs):
        body = {**kwargs, **(kwargs.get("extra_body") or {})}
        body.pop("extra_body", None)
        self.asked.append(copy.deepcopy(body))
        if self.fail:
            raise RuntimeError("503 from the server")
        return _Stream(self, len(self.asked))


class _Stream:
    def __init__(self, server: _Server, number: int) -> None:
        self.server, self.number, self.stop = server, number, threading.Event()

    def __iter__(self):
        wait_until(lambda: self.server.gate.is_set() or self.stop.is_set(), what="checkpoint released or closed")
        if self.stop.is_set():
            return
        item = SimpleNamespace(type="compaction", id=f"cmp_{self.number}", encrypted_content=f"sealed-{self.number}")
        yield SimpleNamespace(type="response.output_item.done", item=item)
        usage = SimpleNamespace(input_tokens=18_000, output_tokens=900, total_tokens=18_900)
        yield SimpleNamespace(type="response.completed", response=SimpleNamespace(
            id="r", status="completed", output=[item], usage=usage))

    def close(self):
        if not self.stop.is_set():
            self.server.closed += 1
        self.stop.set()


def _agent(tmp_path, monkeypatch, server, *, config="", prepare_ahead="true", **kwargs):
    from run_agent import AIAgent

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / "config.yaml").write_text(f"compression:\n  prepare_ahead: {prepare_ahead}\n{config}", encoding="utf-8")
    monkeypatch.setattr("tools.schemas.get_tool_definitions", lambda **_: [{"type": "function", "function": {
        "name": "terminal", "description": "Run.", "parameters": {"type": "object", "properties": {}}}}])
    monkeypatch.setattr("tools.schemas.check_toolset_requirements", dict)
    agent = AIAgent(model="gpt-6.3-astra", provider="openai-codex", api_mode="codex_responses", base_url=_CODEX,
                    api_key="test-key", quiet_mode=True, skip_context_files=True, skip_memory=True, **kwargs)
    agent.client = server
    agent.context_compressor.context_length, agent.context_compressor.threshold_tokens = 100_000, 20_000
    return agent


def _rows(n=6):
    rows = []
    for i in range(n):
        rows += [{"role": "user", "content": f"ask {i}"}, {"role": "assistant", "content": f"reply {i}"}]
    return rows


def _near_trigger(agent, rows, tokens=18_000):
    """The state after the newest assistant row answered a request that carried the rows before it."""
    covered = len(rows) - 1
    agent._cached_system_prompt = agent._cached_system_prompt or "You are Hermes."
    pc.note_main_request(agent, {"model": agent.model, "input": [
        {"role": row["role"], "content": row["content"]} for row in rows[:covered]], "store": False}, covered)
    agent.context_compressor.last_prompt_tokens = tokens
    return pc.maybe_prepare(agent, rows, origin="tool-batch")


def _checkpoints(rows):
    return {i: item["encrypted_content"] for i, row in enumerate(rows)
            for item in row.get("codex_reasoning_items") or [] if item.get("type") == "compaction"}


def _compact(agent, rows, **kwargs):
    return agent._compress_context(rows, "You are Hermes.", approx_tokens=20_500, **kwargs)[0]


def _call(call_id):
    return SimpleNamespace(type="function_call", id=f"fc_{call_id}", call_id=call_id, name="terminal",
                           arguments=json.dumps({"n": call_id}))


def _reply(tokens, *calls, text=None):
    output = [_call(c) for c in calls] or [
        SimpleNamespace(type="message", content=[SimpleNamespace(type="output_text", text=text)])]
    return SimpleNamespace(output=output, status="completed", model="gpt-6.3-astra", usage=SimpleNamespace(
        input_tokens=tokens, output_tokens=10, total_tokens=tokens + 10))


def test_the_chat_works_on_while_its_checkpoint_is_written_and_only_the_covered_rows_go(tmp_path, monkeypatch):
    server = _Server()
    server.gate.clear()
    agent = _agent(tmp_path, monkeypatch, server)
    sent, replies = [], [
        _reply(18_000, "a1", "a2"), _reply(20_500, "b1"), _reply(20_900, "c1"), _reply(6_000, text="done")]

    def main_request(kwargs):
        sent.append(copy.deepcopy(kwargs))
        return replies.pop(0)

    def tools(message, messages, *_a, **_k):
        for call in message.tool_calls:
            messages.append({"role": "tool", "tool_call_id": call.id, "content": f"result of {call.id}"})
        if len(sent) == 3:  # the trigger was passed one round ago, with the checkpoint still being written
            server.gate.set()
            wait_until(lambda: not agent.context_compressor.prepared_compaction.has_running_pass(), what="pass done")

    monkeypatch.setattr(agent, "_interruptible_api_call", main_request)
    monkeypatch.setattr(agent, "_execute_tool_calls", tools)
    result = agent.run_conversation("start", conversation_history=_rows(2))
    assert result["final_response"] == "done"

    [asked] = server.asked
    first = dict(sent[0])
    assert first.pop("context_management")
    assert asked.pop("stream") is True
    assert asked.pop("input") == [*first.pop("input"), {"type": "compaction_trigger"}]
    assert {k: v for k, v in asked.items() if k != "timeout"} == {k: v for k, v in first.items() if k != "timeout"}

    assert not any(item.get("type") == "compaction" for item in sent[2]["input"]), "over the trigger, not held up"
    wire = [item for item in sent[3]["input"] if item.get("role") != "developer"]
    assert wire[0]["encrypted_content"] == "sealed-1"
    called = [i["call_id"] for i in wire if i.get("type") == "function_call"]
    assert called == [i["call_id"] for i in wire if i.get("type") == "function_call_output"] and len(called) == 4
    assert "reply 0" not in json.dumps(wire) and "ask 0" in json.dumps(wire)

    compressor = agent.context_compressor
    assert compressor.last_prompt_tokens == 6_000 and not compressor.awaiting_real_usage_after_compression
    assert compressor._ineffective_compression_count == 0


@pytest.mark.parametrize("ready", [True, False], ids=["ready", "still-running"])
def test_a_compaction_uses_or_waits_for_the_one_request(tmp_path, monkeypatch, ready):
    server = _Server()
    agent, rows = _agent(tmp_path, monkeypatch, server), _rows()
    if not ready:
        server.gate.clear()
    thread = _near_trigger(agent, rows)
    if ready:
        thread.join(5)
    else:
        real = pc.PreparedCompaction._await
        monkeypatch.setattr(pc.PreparedCompaction, "_await", lambda s, p: server.gate.set() or real(s, p))
    later = [*rows, {"role": "user", "content": "newer ask"}, {"role": "assistant", "content": "newer reply"}]
    compacted = _compact(agent, later)
    assert _checkpoints(compacted) == {len(rows) - 1: "sealed-1"} and len(server.asked) == 1
    assert [row["content"] for row in compacted] == [row["content"] for row in later]


def _edit(agent, rows):
    rows[1]["content"] = "edited"


def _undo(agent, rows):
    del rows[-4:]


@pytest.mark.parametrize("change", [
    _edit, _undo,
    lambda agent, rows: setattr(agent, "model", "gpt-6.1-sol"),
    lambda agent, rows: setattr(agent, "tools", []),
    lambda agent, rows: setattr(agent, "ephemeral_system_prompt", "Other instructions."),
], ids=["edit", "undo", "model", "tools", "instructions"])
def test_a_checkpoint_that_no_longer_fits_is_asked_for_again_inline(tmp_path, monkeypatch, change):
    server = _Server()
    agent, rows = _agent(tmp_path, monkeypatch, server), _rows()
    _near_trigger(agent, rows).join(5)
    change(agent, rows)
    compacted = _compact(agent, rows)
    assert _checkpoints(compacted) == {len(rows) - 1: "sealed-2"} and len(server.asked) == 2


def test_overflow_recovery_drops_the_ready_checkpoint_for_a_summary(tmp_path, monkeypatch):
    server = _Server()
    agent, rows = _agent(tmp_path, monkeypatch, server), _rows(30)
    _near_trigger(agent, rows).join(5)
    cc = agent.context_compressor
    cc.tail_token_budget = 50
    cc._generate_summary = lambda turns, **_: cc._with_summary_prefix("short")
    compacted = _compact(agent, rows, bypass_cooldown=True, trigger="overflow")
    assert len(compacted) < len(rows) and not _checkpoints(compacted) and len(server.asked) == 1


@pytest.mark.parametrize("path, window", [("prepared", 90), ("inline", 90), ("prepared", None), ("prepared", "bad")])
def test_checkpoint_uses_the_chat_progress_window(tmp_path, monkeypatch, path, window):
    from agent import auxiliary_client as aux
    from agent.compaction.modes.native import checkpoint_ahead, try_native_manual_compaction
    from agent.runtime_scope import bind_profile_scope

    server = _Server()
    agent, rows = _agent(tmp_path, monkeypatch, server), _rows()
    monkeypatch.setattr(agent, "_resolved_api_call_timeout", lambda: 300.0)
    owner = tmp_path / "owner"
    owner.mkdir()
    if window is not None:
        (owner / "config.yaml").write_text(
            f"auxiliary:\n  compression:\n    no_progress_timeout: {window}\n", encoding="utf-8")
    now = 0.0
    events = _Stream.__iter__

    def slow_stream(stream):
        nonlocal now
        # Neither gap is 60s, but lifecycle frames must not re-arm the window.
        for gap in (30, 31):
            now += gap
            yield SimpleNamespace(type="response.in_progress")
        yield from events(stream)

    monkeypatch.setattr(aux, "time", SimpleNamespace(monotonic=lambda: now))
    monkeypatch.setattr(_Stream, "__iter__", slow_stream)
    with bind_profile_scope(owner, hydrate_secrets=False):
        if path == "inline":
            result = try_native_manual_compaction(agent, rows, system_message="Sys", force=True, focus_topic=None)
            assert result is not None and _checkpoints(result) == {len(rows) - 1: "sealed-1"}
            return
        request = checkpoint_ahead(agent, rows, ({"model": agent.model, "input": rows[:-1]}, len(rows) - 1))
    # The sender need not have the chat's profile bound.
    assert request is not None
    if window == 90:
        items = request.send()
        assert items and items[0]["encrypted_content"] == "sealed-1"
    else:
        with pytest.raises(TimeoutError, match=r"produced no output within 60\.0s"):
            request.send()


@pytest.mark.parametrize("outcome", ["timeout", "eof", "cancel", "read_error"])
def test_checkpoint_stream_close_reason(tmp_path, monkeypatch, outcome):
    import httpx

    from agent import auxiliary_client as aux
    from agent.compaction.modes.native import checkpoint_ahead

    server = _Server()
    agent, rows = _agent(tmp_path, monkeypatch, server), _rows()
    request = checkpoint_ahead(agent, rows, ({"model": agent.model, "input": rows[:-1]}, len(rows) - 1))
    assert request is not None
    cancel = threading.Event()
    error = httpx.ReadError("Broken pipe")

    def stalled(stream):
        yield SimpleNamespace(type="response.in_progress")
        if outcome != "read_error":
            assert stream.stop.wait(5), "watchdog did not close the stalled stream"
            if outcome == "cancel":
                cancel.set()  # Both signals are present when the read unwinds.
            if outcome == "eof":
                return
        raise error

    monkeypatch.setattr(_Stream, "__iter__", stalled)
    monkeypatch.setattr(aux, "_AUX_STREAM_NO_PROGRESS_TIMEOUT_SECONDS", 0.5)
    with aux.aux_interrupt_protection(cancel_event=cancel):
        if outcome == "read_error":
            with pytest.raises(httpx.ReadError) as caught:
                request.send()
            assert caught.value is error
        elif outcome == "cancel":
            with pytest.raises(aux.AuxiliaryExplicitCancellation):
                request.send()
        else:
            with pytest.raises(TimeoutError, match=r"produced no output within 0\.5s \(no-progress timeout"):
                request.send()
    assert server.closed == 1


def test_one_request_per_approach_to_the_trigger(tmp_path, monkeypatch):
    server = _Server(fail=True)
    agent, rows = _agent(tmp_path, monkeypatch, server), _rows()
    _near_trigger(agent, rows).join(5)
    agent.context_compressor.prepared_compaction._retry_after = 0.0
    assert _near_trigger(agent, rows) is None and len(server.asked) == 1
    server.fail = False
    assert _near_trigger(agent, rows, tokens=5_000) is None  # well below the band: the next climb is a new approach
    _near_trigger(agent, rows).join(5)
    assert len(server.asked) == 2


def test_a_prefix_with_an_open_tool_call_is_never_condensed(tmp_path, monkeypatch):
    server = _Server()
    agent, rows = _agent(tmp_path, monkeypatch, server), _rows()
    calls = [{"id": c, "type": "function", "function": {"name": "terminal", "arguments": "{}"}} for c in ("x", "y")]
    rows[-3] = {"role": "assistant", "content": "", "tool_calls": calls}
    rows[-2] = {"role": "tool", "tool_call_id": "x", "content": "only one of two"}
    assert _near_trigger(agent, rows) is None and not server.asked


def test_stop_closes_the_running_request_and_a_new_message_does_not(tmp_path, monkeypatch):
    server = _Server()
    server.gate.clear()
    agent, rows = _agent(tmp_path, monkeypatch, server), _rows()
    thread = _near_trigger(agent, rows)
    wait_until(lambda: server.asked, what="request sent")
    agent.interrupt("one more thing")
    assert agent.context_compressor.prepared_compaction.has_running_pass()
    agent.interrupt(hard_cancel=True)
    thread.join(5)
    assert not thread.is_alive() and server.closed
    state = agent.context_compressor.prepared_compaction
    assert state._entry is None and state._pending is None


def test_a_closed_chat_leaves_its_checkpoint_to_the_next_agent_and_keeps_nothing(tmp_path, monkeypatch):
    server, db = _Server(), storage_handle(tmp_path)
    seed_session(db, "S-CKPT", "test")
    rows = _rows()
    first = _agent(tmp_path, monkeypatch, server, persistence=db, session_id="S-CKPT")
    _near_trigger(first, rows).join(5)
    pc.note_main_request(first, {"input": []}, 1)
    first.release_clients()
    state = first.context_compressor.prepared_compaction
    assert state._entry is None and state._pending is None and state._sent is None

    second = _agent(tmp_path, monkeypatch, server, persistence=db, session_id="S-CKPT")
    second._cached_system_prompt = "You are Hermes."
    from agent.compaction.modes.native import try_native_manual_compaction

    compacted = try_native_manual_compaction(second, rows, system_message=None, force=False, focus_topic=None)
    assert _checkpoints(compacted) == {len(rows) - 1: "sealed-1"} and len(server.asked) == 1


@pytest.mark.parametrize("settings, prepares", [
    ({}, True), ({"config": "  codex_responses_compact_threshold: 15000\n"}, False),
    ({"config": "  checkpoint_required: true\n"}, False), ({"config": "  enabled: false\n"}, False),
    ({"config": "  codex_responses_native: false\n"}, False), ({"prepare_ahead": "false"}, False),
], ids=["default", "server-threshold", "checkpoint-required", "disabled", "native-off", "prepare-off"])
def test_no_checkpoint_is_prepared_where_the_settings_say_otherwise(tmp_path, monkeypatch, settings, prepares):
    server = _Server()
    agent = _agent(tmp_path, monkeypatch, server, **settings)
    agent.context_compressor._generate_summary = lambda *_a, **_k: None
    thread = _near_trigger(agent, _rows())
    if thread is not None:
        thread.join(5)
    assert (len(server.asked) == 1) is prepares
