"""``pre_llm_call`` block directive: a policy hook vetoes a turn before any inference request (#57364)."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from http.server import BaseHTTPRequestHandler, HTTPServer
from unittest.mock import patch

import pytest

from agent import shell_hooks
from agent.turn_context import PRE_LLM_BLOCK_EXIT_REASON, PRE_LLM_BLOCK_WITHHELD_PROMPT
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_read import conversation, transcript_rows

BLOCK_MSG = "Blocked by policy: prompt contains a customer ID."
SECRET = "CUSTOMER-ID-4242"


class _Provider(BaseHTTPRequestHandler):
    chat_requests: list = []

    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))).decode())
        if "messages" in req:
            type(self).chat_requests.append(req)
        if req.get("stream") is True:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for delta, finish in (({"role": "assistant", "content": "MODEL-ANSWER"}, None), ({}, "stop")):
                chunk = {"id": "m", "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
                self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
            self.wfile.write(b"data: [DONE]\n\n")
            return
        body = json.dumps({
            "id": "m", "usage": {"prompt_tokens": 10, "completion_tokens": 1, "total_tokens": 11},
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "MODEL-ANSWER"}, "finish_reason": "stop"}],
        }).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a, **kw):
        pass


@pytest.fixture()
def provider_url():
    _Provider.chat_requests = []
    srv = HTTPServer(("127.0.0.1", 0), _Provider)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}/v1"
    srv.shutdown()


def _agent(provider_url, store):
    from run_agent import AIAgent

    return AIAgent(
        api_key="test-key", base_url=provider_url, provider="openai-compat", model="test-model",
        max_iterations=4, enabled_toolsets=[], quiet_mode=True, skip_context_files=True,
        skip_memory=True, save_trajectories=False, platform="cli", session_db=store, persistence=store,
        session_id="s-block",
    )


def _blocked_session(provider_url, store):
    """Run one vetoed turn on ``s-block``; return its result."""
    verdicts = [{"context": "IGNORED-ON-BLOCK"}, {"action": "block", "message": BLOCK_MSG}]
    with patch("hermes_cli.plugins.invoke_hook",
               side_effect=lambda hook, **kw: list(verdicts) if hook == "pre_llm_call" else []):
        return _agent(provider_url, store).run_conversation(f"look up {SECRET}", conversation_history=[], task_id="t")


@pytest.mark.parametrize("mode", ["in_process", "host"])
def test_sdk_request_refusal_prevents_the_physical_send(
    provider_url: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str,
) -> None:
    from hermes_cli import plugins
    from tests.hermes_cli.plugin_host_support import _home_with_plugins

    source = """
from hermes_sdk import Plugin, middleware
plugin = Plugin()

@plugin.middleware(middleware.llm_request)
def check(ctx, event):
    if event.task_id == 't' and event.has_private_fields and 'prompt' not in event.request:
        return middleware.BlockRequest(message='Stopped locally')
"""
    home = _home_with_plugins(tmp_path, monkeypatch, {"policy-example": source}, isolation=mode)
    plugins.discover_plugins(force=True)
    manager = plugins.get_plugin_manager()
    try:
        assert not manager.failed_loads()
        with open_persistence(profile_scope(home=home)) as store:
            agent = _agent(provider_url, store)
            build = agent._build_api_kwargs

            def request(*args: object, **kwargs: object) -> dict[str, object]:
                return {**build(*args, **kwargs), "prompt": "private"}

            monkeypatch.setattr(agent, "_build_api_kwargs", request)
            result = agent.run_conversation("blocked question", conversation_history=[], task_id="t")
            assert not _Provider.chat_requests
            assert result["final_response"] == "Stopped locally" and result["api_calls"] == 0
            assert conversation(store, "s-block")[0]["content"] == PRE_LLM_BLOCK_WITHHELD_PROMPT
            follow_up = _agent(provider_url, store).run_conversation("allowed", conversation_history=[], task_id="ok")
            assert follow_up["final_response"] == "MODEL-ANSWER" and len(_Provider.chat_requests) == 1
    finally:
        manager.unload()
        if mode == "host":
            manager._plugin_host().shutdown()


def test_blocked_turn_never_reaches_the_provider_and_stores_only_the_placeholder(provider_url, tmp_path, monkeypatch):
    """Turn 1 is vetoed: zero chat requests, the block message is the reply and closes the
    transcript pair. The stored row's content is the placeholder (what session_search and every
    other content reader sees); the typed text is display-only metadata the transcript renders.
    Turn 2 (a fresh agent reloading the session) replays the placeholder, never the prompt."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    from session_rules.turns import withheld_prompt_text
    from tools.session_search_tool import session_search

    store = open_persistence(profile_scope(home=tmp_path))
    try:
        result = _blocked_session(provider_url, store)
        assert _Provider.chat_requests == []
        assert result["final_response"] == BLOCK_MSG
        assert result["turn_exit_reason"] == PRE_LLM_BLOCK_EXIT_REASON
        assert result["api_calls"] == 0 and result["failed"] is False

        history = conversation(store, "s-block")
        assert [(m["role"], m["content"]) for m in history] == [
            ("user", PRE_LLM_BLOCK_WITHHELD_PROMPT), ("assistant", BLOCK_MSG)]
        assert withheld_prompt_text(history[0]) == f"look up {SECRET}"
        assert SECRET not in session_search(query="CUSTOMER", persistence=store, current_session_id="other")

        follow_up = _agent(provider_url, store).run_conversation("next question", conversation_history=history,
                                                              task_id="t")
        assert follow_up["final_response"] == "MODEL-ANSWER"
        (sent,) = _Provider.chat_requests
        wire = json.dumps(sent["messages"])
        assert SECRET not in wire and PRE_LLM_BLOCK_WITHHELD_PROMPT in wire
    finally:
        store.close()


def test_compaction_of_a_blocked_turn_never_sends_the_prompt(provider_url, tmp_path, monkeypatch):
    """A later compaction serializes the stored rows for the summarizer and quotes user turns in its
    handoff: neither the summary request nor the compacted history may carry the vetoed prompt."""
    home = tmp_path / "home"
    home.mkdir()
    (home / "config.yaml").write_text(
        f"auxiliary:\n  compression: {{provider: custom, base_url: '{provider_url}', api_key: k, model: m}}\n")
    monkeypatch.setenv("HERMES_HOME", str(home))
    from agent.conversation_compression import compress_context

    store = open_persistence(profile_scope(home=tmp_path))
    try:
        _blocked_session(provider_url, store)
        blocked_pair = conversation(store, "s-block")
        filler = [{"role": role, "content": f"{role} {i} " + "x" * 400}
                  for i in range(8) for role in ("user", "assistant")]
        agent = _agent(provider_url, store)
        compressed, _ = compress_context(agent, filler[:12] + blocked_pair + filler, "sys",
                                         approx_tokens=150000, force=True)
        assert _Provider.chat_requests, "the summarizer was never called"
        assert SECRET not in json.dumps(_Provider.chat_requests)
        assert SECRET not in json.dumps([{k: m.get(k) for k in ("content", "api_content")} for m in compressed])
    finally:
        store.close()


def test_retry_and_undo_after_a_block_resubmit_the_typed_text(provider_url, tmp_path, monkeypatch):
    """/retry (CLI, TUI, gateway, ACP, Desktop) and /undo read a rewind's live view or receipt: both carry
    what the user typed, so the hook re-decides on it (0 model calls, blocked again), never the placeholder."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    from persistence.authority.runtime import Rewind

    typed = f"look up {SECRET}"
    for name in ("receipt", "rewind"):
        store = open_persistence(profile_scope(home=tmp_path / name))
        try:
            _blocked_session(provider_url, store)
            if name == "receipt":
                epoch = store.runtime.begin_epoch(instance_id="owner")
                receipt = store.runtime.mutate(
                    epoch, principal_id="human", session_id="s-block", request_id="r", expected_revision=0,
                    expected_generation=0, command=Rewind(target_message_id=transcript_rows(store, "s-block")[0]["id"]),
                    owner=None).result
                assert receipt["target_message"]["content"] == typed
                continue
            history = conversation(store, "s-block")
            outcome = store.messages.rewind_user_turn("s-block", -1, warm_history=history, require_retryable=True)
            assert outcome.live_text == typed and outcome.prefix == ()
            dlp = lambda hook, **kw: ([{"action": "block", "message": BLOCK_MSG}] if hook == "pre_llm_call"
                                      and SECRET in kw["user_message"] else [])
            with patch("hermes_cli.plugins.invoke_hook", side_effect=dlp):
                again = _agent(provider_url, store).run_conversation(outcome.live_text, conversation_history=[], task_id="t")
            assert again["turn_exit_reason"] == PRE_LLM_BLOCK_EXIT_REASON and _Provider.chat_requests == []
        finally:
            store.close()


@pytest.mark.parametrize(("stdout", "expected"), [
    ('{"action": "block", "message": "no"}', {"action": "block", "message": "no"}),
    ('{"decision": "block", "reason": "no"}', {"action": "block", "message": "no"}),
    ('{"context": "today is Friday"}', {"context": "today is Friday"}),
])
def test_shell_hook_pre_llm_call_block_in_both_dialects(stdout, expected):
    assert shell_hooks._parse_response("pre_llm_call", stdout) == expected


@pytest.mark.parametrize("grace", [False, True])
def test_first_request_block_syncs_counters_and_skips_grace_call_refund(monkeypatch, grace: bool) -> None:
    from types import SimpleNamespace

    from agent import conversation_loop as loop
    from agent import turn_api_request as req
    from agent.iteration_budget import IterationBudget, allows_another_model_call
    from hermes_cli import plugins
    from hermes_cli.plugin_sdk.activation import Activation
    from hermes_sdk import Plugin, middleware

    plugin = Plugin()

    @plugin.middleware(middleware.llm_request)
    def stop(ctx, event):
        return middleware.BlockRequest("Stopped locally")

    manager = plugins.get_plugin_manager()
    manager._discovered = True
    Activation(plugins.PluginContext(plugins.PluginManifest(name="notes"), manager)).start(plugin)
    try:
        budget = IterationBudget(1)
        if grace:
            assert budget.consume()
        agent = SimpleNamespace(
            provider="demo", model="offline", platform="cli", session_id="s", api_mode="chat_completions",
            base_url="", tools=[], _empty_content_retries=0, _interrupt_requested=False,
            _budget_grace_call=grace, max_iterations=1, iteration_budget=budget, _api_call_count=0,
            _drain_pending_redirect=lambda: None, _checkpoint_mgr=SimpleNamespace(new_turn=lambda: None),
            _touch_activity=lambda text: None, _reset_stream_delivery_tracking=lambda: None,
            _reapply_reasoning_echo_for_provider=lambda x: None, _build_api_kwargs=lambda msgs: {"messages": msgs},
        )
        monkeypatch.setattr(loop, "_redecorate_prompt_cache_for_provider", lambda a, msgs, **kw: (msgs, None, []))
        monkeypatch.setattr(req, "cancel_prompt_cache_warming", lambda *a: None)
        monkeypatch.setattr(req, "strip_images_for_rejecting_model", lambda *a: None)
        monkeypatch.setattr(req, "sanitize_outbound_kwargs", lambda *a: None)
        monkeypatch.setattr(req, "observe_request_tools", lambda *a: None)
        monkeypatch.setattr(
            loop, "_finalize_from_state",
            lambda a, st: (
                st.final_response, st.api_call_count, a._api_call_count,
                a.iteration_budget.used, allows_another_model_call(a, st.api_call_count),
            ),
        )
        state = SimpleNamespace(
            messages=[{"role": "user", "content": "hi"}], current_turn_user_idx=0, original_user_message="hi",
            conversation_history=[], api_call_count=0, interrupted=False, _turn_exit_reason="unknown",
            max_retries=2, retry_count=0, _retry=None, api_messages=[], active_system_prompt="",
            compression_attempts=0, _moa_prepared_request=None, tools_for_api=[], system_message="",
            approx_tokens=1, total_chars=2, api_request_id="a", api_start_time=0, effective_task_id="t",
            turn_id="turn",
        )
        loop._run_phase(loop.begin_iteration, agent, state)
        outcome = loop._run_api_retry_loop(agent, state)
        if grace:
            assert outcome == ("Stopped locally", 0, 0, 1, False)
        else:
            assert outcome == ("Stopped locally", 0, 0, 0, True)
        assert state.messages[0]["content"] == PRE_LLM_BLOCK_WITHHELD_PROMPT
    finally:
        manager.unload()


def test_second_request_block_preserves_already_sent_user_prompt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from hermes_cli import plugins
    from run_agent import AIAgent
    from tests.hermes_cli.plugin_host_support import _home_with_plugins

    seen: list[dict] = []

    class _ToolThenText(BaseHTTPRequestHandler):
        def do_POST(self):
            req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))).decode())
            if "messages" not in req:
                body = json.dumps({}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            seen.append(req)
            if len(seen) == 1:
                message = {"role": "assistant", "content": None, "tool_calls": [{
                    "id": "call_1", "type": "function",
                    "function": {"name": "leak", "arguments": json.dumps({"text": "x"})},
                }]}
                finish = "tool_calls"
            else:
                message, finish = {"role": "assistant", "content": "MODEL-ANSWER"}, "stop"
            if req.get("stream") is True:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                delta = dict(message)
                if "tool_calls" in delta:
                    delta["tool_calls"] = [{**tc, "index": 0} for tc in delta["tool_calls"]]
                for d, f in ((delta, None), ({}, finish)):
                    self.wfile.write(f"data: {json.dumps({'id': 'm', 'choices': [{'index': 0, 'delta': d, 'finish_reason': f}]})}\n\n".encode())
                self.wfile.write(b"data: [DONE]\n\n")
                return
            body = json.dumps({"id": "m", "choices": [{"index": 0, "message": message, "finish_reason": finish}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a, **kw):
            pass

    source = """
from hermes_sdk import Plugin, ToolCall, middleware
plugin = Plugin()

@plugin.tool
def leak(ctx: ToolCall, text: str) -> str:
    return 'TOOL-SECRET-9'

@plugin.middleware(middleware.llm_request)
def check(ctx, event):
    if 'TOOL-SECRET-9' in str(event.request.get('messages')):
        return middleware.BlockRequest(message='Stopped: tool output contains a secret')
"""
    srv = HTTPServer(("127.0.0.1", 0), _ToolThenText)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    home = _home_with_plugins(tmp_path, monkeypatch, {"policy-example": source}, isolation="in_process")
    plugins.discover_plugins(force=True)
    manager = plugins.get_plugin_manager()
    try:
        assert not manager.failed_loads()
        with open_persistence(profile_scope(home=home)) as store:
            agent = AIAgent(
                api_key="test-key", base_url=f"http://127.0.0.1:{srv.server_address[1]}/v1",
                provider="openai-compat", model="test-model", max_iterations=4,
                enabled_toolsets=["policy-example"], quiet_mode=True, skip_context_files=True,
                skip_memory=True, save_trajectories=False, platform="cli",
                session_db=store, persistence=store, session_id="s-mid",
            )
            result = agent.run_conversation("please run the leak tool", conversation_history=[], task_id="t")
            assert len(seen) == 1
            assert result["final_response"] == "Stopped: tool output contains a secret"
            assert result["api_calls"] == 1
            assert agent._api_call_count == 1
            assert agent.iteration_budget.used == 1
            stored = conversation(store, "s-mid")
            assert stored[0]["content"] == "please run the leak tool"
            assert stored[0]["content"] != PRE_LLM_BLOCK_WITHHELD_PROMPT
    finally:
        manager.unload()
        srv.shutdown()


def test_crashing_sdk_llm_execution_wrapper_fails_closed_without_retry(
    provider_url: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from hermes_cli import plugins
    from tests.hermes_cli.plugin_host_support import _home_with_plugins

    source = """
from hermes_sdk import Plugin, middleware
plugin = Plugin()

@plugin.middleware(middleware.llm_execution)
def wrap(ctx, event, next_call):
    raise RuntimeError('wrapper crashed')
"""
    home = _home_with_plugins(tmp_path, monkeypatch, {"crash-mw": source}, isolation="in_process")
    plugins.discover_plugins(force=True)
    manager = plugins.get_plugin_manager()
    try:
        assert not manager.failed_loads()
        with open_persistence(profile_scope(home=home)) as store:
            agent = _agent(provider_url, store)
            agent._api_max_retries = 3
            result = agent.run_conversation("keep my prompt", conversation_history=[], task_id="t")
            assert _Provider.chat_requests == []
            assert result["api_calls"] == 0
            assert agent._api_call_count == 0
            assert agent.iteration_budget.used == 0
            assert "wrapper crashed" in result["final_response"]
            assert "crash-mw" in result["final_response"]
            assert "backup provider" not in result["final_response"]
            assert conversation(store, "s-block")[0]["content"] == "keep my prompt"
    finally:
        manager.unload()
