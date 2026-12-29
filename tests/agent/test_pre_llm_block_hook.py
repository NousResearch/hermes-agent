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


def _agent(provider_url, store, save_trajectories=False):
    from run_agent import AIAgent

    return AIAgent(
        api_key="test-key", base_url=provider_url, provider="openai-compat", model="test-model",
        max_iterations=4, enabled_toolsets=[], quiet_mode=True, skip_context_files=True,
        skip_memory=True, save_trajectories=save_trajectories, platform="cli", session_db=store, persistence=store,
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
            assert result["failed"] is False
            assert conversation(store, "s-block")[0]["content"] == PRE_LLM_BLOCK_WITHHELD_PROMPT
            follow_up = _agent(provider_url, store).run_conversation("allowed", conversation_history=[], task_id="ok")
            assert follow_up["final_response"] == "MODEL-ANSWER" and len(_Provider.chat_requests) == 1
    finally:
        manager.unload()
        if mode == "host":
            manager._plugin_host().shutdown()


@pytest.mark.parametrize("raw_spinner", [True, False])
def test_crashed_sdk_wrapper_fails_the_turn_and_stops_the_thinking_indicator(
    provider_url: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, raw_spinner: bool,
) -> None:
    from agent.display import KawaiiSpinner
    from hermes_cli import plugins
    from tests.hermes_cli.plugin_host_support import _home_with_plugins

    source = """
from hermes_sdk import Plugin, middleware
plugin = Plugin()
calls = []

@plugin.middleware(middleware.llm_execution)
def crash(ctx, event, next_call):
    calls.append(event)
    raise RuntimeError(f'wrapper broke on call {len(calls)}')
"""
    home = _home_with_plugins(tmp_path, monkeypatch, {"wrapper-example": source}, isolation="in_process")
    plugins.discover_plugins(force=True)
    manager = plugins.get_plugin_manager()
    spinners: list[KawaiiSpinner] = []
    indicator: list[str] = []
    start = KawaiiSpinner.start

    def record(spinner: KawaiiSpinner) -> None:
        spinners.append(spinner)
        start(spinner)

    monkeypatch.setattr(KawaiiSpinner, "start", record)
    try:
        assert not manager.failed_loads()
        with open_persistence(profile_scope(home=home)) as store:
            agent = _agent(provider_url, store)
            if raw_spinner:
                monkeypatch.setattr(agent, "_should_start_quiet_spinner", lambda: True)
            else:
                agent.thinking_callback = indicator.append
            result = agent.run_conversation("question", conversation_history=[], task_id="t")
            assert result["failed"] is True and result["completed"] is False
            assert "wrapper broke on call 1" in result["final_response"]
            assert result["api_calls"] == 0 and not _Provider.chat_requests
            if raw_spinner:
                assert spinners and not any(spinner.running for spinner in spinners)
            else:
                assert len(indicator) > 1 and indicator[0] and indicator[-1] == ""
    finally:
        for spinner in spinners:
            spinner.stop("")
        manager.unload()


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
    from agent.compaction.conversation_compression import compress_context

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


def _vetoed_turn_copies(provider_url, tmp_path, monkeypatch, caplog, verdict):
    """One vetoed turn with trajectories on: ``(stored user row, every file under tmp_path, DEBUG+ log text,
    what post_llm_call was given, the text a rewind hands back)``."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    monkeypatch.chdir(tmp_path)  # trajectory_samples.jsonl lands in the working directory
    seen: dict = {}

    def hooks(hook, **kw):
        seen.setdefault(hook, kw)
        return [verdict] if hook == "pre_llm_call" else []

    store = open_persistence(profile_scope(home=tmp_path))
    try:
        with caplog.at_level("DEBUG"), patch("hermes_cli.plugins.invoke_hook", side_effect=hooks):
            result = _agent(provider_url, store, save_trajectories=True).run_conversation(
                f"look up {SECRET}", conversation_history=[], task_id="t",
                persist_user_display_metadata={"title_preview": f"paste {SECRET}", "reply_to": "m1"})
        assert result["turn_exit_reason"] == PRE_LLM_BLOCK_EXIT_REASON and _Provider.chat_requests == []
        history = conversation(store, "s-block")
        rewound = store.messages.rewind_user_turn("s-block", -1, warm_history=history, require_retryable=True)
    finally:
        store.close()
    assert (tmp_path / "trajectory_samples.jsonl").is_file()
    files = b"".join(f.read_bytes() for f in tmp_path.rglob("*") if f.is_file())
    logs = "\n".join(r.getMessage() for r in caplog.records)
    return history[0], files, logs, seen["post_llm_call"]["user_message"], rewound.live_text


def test_store_prompt_false_veto_leaves_no_copy_of_the_typed_text(provider_url, tmp_path, monkeypatch, caplog):
    """A veto that returns ``store_prompt: false`` (a login check that was handed a password): the row keeps
    the placeholder, and the display metadata, the trajectory, the log, later hooks and /retry get a marker."""
    from session_rules.turns import WITHHELD_PROMPT
    from session_rules.withheld_prompts import UNSTORED_PROMPT

    row, files, logs, later_hook, retried = _vetoed_turn_copies(
        provider_url, tmp_path, monkeypatch, caplog, {"action": "block", "message": BLOCK_MSG, "store_prompt": False})
    assert row["content"] == PRE_LLM_BLOCK_WITHHELD_PROMPT and later_hook == retried == UNSTORED_PROMPT
    # The titler's preview of a large paste is a second copy of the typed text; what is not one stays.
    assert row["display_metadata"] == {WITHHELD_PROMPT: UNSTORED_PROMPT, "reply_to": "m1", "presentation": "user"}
    assert SECRET.encode() not in files and UNSTORED_PROMPT.encode() in files
    assert SECRET not in logs


@pytest.mark.parametrize("store_prompt", [None, True, "false", 0])
def test_only_an_explicit_false_refuses_retention(provider_url, tmp_path, monkeypatch, caplog, store_prompt):
    """Any other value keeps today's behaviour: transcript views and /retry still have the typed text."""
    from session_rules.turns import withheld_prompt_text

    verdict = {"action": "block", "message": BLOCK_MSG, "store_prompt": store_prompt}
    if store_prompt is None:
        del verdict["store_prompt"]
    row, files, _, later_hook, retried = _vetoed_turn_copies(provider_url, tmp_path, monkeypatch, caplog, verdict)
    assert withheld_prompt_text(row) == later_hook == retried == f"look up {SECRET}"
    assert SECRET.encode() in files and "title_preview" not in row["display_metadata"]


def test_the_first_veto_decides_retention(provider_url, tmp_path, monkeypatch):
    """A later hook's ``store_prompt: false`` does not change what the winning veto keeps."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    from session_rules.turns import withheld_prompt_text

    verdicts = [{"action": "block", "message": BLOCK_MSG}, {"action": "block", "message": "x", "store_prompt": False}]
    store = open_persistence(profile_scope(home=tmp_path))
    try:
        with patch("hermes_cli.plugins.invoke_hook",
                   side_effect=lambda hook, **kw: list(verdicts) if hook == "pre_llm_call" else []):
            result = _agent(provider_url, store).run_conversation(f"look up {SECRET}", conversation_history=[], task_id="t")
        assert result["final_response"] == BLOCK_MSG
        assert withheld_prompt_text(conversation(store, "s-block")[0]) == f"look up {SECRET}"
    finally:
        store.close()


@pytest.mark.parametrize(("stdout", "expected"), [
    ('{"action": "block", "message": "no"}', {"action": "block", "message": "no"}),
    ('{"decision": "block", "reason": "no"}', {"action": "block", "message": "no"}),
    ('{"action": "block", "message": "no", "store_prompt": false}',
     {"action": "block", "message": "no", "store_prompt": False}),
    ('{"decision": "block", "reason": "no", "store_prompt": false}',
     {"action": "block", "message": "no", "store_prompt": False}),
    ('{"action": "block", "message": "no", "store_prompt": "false"}', {"action": "block", "message": "no"}),
    ('{"action": "block", "message": "no", "store_prompt": 0}', {"action": "block", "message": "no"}),
    ('{"context": "today is Friday", "store_prompt": false}', {"context": "today is Friday"}),
    ('{"context": "today is Friday"}', {"context": "today is Friday"}),
])
def test_shell_hook_pre_llm_call_block_in_both_dialects(stdout, expected):
    assert shell_hooks.wire._parse_response("pre_llm_call", stdout) == expected
