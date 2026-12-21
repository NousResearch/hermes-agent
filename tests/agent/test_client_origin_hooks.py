"""``pre_llm_call`` receives the active turn's explicit client origin."""

from __future__ import annotations

import types
from unittest.mock import patch

import pytest

from agent.turn_context import build_turn_context

PHONE = {"client_id": "kyllene", "input_kind": "voice"}


class _FakeAgent:
    def __init__(self):
        self.session_id = "sess-origin"
        self.model = "test/model"
        self.provider = "openrouter"
        self.base_url = "https://openrouter.ai/api/v1"
        self.api_key = "sk-x"
        self.api_mode = "chat_completions"
        self.platform = "discord"
        self.quiet_mode = True
        self.max_iterations = 90
        self.tools = []
        self.valid_tool_names = set()
        self._skip_mcp_refresh = True
        self.compression_enabled = False
        self.context_compressor = types.SimpleNamespace(protect_first_n=2, protect_last_n=2)
        self._cached_system_prompt = "SYSTEM"
        self._memory_store = None
        self._memory_manager = None
        self._memory_nudge_interval = 0
        self._turns_since_memory = 0
        self._user_turn_count = 0
        self._todo_store = types.SimpleNamespace(has_items=lambda: False)
        self._tool_guardrails = types.SimpleNamespace(reset_for_turn=lambda: None)
        self._compression_warning = None
        self._interrupt_requested = False
        self._memory_write_origin = "assistant_tool"
        self._stream_context_scrubber = None
        self._stream_think_scrubber = None

    def _ensure_db_session(self):
        pass

    def _restore_primary_runtime(self):
        pass

    def _cleanup_dead_connections(self):
        return False

    def _emit_status(self, _msg):
        pass

    def _replay_compression_warning(self):
        pass

    def _hydrate_todo_store(self, *_a, **_k):
        pass

    def _safe_print(self, *_a, **_k):
        pass

    def _persist_session(self, messages, _history=None):
        pass


def _build(agent, **overrides):
    kwargs = dict(
        agent=agent,
        user_message="hello",
        system_message=None,
        conversation_history=None,
        task_id=None,
        stream_callback=None,
        persist_user_message=None,
        restore_or_build_system_prompt=lambda *a, **k: None,
        install_safe_stdio=lambda: None,
        sanitize_surrogates=lambda s: s,
        summarize_user_message_for_log=lambda s: str(s),
        set_session_context=lambda _sid: None,
        set_current_write_origin=lambda _o: None,
        ra=lambda: types.SimpleNamespace(_set_interrupt=lambda *a, **k: None),
    )
    kwargs.update(overrides)
    return build_turn_context(**kwargs)


@pytest.fixture(autouse=True)
def _stub_runtime_main():
    with patch("agent.auxiliary_client.set_runtime_main", lambda *a, **k: None):
        yield


def _capture_pre_llm_call(agent, **overrides):
    captured: list[dict] = []

    def fake_invoke(name, **kwargs):
        if name == "pre_llm_call":
            captured.append(kwargs)
        return []

    with patch("hermes_cli.lifecycle.invoke_hook", side_effect=fake_invoke):
        _build(agent, **overrides)
    assert len(captured) == 1
    return captured[0]


def test_tagged_turn_api_content_sidecar_includes_marker_before_capture():
    agent = _FakeAgent()
    with patch("hermes_cli.lifecycle.invoke_hook", return_value=[{"context": "PLUGIN-CTX"}]):
        ctx = _build(agent, persist_user_display_metadata={"client_origin": PHONE})
    msg = ctx.messages[ctx.current_turn_user_idx]
    assert msg["content"] == "hello"
    assert msg["api_content"] == "[client: kyllene | voice]\nhello\n\nPLUGIN-CTX"


def test_tagged_current_turn_exposes_client_origin_and_origin_string():
    agent = _FakeAgent()
    kwargs = _capture_pre_llm_call(
        agent,
        persist_user_display_metadata={"client_origin": PHONE},
    )
    assert kwargs["client_origin"] == PHONE
    assert kwargs["origin"] == "kyllene"


def test_untagged_current_turn_passes_no_origin_even_with_tagged_history():
    agent = _FakeAgent()
    history = [
        {
            "role": "user",
            "content": "earlier",
            "display_metadata": {"client_origin": PHONE},
        },
        {"role": "assistant", "content": "ok"},
    ]
    kwargs = _capture_pre_llm_call(agent, conversation_history=history)
    assert kwargs["client_origin"] is None
    assert kwargs["origin"] == ""


def test_hook_runs_before_turn_start_compaction_mutates_messages():
    agent = _FakeAgent()
    order: list[str] = []
    hook_history: list[list] = []

    def fake_invoke(name, **kwargs):
        if name == "pre_llm_call":
            order.append("hook")
            hook_history.append(kwargs["conversation_history"])
        return []

    def fake_compaction(_agent, **kwargs):
        order.append("compaction")
        messages = kwargs["messages"]
        messages.clear()
        return types.SimpleNamespace(
            messages=messages,
            active_system_prompt=kwargs["active_system_prompt"],
            conversation_history=kwargs["conversation_history"],
            current_turn_user_idx=0,
            blocked=False,
            compressed=False,
        )

    with (
        patch("hermes_cli.lifecycle.invoke_hook", side_effect=fake_invoke),
        patch("agent.turn_context_compaction.run_turn_start_compaction", side_effect=fake_compaction),
    ):
        _build(agent)

    assert order == ["hook", "compaction"]
    assert hook_history[0][-1]["role"] == "user"
    assert hook_history[0][-1]["content"] == "hello"
