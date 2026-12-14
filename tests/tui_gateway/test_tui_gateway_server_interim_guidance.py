"""Between-turns TUI prompt rebuilds keep the interim preamble line without touching the live callback."""
import contextlib
import threading
import types
from unittest.mock import Mock

import pytest

from tui_gateway import server


def _make_fake_agent():
    from agent.system_prompt import _guidance_parts

    class FakeAgent:
        valid_tool_names = ["read_file"]
        model = "claude"
        _tool_use_enforcement = False
        interim_assistant_callback = None
        _session_db = object()

        def _build_system_prompt(self, system_message=None):
            return "\n\n".join(part for part in _guidance_parts(self) if part)

    return FakeAgent()


@pytest.mark.parametrize("enabled", [True, False], ids=["enabled", "disabled"])
def test_persist_live_session_system_prompt_interim_guidance(monkeypatch, enabled):
    from agent.prompt_builder import INTERIM_PREAMBLE_GUIDANCE
    from agent.system_prompt import _interim_surface

    sessions = Mock()
    persistence = types.SimpleNamespace(sessions=sessions)
    monkeypatch.setattr(server, "_persistence_for", lambda _db: contextlib.nullcontext(persistence))
    monkeypatch.setattr(server, "_load_interim_assistant_messages", lambda: enabled)
    agent = _make_fake_agent()
    server._persist_live_session_system_prompt({"agent": agent, "session_key": "interim-test"})

    prompt = sessions.update_system_prompt.call_args.args[1]
    assert (INTERIM_PREAMBLE_GUIDANCE in prompt) is enabled
    assert agent.interim_assistant_callback is None and not _interim_surface.get()


@pytest.mark.parametrize("enabled", [True, False], ids=["enabled", "disabled"])
def test_compress_session_history_interim_guidance(monkeypatch, enabled):
    from agent.conversation_compression_manual import CompressResult
    from agent.prompt_builder import INTERIM_PREAMBLE_GUIDANCE
    from agent.system_prompt import _interim_surface

    rebuilt = {}

    def fake_compress_now(agent, messages, request, **_kw):
        rebuilt["prompt"] = agent._build_system_prompt(None)
        return CompressResult(
            status="compressed", before_messages=list(messages), after_messages=list(messages[:1]),
            before_tokens=100, after_tokens=20, request=request,
        )

    monkeypatch.setattr("agent.conversation_compression_manual.compress_now", fake_compress_now)
    monkeypatch.setattr(server, "_load_interim_assistant_messages", lambda: enabled)
    monkeypatch.setattr(server, "_get_usage", lambda _agent: {})

    agent = _make_fake_agent()
    history = [{"role": "user", "content": f"m{i}"} for i in range(6)]
    session = {"agent": agent, "session_key": "interim-compress", "history": history, "history_version": 0, "history_lock": threading.Lock()}
    server._compress_session_history(session)

    assert (INTERIM_PREAMBLE_GUIDANCE in rebuilt["prompt"]) is enabled
    assert agent.interim_assistant_callback is None and not _interim_surface.get()
