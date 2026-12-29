"""#51797: the legacy TUI factory forwards rule isolation without disabling memory tools."""
from unittest.mock import patch

import pytest


@pytest.mark.parametrize("isolated", [False, True])
def test_tui_factory_forwards_memory_prompt_gate(monkeypatch, tmp_path, isolated):
    from tui_gateway import server

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("HERMES_IGNORE_RULES", "1" if isolated else "0")
    monkeypatch.setattr(server, "_hermes_home", tmp_path)
    monkeypatch.setattr(server, "_load_cfg", dict)
    monkeypatch.setattr(server, "_get_db", lambda: None)
    monkeypatch.setattr(server, "_load_enabled_toolsets", lambda platform: ["memory", "file"])
    monkeypatch.setattr(server, "_resolve_agent_model_runtime", lambda *a: (
        "fixture", {"provider": "custom", "base_url": "http://127.0.0.1:9/v1", "api_key": "fixture"}))
    with patch("run_agent.AIAgent") as constructor:
        server._make_agent("memory-gate-session", "memory-gate-key", context_cwd_is_launch_artifact=False)
    kwargs = constructor.call_args.kwargs
    assert kwargs["skip_memory_prompt"] is isolated
    assert kwargs["skip_memory"] is isolated
    assert "memory" in kwargs["enabled_toolsets"]


@pytest.mark.parametrize("agent_built", [True, False])
@pytest.mark.parametrize("isolated", [False, True])
def test_tui_background_run_keeps_the_chats_memory_choice(monkeypatch, tmp_path, isolated, agent_built):
    """``prompt.background`` builds a fresh agent: it shows saved memory only when its chat does. Before the chat's
    own agent is built the launch flag decides; afterwards that agent's choice does."""
    from agent.system_prompt import _memory_parts
    from run_agent import AIAgent
    from tests.agent.test_skip_memory_store import _FakeOpenAI
    from tests.test_agent_close_lifecycle import _bg_session
    from tui_gateway import server

    (tmp_path / "memories").mkdir()
    (tmp_path / "memories" / "MEMORY.md").write_text("bg-memory-sentinel\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("HERMES_IGNORE_RULES", "1" if isolated is not agent_built else "0")
    monkeypatch.setattr(server, "_load_enabled_toolsets", lambda platform: ["memory"])
    monkeypatch.setattr(server, "_load_cfg", dict)
    monkeypatch.setattr(server, "_get_db", lambda: None)
    monkeypatch.setattr(server, "_start_agent_build", lambda sid, session: None)
    monkeypatch.setattr("agent.process_bootstrap.OpenAI", _FakeOpenAI)
    runs, bodies = [], []

    def record(agent, **kwargs):
        runs.append((" ".join(_memory_parts(agent)), agent._memory_store is not None, kwargs["user_message"]))
        return {"final_response": "done"}

    built = []
    route = {"api_key": "fixture", "base_url": "http://127.0.0.1:9/v1", "provider": "custom", "model": "fixture"}
    original = AIAgent.__init__
    monkeypatch.setattr(AIAgent, "__init__", lambda self, **kw: built.append(kw) or original(self, **{**kw, **route}))
    monkeypatch.setattr(AIAgent, "run_conversation", record)
    monkeypatch.setattr(server, "_spawn_side_agent",
                        lambda rid, session, task_id, parent, event, body, **kw: bodies.append(body) or {"result": {}})
    chat = AIAgent(quiet_mode=True, skip_context_files=True, enabled_toolsets=["memory"],
                   skip_memory=isolated, skip_memory_prompt=isolated) if agent_built else None
    sid = f"memory-gate-bg-{isolated}-{agent_built}"
    try:
        _bg_session(server, sid)["agent"] = chat
        response = server._methods["prompt.background"](1, {"session_id": sid, "text": "do work"})
        assert "error" not in response, response
        bodies[0]()
    finally:
        server._sessions.pop(sid, None)
        if chat is not None:
            chat.close()
    [(shown, has_store, text)] = runs
    assert text == "do work"
    assert ("bg-memory-sentinel" in shown) is not isolated
    assert has_store  # the memory tool still works
    assert built[-1].get("skip_memory", False) is isolated  # and no external provider is loaded either
