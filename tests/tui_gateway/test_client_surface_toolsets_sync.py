"""One-time rebuild when a desktop turn needs the desktop_ui toolset a TUI-sourced
session did not build (it keeps its stored source when the desktop app continues it)."""

import types

from tui_gateway import server


def _agent(names):
    return types.SimpleNamespace(valid_tool_names=set(names))


def test_sync_rebuilds_once_when_desktop_surface_needs_desktop_ui(monkeypatch):
    session = {"session_key": "session-1", "source": "local", "client_surface": "desktop",
               "agent": _agent({"terminal"})}
    rebuilt = []

    def fake_rebuild(sid, sess, **kw):
        rebuilt.append(kw)
        sess["agent"] = _agent({"terminal", "desktop_preview"})

    monkeypatch.setattr(server, "_rebuild_session_agent", fake_rebuild)
    server._sync_client_surface_toolsets("sid-1", session)

    assert len(rebuilt) == 1
    assert rebuilt[0]["platform_override"] == "local"
    assert session["agent_surface"] == "desktop"

    # the rebuilt agent carries desktop_preview; a later desktop turn does not rebuild again
    server._sync_client_surface_toolsets("sid-1", session)
    assert len(rebuilt) == 1


def test_sync_skips_a_session_that_already_built_desktop_tools(monkeypatch):
    session = {"session_key": "s", "client_surface": "desktop", "agent": _agent({"desktop_preview"})}
    called = []
    monkeypatch.setattr(server, "_rebuild_session_agent", lambda *a, **k: called.append(1))

    server._sync_client_surface_toolsets("sid", session)

    assert called == []
    assert session["agent_surface"] == "desktop"


def test_sync_rebuilds_for_the_desktop_clients_hud_and_voice_surfaces(monkeypatch):
    for surface in ("hud", "voice-live"):
        session = {"session_key": "session-1", "source": "local", "client_surface": surface,
                   "agent": _agent({"terminal"})}
        rebuilt = []

        def fake_rebuild(sid, sess, **kw):
            rebuilt.append(kw)
            sess["agent"] = _agent({"terminal", "desktop_preview"})

        monkeypatch.setattr(server, "_rebuild_session_agent", fake_rebuild)
        server._sync_client_surface_toolsets("sid-1", session)
        assert len(rebuilt) == 1
        assert session["agent_surface"] == "desktop"


def test_sync_ignores_a_tui_surface(monkeypatch):
    session = {"session_key": "s", "client_surface": "tui", "agent": _agent({"terminal"})}
    called = []
    monkeypatch.setattr(server, "_rebuild_session_agent", lambda *a, **k: called.append(1))

    server._sync_client_surface_toolsets("sid", session)

    assert called == []
    assert "agent_surface" not in session


def test_sync_keeps_a_one_turn_model_override_on_the_rebuilt_agent(monkeypatch):
    class _OldAgent:
        valid_tool_names = {"terminal"}
        model = "once-model"
        provider = "once-provider"
        api_key = "once-key"
        base_url = "https://once.example/v1"
        api_mode = "chat_completions"
        reasoning_config = {"effort": "high"}

    switched = []

    class _NewAgent:
        valid_tool_names = {"terminal", "desktop_preview"}
        model = "pinned-model"
        provider = "pinned-provider"
        api_key = "pinned-key"
        base_url = "https://pinned.example/v1"
        api_mode = "chat_completions"
        reasoning_config = None

        def switch_model(self, **kwargs):
            switched.append(kwargs)
            self.model = kwargs["new_model"]
            self.provider = kwargs["new_provider"]
            self.base_url = kwargs["base_url"]
            self.api_mode = kwargs["api_mode"]

    new_agent = _NewAgent()
    session = {"session_key": "session-1", "source": "local", "client_surface": "desktop",
               "agent": _OldAgent()}

    def fake_rebuild(sid, sess, **kw):
        sess["agent"] = new_agent
        return new_agent

    monkeypatch.setattr(server, "_rebuild_session_agent", fake_rebuild)
    server._sync_client_surface_toolsets("sid-1", session)

    assert switched and switched[0]["new_model"] == "once-model"
    assert new_agent.model == "once-model" and new_agent.provider == "once-provider"
    assert new_agent.reasoning_config == {"effort": "high"}
    assert session["agent_surface"] == "desktop"
