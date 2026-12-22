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
