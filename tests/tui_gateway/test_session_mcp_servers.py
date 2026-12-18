"""Per-session MCP servers on ``session.create`` / ``session.resume`` (``mcp_servers``).

A gateway client (the Paseo plugin) hands a session its own MCP servers: they must be validated
into the ``register_mcp_servers`` config shape, stored on the session record (create and the
deferred/cold resume record), registered when the agent builds, and named on THAT agent's
enabled toolsets as ``mcp-<name>`` — while a live resume registers and refreshes immediately.
"""

from __future__ import annotations

import types

import pytest

from tui_gateway import server
from tui_gateway import session_mcp


STDIO = {"name": "paseo", "command": "/usr/bin/env", "args": ["paseo-mcp"], "env": {"TOKEN": "top-secret-value"}}
HTTP = {"name": "docs", "url": "https://mcp.example.test/mcp", "headers": {"Authorization": "Bearer x"}}
SSE = {"name": "events", "url": "https://mcp.example.test/sse", "transport": "sse"}


@pytest.fixture(autouse=True)
def _clean_sessions():
    known = set(server._sessions)
    yield
    with server._sessions_lock:
        for sid in [sid for sid in server._sessions if sid not in known]:
            server._sessions.pop(sid, None)


class _NullScope:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _stub_session_create(monkeypatch):
    """The heavy deps ``session.create`` touches, stubbed (same set as test_protocol)."""
    monkeypatch.setattr(server, "_register_session_cwd", lambda *a, **kw: None)
    monkeypatch.setattr(server, "_schedule_agent_build", lambda *a, **kw: None)
    monkeypatch.setattr(server, "_schedule_session_cap_enforcement", lambda *a, **kw: None)
    monkeypatch.setattr(server, "_enable_gateway_prompts", lambda: None)
    monkeypatch.setattr(server, "_load_show_reasoning", lambda: False)
    monkeypatch.setattr(server, "_load_tool_progress_mode", lambda: None)
    monkeypatch.setattr(server, "_profile_home", lambda p: None)
    monkeypatch.setattr(server, "_profile_build_scope", lambda profile_home: _NullScope())
    monkeypatch.setattr(server, "_seed_row", lambda *a, **kw: None)
    monkeypatch.setattr(server, "_seed_branch_row", lambda *a, **kw: None)
    monkeypatch.setattr(server, "_ensure_session_db_row", lambda *a, **kw: None)
    server._idempotency_keys.clear()


# ── normalize_servers ─────────────────────────────────────────────────────────────────────────


def test_normalize_maps_stdio_and_http_shapes():
    configs = session_mcp.normalize_servers([STDIO, HTTP, SSE])

    assert configs == {
        "paseo": {"command": "/usr/bin/env", "args": ["paseo-mcp"], "env": {"TOKEN": "top-secret-value"}},
        "docs": {"url": "https://mcp.example.test/mcp", "headers": {"Authorization": "Bearer x"}},
        "events": {"url": "https://mcp.example.test/sse", "headers": {}, "transport": "sse"},
    }


def test_normalize_none_means_no_servers():
    assert session_mcp.normalize_servers(None) is None


@pytest.mark.parametrize("raw", ["nope", [{"name": "only-name"}], [STDIO, STDIO]])
def test_normalize_rejects_bad_lists(raw):
    with pytest.raises(ValueError):
        session_mcp.normalize_servers(raw)


def test_normalize_rejects_both_command_and_url():
    with pytest.raises(ValueError, match="exactly one"):
        session_mcp.normalize_servers([
            {"name": "mixed", "command": "x", "url": "https://example.test/mcp"},
        ])


def test_normalize_error_never_echoes_credential_values():
    bad = {"name": "leaky", "command": "x", "env": "NOT-A-DICT", "args": [1]}
    with pytest.raises(ValueError) as excinfo:
        session_mcp.normalize_servers([bad])
    assert "top-secret-value" not in str(excinfo.value)


def test_normalize_rejects_more_than_sixteen_servers():
    many = [{"name": f"s{i}", "command": "x"} for i in range(session_mcp.MAX_SERVERS + 1)]
    with pytest.raises(ValueError, match="at most"):
        session_mcp.normalize_servers(many)


# ── extend_toolsets ───────────────────────────────────────────────────────────────────────────


def test_extend_toolsets_appends_mcp_toolset_once():
    assert session_mcp.extend_toolsets(["file", "mcp-paseo"], ["paseo", "kanban"]) == [
        "file", "mcp-paseo", "mcp-kanban",
    ]


def test_extend_toolsets_keeps_unrestricted_none():
    assert session_mcp.extend_toolsets(None, ["paseo"]) is None


# ── RPC: session.create / session.resume ──────────────────────────────────────────────────────


def test_session_create_stores_normalized_mcp_servers_on_the_session(monkeypatch):
    _stub_session_create(monkeypatch)

    resp = server.handle_request({
        "id": "1", "method": "session.create",
        "params": {"cols": 80, "source": "desktop", "mcp_servers": [STDIO]},
    })

    assert "error" not in resp, resp
    record = server._sessions[resp["result"]["session_id"]]
    tagged = f"paseo_{session_mcp.session_tag(record['session_key'])}"
    assert record["session_mcp_servers"] == {
        tagged: {"command": "/usr/bin/env", "args": ["paseo-mcp"], "env": {"TOKEN": "top-secret-value"}},
    }


def test_normalize_servers_tags_every_name_with_the_session_tag():
    configs = session_mcp.normalize_servers([STDIO, HTTP], tag="ab12cd34")

    assert configs == {
        "paseo_ab12cd34": {"command": "/usr/bin/env", "args": ["paseo-mcp"], "env": {"TOKEN": "top-secret-value"}},
        "docs_ab12cd34": {"url": "https://mcp.example.test/mcp", "headers": {"Authorization": "Bearer x"}},
    }


def test_session_tag_is_stable_short_and_distinct():
    assert session_mcp.session_tag("20261216_215224_3bd5de") == session_mcp.session_tag("20261216_215224_3bd5de")
    assert session_mcp.session_tag("20261216_215224_3bd5de") != session_mcp.session_tag("20261216_171344_487e00")
    assert len(session_mcp.session_tag("x")) == 8


def test_resume_tags_mcp_servers_with_the_resumed_session_id():
    from tui_gateway.methods_session import _Resume
    ctx = _Resume("rid", {"session_id": "20261216_171344_487e00", "mcp_servers": [STDIO]}, "20261216_171344_487e00")

    tagged = f"paseo_{session_mcp.session_tag('20261216_171344_487e00')}"
    assert set(ctx.mcp_servers) == {tagged}
    assert ctx.mcp_error is None


def test_session_create_rejects_invalid_mcp_servers(monkeypatch):
    _stub_session_create(monkeypatch)

    resp = server.handle_request({
        "id": "1", "method": "session.create",
        "params": {"cols": 80, "source": "desktop", "mcp_servers": [{"name": "missing-transport"}]},
    })

    assert resp["error"]["code"] == -32602
    assert "mcp_servers" in resp["error"]["message"]
    assert not [s for s in server._sessions.values() if s.get("session_mcp_servers")]


def test_session_create_rejects_unknown_mcp_server_key(monkeypatch):
    _stub_session_create(monkeypatch)

    resp = server.handle_request({
        "id": "1", "method": "session.create",
        "params": {"cols": 80, "source": "desktop",
                   "mcp_servers": [{"name": "paseo", "command": "x", "opaque": True}]},
    })

    assert resp["error"]["code"] == 4000
    assert "opaque" in resp["error"]["message"]


def test_session_resume_rejects_invalid_mcp_servers_before_any_db_work():
    resp = server.handle_request({
        "id": "1", "method": "session.resume",
        "params": {"session_id": "stored-id", "mcp_servers": "not-a-list"},
    })

    assert resp["error"]["code"] == -32602
    assert "mcp_servers" in resp["error"]["message"]


# ── _make_agent: build-time registration + toolset selection ───────────────────────────────────


def _run_make_agent(monkeypatch, *, enabled_toolsets, session_servers):
    captured = {}
    registered = []

    def fake_agent(**kwargs):
        captured.update(kwargs)
        return types.SimpleNamespace(model=kwargs.get("model"))

    monkeypatch.delenv("HERMES_TUI_TOOLSETS", raising=False)
    monkeypatch.setattr(server, "_load_cfg", lambda: {"model": {"default": "gpt-5.5", "provider": "openai-codex"}})
    monkeypatch.setattr(
        "hermes_cli.runtime_provider.resolve_runtime_provider",
        lambda requested=None, target_model=None: {
            "provider": "openai-codex", "base_url": "https://chatgpt.com/backend-api/codex",
            "api_key": "token", "api_mode": "codex_responses", "credential_pool": None,
        },
    )
    monkeypatch.setattr("run_agent.AIAgent", fake_agent)
    monkeypatch.setattr(server, "_load_enabled_toolsets", lambda platform=None: enabled_toolsets)
    monkeypatch.setattr(server, "_get_db", lambda: None)
    monkeypatch.setattr(server, "_load_disabled_toolsets", lambda: None)
    monkeypatch.setattr(server, "_load_show_reasoning", lambda: False)
    monkeypatch.setattr(server, "_load_provider_routing", dict)
    monkeypatch.setattr(server, "_load_fallback_model", lambda: None)
    monkeypatch.setattr(server, "_load_prefill_messages", lambda: None)
    monkeypatch.setattr(server, "_load_service_tier", lambda: None)
    monkeypatch.setattr(server, "_load_reasoning_config", lambda *a: None)
    monkeypatch.setattr(server, "_resolve_checkpoints_enabled", lambda cfg: False)
    monkeypatch.setattr(server, "_resolve_agent_platform", lambda source=None: "tui")
    monkeypatch.setattr(server, "_agent_cbs", lambda sid: {})
    monkeypatch.setattr(server, "_sessions", {"sid": {"session_mcp_servers": session_servers, "cwd": "/tmp"}})
    monkeypatch.setattr(
        session_mcp, "register_session_servers",
        lambda configs: registered.append(configs) or sorted(configs),
    )
    server._make_agent("sid", "session-key")
    return captured, registered


def test_make_agent_registers_session_servers_and_extends_its_toolsets(monkeypatch):
    captured, registered = _run_make_agent(
        monkeypatch, enabled_toolsets=["file"], session_servers={"paseo": {"command": "paseo-mcp", "args": [], "env": {}}},
    )

    assert registered == [{"paseo": {"command": "paseo-mcp", "args": [], "env": {}}}]
    assert captured["enabled_toolsets"] == ["file", "mcp-paseo"]


def test_make_agent_keeps_unrestricted_toolsets_unrestricted(monkeypatch):
    captured, registered = _run_make_agent(
        monkeypatch, enabled_toolsets=None, session_servers={"paseo": {"command": "paseo-mcp", "args": [], "env": {}}},
    )

    assert registered == [{"paseo": {"command": "paseo-mcp", "args": [], "env": {}}}]
    assert captured["enabled_toolsets"] is None


def test_make_agent_without_session_servers_does_not_touch_toolsets(monkeypatch):
    captured, registered = _run_make_agent(monkeypatch, enabled_toolsets=["file"], session_servers=None)

    assert registered == []
    assert captured["enabled_toolsets"] == ["file"]


# ── live resume: register + refresh immediately ───────────────────────────────────────────────


def _fake_agent():
    invalidated = []
    agent = types.SimpleNamespace(
        enabled_toolsets=["file"], tools=[], valid_tool_names=set(),
        _invalidate_system_prompt=lambda: invalidated.append(True),
    )
    return agent, invalidated


def test_apply_live_servers_registers_and_refreshes_a_built_agent(monkeypatch):
    registered, refreshed = [], []
    monkeypatch.setattr("tools.mcp.manager.register_mcp_servers", lambda configs: registered.append(configs))
    monkeypatch.setattr(
        "agent.tool_snapshot.refresh_agent_mcp_tools",
        lambda agent, quiet_mode=True: refreshed.append(list(agent.enabled_toolsets)) or {"mcp__paseo__x"},
    )
    agent, invalidated = _fake_agent()
    session = {"agent": agent, "running": False, "session_key": "k"}

    session_mcp.apply_live_servers(session, {"paseo": {"command": "paseo-mcp", "args": [], "env": {}}})

    assert session["session_mcp_servers"] == {"paseo": {"command": "paseo-mcp", "args": [], "env": {}}}
    assert registered == [{"paseo": {"command": "paseo-mcp", "args": [], "env": {}}}]
    assert agent.enabled_toolsets == ["file", "mcp-paseo"]
    assert refreshed == [["file", "mcp-paseo"]]
    assert invalidated == [True]


def test_apply_live_servers_defers_tool_refresh_while_running(monkeypatch):
    registered, refreshed = [], []
    monkeypatch.setattr("tools.mcp.manager.register_mcp_servers", lambda configs: registered.append(configs))
    monkeypatch.setattr(
        "agent.tool_snapshot.refresh_agent_mcp_tools",
        lambda agent, quiet_mode=True: refreshed.append(True) or set(),
    )
    agent, _ = _fake_agent()
    session = {"agent": agent, "running": True, "session_key": "k"}

    session_mcp.apply_live_servers(session, {"paseo": {"command": "paseo-mcp", "args": [], "env": {}}})

    assert registered and session["session_mcp_servers"]["paseo"]["command"] == "paseo-mcp"
    assert refreshed == []
    assert agent.enabled_toolsets == ["file"]


def test_resume_live_helper_attaches_servers_inside_profile_scope(monkeypatch):
    registered = []
    monkeypatch.setattr("tools.mcp.manager.register_mcp_servers", lambda configs: registered.append(configs))
    monkeypatch.setattr(
        "agent.tool_snapshot.refresh_agent_mcp_tools", lambda agent, quiet_mode=True: set(),
    )
    scopes = []
    monkeypatch.setattr(server, "_set_session_context", lambda *a, **kw: [])
    monkeypatch.setattr(server, "_clear_session_context", lambda tokens: None)
    monkeypatch.setattr(server, "_session_cwd", lambda session: session.get("cwd", ""))
    monkeypatch.setattr(server, "_profile_build_scope", lambda home: scopes.append(home) or _NullScope())
    agent, _ = _fake_agent()
    session = {"agent": agent, "running": False, "session_key": "k", "profile_home": "/tmp/profile", "cwd": "/tmp"}
    ctx = types.SimpleNamespace(mcp_servers={"paseo": {"command": "paseo-mcp", "args": [], "env": {}}})

    server._apply_resume_mcp_servers_live(ctx, session)

    assert scopes == ["/tmp/profile"]
    assert session["session_mcp_servers"]["paseo"]["command"] == "paseo-mcp"
    assert registered
    assert agent.enabled_toolsets == ["file", "mcp-paseo"]


# ── stale session connections: dead / parked / re-credentialed entries reconnect ────────────────


class _FakeLiveServer:
    def __init__(self, *, live: bool, config: dict | None = None, parked: bool = False):
        self.session = object() if live else None
        self._config = config or {}
        if parked:
            self._park_reason = "reconnects exhausted"


def _stub_shutdown(monkeypatch):
    calls = []
    monkeypatch.setattr(
        "tools.mcp.runtime.shutdown_mcp_servers",
        lambda **kwargs: calls.append(kwargs) or True,
    )
    return calls


def test_release_stale_skips_a_live_matching_server(monkeypatch):
    from tools.mcp.models import _store

    calls = _stub_shutdown(monkeypatch)
    config = {"url": "http://127.0.0.1:1/mcp", "headers": {"Authorization": "Bearer a"}}
    monkeypatch.setattr(_store, "servers", {"paseo_ab12cd34": _FakeLiveServer(live=True, config=config)})

    stale = session_mcp._release_stale_session_servers({"paseo_ab12cd34": dict(config)}, None)

    assert stale == []
    assert calls == []


def test_release_stale_tears_down_a_parked_leftover(monkeypatch):
    from tools.mcp.models import _store

    calls = _stub_shutdown(monkeypatch)
    config = {"url": "http://127.0.0.1:1/mcp", "headers": {"Authorization": "Bearer a"}}
    monkeypatch.setattr(_store, "servers", {"paseo_ab12cd34": _FakeLiveServer(live=False, config=config, parked=True)})

    stale = session_mcp._release_stale_session_servers({"paseo_ab12cd34": dict(config)}, None)

    assert stale == ["paseo_ab12cd34"]
    assert calls and calls[0]["names"] == {"paseo_ab12cd34"} and calls[0]["scope"] is None


def test_release_stale_tears_down_a_credential_mismatch(monkeypatch):
    from tools.mcp.models import _store

    calls = _stub_shutdown(monkeypatch)
    old = {"url": "http://127.0.0.1:1/mcp", "headers": {"Authorization": "Bearer old"}}
    new = {"url": "http://127.0.0.1:1/mcp", "headers": {"Authorization": "Bearer new"}}
    monkeypatch.setattr(_store, "servers", {"paseo_ab12cd34": _FakeLiveServer(live=True, config=old)})

    stale = session_mcp._release_stale_session_servers({"paseo_ab12cd34": dict(new)}, None)

    assert stale == ["paseo_ab12cd34"]
    assert calls and calls[0]["names"] == {"paseo_ab12cd34"}


def test_register_session_servers_releases_stale_then_registers(monkeypatch):
    registered, released = [], []
    monkeypatch.setattr(session_mcp, "_release_stale_session_servers", lambda configs, scope: released.append(list(configs)) or [])
    monkeypatch.setattr("tools.mcp.manager.register_mcp_servers", lambda configs: registered.append(sorted(configs)))

    names = session_mcp.register_session_servers({"paseo_ab12cd34": {"url": "http://127.0.0.1:1/mcp"}})

    assert names == ["paseo_ab12cd34"]
    assert released == [["paseo_ab12cd34"]] and registered == [["paseo_ab12cd34"]]


def test_release_session_servers_shuts_down_the_sessions_own_names(monkeypatch):
    calls = _stub_shutdown(monkeypatch)
    import tools.mcp.models as mcp_models

    monkeypatch.setattr(mcp_models, "_mcp_registry_scope", lambda: None)
    session = {"session_mcp_servers": {"paseo_ab12cd34": {"url": "http://x/mcp"}}}

    assert session_mcp.release_session_servers(session) is True
    assert calls and calls[0]["names"] == {"paseo_ab12cd34"}
    assert session_mcp.release_session_servers({"session_mcp_servers": None}) is False
