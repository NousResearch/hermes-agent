"""E2E tests for the per-profile MCP lifecycle RPCs (mcp.servers.*).

These drive the real registered gateway handlers against a real temp
``HERMES_HOME`` with named profile dirs — no mocks of the config/mcp layer — and
assert that every write lands in the RIGHT profile's ``config.yaml`` / ``.env``
and NEVER leaks into the launch (default) profile.

Covered: add + list + set_api_key + remove, profile isolation, and the
duplicate/not-found error envelopes.
"""

from __future__ import annotations

import os
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from tui_gateway import server
from tests.fixtures.storage_seed import seed_messages, seed_session
from tests.tools.mcp.test_mcp_structured_content import _fake_run_on_mcp_loop


@pytest.fixture
def hermes_root(tmp_path, monkeypatch):
    """A temp HERMES_HOME root with two named profiles: 'work' and 'other'.

    Pointing HERMES_HOME at a dir outside ~/.hermes makes it the profile ROOT
    (get_default_hermes_root's Docker/custom branch), so named profiles live at
    ``<root>/profiles/<name>/`` and the launch/default profile is ``<root>``.
    """
    root = tmp_path / "hermes_home"
    (root / "profiles" / "work").mkdir(parents=True)
    (root / "profiles" / "other").mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(root))
    # Make sure no stale process-wide home override leaks in from another test.
    from hermes_constants import get_hermes_home_override

    assert get_hermes_home_override() is None
    return root


def _call(method, params=None):
    handler = server._methods[method]
    return handler(1, params or {})


def _result(resp):
    assert "error" not in resp, resp.get("error")
    return resp["result"]


def _read_yaml(path: Path) -> dict:
    """Read a config.yaml directly for assertions (test-side, not the guarded loader)."""
    import hermes_yaml as yaml

    if not path.is_file():
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def test_add_lands_in_named_profile_only(hermes_root):
    root = hermes_root
    resp = _call(
        "mcp.servers.add",
        {
            "profile": "work",
            "name": "weather",
            "config": {"url": "https://mcp.example.com/weather"},
        },
    )
    result = _result(resp)
    assert result["ok"] is True
    assert result["server"]["transport"] == "http"
    assert result["server"]["url"] == "https://mcp.example.com/weather"

    work_cfg = _read_yaml(root / "profiles" / "work" / "config.yaml")
    assert "weather" in work_cfg.get("mcp_servers", {})
    assert work_cfg["mcp_servers"]["weather"]["url"] == "https://mcp.example.com/weather"

    # The launch/default profile and the sibling profile stay untouched.
    default_cfg = _read_yaml(root / "config.yaml")
    assert "weather" not in default_cfg.get("mcp_servers", {})
    other_cfg = _read_yaml(root / "profiles" / "other" / "config.yaml")
    assert "weather" not in other_cfg.get("mcp_servers", {})


def test_list_reflects_the_scoped_profile(hermes_root):
    _result(
        _call(
            "mcp.servers.add",
            {"profile": "work", "name": "svc-a", "config": {"command": "svc-a-bin"}},
        )
    )
    _result(
        _call(
            "mcp.servers.add",
            {"profile": "other", "name": "svc-b", "config": {"command": "svc-b-bin"}},
        )
    )

    work_names = [s["name"] for s in _result(_call("mcp.servers.list", {"profile": "work"}))["servers"]]
    other_names = [s["name"] for s in _result(_call("mcp.servers.list", {"profile": "other"}))["servers"]]

    assert work_names == ["svc-a"]
    assert other_names == ["svc-b"]

    # stdio transport surfaced correctly.
    work_server = _result(_call("mcp.servers.list", {"profile": "work"}))["servers"][0]
    assert work_server["transport"] == "stdio"
    assert work_server["command"] == "svc-a-bin"


def test_status_is_profile_scoped_and_credential_safe(hermes_root):
    _result(
        _call(
            "mcp.servers.add",
            {"profile": "work", "name": "svc-a", "config": {"command": "svc-a-bin"}},
        )
    )
    _result(
        _call(
            "mcp.servers.add",
            {"profile": "other", "name": "svc-b", "config": {"command": "svc-b-bin"}},
        )
    )

    payload = _result(_call("mcp.servers.status", {"profile": "work"}))

    assert payload["checked_at"] > 0
    assert payload["servers"] == [
        {
            "name": "svc-a",
            "transport": "stdio",
            "tools": 0,
            "connected": False,
            "disabled": False,
            "status": "configured",
            "source": "config",
            "plugin": None,
            "needs_auth": False,
        }
    ]
    assert "error" not in str(payload)


def test_status_reports_parked_servers_and_flags_rejected_oauth(hermes_root):
    """Desktop's background health toast reads this flag instead of probing (#89576, #142406)."""
    from tools.mcp import client as mcp_tool

    for name in ("expired", "offline", "dropped"):
        _result(_call("mcp.servers.add", {"name": name, "config": {"url": f"https://{name}.example/mcp"}}))
    expired, offline, dropped = (mcp_tool.MCPServerTask(n) for n in ("expired", "offline", "dropped"))
    expired._auth_park = (object(), "stamp")
    # Connected once, then parked after reconnects ran out: no connect error is recorded.
    dropped._park_reason = "from parked state"
    with mcp_tool._lock:
        saved_servers, saved_errors = dict(mcp_tool._servers), dict(mcp_tool._server_connect_errors)
        mcp_tool._servers.update(expired=expired, offline=offline, dropped=dropped)
        mcp_tool._server_connect_errors.update(expired="401 Unauthorized", offline="All connection attempts failed")

    try:
        payload = _result(_call("mcp.servers.status", {}))
    finally:
        with mcp_tool._lock:
            mcp_tool._servers.clear()
            mcp_tool._servers.update(saved_servers)
            mcp_tool._server_connect_errors.clear()
            mcp_tool._server_connect_errors.update(saved_errors)

    rows = {row["name"]: row for row in payload["servers"]}
    assert (rows["expired"]["status"], rows["expired"]["needs_auth"]) == ("failed", True)
    assert (rows["offline"]["status"], rows["offline"]["needs_auth"]) == ("failed", False)
    assert (rows["dropped"]["status"], rows["dropped"]["needs_auth"]) == ("failed", False)
    assert "Unauthorized" not in str(payload) and "attempts" not in str(payload)


def test_status_does_not_mix_launch_runtime_into_another_profile(hermes_root):
    from tools.mcp import client as mcp_tool

    _result(
        _call(
            "mcp.servers.add",
            {"profile": "work", "name": "shared", "config": {"command": "work-bin"}},
        )
    )
    launch_server = SimpleNamespace(
        session=object(),
        _registered_tool_names=["launch_secret_tool"],
        _tools=[],
        _sampling=None,
    )
    with mcp_tool._lock:
        saved_servers = dict(mcp_tool._servers)
        saved_scopes = dict(mcp_tool._server_scope_keys)
        mcp_tool._servers["shared"] = launch_server
        mcp_tool._server_scope_keys.pop("shared", None)

    try:
        payload = _result(_call("mcp.servers.status", {"profile": "work"}))
    finally:
        with mcp_tool._lock:
            mcp_tool._servers.clear()
            mcp_tool._servers.update(saved_servers)
            mcp_tool._server_scope_keys.clear()
            mcp_tool._server_scope_keys.update(saved_scopes)

    assert payload["servers"][0]["status"] == "configured"
    assert payload["servers"][0]["tools"] == 0


def test_status_includes_named_profile_runtime_in_multiplex(hermes_root):
    from agent.secret_scope import is_multiplex_active, set_multiplex_active
    from hermes_constants import (
        hermes_home_key,
        reset_hermes_home_override,
        set_hermes_home_override,
    )
    from tools.mcp import client as mcp_tool

    _result(
        _call(
            "mcp.servers.add",
            {"profile": "work", "name": "shared", "config": {"command": "work-bin"}},
        )
    )
    work_token = set_hermes_home_override(hermes_root / "profiles" / "work")
    try:
        work_scope = hermes_home_key()
    finally:
        reset_hermes_home_override(work_token)

    work_server = SimpleNamespace(
        session=object(),
        _registered_tool_names=["work_tool"],
        _tools=[],
        _sampling=None,
    )
    previous_multiplex = is_multiplex_active()
    with mcp_tool._lock:
        saved_servers = dict(mcp_tool._servers)
        saved_scopes = dict(mcp_tool._server_scope_keys)
        mcp_tool._servers["shared"] = work_server  # type: ignore[assignment]
        mcp_tool._server_scope_keys["shared"] = work_scope

    set_multiplex_active(True)
    try:
        payload = _result(_call("mcp.servers.status", {"profile": "work"}))
    finally:
        set_multiplex_active(previous_multiplex)
        with mcp_tool._lock:
            mcp_tool._servers.clear()
            mcp_tool._servers.update(saved_servers)
            mcp_tool._server_scope_keys.clear()
            mcp_tool._server_scope_keys.update(saved_scopes)

    assert payload["servers"][0]["status"] == "connected"
    assert payload["servers"][0]["tools"] == 1


def test_set_api_key_writes_env_and_header_to_right_profile(hermes_root):
    root = hermes_root
    _result(
        _call(
            "mcp.servers.add",
            {
                "profile": "work",
                "name": "gizmo",
                "config": {"url": "https://mcp.example.com/gizmo"},
            },
        )
    )

    resp = _result(
        _call(
            "mcp.servers.set_api_key",
            {"profile": "work", "name": "gizmo", "value": "sk-secret-123"},
        )
    )
    assert resp["ok"] is True
    env_var = resp["env_var"]
    assert env_var == "MCP_GIZMO_API_KEY"

    # The secret is in the work profile's .env — and NOT the default profile's.
    work_env = (root / "profiles" / "work" / ".env").read_text(encoding="utf-8")
    assert "MCP_GIZMO_API_KEY=sk-secret-123" in work_env
    assert not (root / ".env").exists() or "sk-secret-123" not in (root / ".env").read_text(
        encoding="utf-8"
    )

    # config.yaml stores only the interpolation template, never the raw secret.
    work_cfg = _read_yaml(root / "profiles" / "work" / "config.yaml")
    headers = work_cfg["mcp_servers"]["gizmo"]["headers"]
    assert headers["Authorization"] == "Bearer ${MCP_GIZMO_API_KEY}"
    assert "sk-secret-123" not in str(work_cfg)


def test_set_api_key_stdio_references_env_block(hermes_root):
    root = hermes_root
    _result(
        _call(
            "mcp.servers.add",
            {"profile": "work", "name": "localtool", "config": {"command": "localtool-bin"}},
        )
    )
    resp = _result(
        _call(
            "mcp.servers.set_api_key",
            {
                "profile": "work",
                "name": "localtool",
                "env_var": "LOCALTOOL_TOKEN",
                "value": "tok-xyz",
            },
        )
    )
    assert resp["env_var"] == "LOCALTOOL_TOKEN"

    work_cfg = _read_yaml(root / "profiles" / "work" / "config.yaml")
    env_block = work_cfg["mcp_servers"]["localtool"]["env"]
    assert env_block["LOCALTOOL_TOKEN"] == "${LOCALTOOL_TOKEN}"
    work_env = (root / "profiles" / "work" / ".env").read_text(encoding="utf-8")
    assert "LOCALTOOL_TOKEN=tok-xyz" in work_env


def test_remove_scoped_to_profile(hermes_root):
    root = hermes_root
    _result(
        _call(
            "mcp.servers.add",
            {"profile": "work", "name": "temp", "config": {"command": "temp-bin"}},
        )
    )
    # Same-named server in a different profile must be unaffected by the remove.
    _result(
        _call(
            "mcp.servers.add",
            {"profile": "other", "name": "temp", "config": {"command": "temp-bin"}},
        )
    )

    resp = _result(_call("mcp.servers.remove", {"profile": "work", "name": "temp"}))
    assert resp["removed"] is True

    assert "temp" not in _read_yaml(root / "profiles" / "work" / "config.yaml").get("mcp_servers", {})
    # The 'other' profile still has its server.
    assert "temp" in _read_yaml(root / "profiles" / "other" / "config.yaml").get("mcp_servers", {})


def test_add_duplicate_and_missing_errors(hermes_root):
    _result(
        _call(
            "mcp.servers.add",
            {"profile": "work", "name": "dup", "config": {"command": "dup-bin"}},
        )
    )
    dup = _call(
        "mcp.servers.add",
        {"profile": "work", "name": "dup", "config": {"command": "dup-bin"}},
    )
    assert "error" in dup
    assert dup["error"]["code"] == 4090

    missing = _call("mcp.servers.remove", {"profile": "work", "name": "nope"})
    assert "error" in missing
    assert missing["error"]["code"] == 4064

    bad_profile = _call(
        "mcp.servers.add",
        {"profile": "ghost", "name": "x", "config": {"command": "x"}},
    )
    assert "error" in bad_profile
    assert bad_profile["error"]["code"] == 4064


def test_add_requires_transport(hermes_root):
    resp = _call("mcp.servers.add", {"profile": "work", "name": "empty", "config": {}})
    assert "error" in resp
    assert resp["error"]["code"] == 4063


def _catalog_http_entry(*, auth: str | None = None):
    """A real HTTP catalog entry. Assertions compare the saved block to this manifest."""
    from hermes_cli.mcp_catalog import list_catalog

    for entry in list_catalog():
        if entry.transport.type != "http" or not entry.transport.url:
            continue
        if auth is not None and entry.auth.type != auth:
            continue
        return entry
    raise AssertionError(f"catalog has no http entry with auth={auth!r}")


def _saved_server(root: Path, profile: str, name: str) -> dict:
    path = root / "profiles" / profile / "config.yaml" if profile else root / "config.yaml"
    return (_read_yaml(path).get("mcp_servers") or {}).get(name) or {}


def test_add_catalog_id_in_profile_param_saves_manifest_in_that_profile(hermes_root):
    """Desktop add-from-catalog sends {profile, name, preset} with a catalog id."""
    entry = _catalog_http_entry()
    result = _result(
        _call(
            "mcp.servers.add",
            {"profile": "work", "name": entry.name, "preset": entry.name},
        )
    )

    assert result["ok"] is True
    assert result["server"]["transport"] == "http"
    saved = _saved_server(hermes_root, "work", entry.name)
    assert saved["url"] == entry.transport.url
    assert entry.name not in (_read_yaml(hermes_root / "config.yaml").get("mcp_servers") or {})
    other = _read_yaml(hermes_root / "profiles" / "other" / "config.yaml").get("mcp_servers") or {}
    assert entry.name not in other


def test_oauth_catalog_add_follows_routed_profile_not_payload(hermes_root):
    """OAuth add sends {name, preset} only. requestGatewayForAgent carries the
    profile as routing metadata, so the write follows the bound scope."""
    from agent.secret_scope import is_multiplex_active, set_multiplex_active
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override

    entry = _catalog_http_entry(auth="oauth")
    routed = hermes_root / "profiles" / "work"
    previous = is_multiplex_active()
    set_multiplex_active(False)
    token = set_hermes_home_override(routed)
    try:
        result = _result(
            _call("mcp.servers.add", {"name": entry.name, "preset": entry.name})
        )
    finally:
        reset_hermes_home_override(token)
        set_multiplex_active(previous)

    assert result["server"]["transport"] == "http"
    assert result["server"]["auth"] == "oauth"
    saved = _saved_server(hermes_root, "work", entry.name)
    assert saved["url"] == entry.transport.url
    assert saved["auth"] == "oauth"
    assert entry.auth.type == "oauth"
    assert entry.name not in (_read_yaml(hermes_root / "config.yaml").get("mcp_servers") or {})
    assert not _saved_server(hermes_root, "other", entry.name)


def test_explicit_transport_wins_over_catalog_or_unknown_preset(hermes_root):
    entry = _catalog_http_entry()
    catalog = _result(
        _call(
            "mcp.servers.add",
            {
                "profile": "work",
                "name": "kept-catalog",
                "preset": entry.name,
                "config": {"command": "explicit-bin"},
            },
        )
    )
    unknown = _result(
        _call(
            "mcp.servers.add",
            {
                "profile": "work",
                "name": "kept-unknown",
                "preset": "not-a-catalog-entry",
                "config": {"url": "https://override.example/mcp"},
            },
        )
    )

    assert catalog["server"]["command"] == "explicit-bin"
    assert catalog["server"]["url"] != entry.transport.url
    saved_catalog = _saved_server(hermes_root, "work", "kept-catalog")
    assert saved_catalog["command"] == "explicit-bin"
    assert saved_catalog.get("url") != entry.transport.url
    assert unknown["server"]["url"] == "https://override.example/mcp"
    assert _saved_server(hermes_root, "work", "kept-unknown")["url"] == "https://override.example/mcp"


def test_unknown_preset_returns_4063_and_writes_nothing(hermes_root):
    resp = _call(
        "mcp.servers.add",
        {"profile": "work", "name": "unknown", "preset": "not-a-catalog-entry"},
    )

    assert resp["error"]["code"] == 4063
    assert not _saved_server(hermes_root, "work", "unknown")
    assert "unknown" not in (_read_yaml(hermes_root / "config.yaml").get("mcp_servers") or {})


def test_cli_preset_still_fills_transport_when_not_in_catalog(hermes_root):
    from hermes_cli import mcp_config
    from hermes_cli.mcp_catalog import get_entry

    preset_name = next(
        name for name in mcp_config._MCP_PRESETS if get_entry(name) is None
    )
    expected = mcp_config._MCP_PRESETS[preset_name]
    result = _result(
        _call(
            "mcp.servers.add",
            {"profile": "work", "name": "cli-preset", "preset": preset_name},
        )
    )

    saved = _saved_server(hermes_root, "work", "cli-preset")
    assert result["server"]["command"] == expected["command"]
    assert saved["command"] == expected["command"]
    assert saved.get("args") == list(expected.get("args") or [])


def test_default_profile_add_when_profile_omitted(hermes_root):
    root = hermes_root
    _result(
        _call(
            "mcp.servers.add",
            {"name": "rootsvc", "config": {"command": "rootsvc-bin"}},
        )
    )
    # Omitted profile → launch/default profile == HERMES_HOME root config.yaml.
    default_cfg = _read_yaml(root / "config.yaml")
    assert "rootsvc" in default_cfg.get("mcp_servers", {})
    # ...and NOT in a named profile.
    assert "rootsvc" not in _read_yaml(root / "profiles" / "work" / "config.yaml").get(
        "mcp_servers", {}
    )


def test_test_resolves_env_refs_from_requested_profile_secret_scope(hermes_root, monkeypatch):
    """``mcp.servers.test`` for a secondary must expand its ``${VAR}`` header from THAT profile's
    secret scope, not the launch process's ``os.environ`` (the default profile's value) — the
    Desktop MCP setup "Test connection" otherwise reports green against the wrong credential.
    ``os.environ`` is never mutated by the scope."""
    from hermes_cli import mcp_config

    work = hermes_root / "profiles" / "work"
    (work / ".env").write_text("ALPHA_ONLY_TOKEN=work-token\n", encoding="utf-8")
    (work / "config.yaml").write_text(
        "mcp_servers:\n  srv:\n    url: http://x/mcp\n"
        "    headers:\n      Authorization: Bearer ${ALPHA_ONLY_TOKEN}\n", encoding="utf-8")
    monkeypatch.setenv("ALPHA_ONLY_TOKEN", "default-process-token")

    resolved = {}

    def fake_probe(name, config, connect_timeout=30, details=None):
        resolved.update(mcp_config._resolve_mcp_server_config(config).get("headers", {}))
        return [("tool-a", "desc")]

    monkeypatch.setattr(mcp_config, "_probe_single_server", fake_probe)
    result = _result(_call("mcp.servers.test", {"profile": "work", "name": "srv"}))

    assert result["ok"] is True
    assert resolved["Authorization"] == "Bearer work-token"
    assert os.environ["ALPHA_ONLY_TOKEN"] == "default-process-token"


def test_an_mcp_add_under_ignore_user_config_writes_no_secret(hermes_root, monkeypatch):
    work = hermes_root / "profiles" / "work"
    monkeypatch.setenv("HERMES_IGNORE_USER_CONFIG", "1")
    resp = _call("mcp.servers.add", {"profile": "work", "name": "gizmo",
                                     "config": {"url": "https://mcp.example.com/gizmo"}, "bearer_token": "sk-new"})
    assert "--ignore-user-config" in resp["error"]["message"]
    assert not (work / ".env").exists()
    assert "gizmo" not in _read_yaml(work / "config.yaml").get("mcp_servers", {})


def test_a_refused_config_write_answers_the_rpc_with_the_refusal(monkeypatch):
    from hermes_cli.config_backend import ConfigIgnoredError

    def refuse(rid, params):
        raise ConfigIgnoredError()

    monkeypatch.setitem(server._methods, "test.refused_write", refuse)
    resp = server.handle_request({"jsonrpc": "2.0", "id": 7, "method": "test.refused_write", "params": {}})
    assert resp["error"]["code"] == 4001
    assert "--ignore-user-config" in resp["error"]["message"]


# MCP Apps host (mcp.app.*) -------------------------------------------------------------------------

_VIEW_URI = "ui://srv/view.html"


@pytest.fixture
def mcp_app(tmp_path, monkeypatch):
    """A live session owned by ``transport`` in its own profile home (its agent writes rows as
    ``agent-sid`` into that home's real state.db), and two MCP servers connected for that
    profile: ``srv`` (the view's) and ``other``. ``key`` maps a server name to its connection key."""
    from unittest.mock import MagicMock, patch

    from mcp.types import Tool

    from persistence_assembly import open_persistence, profile_scope
    from tools.mcp import client as mcp_tool
    from tools.mcp.scope import _server_key

    def tool(name, **ui):
        return Tool(name=name, inputSchema={"type": "object"}, _meta={"ui": {"resourceUri": _VIEW_URI, **ui}})

    def mcp_server(tools, **extra):
        return SimpleNamespace(session=MagicMock(), _rpc_lock=None, tool_timeout=30.0, _tools=tools, **extra)

    srv = mcp_server([tool("view"), tool("refresh", visibility=["app"]), tool("peek", visibility=["app"]),
                      tool("model_only", visibility=["model"]), tool("hidden")],
                     _config={"tools": {"exclude": ["hidden"]}})
    other = mcp_server([tool("elsewhere")], _config={})
    home = tmp_path / "profile"
    home.mkdir()
    transport = SimpleNamespace(write=lambda frame: True)
    session = {"session_key": "owner-key", "agent": SimpleNamespace(session_id="agent-sid"), "transport": transport,
               "profile_home": str(home), "history": [], "history_lock": threading.Lock(), "history_version": 0}
    monkeypatch.setitem(server._sessions, "ui-sid", session)
    with server._session_profile_runtime_scope(session, hydrate_secrets=False):
        key = {name: _server_key(name) for name in ("srv", "other")}
    # Registration records each server's trust tier; a server without one is gated as untrusted.
    monkeypatch.setitem(mcp_tool._server_trust_levels, key["srv"], "full")
    with open_persistence(profile_scope(home=home)) as db, \
         patch.dict(mcp_tool._servers, {key["srv"]: srv, key["other"]: other}), \
         patch("tools.mcp.loop._run_on_mcp_loop", side_effect=_fake_run_on_mcp_loop):
        seed_session(db, "agent-sid", "tui", model="test/model")
        yield SimpleNamespace(transport=transport, db=db, srv=srv, other=other, key=key)


def _app_rpc(transport, method, **params):
    """One ``mcp.app.*`` request over the contract-checked dispatch, from *transport*."""
    from tui_gateway.transport import bind_transport, reset_transport

    token = bind_transport(transport)
    try:
        return server.handle_request({"id": 1, "method": method, "params": {"session_id": "ui-sid", **params}})
    finally:
        reset_transport(token)


def _view_row(db, call_id, record):
    """The committed tool row of a view call (as ``_commit_tool_result`` leaves it)."""
    seed_messages(db, "agent-sid", {"role": "assistant", "content": "", "tool_calls": [
        {"id": call_id, "type": "function", "function": {"name": "mcp__srv__view", "arguments": "{}"}}]},
        {"role": "tool", "content": "{}", "tool_name": "mcp__srv__view", "tool_call_id": call_id,
         "display_metadata": {"mcp_app": record}})


def test_mcp_app_view_answers_from_the_calls_committed_row(mcp_app):
    failed = {"content": [{"type": "text", "text": "no such city"}], "isError": True}
    _view_row(mcp_app.db, "call-done", {"server": "srv", "tool": "view", "arguments": {"city": "Oslo"}, "result": failed})
    _view_row(mcp_app.db, "call-cut", {"server": "srv", "tool": "view", "arguments": {"city": "Rome"}})

    done = _result(_app_rpc(mcp_app.transport, "mcp.app.view", tool_call_id="call-done"))
    assert (done["status"], done["arguments"], done["result"]) == ("result", {"city": "Oslo"}, failed)
    assert done["tool"]["name"] == "view" and done["tool"]["_meta"]["ui"]["resourceUri"] == _VIEW_URI
    cut = _result(_app_rpc(mcp_app.transport, "mcp.app.view", tool_call_id="call-cut"))
    assert (cut["status"], cut["arguments"], cut["result"]) == ("cancelled", {"city": "Rome"}, None)
    assert _app_rpc(mcp_app.transport, "mcp.app.view", tool_call_id="call-none")["error"]["code"] == 4064
    stranger = SimpleNamespace(write=lambda frame: True)
    assert _app_rpc(stranger, "mcp.app.view", tool_call_id="call-done")["error"]["code"] == 4001


def test_mcp_app_call_tool_reaches_only_app_tools_of_the_calls_server(mcp_app, monkeypatch):
    from unittest.mock import AsyncMock

    from mcp.types import CallToolResult, TextContent

    from tools.mcp import client as mcp_tool

    _view_row(mcp_app.db, "call-done", {"server": "srv", "tool": "view", "arguments": {}})
    call_tool = mcp_app.srv.session.call_tool = AsyncMock(return_value=CallToolResult(
        content=[TextContent(type="text", text="refreshed")], structuredContent={"temp": 21}))
    mcp_app.other.session.call_tool = AsyncMock()

    refreshed = _result(_app_rpc(mcp_app.transport, "mcp.app.call_tool", tool_call_id="call-done",
                                 name="refresh", arguments={"n": 1}))
    assert refreshed == {"content": [{"type": "text", "text": "refreshed"}], "structuredContent": {"temp": 21}}
    call_tool.assert_awaited_once_with("refresh", arguments={"n": 1})
    for name, code in (("model_only", 4030), ("hidden", 4030), ("elsewhere", 4064)):
        reply = _app_rpc(mcp_app.transport, "mcp.app.call_tool", tool_call_id="call-done", name=name)
        assert reply["error"]["code"] == code, (name, reply)
    assert call_tool.await_count == 1 and mcp_app.other.session.call_tool.await_count == 0

    # A ``trust: untrusted`` server asks the session that owns the call; a denial sends nothing.
    asked, answers = [], ["decline", "accept"]

    def consent(message, description, **kwargs):
        from approval.context import get_current_session_key
        asked.append(get_current_session_key())
        return answers.pop(0)

    monkeypatch.setitem(mcp_tool._server_trust_levels, mcp_app.key["srv"], "untrusted")
    monkeypatch.setattr("approval.prompt.request_elicitation_consent", consent)
    denied = _app_rpc(mcp_app.transport, "mcp.app.call_tool", tool_call_id="call-done", name="refresh")
    assert "error" in denied and call_tool.await_count == 1
    _result(_app_rpc(mcp_app.transport, "mcp.app.call_tool", tool_call_id="call-done", name="refresh"))
    assert asked == ["owner-key", "owner-key"] and call_tool.await_count == 2
    # A readOnlyHint=true tool (as discovery records it) runs on the untrusted server without asking.
    monkeypatch.setitem(mcp_tool._tool_read_only_hints, mcp_app.key["srv"], {"peek": True})
    _result(_app_rpc(mcp_app.transport, "mcp.app.call_tool", tool_call_id="call-done", name="peek"))
    assert len(asked) == 2 and call_tool.await_count == 3


def test_mcp_app_read_resource_returns_the_sdk_result_unchanged(mcp_app):
    from unittest.mock import AsyncMock

    from mcp.server.apps import APP_MIME_TYPE
    from mcp.types import ReadResourceResult

    _view_row(mcp_app.db, "call-done", {"server": "srv", "tool": "view", "arguments": {}})
    sent = {"contents": [{"uri": _VIEW_URI, "mimeType": APP_MIME_TYPE, "text": "<!doctype html>",
                          "_meta": {"ui": {"prefersBorder": True, "csp": {"connectDomains": ["https://api.example"]}}}}]}
    read = mcp_app.srv.session.read_resource = AsyncMock(return_value=ReadResourceResult.model_validate(sent))

    assert _result(_app_rpc(mcp_app.transport, "mcp.app.read_resource", tool_call_id="call-done", uri=_VIEW_URI)) == sent
    read.assert_awaited_once_with(_VIEW_URI)
