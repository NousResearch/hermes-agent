"""Behavior tests for manage_connections.

DI-callable idiom: a fake client injected through manage_connections'
seams; no module mocks, no network.
"""

import json
from unittest.mock import patch

import pytest

from tools.connectors.mcp_ops import build_mcp_status_rows
from tools.connectors.targets import parse_status_filter
from tools.connectors.tool import MANAGE_CONNECTIONS_SCHEMA, manage_connections


class FakeClient:
    def __init__(self):
        self.calls = []

    def list_connectors(self, **_):
        self.calls.append(("list",))
        return [
            {"connector": "gmail", "enabled": True, "connected": False},
            {"connector": "linear", "enabled": True, "connected": True},
        ]

    def connections(self, connectors, *, reinitiate=False):
        self.calls.append(("connections", tuple(connectors), reinitiate))
        return {
            "results": [
                {
                    "connector": c,
                    "status": "initiated",
                    "connect_url": f"https://connect.example/{c}",
                    "instruction": f"finish authorizing {c} in the browser",
                    "reinitiated": reinitiate,
                }
                for c in connectors
            ],
            "summary": {"total": len(connectors), "initiated": len(connectors)},
        }


def test_status_lists_and_filters_connectors():
    client = FakeClient()
    out = json.loads(
        manage_connections(
            {"action": "status", "connectors": ["GMAIL"]},
            client_factory=lambda: client,
        )
    )
    assert out["connectors"] == [
        {"connector": "gmail", "enabled": True, "connected": False}
    ]


class _SeparatorClient(FakeClient):
    def list_connectors(self, **_):
        return [
            {"connector": slug, "enabled": True, "connected": True}
            for slug in ("googledrive", "one_drive", "microsoft_teams", "business_central", "gmail")
        ]


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("google drive", ["googledrive"]),
        ("onedrive", ["one_drive"]),
        ("one-drive", ["one_drive"]),
        ("Microsoft Teams", ["microsoft_teams"]),
        ("business-central", ["business_central"]),
        ("microsoft_teams", ["microsoft_teams"]),
        ("zzz", []),
    ],
)
def test_status_query_ignores_separators_and_case_in_connector_slugs(query, expected):
    out = json.loads(
        manage_connections(
            {"action": "status", "kind": "hosted", "query": query},
            client_factory=lambda: _SeparatorClient(),
        )
    )
    assert [r["connector"] for r in out["connectors"]] == expected


def test_status_query_made_only_of_separators_is_a_literal_match():
    out = json.loads(
        manage_connections(
            {"action": "status", "kind": "hosted", "query": "_"},
            client_factory=lambda: _SeparatorClient(),
        )
    )
    assert [r["connector"] for r in out["connectors"]] == ["one_drive", "microsoft_teams", "business_central"]


def test_mcp_status_query_ignores_separators_and_checks_fields_independently():
    rows = [
        {"name": "business-central", "transport": "http", "connected": True, "tools": 2},
        {"name": "ssh", "transport": "stdio", "connected": True, "tools": 1},
    ]
    with patch("tools.mcp.manager.get_mcp_status", return_value=rows), patch(
        "tools.connectors.mcp_ops._get_mcp_servers", return_value={r["name"]: {} for r in rows}
    ):
        for query, expected in [
            ("business central", ["business-central"]),
            ("business_central", ["business-central"]),
            ("businesscentral", ["business-central"]),
            ("business http", []),
            ("stdio", ["ssh"]),
        ]:
            out = build_mcp_status_rows([], parse_status_filter({"kind": "mcp", "query": query})[0])
            assert [r["name"] for r in out] == expected, query








def test_connect_without_connectors_is_a_usage_error():
    out = json.loads(
        manage_connections({"action": "connect"}, client_factory=FakeClient)
    )
    assert "requires 'connectors'" in out["error"]


def test_disconnect_is_refused_before_any_gateway_call():
    # De-authentication is user-only: the tool rejects it up front and the
    # gateway never hears about it.
    client = FakeClient()
    out = json.loads(
        manage_connections(
            {"action": "disconnect", "connectors": ["gmail"]},
            client_factory=lambda: client,
        )
    )
    assert "error" in out
    assert client.calls == []


def test_gateway_failure_is_a_model_actionable_error():
    def exploding():
        raise RuntimeError("gateway on fire")

    out = json.loads(
        manage_connections({"action": "status", "kind": "hosted"}, client_factory=exploding)
    )
    assert "connector gateway request failed" in out["error"]


def test_mcp_actions_belong_to_mcp_targets_only():
    enum = MANAGE_CONNECTIONS_SCHEMA["parameters"]["properties"]["action"]["enum"]
    assert {"install", "enable", "disable", "remove", "authorize"} <= set(enum)

    out = json.loads(manage_connections({"action": "enable", "connectors": ["linear"]}))
    assert "mcp" in out["error"] and "enable" in out["error"]

    out = json.loads(
        manage_connections({"action": "connect", "connectors": [{"name": "linear", "mcp": True}]})
    )
    assert "hosted-connector action" in out["error"]

    out = json.loads(manage_connections({"action": "uninstall", "connectors": ["gmail"]}))
    assert "action must be one of" in out["error"]


# ---------------------------------------------------------------------------
# blocking operations are never parallelized
# ---------------------------------------------------------------------------




# ---------------------------------------------------------------------------
# reachability: a registered tool nobody enables is a tool nobody can call
# ---------------------------------------------------------------------------


def _session_tool_names(enabled_toolsets, *, connectors, disabled_toolsets=None):
    """Tool names a session would actually receive, through the real assembly.

    Skips the tool_search step so the assertion is about NAME resolution and
    check_fn, not about how many MCP servers the developer running the suite
    happens to have configured.
    """
    from tools.schemas import _compute_tool_definitions
    from tools.registry import invalidate_check_fn_cache

    with patch("tools.connectors.gateway.config.connectors_available",
               return_value=connectors):
        invalidate_check_fn_cache()
        try:
            defs = _compute_tool_definitions(
                enabled_toolsets=enabled_toolsets,
                disabled_toolsets=disabled_toolsets,
                quiet_mode=True,
                skip_tool_search_assembly=True,
            )
        finally:
            invalidate_check_fn_cache()
    return {d["function"]["name"] for d in defs}



def test_cli_session_gets_the_tool_outside_a_code_workspace(tmp_path, monkeypatch):
    """The path a plain `hermes` run takes: _get_platform_tools, no git cwd."""
    from tools.toolsets import _get_platform_tools

    monkeypatch.chdir(tmp_path)
    enabled = sorted(_get_platform_tools({}, "cli", include_default_mcp_servers=True))

    assert "connections" in enabled
    assert "manage_connections" in _session_tool_names(enabled, connectors=True)




def test_tui_and_desktop_sessions_get_the_tool(monkeypatch):
    """The path the TUI/desktop gateway takes to build its selection."""
    from tui_gateway.server import _load_enabled_toolsets

    monkeypatch.delenv("HERMES_TUI_TOOLSETS", raising=False)
    for platform in ("tui", "desktop"):
        selection = _load_enabled_toolsets(platform)
        names = _session_tool_names(selection, connectors=True)
        assert "manage_connections" in names, platform


def test_focus_mode_coding_posture_gets_the_tool(monkeypatch):
    """An engineer pinned to the coding posture still sees their accounts."""
    from pathlib import Path

    from agent.coding_context import coding_selection

    repo = Path(__file__).resolve().parents[2]
    monkeypatch.chdir(repo)
    selection = coding_selection(
        platform="cli", cwd=str(repo), config={"agent": {"coding_context": "focus"}}
    )
    assert selection == ["coding"]  # posture collapse still collapses
    assert "manage_connections" in _session_tool_names(selection, connectors=True)


def test_oss_session_without_portal_still_receives_manage_connections_for_mcp(tmp_path, monkeypatch):
    from tools.toolsets import _get_platform_tools
    from tools.registry import registry
    from tui_gateway.server import _load_enabled_toolsets

    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("HERMES_TUI_TOOLSETS", raising=False)
    selections = [
        sorted(_get_platform_tools({}, "cli", include_default_mcp_servers=True)),
        _load_enabled_toolsets("tui"),
        _load_enabled_toolsets("desktop"),
        ["coding"],
    ]
    for selection in selections:
        assert "manage_connections" in _session_tool_names(selection, connectors=False), selection

    with patch("tools.connectors.gateway.config.connectors_available", return_value=False):
        status = json.loads(registry.dispatch("manage_connections", {"action": "status"}))
        assert status["hosted_available"] is False
        assert isinstance(status["mcp_servers"], list)
        hosted_only = json.loads(registry.dispatch("manage_connections", {"action": "connect", "connectors": ["gmail"]}))
        assert "not available in this session" in hosted_only["error"]


def test_operator_can_still_turn_it_off(tmp_path, monkeypatch):
    """`agent.disabled_toolsets: [connections]` wins; a bundle name does not.

    The name is added before the disabled subtraction, so the toolset behaves
    like any other. Naming a platform composite instead must NOT strip it —
    that branch preserves core tools on purpose (#33924).
    """
    from tools.toolsets import _get_platform_tools

    monkeypatch.chdir(tmp_path)
    enabled = sorted(_get_platform_tools({}, "cli", include_default_mcp_servers=True))

    assert "manage_connections" not in _session_tool_names(
        enabled, connectors=True, disabled_toolsets=["connections"]
    )
    assert "manage_connections" in _session_tool_names(
        enabled, connectors=True, disabled_toolsets=["hermes-cli"]
    )


def test_tool_is_never_deferrable():
    from tools.deferral import is_deferrable_tool_name

    # Core names short-circuit before the toolset check, so listing
    # "connections" in _DIRECT_SURFACE_TOOLSETS would be redundant.
    assert is_deferrable_tool_name("manage_connections") is False


def test_schema_guides_the_model_to_connect_on_the_first_request():
    """Connecting a missing app is one turn: no extra "Want to connect?" round, and a card is an
    offer, not consent."""
    description = MANAGE_CONNECTIONS_SCHEMA["description"]

    assert description.startswith("Connect the user's app accounts and install MCP servers.")
    for phrase in (
        "already has this connector's tools",
        "call 'connect' directly",
        "Connect card appears on the first request",
        "not consent",
        "explain the tradeoffs instead of showing a Connect card",
        "Respect a skipped row",
    ):
        assert phrase in description
