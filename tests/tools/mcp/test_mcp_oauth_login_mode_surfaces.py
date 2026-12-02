"""Every interactive MCP sign-in probes in login mode, so a server that lists tools without a 401
still starts the authorization (#89412): ``hermes mcp login``, the dashboard's OAuth start worker,
and the Desktop/TUI gateway's session worker. A plain probe (background connect) stays out of it."""
from __future__ import annotations

import pytest

from tools.mcp.dashboard_oauth import DashboardOAuthFlow


def _record_login_mode(monkeypatch):
    import hermes_cli.mcp_config as mc
    from tools.mcp.oauth import _is_interactive
    from tools.mcp.oauth_provider import _authorization_requested

    seen = []

    def probe(name, cfg, **_kw):
        seen.append((_is_interactive(), _authorization_requested.get()))
        raise RuntimeError("stop after the probe starts")

    monkeypatch.setattr(mc, "_probe_single_server", probe)
    return seen


def _cli(tmp_path, cfg):
    from hermes_cli.mcp_config import _reauth_oauth_server
    _reauth_oauth_server("srv", cfg)


def _dashboard(tmp_path, cfg):
    from hermes_cli.web_server_mcp import _run_dashboard_mcp_oauth
    _run_dashboard_mcp_oauth(DashboardOAuthFlow("f1", "srv", str(tmp_path), "http://127.0.0.1:1/cb"), cfg)


def _gateway_session(tmp_path, cfg):
    from tools.connectors.mcp_oauth import run_worker
    run_worker(str(tmp_path), "srv", cfg, False,
               flow=DashboardOAuthFlow("f2", "srv", str(tmp_path), "http://127.0.0.1:1/cb"))


@pytest.mark.parametrize("entry", [_cli, _dashboard, _gateway_session], ids=["cli", "dashboard", "gateway"])
def test_every_interactive_sign_in_probes_in_login_mode(tmp_path, monkeypatch, entry):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    seen = _record_login_mode(monkeypatch)
    entry(tmp_path, {"url": "http://127.0.0.1:1/mcp", "auth": "oauth"})
    assert seen == [(True, True)]
