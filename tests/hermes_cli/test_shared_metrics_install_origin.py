"""Who asked for an extension install (``origin`` on hermes.extension.install.count), the MCP adds
the connectors tool and OAuth flows used to save unrecorded, and Desktop's pre-apply ``prepare``."""

from __future__ import annotations

from types import SimpleNamespace

from hermes_cli.observability import shared_metrics_contract as contract
from hermes_cli.observability import shared_metrics_fields as fields
from hermes_cli.observability.shared_metrics.install_origin import install_origin


def _row(**kw) -> dict[str, str]:
    row = fields.extension_install_fields(**kw)
    assert row is not None
    return row


def _origin_seen_by(install_into, monkeypatch) -> str | None:
    """Run an automatic installer's install callable with the real install stubbed to report the
    origin its row would carry."""
    from hermes_cli import plugins_cmd

    seen = {}

    def fake_install(*_a, **_kw):
        seen["origin"] = _row(kind="plugin", source="catalog", name=None, outcome="success")["origin"]
        return {"ok": True}

    monkeypatch.setattr(plugins_cmd, "dashboard_install_plugin", fake_install)
    install_into("google")
    return seen.get("origin")


def test_automatic_installs_are_not_counted_as_user_installs(tmp_path, monkeypatch):
    from hermes_cli.left_core_migration.migrate import _install_into
    from hermes_cli import memory_provider_migration

    # default_plugins goes through the migrator's installer: the outer caller's name wins.
    with install_origin("default"):
        assert _origin_seen_by(_install_into(tmp_path, consent=True), monkeypatch) == "default"
    assert _origin_seen_by(_install_into(tmp_path, consent=True), monkeypatch) == "migration"
    assert _origin_seen_by(memory_provider_migration._install_into(tmp_path, consent=True), monkeypatch) == "migration"
    # An agent tool driving the user-facing path stays the agent's; nothing named reads unknown.
    with install_origin("agent"), install_origin("user"):
        assert _row(kind="skill", source="hub", name=None, outcome="success")["origin"] == "agent"
    row = _row(kind="skill", source="hub", name=None, outcome="success", origin="~/x")
    assert row["origin"] == "unknown"
    assert contract.counter_dimensions_are_valid(contract.EXTENSION_INSTALL_METRIC, row)
    legacy = {k: v for k, v in row.items() if k != "origin"}  # pending pre-origin rows still drain
    assert contract.counter_dimensions_are_valid(contract.EXTENSION_INSTALL_METRIC, legacy)


def test_oauth_mcp_add_is_counted_once_at_its_terminal_outcome(monkeypatch):
    from hermes_cli import mcp_config
    from tools.connectors import mcp_oauth

    rows: list[dict] = []
    monkeypatch.setattr(mcp_config, "record_mcp_install",
                        lambda source, name, outcome, **kw: rows.append({"outcome": outcome, **kw}))
    configured: dict = {}
    monkeypatch.setattr(mcp_config, "_get_mcp_servers", lambda config=None: configured)

    def committed(server_name, cfg, hermes_home, flow, reconnect_live, *, on_commit=None):
        flow.committed = True

    def refused(*_a, **_kw):
        raise mcp_oauth._OAuthFlowError("no token", failure_class="auth_required")

    def flow():
        return SimpleNamespace(persist_config=True, mark_error=lambda _m: None, mark_worker_done=lambda: None)

    cfg = {"url": "https://mcp.example.invalid/mcp", "auth": "oauth"}
    for probe in (committed, refused):
        monkeypatch.setattr(mcp_oauth, "probe_with_rollback", probe)
        mcp_oauth.run_worker("/nonexistent-home", "srv", cfg, False, flow=flow(), origin="agent")
    assert rows == [
        {"outcome": "success", "failure_class": None, "origin": "agent"},
        {"outcome": "failed", "failure_class": "auth_required", "origin": "agent"},
    ]
    import asyncio
    from tools.mcp.auth.flows import DashboardOAuthFlow

    def cancelled(server_name, cfg, home, flow, *args, **kwargs):
        mcp_oauth.cancel_attempt(flow)
        asyncio.run(flow.wait_for_callback(timeout=0.1))

    monkeypatch.setattr(mcp_oauth, "probe_with_rollback", cancelled)
    pending = DashboardOAuthFlow("id", "srv", "/nonexistent-home", "http://localhost")
    mcp_oauth.run_worker("/nonexistent-home", "srv", cfg, False, flow=pending, origin="agent")
    assert pending.cancelled and len(rows) == 2
    # Signing in again to a server already configured is not an install.
    configured["srv"] = cfg
    monkeypatch.setattr(mcp_oauth, "probe_with_rollback", committed)
    mcp_oauth.run_worker("/nonexistent-home", "srv", cfg, False, flow=flow())
    assert len(rows) == 2


def test_desktop_prepare_failure_is_a_pre_apply_stage():
    from hermes_cli.observability.shared_metrics_update import desktop_update_fields

    row = desktop_update_fields(outcome="failed", failed_stage="prepare", duration_ms=1000, mechanism="electron-updater")
    assert row["failed_stage"] == "prepare"
    assert contract.counter_dimensions_are_valid(contract.UPDATE_RUN_METRIC, row)
