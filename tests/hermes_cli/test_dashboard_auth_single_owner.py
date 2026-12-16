"""Hermes has one owner: a dashboard sign-in that can admit more than one account says so.

Every account a sign-in admits acts as the owner (same chats, memory, agent, terminal), so a
provider that cannot promise a single account (self-hosted OIDC, whose IdP decides who gets in, or
any third-party provider) is warned about at serve startup and in the gateway's ``webapp-status``
answer Desktop's Web Access pane reads. Single-account providers (username/password, Nous Portal,
the deployment session token) stay quiet.
"""
from __future__ import annotations

import json
import logging
from types import SimpleNamespace

import pytest

import plugins.dashboard_auth.basic as basic_plugin
import plugins.dashboard_auth.nous as nous_plugin
import plugins.dashboard_auth.self_hosted as self_hosted_plugin
import plugins.dashboard_auth.session_token as session_token_plugin
from hermes_cli import web_server
from hermes_cli.dashboard_auth import DashboardAuthProvider, clear_providers, register_provider
from hermes_cli.dashboard_auth.single_owner import DOCS_URL
from tests.hermes_cli.conftest_dashboard_auth import register_as_bundled
from hermes_cli.dashboard_auth.registry import BUNDLED_PROVIDER_NAMES


class _ThirdPartyProvider(DashboardAuthProvider):
    """A plugin provider that says nothing about how many accounts it admits."""
    name = "myidp"
    display_name = "My IdP"

    def start_login(self, *, redirect_uri): raise NotImplementedError
    def complete_login(self, *, code, state, code_verifier, redirect_uri): raise NotImplementedError
    def verify_session(self, *, access_token): return None
    def refresh_session(self, *, refresh_token): raise NotImplementedError
    def revoke_session(self, *, refresh_token): return None


def _single_account_providers():
    return [
        basic_plugin.BasicAuthProvider(
            username="admin", password_hash=basic_plugin.hash_password("pw"), secret=b"s" * 32),
        nous_plugin.NousDashboardAuthProvider(client_id="agent:test", portal_url="https://portal.example"),
        session_token_plugin.SessionTokenProvider(token="t" * 43),
    ]


def _self_hosted():
    return self_hosted_plugin.SelfHostedOIDCProvider(issuer="https://idp.example", client_id="hermes")


@pytest.fixture
def providers():
    clear_providers()
    # The shipped classes go in the way their bundled plugins register them; the third party as itself.
    yield lambda *items: [register_as_bundled(p) if p.name in BUNDLED_PROVIDER_NAMES else register_provider(p)
                          for p in items]
    clear_providers()


def _gate_warnings(caplog, host="0.0.0.0"):
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        web_server._configure_auth_gate(host, allow_public=False, ssh_session_token=None, ssh_owner_nonce=None)
    return [r.getMessage() for r in caplog.records if DOCS_URL in r.getMessage()]


@pytest.mark.parametrize("extra", [_self_hosted, _ThirdPartyProvider], ids=["self-hosted", "third-party"])
def test_gated_serve_warns_once_when_sign_in_can_admit_several_accounts(providers, caplog, extra):
    provider = extra()
    providers(*_single_account_providers(), provider)
    warnings = _gate_warnings(caplog)
    assert len(warnings) == 1, warnings
    assert f"through {provider.name} can admit more than one account" in warnings[0]
    assert "acts as you" in warnings[0] and "own Hermes profile or instance" in warnings[0]


def test_single_account_sign_in_and_an_ungated_bind_stay_quiet(providers, caplog):
    providers(*_single_account_providers())
    assert _gate_warnings(caplog) == []
    providers(_self_hosted())
    # Loopback without a public URL: no sign-in is offered, so nobody is admitted through it.
    assert _gate_warnings(caplog, host="127.0.0.1") == []


def test_webapp_status_names_the_multi_account_sign_in_behind_the_gate(providers, tmp_path):
    from gateway.control_socket import GatewayControlServer
    from gateway.webapp_listener import register_control_verbs

    providers(*_single_account_providers(), _self_hosted())
    home = tmp_path / ".hermes"
    state = SimpleNamespace(auth_required=True)
    runner = SimpleNamespace(
        session_control_server=GatewayControlServer(home),
        webapp_status={"state": "serving", "url": "http://192.168.1.5:9130", "reason": None},
        session_api=SimpleNamespace(app=SimpleNamespace(web=SimpleNamespace(app=SimpleNamespace(state=state)))))
    register_control_verbs(runner, home)

    def status():
        raw = json.dumps({"protocol": 1, "verb": "webapp-status", "id": 1, "params": {}}).encode()
        answer = json.loads(runner.session_control_server.handle_request_line(raw, "same-user"))
        assert answer["ok"], answer
        return answer["result"]

    assert status()["multi_account_sign_in"] == ["self-hosted"]
    state.auth_required = False  # a Webapp on this computer only: no sign-in, no warning
    assert "multi_account_sign_in" not in status()
    state.auth_required = True
    clear_providers()
    providers(*_single_account_providers())
    assert "multi_account_sign_in" not in status()
