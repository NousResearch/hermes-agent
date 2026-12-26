"""Tests for hermes_cli.doctor_mobile — the Hermes Mobile prerequisite rows in ``hermes doctor``."""

import sys

import pytest

import hermes_cli.doctor_mobile as dm
from hermes_cli.doctor_report import Finding

_HEALTHY_TOKEN = "t" * 43


@pytest.fixture
def mobile_env(monkeypatch):
    """A healthy baseline every test can override: webapp serving with the gate engaged,
    token provisioned, connector enabled, hermes on PATH, sshd running with an Any-profile rule."""
    monkeypatch.setattr(dm, "_webapp_bind", lambda: ("127.0.0.1", 9120, True, ""))
    monkeypatch.setattr(dm, "_probe_status", lambda h, p, timeout=3.0: {
        "auth_required": True, "auth_providers": ["session-token"], "auth_flows": ["cookie"],
    })
    monkeypatch.setenv("HERMES_DASHBOARD_SESSION_TOKEN", _HEALTHY_TOKEN)
    monkeypatch.setattr("shutil.which", lambda name: "/usr/local/bin/hermes")
    monkeypatch.setattr(dm, "_port_22_listening", lambda timeout=1.5: True)
    monkeypatch.setattr(dm, "_windows_ssh_readiness", lambda: {
        "service": "running", "rule_profiles": ["Any"], "categories": ["Public"],
    })
    monkeypatch.setattr(sys, "platform", "win32", raising=False)
    import pm.plugins_state as ps
    monkeypatch.setattr(ps, "read_home_selection", lambda home: {"plugins": {"disabled": ()}})


def _run():
    return dm._check_mobile_connection(False)


class TestHealthyBaseline:
    def test_no_issues_and_key_rows(self, mobile_env, capsys):
        f = _run()
        assert f.issues == [] and f.manual_issues == []
        out = capsys.readouterr().out
        for row in ("Sign-in gate is engaged", "Deployment session token provisioned",
                    "Push-notification connector is enabled", "OpenSSH Server (sshd) service is running",
                    "Port 22 is listening", "firewall rules cover"):
            assert row in out, row


class TestGate:
    def test_gate_off_flags_the_public_url_fix(self, mobile_env, monkeypatch, capsys):
        monkeypatch.setattr(dm, "_probe_status", lambda h, p, timeout=3.0: {
            "auth_required": False, "auth_providers": [], "auth_flows": []})
        f = _run()
        assert any("webapp.public_url" in i for i in f.manual_issues)
        assert "Sign-in gate is OFF" in capsys.readouterr().out

    def test_gate_on_without_session_token_provider_informs(self, mobile_env, monkeypatch, capsys):
        monkeypatch.setattr(dm, "_probe_status", lambda h, p, timeout=3.0: {
            "auth_required": True, "auth_providers": ["basic"], "auth_flows": []})
        f = _run()
        assert f.manual_issues == []
        assert "No deployment session token provider" in capsys.readouterr().out


class TestListener:
    def test_not_serving_when_disabled_points_at_the_one_liner(self, mobile_env, monkeypatch, capsys):
        monkeypatch.setattr(dm, "_webapp_bind", lambda: ("127.0.0.1", 9120, False, ""))
        monkeypatch.setattr(dm, "_probe_status", lambda h, p, timeout=3.0: None)
        f = _run()
        assert any("hermes webapp --host 127.0.0.1 --port 9120 --no-open" in i for i in f.manual_issues)
        assert "not serving" in capsys.readouterr().out

    def test_not_serving_when_enabled_points_at_a_user_fired_restart(self, mobile_env, monkeypatch):
        monkeypatch.setattr(dm, "_probe_status", lambda h, p, timeout=3.0: None)
        f = _run()
        assert any("hermes gateway restart" in i and "your own shell" in i for i in f.manual_issues)


class TestToken:
    def test_missing_token_is_an_issue_with_the_recipe(self, mobile_env, monkeypatch, capsys):
        monkeypatch.delenv("HERMES_DASHBOARD_SESSION_TOKEN", raising=False)
        f = _run()
        assert any("token_urlsafe(32)" in i for i in f.manual_issues)
        assert "not provisioned" in capsys.readouterr().out


class TestConnector:
    def test_disabled_connector_is_an_issue(self, mobile_env, monkeypatch):
        import pm.plugins_state as ps
        monkeypatch.setattr(ps, "read_home_selection",
                            lambda home: {"plugins": {"disabled": ("hermes-mobile-app-connector",)}})
        f = _run()
        assert any("hermes plugins enable hermes-mobile-app-connector" in i for i in f.manual_issues)


class TestWindowsSsh:
    def test_firewall_profile_mismatch_is_flagged(self, mobile_env, monkeypatch, capsys):
        monkeypatch.setattr(dm, "_windows_ssh_readiness", lambda: {
            "service": "running", "rule_profiles": ["Private"], "categories": ["Public"]})
        f = _run()
        assert any("Set-NetFirewallRule" in i for i in f.manual_issues)
        assert "do NOT cover" in capsys.readouterr().out

    def test_missing_sshd_points_at_the_winget_route(self, mobile_env, monkeypatch, capsys):
        monkeypatch.setattr(dm, "_windows_ssh_readiness", lambda: {
            "service": "missing", "rule_profiles": [], "categories": ["Public"]})
        monkeypatch.setattr(dm, "_port_22_listening", lambda timeout=1.5: False)
        f = _run()
        assert any("Microsoft.OpenSSH.Preview" in i for i in f.manual_issues)
        assert any("source files could not be found" in i for i in f.manual_issues)

    @pytest.mark.parametrize("profiles,category,expected", [
        (["Any"], "Public", True),
        (["Any"], "Private", True),
        (["Private"], "Public", False),
        (["Private", "Public"], "Public", True),
        ([], "Public", False),
    ])
    def test_rule_covers(self, profiles, category, expected):
        assert dm._rule_covers(profiles, category) is expected


class TestBind:
    def test_wildcard_bind_probes_loopback(self, monkeypatch):
        import hermes_cli.config as config_mod
        monkeypatch.setattr(config_mod, "load_config", lambda *a, **k: {
            "webapp": {"host": "0.0.0.0", "port": "9121", "enabled": True, "public_url": "http://example.test"}
        })
        assert dm._webapp_bind() == ("127.0.0.1", 9121, True, "http://example.test")


class TestRegistration:
    def test_section_is_wired_into_doctor_checks(self):
        from hermes_cli import doctor as doctor_mod
        assert any(title == "Mobile App Connection" and fn is dm._check_mobile_connection
                   for title, fn in doctor_mod.DOCTOR_CHECKS)
