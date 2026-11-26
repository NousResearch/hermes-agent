"""``Telemetry Egress (BYO OTel)`` status in ``hermes doctor`` and ``hermes monitoring status``.

The section names each egress plane, whether it is on, where it sends (scheme and host only),
the content mode, and whether each configured header variable is SET. It never prints a header
value, a URL path/port/query, or credentials embedded in a URL.
"""

from __future__ import annotations

import argparse
import os

import pytest

SECRET = "Bearer status-secret-5d2e"


def _cfg(**otlp):
    return {
        "telemetry": {
            "otlp": {"enabled": True, "endpoint": "https://user:pw@otel.example.com:4318/v1/traces?tenant=t9",
                     "headers_env": {"Authorization": "BYO_TOKEN", "x-tenant": "BYO_TENANT_UNSET"},
                     "content_mode": "fenced_metadata", "include_shared_metrics_marks": True, **otlp},
            "shared_metrics": {"enabled": False, "send": False},
        },
        "monitoring": {
            "gateway_health_export": {"enabled": True},
            "export": {"otlp": {"enabled": True, "endpoint": "https://health.example.net/otlp",
                                "headers_env": {"x-api-key": "GW_HEALTH_KEY"}}},
        },
    }


@pytest.fixture
def env(monkeypatch):
    from agent.relay_otlp_config import forget_standard_headers

    monkeypatch.setenv("BYO_TOKEN", SECRET)
    monkeypatch.setenv("GW_HEALTH_KEY", SECRET)
    monkeypatch.delenv("BYO_TENANT_UNSET", raising=False)
    monkeypatch.delenv("OTEL_EXPORTER_OTLP_HEADERS", raising=False)
    forget_standard_headers()


def test_doctor_reports_standard_header_presence_only(env, monkeypatch, capsys):
    from hermes_cli import doctor_config

    monkeypatch.setenv("OTEL_EXPORTER_OTLP_HEADERS", "Authorization=Bearer%20status-secret-5d2e")
    monkeypatch.setattr(doctor_config, "_egress_config", lambda: _cfg(
        endpoint="https://otel.example.com", headers_env={}))
    doctor_config._check_telemetry_egress(False)
    out = capsys.readouterr().out
    _assert_safe(out)
    assert "status-secret-5d2e" not in out
    assert "OTEL_EXPORTER_OTLP_HEADERS: set, used (headers_env is empty)" in out
    assert "OTEL_EXPORTER_OTLP_HEADERS: set, not used (headers_env is set)" in out  # the health plane has its own
    assert os.environ["OTEL_EXPORTER_OTLP_HEADERS"]  # status never adopts or mutates


def test_status_reports_presence_not_values(env):
    from agent.relay_otlp_config import egress_status

    status = egress_status(_cfg())
    traces = status["relay_traces"]
    assert traces["enabled"] is True
    assert traces["endpoint"] == "https://otel.example.com"
    assert traces["content_mode"] == "fenced_metadata"
    assert traces["include_shared_metrics_marks"] is True
    assert traces["headers_env"] == {"Authorization": {"env": "BYO_TOKEN", "present": True},
                                     "x-tenant": {"env": "BYO_TENANT_UNSET", "present": False}}
    # URL credentials make the setting invalid; status says so without echoing them.
    assert traces["problem"] and "pw" not in traces["problem"]
    gateway = status["gateway_health"]
    assert gateway == {"enabled": True, "endpoint": "https://health.example.net",
                       "headers_env": {"x-api-key": {"env": "GW_HEALTH_KEY", "present": True}},
                       "standard_headers": {"env": "OTEL_EXPORTER_OTLP_HEADERS", "present": False,
                                            "used": False, "problem": None},
                       "health_export_enabled": True}
    assert status["shared_metrics"] == {"enabled": False, "send": False}
    assert SECRET not in repr(status)


def _assert_safe(out: str) -> None:
    assert SECRET not in out
    for leak in ("user:pw", ":4318", "/v1/traces", "tenant=t9", "/otlp"):
        assert leak not in out, leak


def test_doctor_section(env, monkeypatch, capsys):
    from hermes_cli import doctor_config

    monkeypatch.setattr(doctor_config, "_egress_config", lambda: _cfg(endpoint="https://otel.example.com:4318/v1/traces"))
    finding = doctor_config._check_telemetry_egress(False)
    out = capsys.readouterr().out
    _assert_safe(out)
    assert "https://otel.example.com" in out and "https://health.example.net" in out
    assert "fenced_metadata" in out
    assert "Authorization <- BYO_TOKEN: set" in out
    assert "x-tenant <- BYO_TENANT_UNSET: unset" in out
    assert "x-api-key <- GW_HEALTH_KEY: set" in out
    assert "shared metrics" in out.lower() and "send off" in out
    assert any("BYO_TENANT_UNSET" in issue for issue in finding.manual_issues)


def test_doctor_reports_a_refused_setting(env, monkeypatch, capsys):
    from hermes_cli import doctor_config

    monkeypatch.setattr(doctor_config, "_egress_config", lambda: _cfg(endpoint="http://otel.example.com:4318"))
    finding = doctor_config._check_telemetry_egress(False)
    out = capsys.readouterr().out
    _assert_safe(out)
    assert "HTTPS" in out and finding.manual_issues


def test_doctor_all_off(monkeypatch, capsys):
    from hermes_cli import doctor_config
    from hermes_cli.config_defaults import DEFAULT_CONFIG

    monkeypatch.setattr(doctor_config, "_egress_config", lambda: DEFAULT_CONFIG)
    finding = doctor_config._check_telemetry_egress(False)
    out = capsys.readouterr().out
    assert "Relay traces (telemetry.otlp): disabled" in out
    assert "Gateway Health (monitoring.export.otlp): disabled" in out
    assert not finding.manual_issues


def test_doctor_registers_the_section():
    from hermes_cli import doctor
    from hermes_cli.doctor_config import _check_telemetry_egress

    assert ("Telemetry Egress (BYO OTel)", _check_telemetry_egress) in doctor.DOCTOR_CHECKS


def test_monitoring_status_prints_the_section(env, monkeypatch, capsys):
    import hermes_cli.config as config_mod
    from hermes_cli.main_agent_cmds import cmd_monitoring

    monkeypatch.setattr(config_mod, "load_config", lambda *a, **k: _cfg(endpoint="https://otel.example.com:4318/v1/traces"))
    cmd_monitoring(argparse.Namespace(monitoring_action="status"))
    out = capsys.readouterr().out
    _assert_safe(out)
    assert "Telemetry Egress (BYO OTel)" in out
    assert "Gateway monitoring" in out
    assert "content_mode: fenced_metadata" in out
    assert "Authorization <- BYO_TOKEN: set" in out
