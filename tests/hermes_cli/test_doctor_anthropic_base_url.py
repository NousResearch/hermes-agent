"""``hermes doctor``'s Anthropic row must probe the endpoint the runtime talks to (#143023).

A gateway-issued token behind ``ANTHROPIC_BASE_URL`` (or a trusted ``model.base_url``) never validates
against api.anthropic.com, so the old hardcoded ``GET api.anthropic.com/v1/models`` reported a healthy
gateway as "(invalid API key)". The probe now posts ``<base>/v1/messages`` like the runtime does.
"""

from __future__ import annotations

import json

import httpx

from agent.anthropic_endpoints import _requires_bearer_auth
from hermes_cli import doctor, doctor_connectivity as dc
from hermes_constants import get_hermes_home

_GW = "https://gw.corp.example"
_MANIFEST = "https://app.manifest.build/v1"


def _record_http(monkeypatch, status: int, html: bool = False) -> list:
    calls: list = []
    err = {"type": "error", "error": {"type": "authentication_error", "message": "x"}}

    def _post(url, headers=None, params=None, json=None, timeout=None):
        calls.append(("POST", url, headers))
        if html:  # a fronting proxy's own error page, not the Messages API
            return httpx.Response(status, text="<html><h1>400 Bad Request</h1>Bad Host</html>")
        return httpx.Response(status, json=err)

    def _get(url, headers=None, timeout=None):
        calls.append(("GET", url, headers))
        return httpx.Response(401, json=err)

    monkeypatch.setattr(httpx, "post", _post)
    monkeypatch.setattr(httpx, "get", _get)
    return calls


def _doctor_anthropic_row(monkeypatch, capsys) -> tuple[str, list]:
    """Drive the real ``API Connectivity`` doctor check, keeping only the production Anthropic probe."""
    real = dc.build_probes
    monkeypatch.setattr(doctor, "build_probes", lambda: [p for p in real() if p[0] == "Anthropic API"])
    finding = doctor._check_api_connectivity(False)
    row = next(line for line in capsys.readouterr().out.splitlines() if "Anthropic API" in line)
    return row, finding.issues


def test_doctor_probes_anthropic_base_url_gateway_not_api_anthropic(monkeypatch, capsys):
    """ANTHROPIC_BASE_URL gateway: one x-api-key POST to <gateway>/v1/messages; 200 is ok, 401 names the gateway."""
    monkeypatch.setenv("ANTHROPIC_TOKEN", "gw-token")
    monkeypatch.setenv("ANTHROPIC_BASE_URL", _GW + "/")
    calls = _record_http(monkeypatch, 200)
    row, issues = _doctor_anthropic_row(monkeypatch, capsys)
    assert [(c[0], c[1]) for c in calls] == [("POST", _GW + "/v1/messages")], calls
    assert calls[0][2]["x-api-key"] == "gw-token" and "Authorization" not in calls[0][2]
    assert "\u2713" in row and "invalid API key" not in row and issues == [], row

    calls = _record_http(monkeypatch, 401)
    row, _ = _doctor_anthropic_row(monkeypatch, capsys)
    assert [c[1] for c in calls] == [_GW + "/v1/messages"], calls
    assert "\u2717" in row and "gw.corp.example rejected the key" in row, row


def test_trusted_config_base_url_wins_and_default_host_keeps_native_probe(monkeypatch, capsys):
    """Runtime order: a trusted ``model.base_url`` beats ANTHROPIC_BASE_URL and is probed with what chat sends
    there (the owning entry's own key + extra_headers, even with no ANTHROPIC_* key set); only an
    Anthropic-shaped 400 proves the route; no override keeps GET /v1/models."""
    monkeypatch.delenv("ANTHROPIC_TOKEN", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "https://other.example")
    cfg = get_hermes_home() / "config.yaml"
    route = _GW + "/anthropic"
    cfg.write_text(json.dumps({"model": {"provider": "anthropic", "base_url": route},
                               "custom_providers": [{"name": "corp", "base_url": route, "api_key": "owned-key",
                                                     "extra_headers": {"CF-Access-Client-Id": "cf-id"}}]}),
                   encoding="utf-8")
    calls = _record_http(monkeypatch, 400)  # an Anthropic-shaped 400 proves route + auth (#66756)
    row, _ = _doctor_anthropic_row(monkeypatch, capsys)
    assert [c[1] for c in calls] == [route + "/v1/messages"], calls
    assert calls[0][2]["x-api-key"] == "owned-key" and calls[0][2]["CF-Access-Client-Id"] == "cf-id"
    assert "\u2713" in row, row

    _record_http(monkeypatch, 400, html=True)
    row, _ = _doctor_anthropic_row(monkeypatch, capsys)
    assert "\u2713" not in row and "couldn't verify" in row, row

    cfg.unlink()
    monkeypatch.setenv("ANTHROPIC_TOKEN", "gw-token")
    monkeypatch.delenv("ANTHROPIC_BASE_URL")
    calls = _record_http(monkeypatch, 200)
    row, _ = _doctor_anthropic_row(monkeypatch, capsys)
    assert [(c[0], c[1]) for c in calls] == [("GET", "https://api.anthropic.com/v1/models")], calls
    assert "\u2717" in row and "invalid API key" in row, row  # native 401 stays exactly as on main


def test_manifest_gateway_requires_bearer_auth():
    """Manifest's Anthropic-compatible gateway rejects x-api-key with 401 M001 even for a valid key
    (#77284), so it must be classified as Bearer. Hostname matching keeps lookalikes out."""
    assert _requires_bearer_auth(_MANIFEST) is True
    assert _requires_bearer_auth("https://app.manifest.build") is True
    assert _requires_bearer_auth("https://MANIFEST.BUILD/v1") is True
    # lookalikes: a path or a suffixed host must not trigger the Bearer path
    assert _requires_bearer_auth("https://evil.com/manifest.build") is False
    assert _requires_bearer_auth("https://manifest.build.evil.com") is False


def test_doctor_manifest_gateway_probe_sends_bearer(monkeypatch, capsys):
    """The doctor Anthropic row must send Authorization: Bearer to a Manifest gateway. Sending
    x-api-key produced "rejected the key: HTTP 401" against a perfectly good key."""
    monkeypatch.delenv("ANTHROPIC_TOKEN", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "manifest-token")
    monkeypatch.setenv("ANTHROPIC_BASE_URL", _MANIFEST)
    calls = _record_http(monkeypatch, 200)
    row, issues = _doctor_anthropic_row(monkeypatch, capsys)
    assert [c[1] for c in calls] == ["https://app.manifest.build/v1/messages"], calls
    assert calls[0][2]["Authorization"] == "Bearer manifest-token", calls
    assert "x-api-key" not in calls[0][2], calls
    assert "\u2713" in row and issues == [], row
