"""Tests for the shared Hermes Agent OAuth callback page renderer and handlers."""

from __future__ import annotations

from http.client import HTTPConnection
from pathlib import Path
import threading

import pytest

from hermes_cli.auth import AuthError
from hermes_cli.auth_device_flow import _bind_loopback_callback_server, _make_loopback_callback_handler
from hermes_cli.auth_oauth_pkce_plugin import _make_pkce_callback_handler
from hermes_cli.oauth_callback_page import (
    CALLBACK_SECURITY_HEADERS,
    _load_brand_data_uris,
    render_oauth_callback_page,
    render_provider_callback_page,
)


def _fetch_loopback(handler_cls, path: str) -> tuple[int, dict[str, str], str]:
    server = _bind_loopback_callback_server("127.0.0.1", 0, handler_cls, err=AuthError, bind_failed_code="bind")
    port = server.server_address[1]
    thread = threading.Thread(target=server.handle_request, daemon=True)
    thread.start()
    try:
        conn = HTTPConnection("127.0.0.1", port, timeout=10)
        conn.request("GET", path)
        resp = conn.getresponse()
        headers = {k.lower(): v for k, v in resp.getheaders()}
        body = resp.read().decode("utf-8")
        conn.close()
        return resp.status, headers, body
    finally:
        thread.join(timeout=5)
        server.server_close()


def test_render_oauth_callback_page_includes_nous_girl_card_and_themes():
    html_text = render_oauth_callback_page(
        heading="Google AI Ultra connected.",
        pill="Google AI Ultra plan",
    )

    assert "<!doctype html>" in html_text
    assert '<meta name="color-scheme" content="light dark">' in html_text
    assert '<meta name="referrer" content="no-referrer">' in html_text
    assert "<h1>Google AI Ultra connected.</h1>" in html_text
    assert "You can close this tab and return to Hermes Agent." in html_text
    assert "<span>Google AI Ultra plan</span>" in html_text
    assert '<span class="brand">Hermes Agent</span>' in html_text
    assert "<span>Nous Research</span>" in html_text
    assert 'class="card status-success"' in html_text
    # Packaged light + dark Nous Girl artwork embedded via zero-JS <picture>
    assert "<picture>" in html_text
    assert '(prefers-color-scheme: dark)' in html_text
    assert "data:image/png;base64," in html_text
    # Script-free: no inline or external scripts ever emitted
    assert "<script" not in html_text.lower()


def test_render_oauth_callback_page_escapes_untrusted_inputs_and_normalizes_status():
    xss = '<script>alert("xss")</script>'
    html_text = render_oauth_callback_page(
        heading=xss,
        subtitle=xss,
        pill=xss,
        title=xss,
        status='success" onclick="alert(1)',
    )

    assert "<script>" not in html_text
    assert "onclick=" not in html_text
    assert 'class="card status-error"' in html_text
    assert "&lt;script&gt;alert(&quot;xss&quot;)&lt;/script&gt;" in html_text


def test_render_oauth_callback_page_gracefully_omits_mark_when_assets_missing(monkeypatch):
    _load_brand_data_uris.cache_clear()
    monkeypatch.setattr("hermes_cli.oauth_callback_page._ASSETS_DIR", Path("/nonexistent"))
    try:
        html_text = render_oauth_callback_page(heading="Connected.")
    finally:
        _load_brand_data_uris.cache_clear()

    assert "<h1>Connected.</h1>" in html_text
    assert "<picture>" not in html_text


@pytest.mark.parametrize(
    ("query", "expected_status_class", "expected_heading"),
    [
        ("/oauth2callback?code=ok&state=s1", "status-success", "Authorization received."),
        ("/oauth2callback?error=access_denied&state=s1", "status-canceled", "Sign-in canceled."),
        ("/oauth2callback?error=server_error&state=s1", "status-error", "Sign-in did not complete."),
    ],
)
def test_pkce_callback_handler_serves_branded_page_with_security_headers(
    query: str,
    expected_status_class: str,
    expected_heading: str,
):
    handler_cls, _result = _make_pkce_callback_handler("/oauth2callback", display_name="Google AI Ultra plan")
    status, headers, body = _fetch_loopback(handler_cls, query)

    assert status == 200
    assert headers["content-type"] == "text/html; charset=utf-8"
    for key, expected in CALLBACK_SECURITY_HEADERS.items():
        assert headers[key.lower()] == expected
    assert f'class="card {expected_status_class}"' in body
    assert f"<h1>{expected_heading}</h1>" in body
    assert "<span>Google AI Ultra plan</span>" in body
    assert "<script" not in body.lower()


def test_device_flow_loopback_handler_serves_branded_page_and_preserves_title():
    handler_cls, result = _make_loopback_callback_handler("/callback", display_name="OpenAI Codex")
    status, headers, body = _fetch_loopback(handler_cls, "/callback?code=c1&state=s1")

    assert status == 200
    assert result["code"] == "c1"
    assert headers["referrer-policy"] == "no-referrer"
    assert headers["cache-control"] == "no-store"
    assert "<h1>Authorization received.</h1>" in body
    assert "<span>OpenAI Codex</span>" in body
    assert "authorization received" in body


def test_render_provider_callback_page_avoids_claiming_connected_before_exchange():
    html_text = render_provider_callback_page("Google AI Ultra plan")

    assert "<h1>Authorization received.</h1>" in html_text
    assert "Return to Hermes Agent to confirm sign-in completed." in html_text
    assert "connected." not in html_text.lower()
    assert "<span>Google AI Ultra plan</span>" in html_text


@pytest.mark.parametrize(
    ("query", "expected_http", "expected_status_class", "expected_heading"),
    [
        ("/callback?code=ok&state=valid-state", 200, "status-success", "Authorization received."),
        ("/callback?error=access_denied&state=valid-state", 200, "status-canceled", "Sign-in canceled."),
        ("/callback?error=server_error&state=valid-state", 200, "status-error", "Authorization failed."),
        ("/callback?state=valid-state", 200, "status-error", "Authorization failed."),
        ("/callback?code=ok&state=wrong-state", 400, "status-error", "Sign-in link rejected."),
    ],
)
def test_connector_loopback_receiver_reflects_provider_error_and_cancellation(
    query: str,
    expected_http: int,
    expected_status_class: str,
    expected_heading: str,
):
    from tools.connectors.mcp_oauth import _start_loopback_receiver
    from tools.mcp.auth.flows import DashboardOAuthFlow

    flow = DashboardOAuthFlow(
        flow_id="flow-1",
        server_name="linear",
        hermes_home="",
        redirect_uri="http://127.0.0.1:0/callback",
    )
    flow.expected_state = "valid-state"
    httpd = _start_loopback_receiver(flow)
    try:
        port = httpd.server_address[1]
        conn = HTTPConnection("127.0.0.1", port, timeout=10)
        conn.request("GET", query)
        resp = conn.getresponse()
        body = resp.read().decode("utf-8")
        conn.close()
    finally:
        httpd.shutdown()
        httpd.server_close()

    assert resp.status == expected_http
    assert f'class="card {expected_status_class}"' in body
    assert f"<h1>{expected_heading}</h1>" in body
    assert "<span>linear</span>" in body
