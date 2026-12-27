"""Configured route headers reach Anthropic model discovery, not only inference (#135448).

A key that is not scoped to one workspace gets a 400 from every Anthropic endpoint unless
``anthropic-workspace-id`` rides along; inference already sends the route's ``extra_headers``.
"""
import io
import json
import threading
import urllib.error
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from hermes_cli import models
from hermes_constants import get_hermes_home

WORKSPACE = {"anthropic-workspace-id": "workspace-test"}


@pytest.fixture
def workspace_server():
    """A two-page /v1/models that answers 400 unless the workspace header is present."""
    seen = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            pass

        def do_GET(self):
            seen.append({key.lower(): value for key, value in self.headers.items()})
            allowed = self.headers.get("anthropic-workspace-id") == "workspace-test"
            page_two = "after_id=" in self.path
            payload = {
                "data": [{"id": "claude-fixture-b" if page_two else "claude-fixture-a"}],
                "has_more": not page_two,
                "last_id": "claude-fixture-a",
            } if allowed else {"error": "workspace header required"}
            raw = json.dumps(payload).encode()
            self.send_response(200 if allowed else 400)
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    server = HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}", seen
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def _write_config(route_url, extra_headers, **model):
    # JSON is valid YAML: the real config loader and route matching run.
    config = {"model": model, "providers": {"claude-api": {
        "base_url": route_url, "api_mode": "anthropic_messages", "extra_headers": extra_headers}}}
    (get_hermes_home() / "config.yaml").write_text(json.dumps(config), encoding="utf-8")


@pytest.mark.parametrize("entry_point", ["picker", "setup_profile"])
def test_workspace_header_reaches_every_catalog_page(workspace_server, entry_point):
    from providers import get_provider_profile

    base, seen = workspace_server
    _write_config(base, WORKSPACE, provider="anthropic", base_url=base, api_key="sk-ant-api-fixture")
    if entry_point == "picker":
        result = models.provider_model_ids("anthropic", force_refresh=True)
    else:
        result = get_provider_profile("anthropic").fetch_models(api_key="sk-ant-api-fixture", base_url=base)

    assert "claude-fixture-a" in result and "claude-fixture-b" in result
    assert len(seen) == 2
    assert all(row.get("anthropic-workspace-id") == "workspace-test" for row in seen)
    assert all(row.get("x-api-key") == "sk-ant-api-fixture" for row in seen)


@pytest.mark.parametrize("via_pool", [False, True])
def test_workspace_switch_invalidates_cached_catalog(workspace_server, monkeypatch, via_pool):
    """Same key and endpoint, another workspace: the cached catalog must not be served, including
    when discovery falls back to the pool key's own endpoint (not the configured one)."""
    for name in ("ANTHROPIC_API_KEY", "ANTHROPIC_TOKEN", "CLAUDE_CODE_OAUTH_TOKEN"):
        monkeypatch.delenv(name, raising=False)
    base, _seen = workspace_server
    route = dict(provider="anthropic", base_url=base, api_key="sk-ant-api-fixture")
    if via_pool:
        route = dict(provider="anthropic")
        pool = [{"id": "p1", "auth_type": "api_key", "source": "manual", "access_token": "sk-ant-api-fixture", "base_url": base}]
        (get_hermes_home() / "auth.json").write_text(json.dumps({"version": 1, "credential_pool": {"anthropic": pool}}))
    _write_config(base, WORKSPACE, **route)
    assert models.cached_provider_model_ids("anthropic", force_refresh=True)[-2:] == ["claude-fixture-a", "claude-fixture-b"]
    _write_config(base, {"anthropic-workspace-id": "workspace-other"}, **route)
    assert "claude-fixture-a" not in models.cached_provider_model_ids("anthropic")


def test_oauth_long_context_retry_keeps_configured_headers(monkeypatch):
    from agent.anthropic_adapter import _CONTEXT_1M_BETA

    _write_config("https://api.anthropic.com", {**WORKSPACE, "Anthropic-Beta": f"fixture-beta,{_CONTEXT_1M_BETA}"})
    captured = []

    def get(url, **kwargs):
        captured.append(kwargs["headers"].copy())
        if len(captured) == 1:
            body = io.BytesIO(b"long context beta is not yet available for this subscription")
            raise urllib.error.HTTPError(url, 400, "Bad Request", {}, body)
        return {"data": [{"id": "claude-fixture-a"}]}

    monkeypatch.setattr(models, "_get_json", get)
    assert models._fetch_anthropic_models(api_key="sk-ant-oat01-fixture") == ["claude-fixture-a"]
    assert [row["anthropic-workspace-id"] for row in captured] == ["workspace-test"] * 2
    assert captured[1]["anthropic-beta"] == "fixture-beta"
