"""The CLI's startup key reaches a custom endpoint only when the runtime resolver would send it there."""

import http.server
import json
import socketserver
import threading

import pytest

from agent.redact import mask_secret

_OPENAI = "tok-TEST-openai-env"
_OPENROUTER = "sk-or-TEST-openrouter-env"


@pytest.fixture
def models_endpoint():
    """A loopback OpenAI-compatible ``/v1/models`` that records the credential each request carries."""
    seen: list = []

    class Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_GET(self):
            seen.append(self.headers.get("Authorization") or self.headers.get("x-api-key") or "")
            body = json.dumps({"object": "list", "data": [{"id": "m1", "object": "model"}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        do_POST = do_GET

        def log_message(self, format, *args):
            pass

    srv = socketserver.TCPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{srv.server_address[1]}/v1", seen
    finally:
        srv.shutdown()
        srv.server_close()


def test_model_switch_on_custom_endpoint_never_sends_ambient_vendor_keys(models_endpoint, monkeypatch):
    """``--provider custom --base-url <host>`` then ``/model`` before the first turn: the endpoint is
    probed with no OPENAI_API_KEY / OPENROUTER_API_KEY, which belong to their own hosts."""
    from cli import HermesCLI
    from hermes_cli.cli_model_switch_mixin import _switch_model_from

    base_url, seen = models_endpoint
    monkeypatch.setenv("OPENAI_API_KEY", _OPENAI)
    monkeypatch.setenv("OPENROUTER_API_KEY", _OPENROUTER)
    for name in ("OPENAI_BASE_URL", "OPENROUTER_BASE_URL", "CUSTOM_BASE_URL", "HERMES_INFERENCE_PROVIDER"):
        monkeypatch.delenv(name, raising=False)

    cli = HermesCLI.__new__(HermesCLI)
    cli._init_model_and_provider(model=None, provider="custom", api_key=None, base_url=base_url)
    result = _switch_model_from(cli, "m1", is_global=False, explicit_provider="",
                                user_providers=None, custom_providers=None)

    assert result.base_url == base_url
    assert seen, "the switch never probed the endpoint"
    assert not [h for h in seen if _OPENAI in h or _OPENROUTER in h], seen
    assert result.api_key not in (_OPENAI, _OPENROUTER)
    assert not cli.api_key


def test_startup_key_keeps_openai_key_for_its_paired_base_url(monkeypatch):
    """OPENAI_BASE_URL names the endpoint OPENAI_API_KEY belongs to, so that endpoint keeps it."""
    from cli import HermesCLI

    proxy = "http://127.0.0.1:9/v1"
    monkeypatch.setenv("OPENAI_API_KEY", _OPENAI)
    monkeypatch.setenv("OPENROUTER_API_KEY", _OPENROUTER)
    monkeypatch.setenv("OPENAI_BASE_URL", proxy)
    cli = HermesCLI.__new__(HermesCLI)
    cli._init_model_and_provider(model=None, provider="custom", api_key=None, base_url=proxy)
    assert cli.api_key == _OPENAI


@pytest.mark.parametrize("via_env", [True, False])
def test_mirror_status_is_neutral_until_resolution(monkeypatch, capsys, via_env):
    from datetime import datetime

    from cli import CLI_CONFIG, HermesCLI

    mirror = "https://mirror.invalid/v1"
    model = {"provider": "openrouter"}
    if via_env:
        monkeypatch.setenv("OPENROUTER_BASE_URL", mirror)
    else:
        monkeypatch.delenv("OPENROUTER_BASE_URL", raising=False)
        model["base_url"] = mirror
    monkeypatch.setitem(CLI_CONFIG, "model", model)
    monkeypatch.setenv("OPENROUTER_API_KEY", _OPENROUTER)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("HERMES_DEFER_AGENT_STARTUP", "1")
    cli = HermesCLI.__new__(HermesCLI)
    cli._init_model_and_provider(model="m1", provider="openrouter", api_key=None, base_url=None)
    assert cli.base_url == mirror
    cli.agent = None
    cli.enabled_toolsets = []
    cli.max_turns = 5
    cli.verbose = False
    cli.session_start = datetime.now()
    cli._console_print = print

    cli._show_status()
    cli.show_config()
    before = capsys.readouterr().out
    assert "○" in before and "—" in before and "Not set!" not in before

    cli._provider_source = "environment"
    cli.api_key = _OPENROUTER
    cli._show_status()
    cli.show_config()
    after = capsys.readouterr().out
    assert "[green bold]●" in after and mask_secret(_OPENROUTER) in after
