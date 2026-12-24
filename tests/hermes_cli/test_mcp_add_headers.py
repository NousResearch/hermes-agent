"""``hermes mcp add --header``: custom HTTP headers for a URL server (#30320)."""

from __future__ import annotations

import argparse
from unittest.mock import patch

import pytest
import hermes_yaml as yaml

from hermes_cli import mcp_config
from hermes_cli.mcp_config import cmd_mcp_add


def _ns(**kw) -> argparse.Namespace:
    base = {"name": "plane", "url": "https://mcp.example.com/mcp", "mcp_command": None, "args": [], "target": [],
            "env": [], "header": [], "auth": None, "preset": None}
    base.update(kw)
    return argparse.Namespace(**base)


def _saved_server(hermes_home, name="plane"):
    return yaml.safe_load(hermes_home.config_path.read_text(encoding="utf-8"))["mcp_servers"][name]


@pytest.fixture
def probe(monkeypatch):
    """Stand in for the network probe; record the config it was handed, answer one tool."""
    seen = {}

    def _probe(name, cfg, **_kw):
        seen["cfg"] = cfg
        seen["resolved"] = mcp_config._resolve_mcp_server_config(cfg)
        return [("ping", "Ping")]

    monkeypatch.setattr(mcp_config, "_probe_single_server", _probe)
    monkeypatch.setattr(mcp_config, "_confirm", lambda *_a, **_k: True)
    monkeypatch.setattr("builtins.input", lambda _prompt="": "y")
    return seen


def test_parse_headers_accepts_name_value_and_rejects_malformed():
    from hermes_cli.mcp_config import _parse_header_assignments

    assert _parse_header_assignments(["X-Workspace-slug: acme", "X-Trace:a:b"]) == {
        "X-Workspace-slug": "acme", "X-Trace": "a:b"}
    for bad in ("no-colon", ": value", "Bad Name: v", "X-Empty:  ", "X-A: v\r\nX-B: w"):
        with pytest.raises(ValueError):
            _parse_header_assignments([bad])
    with pytest.raises(ValueError, match="Duplicate"):
        _parse_header_assignments(["X-A: 1", "x-a: 2"])


def test_non_credential_header_is_saved_as_given_next_to_prompted_bearer(hermes_home, probe, monkeypatch):
    """Plane needs ``Authorization`` AND ``X-Workspace-slug``: the bearer prompt must not replace the slug."""
    monkeypatch.setattr("hermes_cli.cli_output.prompt", lambda *_a, **_k: "tok-123")

    cmd_mcp_add(_ns(header=["X-Workspace-slug: acme"], auth="header"))

    assert _saved_server(hermes_home)["headers"] == {
        "X-Workspace-slug": "acme", "Authorization": "Bearer ${MCP_PLANE_API_KEY}"}
    assert probe["resolved"]["headers"] == {"X-Workspace-slug": "acme", "Authorization": "Bearer tok-123"}


def test_credential_header_literal_goes_to_env_and_skips_the_bearer_prompt(hermes_home, probe, monkeypatch):
    monkeypatch.setattr(
        "hermes_cli.cli_output.prompt", lambda *_a, **_k: pytest.fail("Authorization was already supplied"))

    cmd_mcp_add(_ns(header=["Authorization: Token abc-secret", "X-Api-Key: key-456"]))

    saved = _saved_server(hermes_home)
    assert saved["headers"] == {"Authorization": "${MCP_PLANE_AUTHORIZATION}", "X-Api-Key": "${MCP_PLANE_X_API_KEY}"}
    assert "abc-secret" not in hermes_home.config_path.read_text(encoding="utf-8")
    assert probe["resolved"]["headers"] == {"Authorization": "Token abc-secret", "X-Api-Key": "key-456"}


def test_header_on_stdio_server_is_rejected_without_saving(hermes_home, probe, capsys):
    cmd_mcp_add(_ns(url=None, mcp_command="npx", header=["X-A: 1"]))

    assert "--header is only supported for HTTP" in capsys.readouterr().out
    assert not hermes_home.config_path.exists() or "mcp_servers" not in hermes_home.config_path.read_text()
    assert "cfg" not in probe


def test_declining_auth_does_not_leave_an_empty_headers_mapping(hermes_home, probe, monkeypatch):
    monkeypatch.setattr(mcp_config, "_confirm", lambda prompt, **_k: "authentication" not in prompt)

    cmd_mcp_add(_ns())

    assert "headers" not in _saved_server(hermes_home)


def test_cli_parser_collects_repeated_header_flags():
    from hermes_cli.subcommands.mcp import build_mcp_parser

    parser = argparse.ArgumentParser()
    build_mcp_parser(parser.add_subparsers(dest="cmd"), cmd_mcp=lambda a: None)
    ns = parser.parse_args(["mcp", "add", "plane", "--url", "https://x/mcp",
                            "--header", "X-A: 1", "--header", "X-B: 2"])
    assert ns.header == ["X-A: 1", "X-B: 2"]


def test_vendor_prefixed_credential_headers_are_kept_out_of_config(hermes_home, probe, monkeypatch):
    monkeypatch.setattr(mcp_config, "_confirm", lambda prompt, **_k: "authentication" not in prompt)
    cmd_mcp_add(_ns(header=["X-Acme-API-Key: key-789", "X-Session-Token: tok-1", "Cookie: sid=abc"]))

    text = hermes_home.config_path.read_text(encoding="utf-8")
    assert "key-789" not in text and "tok-1" not in text and "sid=abc" not in text
    assert probe["resolved"]["headers"] == {
        "X-Acme-API-Key": "key-789", "X-Session-Token": "tok-1", "Cookie": "sid=abc"}


def test_credential_header_turns_on_strict_redirect_headers(hermes_home, probe, monkeypatch):
    """Only ``Authorization`` is stripped on a cross-origin redirect by default; ``X-API-Key`` must not leak."""
    monkeypatch.setattr(mcp_config, "_confirm", lambda prompt, **_k: "authentication" not in prompt)
    cmd_mcp_add(_ns(header=["X-Api-Key: key-456"]))

    assert _saved_server(hermes_home)["strict_redirect_headers"] is True


def test_non_credential_header_leaves_redirect_handling_alone(hermes_home, probe, monkeypatch):
    monkeypatch.setattr(mcp_config, "_confirm", lambda prompt, **_k: "authentication" not in prompt)
    cmd_mcp_add(_ns(header=["X-Workspace-slug: acme"]))

    assert "strict_redirect_headers" not in _saved_server(hermes_home)


class _Http405(Exception):
    """Stand-in for the httpx error an SSE-only server's 405 produces."""

    def __init__(self):
        super().__init__("405 Method Not Allowed")
        self.response = type("R", (), {"status_code": 405})()


def test_sse_only_server_still_connects_with_a_credential_header(hermes_home, monkeypatch, capsys):
    """strict_redirect_headers disables the SSE fallback and is unsupported on SSE: add must retry without it."""
    calls = []

    def _probe(name, cfg, **_kw):
        calls.append(bool(cfg.get("strict_redirect_headers")))
        if cfg.get("strict_redirect_headers"):
            raise ConnectionError("Streamable HTTP connect failed (HTTP 405)") from _Http405()
        return [("ping", "Ping")]

    monkeypatch.setattr(mcp_config, "_probe_single_server", _probe)
    monkeypatch.setattr(mcp_config, "_confirm", lambda prompt, **_k: "authentication" not in prompt)
    monkeypatch.setattr("builtins.input", lambda _prompt="": "y")
    cmd_mcp_add(_ns(header=["X-Api-Key: key-456"]))

    assert calls == [True, False]
    saved = _saved_server(hermes_home)
    assert "strict_redirect_headers" not in saved and saved.get("enabled", True) is not False
    assert "key-456" not in hermes_home.config_path.read_text(encoding="utf-8")
    assert "only speaks SSE" in capsys.readouterr().out


def test_other_connect_failures_are_not_retried_without_strict(hermes_home, monkeypatch):
    calls = []

    def _probe(name, cfg, **_kw):
        calls.append(bool(cfg.get("strict_redirect_headers")))
        raise TimeoutError("timed out")

    monkeypatch.setattr(mcp_config, "_probe_single_server", _probe)
    monkeypatch.setattr(mcp_config, "_confirm", lambda prompt, **_k: "authentication" not in prompt and "anyway" not in prompt)
    cmd_mcp_add(_ns(header=["X-Api-Key: key-456"]))

    assert calls == [True]


@pytest.mark.parametrize("header, expected", [
    ("X-Auth", True), ("X-Acme-Authorization", True), ("X-Acme-API-Key", True), ("X-Session-Token", True),
    ("X-Author", False), ("X-Authenticated-User", False), ("X-Workspace-slug", False),
])
def test_credential_header_names_are_whole_segment_auth(header, expected):
    assert mcp_config._is_credential_header(header) is expected


def test_probe_text_redacts_mapping_shaped_custom_credential_headers():
    text = mcp_config.redact_mcp_probe_text(
        "headers={'X-Acme-API-Key': 'key-789', \"X-Auth\": \"abc-123\", 'X-Author': 'ann'}")

    assert "key-789" not in text and "abc-123" not in text
    assert "ann" in text
