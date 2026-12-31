"""Doctor diagnostics keep malformed credentials out of rows and issue summaries (#144458)."""

from __future__ import annotations

import argparse
import http.client
import json
import os
import sys
import threading
import time
import types
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import quote

import httpx
import pytest

from hermes_cli import doctor_connectivity as dc
from hermes_cli import doctor_live as live
from hermes_cli.doctor_report import format_probe_error
from hermes_constants import get_hermes_home


@pytest.fixture
def local_http(monkeypatch):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(401)
            self.end_headers()

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    worker = threading.Thread(target=lambda: server.serve_forever(poll_interval=0.05), daemon=True)
    worker.start()
    url = f"http://127.0.0.1:{server.server_port}/models"
    try:
        with httpx.Client(trust_env=False, timeout=2) as client:
            # Dedicated providers have fixed production URLs; keep the real HTTP/header
            # validation path but route every request to this test's loopback server.
            monkeypatch.setattr(httpx, "get", lambda _url, **kwargs: client.get(url, **kwargs))
            yield url
    finally:
        server.shutdown()
        worker.join(timeout=3)
        server.server_close()


def _run_probe(route, key, url, monkeypatch):
    monkeypatch.setenv("AUDIT_API_KEY", key)
    monkeypatch.setenv("FIRECRAWL_API_KEY", key)
    monkeypatch.setenv("FAL_KEY", key)
    monkeypatch.setattr("hermes_cli.auth_openrouter.resolve_openrouter_api_key", lambda: key)
    monkeypatch.setenv("GITHUB_TOKEN", key)
    monkeypatch.setenv("ELEVENLABS_API_KEY", key)
    monkeypatch.setattr("hermes_cli.auth.get_anthropic_key", lambda: key)
    probes = {
        "generic": lambda: dc._probe_apikey_provider("Audit", ("AUDIT_API_KEY",), url, None, True),
        "openrouter": dc._probe_openrouter,
        "anthropic": dc._probe_anthropic,
        "github": dc._probe_github_token,
        "live-bearer": lambda: live._keyed_probe("Audit", url, "FIRECRAWL_API_KEY", "Bearer", 2),
        "live-key": lambda: live._keyed_probe("Audit", url, "FAL_KEY", "Key", 2),
        "live-xi": lambda: live._probe_audio("tts", {"tts": {"provider": "elevenlabs"}}, 2),
    }
    issues = []
    if route.startswith("live-"):
        result = live._run_one("Audit", probes[route], issues)
        return result.detail, issues
    result = probes[route]()
    return str(result.lines), result.issues


@pytest.mark.parametrize("route", ["generic", "openrouter", "anthropic", "github", "live-bearer", "live-key", "live-xi"])
@pytest.mark.parametrize("token", ["sk-proj-A1B2C3D4E5F6G7H8I9J0aASYNTHETICONLY", "OpaqueSyntheticCredentialA1B2C3D4E5"])
def test_malformed_credentials_are_not_echoed(route, token, local_http, monkeypatch, capsys):
    detail, issues = _run_probe(route, token + "\ninvalid", local_http, monkeypatch)
    output = capsys.readouterr().out
    assert token not in detail + str(issues) + output
    assert "header" in detail.lower()
    assert "check" in detail.lower()


@pytest.mark.parametrize("error_type", [RuntimeError, TimeoutError])
@pytest.mark.parametrize("surface", ["provider", "live", "live-crash"])
def test_other_probe_errors_remain_useful_without_credentials(error_type, surface, monkeypatch, capsys):
    token = "OpaqueSyntheticCredentialA1B2C3D4E5"

    def fail(*args, **kwargs):
        raise error_type(f"connection failed: Authorization: Bearer {token}")

    issues = []
    if surface == "provider":
        monkeypatch.setenv("AUDIT_API_KEY", token)
        monkeypatch.setattr(httpx, "get", fail)
        result = dc._probe_apikey_provider("Audit", ("AUDIT_API_KEY",), "http://unused.invalid", None, True)
        detail = str(result.lines)
    elif surface == "live":
        detail = live._run_one("Audit", fail, issues).detail
    else:
        monkeypatch.setattr(live, "run_live_checks", fail)
        live.maybe_run_live_checks(argparse.Namespace(live=True), issues)
        detail = ""
    output = capsys.readouterr().out
    assert token not in detail + str(issues) + output
    assert "connection failed" in detail + output


@pytest.mark.parametrize("route", ["generic", "openrouter", "anthropic", "github", "live-bearer", "live-key", "live-xi", "live-crash"])
@pytest.mark.parametrize("escaped", [False, True])
@pytest.mark.parametrize("error_type", [RuntimeError, TimeoutError])
def test_known_opaque_credentials_are_removed_from_probe_outputs(route, escaped, error_type, monkeypatch, capsys):
    token = "OpaqueSyntheticCredential'\\éA1B2\ninvalid"
    rendered = repr(token) if escaped else token

    def fail(*args, **kwargs):
        raise error_type(f"connection failed while sending {rendered}")

    monkeypatch.setattr(httpx, "get", fail)
    if route == "live-crash":
        monkeypatch.setenv("FIRECRAWL_API_KEY", token)
        monkeypatch.setattr(live, "run_live_checks", fail)
        issues = []
        live.maybe_run_live_checks(argparse.Namespace(live=True), issues)
        detail = ""
    else:
        detail, issues = _run_probe(route, token, "http://unused.invalid", monkeypatch)
    output = detail + str(issues) + capsys.readouterr().out
    assert "OpaqueSyntheticCredential" not in output
    assert "connection failed" in output


def test_live_mcp_probe_does_not_echo_a_malformed_custom_header(local_http, monkeypatch, capsys):
    """The MCP client sends through httpx2, so the error is not httpx's own exception class."""
    from tools.mcp import models

    monkeypatch.setattr(models, "_MAX_INITIAL_CONNECT_RETRIES", 0)
    secret = "OpaqueSyntheticCredentialA1B2C3D4E5"
    server = {"url": local_http, "headers": {"X-Audit": f"{secret}\ninvalid"}}
    issues = []

    detail = live._run_one("MCP: audit", lambda: live._probe_mcp_server("audit", server, 10), issues).detail

    assert secret not in detail + str(issues) + capsys.readouterr().out
    assert "header value" in detail


def test_anthropic_gateway_errors_do_not_echo_the_routes_own_key(monkeypatch):
    """A gateway's key can belong to its ``providers:`` entry, with no ANTHROPIC_* key set."""
    secret = "OpaqueSyntheticCredentialA1B2C3D4E5"
    monkeypatch.setattr("hermes_cli.auth.get_anthropic_key", lambda: "")
    monkeypatch.setattr(dc, "_model_cfg", lambda: {"provider": "anthropic", "base_url": "http://gateway.invalid/anthropic"})
    monkeypatch.setattr(dc, "_anthropic_probe_base", lambda: "http://gateway.invalid/anthropic")
    monkeypatch.setattr(dc, "_anthropic_gateway_key", lambda base, key: secret)

    def fail(*args, **kwargs):
        raise RuntimeError(f"connection failed while sending {secret}")

    monkeypatch.setattr(httpx, "post", fail)

    detail = str(dc._probe_anthropic().lines)

    assert secret not in detail
    assert "connection failed" in detail


@pytest.mark.parametrize("error, expected", [
    (RuntimeError("connection refused"), "(connection refused)"),
    (RuntimeError("read timed out"), "(timed out: read timed out)"),
    (httpx.ReadTimeout(""), "(timed out: ReadTimeout)"),
])
def test_a_placeholder_key_does_not_garble_the_message(error, expected, monkeypatch, capsys):
    monkeypatch.setenv("OPENAI_API_KEY", "e")

    def fail():
        raise error

    assert live._run_one("Browser", fail, []).detail == expected


@pytest.mark.parametrize("value, message", [
    ("-".join(["word"] * 26) + "/x", "connection refused"),
    ("a1-" * 30 + "q7ZP3mN8", "a1-" * 30 + "is not a known key"),
], ids=["looks-like-a-name", "partly-repeated"])
def test_a_long_value_with_many_separators_does_not_stall_the_check(value, message):
    started = time.process_time()  # CPU time: a busy machine does not count
    assert format_probe_error(RuntimeError(message), value) == message
    assert time.process_time() - started < 2


def test_masking_does_not_change_the_timeout_wording(monkeypatch, capsys):
    monkeypatch.setenv("OPENAI_API_KEY", "timed out")

    def fail():
        raise RuntimeError("read timed out")

    assert live._run_one("Browser", fail, []).detail == "(timed out: read [REDACTED])"


_TOKEN = "q7ZP3mN8vK2xR9tW4cY6bH1j"
_SPACED = "q7ZP3mN8 vK2x+R9tW/4cY6"


@pytest.fixture
def mcp_server(monkeypatch):
    """Port of an MCP endpoint that refuses each request with ``refusal["status"]`` and ``refusal["body"]``."""
    from tools.mcp import models

    monkeypatch.setattr(models, "_MAX_INITIAL_CONNECT_RETRIES", 0)
    refusal = {"status": 401, "body": ""}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers.get("content-length") or 0))
            body = refusal["body"].encode()
            self.send_response(refusal["status"])
            self.send_header("content-type", refusal.get("type", "text/plain"))
            if (length := refusal.get("length", len(body))) is not None:
                self.send_header("content-length", str(length))
            self.end_headers()
            self.wfile.write(body)

        do_GET = do_POST

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    worker = threading.Thread(target=lambda: server.serve_forever(poll_interval=0.05), daemon=True)
    worker.start()
    try:
        yield server.server_port, refusal
    finally:
        server.shutdown()
        worker.join(timeout=3)
        server.server_close()


def _live_mcp_output(entry, capsys) -> str:
    """What ``doctor --live`` prints, returns and lists as issues for one configured MCP server."""
    config = {"mcp_servers": {"audit": entry}, "doctor": {"live_probe_timeout": 10}}
    (get_hermes_home() / "config.yaml").write_text(json.dumps(config), encoding="utf-8")
    issues = []
    results = live.run_live_checks(issues)
    detail = next(result.detail for result in results if result.name == "MCP: audit")
    captured = capsys.readouterr()
    return detail + str(issues) + captured.out + captured.err


@pytest.fixture
def no_other_live_probes(monkeypatch):
    for env_var in ("FIRECRAWL_API_KEY", "FAL_KEY"):
        monkeypatch.delenv(env_var, raising=False)
    monkeypatch.setattr(live, "_browser_available", lambda: False)


@pytest.mark.parametrize("status", [401, 500])
@pytest.mark.parametrize("target, value, source", [
    ("/{}/mcp", _TOKEN, "literal"),
    ("/mcp?k={}", _TOKEN, "literal"),
    ("/mcp?{}", _TOKEN, "literal"),
    ("/mcp?k={}", _SPACED, "literal"),
    ("/mcp?k={}", _SPACED.replace(" ", "%20"), "literal"),
    ("/mcp?k={}", _SPACED, "environment"),
    ("/{}/mcp", _TOKEN, "dotenv"),
], ids=["path", "query", "bare-query", "spaced", "encoded", "environment", "dotenv"])
def test_live_mcp_errors_do_not_show_a_token_in_the_url(
        status, target, value, source, mcp_server, no_other_live_probes, monkeypatch, capsys):
    port, refusal = mcp_server
    refusal["status"] = status
    monkeypatch.delenv("AUDIT_MCP_TOKEN", raising=False)
    if source == "environment":
        monkeypatch.setenv("AUDIT_MCP_TOKEN", value)
    elif source == "dotenv":
        monkeypatch.setenv("AUDIT_MCP_TOKEN", "")  # restored after the test, whatever loading .env sets
        monkeypatch.delenv("AUDIT_MCP_TOKEN")
        (get_hermes_home() / ".env").write_text(f"AUDIT_MCP_TOKEN={value}\n", encoding="utf-8")
    written = value if source == "literal" else "${AUDIT_MCP_TOKEN}"

    output = _live_mcp_output({"url": f"http://127.0.0.1:{port}{target.format(written)}"}, capsys)

    assert value[:8] not in output and value[-6:] not in output
    assert f"HTTP {status}" in output and f"http://127.0.0.1:{port}/" in output and "/mcp" in output


@pytest.mark.parametrize("entry", [
    {"headers": {"X-Audit": _TOKEN}},
    {"headers": {"X-Audit": f"Bearer {_TOKEN}"}},
    {"headers": {"Cookie": f"session={_TOKEN}; theme=dark"}},
    {"identity_header": {"name": "X-User", "value_from": "static", "value": _TOKEN}},
], ids=["header", "scheme", "cookie", "identity"])
def test_live_mcp_errors_do_not_show_a_header_value_the_server_repeats(
        entry, mcp_server, no_other_live_probes, capsys):
    port, refusal = mcp_server
    refusal["body"] = f"unknown caller {_TOKEN} refused"

    output = _live_mcp_output({"url": f"http://127.0.0.1:{port}/mcp", **entry}, capsys)

    assert _TOKEN not in output
    assert "unknown caller" in output


def test_live_mcp_errors_do_not_show_an_encoded_url_value_the_server_repeats_decoded(
        mcp_server, no_other_live_probes, capsys):
    port, refusal = mcp_server
    refusal["body"] = f"unknown caller {_SPACED} refused"

    output = _live_mcp_output({"url": f"http://127.0.0.1:{port}/mcp?k={quote(_SPACED)}"}, capsys)

    assert _SPACED[:8] not in output and _SPACED[-6:] not in output
    assert "unknown caller" in output


@pytest.mark.parametrize("token", [_TOKEN, f"{_TOKEN}_token"], ids=["plain", "ends-like-a-name"])
@pytest.mark.parametrize("status", [401, 429, 500])
@pytest.mark.parametrize("before", ["x" * 285, " " * 1185], ids=["shown-characters", "read-bytes"])
def test_live_mcp_errors_do_not_show_the_start_of_a_value_the_client_cuts(
        before, status, token, mcp_server, no_other_live_probes, capsys):
    """The client quotes 300 characters out of the first 1200 bytes of a refusal."""
    port, refusal = mcp_server
    refusal.update(status=status, body=f"refused {before} {token} tail")

    output = _live_mcp_output({"url": f"http://127.0.0.1:{port}/mcp", "headers": {"X-Audit": token}}, capsys)

    assert _TOKEN[:4] not in output
    assert f"HTTP {status}" in output and "refused" in output


@pytest.mark.parametrize("scheme, answer", [
    ("http", {"status": 401}),
    ("http", {"status": 200}),
    ("http", {"status": 500, "length": 11 * 1024 * 1024}),
    ("http", {"status": 200, "type": "application/json", "length": None, "body": "x" * (11 * 1024 * 1024)}),
    ("ftp", {}),
], ids=["refused", "not-mcp", "declared-too-long", "too-long", "wrong-scheme"])
def test_live_mcp_errors_do_not_show_the_ends_of_a_url_token_with_a_known_prefix(
        scheme, answer, mcp_server, no_other_live_probes, capsys):
    port, refusal = mcp_server
    refusal.update(answer)
    token = f"ghp_{_TOKEN}Zz9Yy8Xx7Ww6"

    output = _live_mcp_output({"url": f"{scheme}://127.0.0.1:{port}/{token}/mcp"}, capsys)

    assert "ghp_" not in output and token[-4:] not in output
    assert f"{scheme}://127.0.0.1:{port}/[REDACTED]/mcp" in output


def test_live_mcp_token_exchange_errors_do_not_show_the_start_of_the_client_secret(
        no_other_live_probes, monkeypatch, capsys):
    from tools.mcp import manager
    from tools.mcp.auth.coordinator import HermesMCPOAuthProvider

    async def refuse(name, config):
        response = httpx.Response(400, text=f"<p>refused</p> {'x' * 180} {_TOKEN} tail")
        await HermesMCPOAuthProvider._handle_token_response(types.SimpleNamespace(), response)

    monkeypatch.setattr(manager, "_connect_server", refuse)

    output = _live_mcp_output({"url": "https://mcp.invalid/mcp", "oauth": {"client_secret": _TOKEN}}, capsys)

    assert _TOKEN[:4] not in output
    assert "failed (400): refused" in output


def test_live_mcp_registration_errors_do_not_show_the_start_of_a_value_in_a_page_title(
        no_other_live_probes, monkeypatch, capsys):
    from tools.mcp import manager
    from tools.mcp.auth.coordinator import _plain_registration_error

    async def refuse(name, config):
        page = f"<html><title>refused {'x' * 100} {_TOKEN}</title></html>"
        raise RuntimeError(_plain_registration_error(f"Registration failed: 400 {page}"))

    monkeypatch.setattr(manager, "_connect_server", refuse)

    output = _live_mcp_output({"url": "https://mcp.invalid/mcp", "headers": {"X-Audit": _TOKEN}}, capsys)

    assert _TOKEN[:4] not in output
    assert "Registration failed: 400" in output and "refused" in output


@pytest.mark.parametrize("before", ["", "x" * 20], ids=["alone", "inside"])
def test_live_mcp_errors_do_not_show_a_part_of_a_value_in_a_malformed_reply(
        before, mcp_server, no_other_live_probes, capsys):
    """pydantic quotes the start and the end of the value it refuses."""
    port, refusal = mcp_server
    reply = {"jsonrpc": "2.0", "id": 0, "result": f"{before}{_TOKEN}{_TOKEN[::-1]}{'y' * 40}{_TOKEN}"}
    refusal.update(status=200, type="application/json", body=json.dumps(reply))

    output = _live_mcp_output({"url": f"http://127.0.0.1:{port}/mcp", "headers": {"X-Audit": _TOKEN}}, capsys)

    assert _TOKEN[:4] not in output and _TOKEN[-4:] not in output
    assert "validation error" in output and "Field required" in output


@pytest.mark.parametrize("password", ["Abcd1234/x", "Abcd1234?x", "Abcd1234#x"])
def test_live_mcp_url_with_an_unencoded_password_is_refused_without_quoting_it(
        password, no_other_live_probes, capfd, caplog):
    """The HTTP client's own refusal quotes the password as a port, in a traceback on stderr."""
    output = _live_mcp_output({"url": f"https://user:{password}@mcp.invalid/mcp"}, capfd)

    assert "percent-encoded" in output
    assert password[:8] not in output + caplog.text


@pytest.mark.parametrize("entry", [
    {"env": {"AUDIT": _TOKEN}},
    {"args": [f"--key={_TOKEN}"]},
    {"args": ["--key", _TOKEN]},
    {"url": f"https://user:{_TOKEN}@mcp.invalid/mcp"},
    {"oauth": {"client_secret": _TOKEN}},
    {"client_cert": ["cert.pem", "key.pem", _TOKEN]},
], ids=["env", "arg-assignment", "arg", "userinfo", "oauth", "key-passphrase"])
def test_live_mcp_errors_do_not_show_the_other_values_of_the_entry(
        entry, no_other_live_probes, monkeypatch, capsys):
    def fail(*args):
        raise RuntimeError(f"connection closed: caller {_TOKEN} refused")

    monkeypatch.setattr(live, "_probe_mcp_server", fail)

    output = _live_mcp_output(entry, capsys)

    assert _TOKEN not in output
    assert "connection closed" in output


def test_live_mcp_errors_do_not_show_the_end_of_a_value_a_local_server_prints(
        no_other_live_probes, monkeypatch, tmp_path, capsys):
    """The probe quotes the last 2000 characters of a local server's own output."""
    monkeypatch.setattr("tools.mcp.models._MAX_INITIAL_CONNECT_RETRIES", 0)
    server = tmp_path / "server.py"
    server.write_text("import os, sys\n"
                      "print(os.environ['AUDIT'] + 'x' * 1960, file=sys.stderr)\n"
                      "print('giving up: no time zone', file=sys.stderr)\nsys.exit(1)\n", encoding="utf-8")

    output = _live_mcp_output({"command": sys.executable, "args": [str(server)], "env": {"AUDIT": _TOKEN}}, capsys)

    assert _TOKEN[-4:] not in output
    assert "The server wrote:" in output and "giving up: no time zone" in output
    assert "timed out" not in output  # the server's own words are not the reason


_OTHER = "Zx81kQpLm3n"  # a secret the server knows and its entry does not contain


@pytest.fixture
def show_mcp_error(mcp_server, no_other_live_probes, monkeypatch, tmp_path, capsys):
    """Send *text* through one of the places that mask a server's own values before a redactor reads the text."""
    def show(route, text, entry):
        from tools.mcp import manager
        from tools.mcp.auth.coordinator import HermesMCPOAuthProvider, _plain_registration_error

        port, refusal = mcp_server
        if route == "output":
            server = tmp_path / "server.py"
            server.write_text(f"import sys\nprint({text!r}, file=sys.stderr)\nsys.exit(1)\n", encoding="utf-8")
            return _live_mcp_output({"command": sys.executable, **entry, "args": [str(server), *entry.get("args", [])]}, capsys)
        if route == "reply":
            refusal["body"] = text
            return _live_mcp_output({"url": f"http://127.0.0.1:{port}/mcp", **entry}, capsys)

        async def fail(name, config):
            if route == "token-exchange":
                await HermesMCPOAuthProvider._handle_token_response(types.SimpleNamespace(), httpx.Response(400, text=text))
            if route == "registration":
                raise RuntimeError(_plain_registration_error(f"Registration failed: 400 <html><title>{text}</title></html>"))
            raise RuntimeError(text)

        monkeypatch.setattr(manager, "_connect_server", fail)
        return _live_mcp_output({"url": "https://mcp.invalid/mcp", **entry}, capsys)
    return show


@pytest.mark.parametrize("route", ["output", "reply", "exception", "registration", "token-exchange"])
@pytest.mark.parametrize("entry, text", [
    ({"env": {"AUTH_MODE": "password"}}, "password={}"),
    ({"env": {"TOKEN_TYPE": "access_token"}}, '{{"access_token": "{}"}}'),
    ({"args": ["--client-secret", _TOKEN]}, "--client-secret {}"),
    ({"args": ["--api-key=${AUDIT_UNSET_KEY}"]}, "--api-key={}"),
    ({"args": ["--header", "password: ${AUDIT_UNSET_KEY}"]}, "password: {}"),
    ({"args": ["--header", "Authorization: Bearer ${AUDIT_UNSET_KEY}"]}, "Authorization: Bearer {}"),
    ({"args": ["--cookie", "session=${AUDIT_UNSET_KEY}"]}, "https://up.invalid/?session={}"),
    ({"args": ["https://up.invalid/mcp?access_token=${AUDIT_UNSET_KEY}"]}, "https://up.invalid/mcp?access_token={}"),
    ({"env": {"FIELD": "db_password"}}, "db_password={}"),
    ({"env": {"FIELD": "oauth_token"}}, "oauth_token: {}"),
    ({"env": {"FIELD": "service_api_key"}}, "service_api_key={}"),
    ({"env": {"FIELD": "oauth2_token"}}, "oauth2_token={}"),
    ({"env": {"DB_USER": "postgres"}}, "postgres_password={}"),
    ({"env": {"DB_NAME": "app2024x9"}}, "app2024x9_password={}"),
    ({"env": {"FIELD": "app2024x9_password"}}, "app2024x9_password={}"),
    ({"args": ['{"db_password": "${AUDIT_UNSET_KEY}"}']}, '{{"db_password": "{}"}}'),
    ({"args": ["https://bob:${AUDIT_UNSET_KEY}"]}, "https://bob:{}@up/mcp"),
], ids=["exact", "json", "flag", "flag-equals", "label-colon", "scheme", "cookie", "url", "db", "oauth", "service", "digit",
        "word-in-a-name", "value-in-a-name",
        "mixed-name", "json-argument", "user-info"])
def test_live_mcp_errors_hide_a_secret_after_a_word_of_the_entry(route, entry, text, show_mcp_error, monkeypatch):
    """The redactors recognize a secret by the name before it, so that name has to be there when they run."""
    monkeypatch.delenv("AUDIT_UNSET_KEY", raising=False)

    output = show_mcp_error(route, f"refused {text.format(_OTHER)}", entry)

    assert _OTHER not in output
    assert "refused" in output


@pytest.mark.parametrize("route", ["output", "reply", "exception", "registration", "token-exchange"])
@pytest.mark.parametrize("value", [f"{_TOKEN}_token", f"{_TOKEN}-secret", "prod_secret"])
def test_live_mcp_errors_do_not_show_a_value_that_ends_like_a_name(route, value, show_mcp_error):
    output = show_mcp_error(route, f"refused {value} here", {"env": {"AUDIT": value}})

    assert value not in output and _TOKEN[:8] not in output
    assert "refused" in output


@pytest.mark.parametrize("token, escaped", [
    ("q7ZP3mN8/vK2xR9tW+4cY6==", r"q7ZP3mN8\/vK2xR9tW+4cY6=="),
    ("q7ZP3mN8/vK2xR9tW+4cY6==", r"q7ZP3mN8/vK2xR9tW\u002b4cY6\u003d\u003d"),
    ("q7ZP3mN8/vK2xR9tW+4cY6==", r"q7ZP3mN8\u002FvK2xR9tW\u002B4cY6\u003D\u003D"),
    ('q7ZP3mN8"vK2xR9tW', r"q7ZP3mN8\"vK2xR9tW"),
    ("q7ZP3mN8\\vK2xR9tW", r"q7ZP3mN8\\vK2xR9tW"),
    ("q7ZP3mN8\u00e9vK2xR9tW", r"q7ZP3mN8\u00e9vK2xR9tW"),
], ids=["slash", "unicode", "upper-case", "quote", "backslash", "accent"])
def test_live_mcp_errors_do_not_show_a_value_the_server_repeats_json_escaped(
        token, escaped, mcp_server, no_other_live_probes, capsys, caplog):
    port, refusal = mcp_server
    refusal["body"] = f'{{"error": "unknown caller {escaped}"}}'

    output = _live_mcp_output({"url": f"http://127.0.0.1:{port}/mcp", "env": {"AUDIT": token}}, capsys) + caplog.text

    assert "q7ZP3mN8" not in output and "R9tW" not in output
    assert "unknown caller" in output


@pytest.mark.parametrize("entry", [
    {"url": "https://mcp.invalid/mcp", "headers": {"Authorization": "Bearer ${AUDIT_UNSET_KEY}"}},
    {"url": "https://mcp.invalid/${AUDIT_UNSET_KEY}/mcp"},
    {"url": "https://mcp.invalid/mcp?k=${AUDIT_UNSET_KEY}"},
], ids=["header", "path", "query"])
def test_live_mcp_errors_name_a_variable_that_is_not_set(entry, no_other_live_probes, monkeypatch, capsys):
    monkeypatch.delenv("AUDIT_UNSET_KEY", raising=False)

    assert "AUDIT_UNSET_KEY" in _live_mcp_output(entry, capsys)


def test_live_mcp_errors_keep_the_host_and_the_query_names(no_other_live_probes, monkeypatch, capsys):
    def fail(*args):
        raise RuntimeError("HTTP 500 from POST https://mcp.auditvendor.invalid/auditvendor/mcp?accountName=" + _TOKEN)

    monkeypatch.setattr(live, "_probe_mcp_server", fail)
    entry = {"url": f"https://mcp.auditvendor.invalid/auditvendor/mcp?accountName={_TOKEN}"}

    assert "https://mcp.auditvendor.invalid/auditvendor/mcp?accountName=[REDACTED]" in _live_mcp_output(entry, capsys)


def test_live_mcp_errors_do_not_show_a_token_in_a_url_without_a_scheme(no_other_live_probes, capsys):
    output = _live_mcp_output({"url": f"mcp.invalid/{_TOKEN}/mcp"}, capsys)

    assert _TOKEN not in output
    assert "mcp.invalid/[REDACTED]/mcp" in output


@pytest.mark.parametrize("url, quoted, expected", [
    ("https://user:Abcd12&Efgh34@mcp.invalid/{t}/mcp", "https://user:Abcd12&Efgh34@mcp.invalid/{t}/mcp",
     "@mcp.invalid/[REDACTED]/mcp"),
    ("https://mcp.invalid/Abcd12&Efgh34/mcp", "https://mcp.invalid/Abcd12&Efgh34/mcp", "https://mcp.invalid/[REDACTED]/mcp"),
    ("mcp.invalid/{t}/mcp?next=https://other.invalid/path", "mcp.invalid/{t}/mcp", "mcp.invalid/[REDACTED]/mcp"),
    ("https://user:Abcd:Efgh1234@mcp.invalid/mcp", "refused Abcd:Efgh1234 here", "refused [REDACTED] here"),
    ("https://mcp.invalid/mcp?k=Abcd12?Efgh34", "refused Abcd12?Efgh34 here", "refused [REDACTED] here"),
    ("https://mcp.invalid/mcp#{t}", "refused {t} here", "refused [REDACTED] here"),
    ("https://mcp.invalid/mcp?{t}==", "refused {t} here", "refused [REDACTED] here"),
    ("https://mcp.invalid/mcp?k={t}==", "refused {t} here", "refused [REDACTED] here"),
    ("https://mcp.invalid/mcp?k=aGVsbG8=", "refused aGVsbG8= here", "refused [REDACTED] here"),
    ("https://mcp.invalid/mcp?url=https://up.invalid/mcp?key={t}", "refused {t} here", "refused [REDACTED] here"),
    ("https://mcp.invalid/mcp#next=/mcp?key={t}", "refused {t} here", "refused [REDACTED] here"),
    (" https://mcp.invalid/{t}/mcp", "https://mcp.invalid/{t}/mcp", "https://mcp.invalid/[REDACTED]/mcp"),
    ("https://user:Abcd1234/x@mcp.invalid/mcp", "Invalid port: 'Abcd1234'", "Invalid port: '[REDACTED]'"),
    ("https://user:Abcd1234?x@mcp.invalid/mcp", "Invalid port: 'Abcd1234'", "Invalid port: '[REDACTED]'"),
    ("https://user:Abcd1234#x@mcp.invalid/mcp", "Invalid port: 'Abcd1234'", "Invalid port: '[REDACTED]'"),
    ("https://user:99999999/x@mcp.invalid/mcp", "https://user:99999999/x@mcp.invalid/mcp",
     "https://user:[REDACTED]/[REDACTED]/mcp"),
    ("https://user:{t}@mcp.invalid:notaport/mcp", "refused {t} here", "refused [REDACTED] here"),
    ("https://mcp.invalid:8443/@team/{t}", "https://mcp.invalid:8443/@team/{t}", "https://mcp.invalid:8443/@team/[REDACTED]"),
    ("https://[2001:db8::1]:8443/@team/{t}", "https://[2001:db8::1]:8443/@team/{t}",
     "https://[2001:db8::1]:8443/@team/[REDACTED]"),
], ids=["ampersand-password", "ampersand-path", "nested-url", "colon-password", "question-mark", "fragment",
        "bare-padded", "padded", "short-padded", "nested-query", "nested-fragment", "leading-space",
        "slash-password", "question-mark-password", "hash-password", "digits-password", "wrong-port",
        "at-in-path", "at-in-path-ipv6"])
def test_live_mcp_url_is_split_only_where_its_parts_end(url, quoted, expected, no_other_live_probes, monkeypatch, capsys):
    def fail(*args):
        raise RuntimeError(quoted.format(t=_TOKEN))

    monkeypatch.setattr(live, "_probe_mcp_server", fail)

    output = _live_mcp_output({"url": url.format(t=_TOKEN)}, capsys)

    assert expected in output
    assert not any(part in output for part in ("Abcd", "Efgh", "aGVs", _TOKEN))


@pytest.mark.parametrize("configured, repeated", [
    ("q7ZP3mN8+vK2xR9tW", "q7ZP3mN8 vK2xR9tW"),
    ("q7ZP3mN8%20vK2xR9tW", "q7ZP3mN8+vK2xR9tW"),
    ("q7ZP3mN8+vK2x+R9tW", "q7ZP3mN8 vK2x+R9tW"),
], ids=["plus-as-space", "space-as-plus", "one-of-two"])
@pytest.mark.parametrize("entry", [
    {"path": "/mcp?k={}"},
    {"path": "/mcp", "headers": {"X-Audit": "{}"}},
], ids=["query", "header"])
def test_live_mcp_errors_do_not_show_a_form_encoded_value_the_server_repeats(
        entry, configured, repeated, mcp_server, no_other_live_probes, capsys):
    """"invalid token" is also a phrase the MCP probe masks itself, one word only."""
    port, refusal = mcp_server
    refusal["body"] = f"unknown caller {repeated}: invalid token {repeated}"
    config = {"url": f"http://127.0.0.1:{port}{entry['path'].format(configured)}"}
    if "headers" in entry:
        config["headers"] = {"X-Audit": configured}

    output = _live_mcp_output(config, capsys)

    assert "q7ZP3mN8" not in output and "R9tW" not in output
    assert "unknown caller" in output


def test_live_mcp_errors_keep_the_server_address_and_the_expected_media_types(no_other_live_probes, monkeypatch, capsys):
    message = "https://mcp.invalid:8443/@team/mcp returned Content-Type 'text/html' (expected one of: application/json, text/event-stream)"

    def fail(*args):
        raise RuntimeError(f"{message} for {_TOKEN}")

    monkeypatch.setattr(live, "_probe_mcp_server", fail)
    entry = {"url": "https://mcp.invalid:8443/@team/mcp", "headers": {
        "Accept": "application/json, text/event-stream", "content-type": "application/json",
        "Origin": "https://mcp.invalid:8443", "X-Audit": _TOKEN}}

    output = _live_mcp_output(entry, capsys)

    assert message in output and _TOKEN not in output


@pytest.mark.parametrize("message, expected", [
    ("All connection attempts failed", "(All connection attempts failed)"),
    ("Connecting to MCP server 'audit' timed out after 10s", "(timed out: Connecting to MCP server 'audit' timed out after 10s)"),
])
def test_live_mcp_errors_without_a_credential_stay_as_they_are(message, expected, no_other_live_probes, monkeypatch, capsys):
    def fail(*args):
        raise RuntimeError(message)

    monkeypatch.setattr(live, "_probe_mcp_server", fail)
    entry = {"url": f"https://mcp.invalid/{_TOKEN}/mcp", "headers": {"X-Audit": f"Bearer {_TOKEN}"}, "env": None}

    assert expected in _live_mcp_output(entry, capsys)


@pytest.mark.parametrize("route", ["gateway", "provider"])
@pytest.mark.parametrize("header", [f"Token {_TOKEN}", f"session={_TOKEN}; theme=dark"], ids=["scheme", "cookie"])
def test_anthropic_route_errors_do_not_show_its_extra_headers(header, route, monkeypatch):
    base = "https://res.services.ai.azure.com/anthropic"
    (get_hermes_home() / "config.yaml").write_text(json.dumps({
        "model": {"provider": "anthropic", "base_url": base},
        "custom_providers": [{"name": "gw", "base_url": base, "api_key": "OpaqueSyntheticCredentialA1B2C3D4E5",
                              "extra_headers": {"X-Audit": header}}],
    }), encoding="utf-8")
    monkeypatch.setenv("AZURE_FOUNDRY_API_KEY", "OpaqueSyntheticCredentialA1B2C3D4E5")
    monkeypatch.setenv("AZURE_FOUNDRY_BASE_URL", base)

    def fail(url, headers, **kwargs):
        assert headers["X-Audit"] == header
        raise RuntimeError(f"connection failed: {_TOKEN}")

    monkeypatch.setattr(httpx, "post", fail)
    if route == "gateway":
        result = dc._probe_anthropic()
    else:
        result = dc._probe_apikey_provider(
            "Azure Foundry", ("AZURE_FOUNDRY_API_KEY",), None, "AZURE_FOUNDRY_BASE_URL", True)

    assert _TOKEN not in str(result.lines)
    assert "connection failed" in str(result.lines)


def test_anthropic_route_errors_hide_a_secret_after_a_word_of_its_extra_headers(monkeypatch):
    monkeypatch.setenv("AUDIT_API_KEY", _TOKEN)
    monkeypatch.setenv("AUDIT_BASE_URL", "https://up.invalid/anthropic")
    monkeypatch.setattr("hermes_cli.config.get_custom_provider_extra_headers", lambda base: {"X-Audit": "mode password"})

    def fail(*args, **kwargs):
        raise RuntimeError(f"connection failed: password={_OTHER}")

    monkeypatch.setattr(httpx, "post", fail)

    result = dc._probe_apikey_provider("Audit", ("AUDIT_API_KEY",), None, "AUDIT_BASE_URL", True)

    assert _OTHER not in str(result.lines)
    assert "connection failed" in str(result.lines)


def _bedrock_result(monkeypatch, list_models):
    config = types.ModuleType("botocore.config")
    config.Config = lambda **kwargs: kwargs
    monkeypatch.setitem(sys.modules, "botocore", types.ModuleType("botocore"))
    monkeypatch.setitem(sys.modules, "botocore.config", config)
    client = types.SimpleNamespace(list_foundation_models=list_models)
    monkeypatch.setitem(sys.modules, "boto3", types.SimpleNamespace(client=lambda *args, **kwargs: client))
    return dc._probe_bedrock()


def test_bedrock_key_with_a_line_break_is_not_shown(monkeypatch):
    """boto3 sends through http.client, which words the refusal differently from httpx."""
    monkeypatch.setenv("AWS_BEARER_TOKEN_BEDROCK", f"{_TOKEN}\nSecondHalfOfTheKey")

    def send():
        connection = http.client.HTTPConnection("127.0.0.1")
        connection.putrequest("GET", "/foundation-models")
        connection.putheader("Authorization", f"Bearer {os.environ['AWS_BEARER_TOKEN_BEDROCK']}".encode())

    result = _bedrock_result(monkeypatch, send)

    output = str(result.lines) + str(result.issues)
    assert _TOKEN not in output and "SecondHalf" not in output
    assert "Invalid HTTP header value" in output


@pytest.mark.parametrize("env_var", ["AWS_BEARER_TOKEN_BEDROCK", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN"])
def test_bedrock_errors_do_not_show_the_aws_credentials(env_var, monkeypatch):
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "synthetic-id")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "synthetic-secret")
    monkeypatch.setenv(env_var, _TOKEN)

    def fail():
        raise RuntimeError(f"request failed for {_TOKEN}")

    result = _bedrock_result(monkeypatch, fail)

    assert _TOKEN not in str(result.lines) + str(result.issues)
    assert "request failed" in str(result.lines)


@pytest.mark.parametrize("source", ["environment", "profile-scope"])
def test_azure_sign_in_errors_do_not_show_the_client_secret(source, monkeypatch):
    from agent import azure_identity_adapter as adapter
    from agent.secret_scope import reset_secret_scope, set_secret_scope

    (get_hermes_home() / "config.yaml").write_text(
        json.dumps({"model": {"provider": "azure-foundry", "auth_mode": "entra_id"}}), encoding="utf-8")
    monkeypatch.setattr(adapter, "has_azure_identity_installed", lambda: True)
    error = f"Invalid client secret provided: {_TOKEN}"
    monkeypatch.setattr(adapter, "describe_active_credential", lambda **kwargs: {"ok": False, "error": error})
    monkeypatch.delenv("AZURE_CLIENT_SECRET", raising=False)
    if source == "environment":
        monkeypatch.setenv("AZURE_CLIENT_SECRET", _TOKEN)
    scope = set_secret_scope({"AZURE_CLIENT_SECRET": _TOKEN} if source == "profile-scope" else {})
    try:
        result = dc._probe_azure_entra()
    finally:
        reset_secret_scope(scope)

    output = str(result.lines) + str(result.issues)
    assert _TOKEN not in output
    assert "Invalid client secret provided" in output
