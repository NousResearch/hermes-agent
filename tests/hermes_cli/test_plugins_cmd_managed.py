"""``hermes plugins managed`` over a real loopback HTTP server speaking the managed-package contract."""

from __future__ import annotations

import argparse
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from hermes_cli import plugins_cmd
from hermes_cli.subcommands.plugins import build_plugins_parser

# Two members of one synthetic team: the same package is a default for one role and only offered
# to the other, and the Gmail connector it needs is allowed for one and denied to the other.
_FEEDS = {
    "token-security-admin": [
        {"packageId": "mail-pack", "assignment": "default",
         "connectors": [{"slug": "gmail", "allowed": True}], "connectorsAllowed": True},
        {"packageId": "notes-pack", "assignment": "available", "connectors": [], "connectorsAllowed": True},
    ],
    "token-member": [
        {"packageId": "mail-pack", "assignment": "available",
         "connectors": [{"slug": "gmail", "allowed": False}], "connectorsAllowed": False},
    ],
}


class _Portal(BaseHTTPRequestHandler):
    seen: list[tuple[str, str, str]] = []

    def do_GET(self):
        token = self.headers.get("Authorization", "").removeprefix("Bearer ")
        type(self).seen.append((self.command, self.path, token))
        if self.path != "/api/v1/managed-packages" or token not in _FEEDS:
            self.send_response(401 if token not in _FEEDS else 404)
            self.end_headers()
            return
        body = json.dumps({"object": "list", "data": _FEEDS[token]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Cache-Control", "private, no-store")
        self.end_headers()
        self.wfile.write(body)

    do_POST = do_PUT = do_DELETE = do_PATCH = do_GET  # any write would be recorded as seen

    def log_message(self, format, *args):
        pass


@pytest.fixture
def portal(monkeypatch):
    _Portal.seen = []
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Portal)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    monkeypatch.setenv("HERMES_PORTAL_BASE_URL", f"http://127.0.0.1:{server.server_address[1]}")
    token = {"value": "token-security-admin"}
    monkeypatch.setattr("tools.connectors.portal.client.read_nous_access_token", lambda: token["value"])
    yield token
    server.shutdown()
    server.server_close()


def _run(capsys, *argv: str):
    parser = argparse.ArgumentParser()
    build_plugins_parser(parser.add_subparsers(dest="command"), cmd_plugins=plugins_cmd.plugins_command)
    plugins_cmd.plugins_command(parser.parse_args(["plugins", *argv]))
    return capsys.readouterr().out


def _install_local(name: str) -> None:
    target = plugins_cmd._plugins_dir() / name
    target.mkdir(parents=True)
    (target / "plugin.yaml").write_text(f"name: {name}\nversion: 1.0.0\ndescription: synthetic\n")


def test_two_roles_see_their_own_defaults_and_connector_limits_over_http(portal, capsys):
    _install_local("notes-pack")

    admin = {row["package"]: row for row in json.loads(_run(capsys, "managed", "--json"))}
    portal["value"] = "token-member"
    member = {row["package"]: row for row in json.loads(_run(capsys, "managed", "--json"))}

    assert admin["mail-pack"]["assignment"] == "default"
    assert admin["notes-pack"]["local_status"].startswith("installed")
    assert admin["mail-pack"]["local_status"] == "not installed"
    assert member == {"mail-pack": {
        "package": "mail-pack", "assignment": "available", "connectors": [{"slug": "gmail", "allowed": False}],
        "connectors_allowed": False, "local_status": "not installed"}}
    assert [(m, p) for m, p, _t in _Portal.seen] == [("GET", "/api/v1/managed-packages")] * 2


def test_viewing_installs_nothing_and_a_denied_connector_stays_denied(portal, capsys):
    portal["value"] = "token-member"
    before = sorted(p.name for p in plugins_cmd._plugins_dir().glob("*")) if plugins_cmd._plugins_dir().exists() else []
    enabled_before = set(plugins_cmd._get_enabled_set())

    out = " ".join(_run(capsys, "managed").split())

    assert "mail-pack" in out and "available" in out and "not installed" in out
    assert "gmail, which your team does not allow you" in out
    assert "Installing the package does not change that" in out
    after = sorted(p.name for p in plugins_cmd._plugins_dir().glob("*")) if plugins_cmd._plugins_dir().exists() else []
    assert after == before
    assert set(plugins_cmd._get_enabled_set()) == enabled_before
    assert {m for m, _p, _t in _Portal.seen} == {"GET"}
