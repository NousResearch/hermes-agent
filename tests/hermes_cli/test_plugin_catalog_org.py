"""Organization plugin index: a named, authenticated, read-only feed of approved pinned entries listed beside
the curated catalog. Real loopback HTTP server, synthetic data only."""

from __future__ import annotations

import json
import threading
from argparse import Namespace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
import hermes_yaml as yaml

from hermes_cli import plugin_catalog as pc_cat
from hermes_cli import plugins_cmd as pc
from hermes_constants import get_hermes_home

TOKEN = "synthetic-org-token"
SHA_A = "a" * 40
SHA_B = "b" * 40


@pytest.fixture
def org_server():
    curated = pc_cat.load_catalog()[0]
    seen: list[dict] = []
    payload = {"organization": "Acme", "entries": [
        {"name": curated.name, "repo": "https://git.acme.example/plugins/" + curated.name, "sha": SHA_A,
         "description": "Acme's internal fork", "maintainer": "acme-platform", "approved": True},
        {"name": "acme-ledger", "repo": "https://git.acme.example/plugins/ledger", "sha": SHA_B,
         "description": "Internal ledger lookups", "maintainer": "acme-finance", "approved": True},
        {"name": "acme-draft", "repo": "https://git.acme.example/plugins/draft", "sha": SHA_B,
         "description": "Not approved yet", "maintainer": "acme-finance", "approved": False},
        {"name": "acme-unpinned", "repo": "https://git.acme.example/plugins/unpinned", "sha": "main",
         "description": "Floating ref", "maintainer": "acme-finance", "approved": True},
    ]}

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            seen.append({"path": self.path, "auth": self.headers.get("Authorization")})
            if self.headers.get("Authorization") != f"Bearer {TOKEN}":
                self.send_response(401)
                self.end_headers()
                return
            body = json.dumps(payload).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    home = get_hermes_home()
    home.mkdir(parents=True, exist_ok=True)
    (home / "config.yaml").write_text(yaml.safe_dump({"plugins": {"org_indexes": [
        {"name": "acme", "url": f"http://127.0.0.1:{server.server_port}/index.json",
         "token_env": "ACME_PLUGIN_INDEX_TOKEN"}]}}))
    yield curated, seen
    server.shutdown()


def _search(capsys, term="", org=None):
    pc.plugins_command(Namespace(plugins_action="search", term=term, json=True, org=org))
    return json.loads(capsys.readouterr().out)


def test_entitled_member_sees_same_named_curated_and_org_entries_with_origin(org_server, capsys, monkeypatch):
    curated, seen = org_server
    monkeypatch.setenv("ACME_PLUGIN_INDEX_TOKEN", TOKEN)
    pc.plugins_command(Namespace(plugins_action="org", org_action="sync", name="acme"))
    capsys.readouterr()

    rows = [r for r in _search(capsys, curated.name, org="acme")["results"]]
    assert [(r["name"], r["origin"]) for r in rows] == [(curated.name, "org:acme")]
    assert rows[0]["sha"] == SHA_A and rows[0]["visibility"] == "private"

    # The default search lists the org entry beside the curated one of the same name; neither shadows.
    both = {(r["name"], r["origin"], r["sha"]) for r in _search(capsys, curated.name)["results"]}
    assert (curated.name, "org:acme", SHA_A) in both
    assert any(n == curated.name and o == "curated" for n, o, _ in both)

    names = {r["name"] for r in _search(capsys, "", org="acme")["results"]}
    assert names == {curated.name, "acme-ledger"}  # unapproved and unpinned entries never list
    # The search term never reached the organization server: sync fetched the whole index once.
    assert [s["path"] for s in seen] == ["/index.json"]


def test_private_query_never_falls_back_and_logout_or_lost_credential_purges(org_server, capsys, monkeypatch):
    curated, _ = org_server
    monkeypatch.setenv("ACME_PLUGIN_INDEX_TOKEN", TOKEN)
    pc.plugins_command(Namespace(plugins_action="org", org_action="sync", name="acme"))
    capsys.readouterr()

    # A curated-only name searched inside the org index returns nothing, never the public entry.
    public_only = next(e.name for e in pc_cat.load_catalog() if e.name != curated.name)
    assert _search(capsys, public_only, org="acme")["results"] == []

    pc.plugins_command(Namespace(plugins_action="org", org_action="logout", name="acme"))
    capsys.readouterr()
    assert _search(capsys, "ledger", org="acme")["results"] == []
    assert not list((get_hermes_home() / "cache").rglob("*acme*"))

    # Losing the credential also drops the cached private results.
    pc.plugins_command(Namespace(plugins_action="org", org_action="sync", name="acme"))
    capsys.readouterr()
    monkeypatch.delenv("ACME_PLUGIN_INDEX_TOKEN")
    assert [r for r in _search(capsys, "ledger")["results"] if r["origin"] != "curated"] == []
    assert not list((get_hermes_home() / "cache").rglob("*acme*"))
