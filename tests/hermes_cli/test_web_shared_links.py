"""Shared-link inventory: bulk revoke survives one failing provider call, and stays per profile.

Real routes, real Session Share ledger files in two profile homes, and a stand-in ``gh`` on PATH
that logs each call and fails the gist ids listed in its ``offline`` file (a provider that cannot be
reached). Nothing leaves the machine.
"""

from __future__ import annotations

import json
import os
import stat
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
from starlette.testclient import TestClient

GIST_OK, GIST_DOWN, GIST_B = "a1" * 10, "b2" * 10, "c3" * 10

FAKE_GH = """#!/bin/sh
here=$(dirname "$0")
echo "$*" >> "$here/calls.log"
for id in $(cat "$here/offline" 2>/dev/null); do
  case "$*" in *"$id"*) echo "error connecting to api.github.com" >&2; exit 1;; esac
done
exit 0
"""


def _ledger(home: Path, *ids: str) -> Path:
    path = home / "plugin-data" / "hermes-share" / "ledger.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [
        {"gist_id": gid, "url": f"https://gist.github.com/{gid}", "sessions": ["s"], "files": ["a.md"],
         "created": f"2026-12-0{i + 1}T00:00:00Z", "status": "shared", "session_key": "k", "platform": "local"}
        for i, gid in enumerate(ids)
    ]
    path.write_text(json.dumps({"version": 1, "shares": rows}), encoding="utf-8")
    return path


@pytest.fixture
def homes(tmp_path, monkeypatch):
    root = tmp_path / "hermes_home"
    b = root / "profiles" / "b"
    b.mkdir(parents=True)
    for home in (root, b):
        (home / "config.yaml").write_text("model:\n  default: x\n", encoding="utf-8")
    bindir = tmp_path / "bin"
    bindir.mkdir()
    gh = bindir / "gh"
    gh.write_text(FAKE_GH, encoding="utf-8")
    gh.chmod(gh.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("PATH", f"{bindir}{os.pathsep}{os.environ.get('PATH', '')}")
    monkeypatch.setenv("HERMES_HOME", str(root))
    from agent import secret_scope
    from tui_gateway import launch_profile_policy as lpp

    monkeypatch.setattr(secret_scope, "_MULTIPLEX_ACTIVE", False)
    monkeypatch.setattr(lpp, "_snapshot", None)
    return root, b, bindir


@pytest.fixture
def client(homes):
    from hermes_cli.web_server import _SESSION_HEADER_NAME, _SESSION_TOKEN, app

    c = TestClient(app)
    c.headers[_SESSION_HEADER_NAME] = _SESSION_TOKEN
    return c


def _calls(bindir: Path) -> list[str]:
    log = bindir / "calls.log"
    return log.read_text().splitlines() if log.exists() else []


def _rows(path: Path) -> dict[str, dict]:
    return {r["gist_id"]: r for r in json.loads(path.read_text())["shares"]}


@pytest.mark.platforms("posix")
def test_bulk_revoke_with_one_provider_call_offline_is_partial_and_retryable(client, homes):
    root, _b, bindir = homes
    ledger = _ledger(root, GIST_OK, GIST_DOWN)
    (bindir / "offline").write_text(GIST_DOWN)
    items = [{"provider": "hermes-share", "remote_id": g} for g in (GIST_OK, GIST_DOWN)]

    resp = client.post("/api/shared-links/revoke", json={"items": items})
    assert resp.status_code == 200, resp.text
    body = resp.json()
    by_id = {r["remote_id"]: r for r in body["results"]}
    assert by_id[GIST_OK]["ok"] is True and by_id[GIST_DOWN]["ok"] is False
    assert "saved a copy" in body["recipient_copies_note"]
    rows = _rows(ledger)
    assert rows[GIST_OK]["status"] == "revoked" and rows[GIST_OK]["revoked"]
    assert rows[GIST_DOWN]["status"] == "shared"  # untouched, still revocable

    listed = {link["remote_id"]: link for link in client.get("/api/shared-links").json()["links"]}
    assert listed[GIST_DOWN]["status"] == "shared" and "github" in listed[GIST_DOWN]["last_error"].lower()
    assert listed[GIST_OK]["verified_status"] == "gone"

    (bindir / "offline").write_text("")  # provider back: the same request now succeeds
    retry = client.post("/api/shared-links/revoke", json={"items": items[1:]}).json()
    assert retry["results"][0]["ok"] is True
    assert _rows(ledger)[GIST_DOWN]["status"] == "revoked"
    after = {link["remote_id"]: link for link in client.get("/api/shared-links").json()["links"]}
    assert after[GIST_DOWN]["last_error"] is None

    # Forget is local only: the record goes, no provider call is made.
    before = len(_calls(bindir))
    forgot = client.post("/api/shared-links/forget", json={"items": items[:1]}).json()
    assert forgot["results"][0]["ok"] is True
    assert len(_calls(bindir)) == before and GIST_OK not in _rows(ledger)


@pytest.mark.platforms("posix")
def test_one_profile_cannot_see_or_revoke_anothers_links(client, homes):
    root, b, bindir = homes
    ledger_a = _ledger(root, GIST_OK)
    _ledger(b, GIST_B)

    seen_b = [link["remote_id"] for link in client.get("/api/shared-links?profile=b").json()["links"]]
    assert seen_b == [GIST_B]

    resp = client.post(
        "/api/shared-links/revoke?profile=b",
        json={"items": [{"provider": "hermes-share", "remote_id": GIST_OK}]},
    ).json()
    assert resp["results"][0]["ok"] is False
    assert _calls(bindir) == []  # never reached the provider
    assert _rows(ledger_a)[GIST_OK]["status"] == "shared"
    assert not (b / "shared_links.json").exists() or GIST_OK not in (b / "shared_links.json").read_text()
