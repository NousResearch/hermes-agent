"""Contract and integration tests for GET /api/hermes/update/check track metadata."""

from __future__ import annotations

import json
import subprocess
import threading
import urllib.request
from copy import deepcopy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urlsplit

import hermes_yaml as yaml
import pytest

pytestmark = pytest.mark.real_release_channels

_OFFICIAL_URL = "https://github.com/NousResearch/hermes-agent.git"


def _write_yaml(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")


def _install_config(repo: Path, channel: str) -> dict:
    from hermes_cli.update_channel import install_id

    return {"update": {"installs": {install_id(repo): {"path": str(repo), "channel": channel}}}}


def _rest_client(repo: Path, root: Path, worker: Path, monkeypatch):
    from fastapi import FastAPI
    from starlette.testclient import TestClient

    from hermes_cli import web_server_profiles
    from hermes_cli.web_routers import actions

    monkeypatch.setenv("HERMES_HOME", str(root))
    monkeypatch.setattr("hermes_cli.config.get_project_root", lambda: repo)
    monkeypatch.setattr(actions, "_server_path", lambda _name: repo)
    monkeypatch.setattr(actions, "_dashboard_local_update_managed_externally", lambda: False)
    monkeypatch.setattr(actions, "detect_install_method", lambda _root: "git")
    monkeypatch.setattr(actions, "get_version_info", lambda: SimpleNamespace(derived_version="0.23.6+1"))
    monkeypatch.setattr(
        web_server_profiles,
        "_resolve_profile_dir",
        lambda name: worker if name == "worker" else root,
    )
    app = FastAPI()
    app.include_router(actions.router)
    return TestClient(app)


@pytest.fixture
def checkout_env(tmp_path, monkeypatch):
    import hermes_constants
    from hermes_cli import github_api, source_check, source_releases

    fake_home = tmp_path / "userhome"
    root = fake_home / ".hermes"
    worker = root / "profiles" / "worker"
    worker.mkdir(parents=True)

    monkeypatch.setattr(Path, "home", lambda: fake_home)
    monkeypatch.setattr(hermes_constants, "_get_platform_default_hermes_home", lambda: root)
    monkeypatch.setattr(hermes_constants, "_default_hermes_root_memo", None)
    monkeypatch.setenv("HERMES_HOME", str(root))
    monkeypatch.delenv("HERMES_REVISION", raising=False)
    monkeypatch.delenv("HERMES_MANAGED", raising=False)

    repo = tmp_path / "hermes-agent"
    repo.mkdir()
    monkeypatch.setenv("GIT_ALLOW_PROTOCOL", "file")

    def git(*args: str, cwd: Path = repo) -> str:
        return subprocess.check_output(
            [
                "git", "-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid",
                "-c", "commit.gpgsign=false", *args,
            ],
            cwd=cwd, text=True,
        ).strip()

    git("init", "-b", "main")
    git("commit", "--allow-empty", "-m", "release v0.23.6")
    release_sha = git("rev-parse", "HEAD")
    git("tag", "v0.23.6")
    git("commit", "--allow-empty", "-m", "post-release main tip")
    main_tip = git("rev-parse", "HEAD")
    git("checkout", "-b", "feat/custom")
    git("commit", "--allow-empty", "-m", "custom branch tip")
    custom_tip = git("rev-parse", "HEAD")
    git("checkout", "main")

    bare_origin = tmp_path / "origin.git"
    subprocess.check_call(["git", "clone", "--bare", "--quiet", str(repo), str(bare_origin)])
    git("remote", "add", "origin", _OFFICIAL_URL)

    real_remote_git_run = source_check.remote_git_run

    def local_remote_git_run(args, **kwargs):
        rewritten = [str(bare_origin) if a == "origin" else a for a in args]
        return real_remote_git_run(rewritten, **kwargs)

    monkeypatch.setattr(source_check, "remote_git_run", local_remote_git_run)

    responses = {
        "/repos/NousResearch/hermes-agent/releases/latest": (
            200, {"tag_name": "v0.23.6", "draft": False, "prerelease": False},
        ),
        "/repos/NousResearch/hermes-agent/commits/v0.23.6": (200, {"sha": release_sha}),
        "/repos/NousResearch/hermes-agent/commits/main": (200, main_tip),
        "/repos/NousResearch/hermes-agent/commits/feat%2Fcustom": (200, custom_tip),
    }

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            code, body = responses.get(urlsplit(self.path).path, (404, {}))
            self.send_response(code)
            self.end_headers()
            self.wfile.write((body if isinstance(body, str) else json.dumps(body)).encode())

        def log_message(self, format: str, *args: object) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    monkeypatch.setattr(source_releases, "_PUBLIC_BASE", f"http://127.0.0.1:{server.server_port}")
    original = urllib.request.urlopen

    def local_open(request, *args, **kwargs):
        url = urlsplit(request.full_url)
        assert url.hostname in {"api.github.com", "hermes-assets.nousresearch.com", "raw.githubusercontent.com"}
        rewritten = urllib.request.Request(
            f"http://127.0.0.1:{server.server_port}{url.path}" + (f"?{url.query}" if url.query else ""),
            headers=dict(request.header_items()),
        )
        return original(rewritten, *args, **kwargs)

    monkeypatch.setattr(urllib.request, "urlopen", local_open)
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    monkeypatch.delenv("GH_TOKEN", raising=False)
    monkeypatch.setattr(github_api, "_gh_cli_token", lambda: None)

    try:
        yield SimpleNamespace(
            repo=repo,
            root=root,
            worker=worker,
            release_sha=release_sha,
            main_tip=main_tip,
            custom_tip=custom_tip,
            git=git,
        )
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def test_up_to_date_rest_check_exposes_root_track_across_channels_for_named_profile(checkout_env, monkeypatch):
    from hermes_cli import source_releases

    env = checkout_env
    client = _rest_client(env.repo, env.root, env.worker, monkeypatch)

    # 1. Implicit default stable (forward_only) when checkout is ahead of v0.23.6.
    resp = client.get("/api/hermes/update/check?profile=worker&force=true")
    assert resp.status_code == 200
    body = resp.json()
    assert body["behind"] == 0
    assert body["update_available"] is False
    assert body["channel"] == "stable"
    assert body["branch"] is None
    assert body["source_version"] == "0.23.6"
    assert body["ahead_of_release"] is True

    # 2. Explicit stable on root when checkout is at the exact release commit.
    env.git("checkout", "--detach", env.release_sha)
    _write_yaml(env.root / "config.yaml", _install_config(env.repo, "stable"))
    resp = client.get("/api/hermes/update/check?profile=worker&force=true")
    assert resp.status_code == 200
    body = resp.json()
    assert body["behind"] == 0
    assert body["update_available"] is False
    assert body["channel"] == "stable"
    assert body["branch"] is None
    assert body["source_version"] == "0.23.6"
    assert body["ahead_of_release"] is False

    # 3. Root configured to main (conflicting profile stable ignored), at origin/main tip.
    env.git("checkout", "main")
    _write_yaml(env.root / "config.yaml", _install_config(env.repo, "main"))
    _write_yaml(env.worker / "config.yaml", _install_config(env.repo, "stable"))
    resp = client.get("/api/hermes/update/check?profile=worker&force=true")
    assert resp.status_code == 200
    body = resp.json()
    assert body["behind"] == 0
    assert body["update_available"] is False
    assert body["channel"] is None
    assert body["branch"] == "main"
    assert body["source_version"] is None
    assert body["ahead_of_release"] is None

    # 4. Root configured to main on a custom branch at its remote tip.
    env.git("checkout", "feat/custom")
    resp = client.get("/api/hermes/update/check?profile=worker&force=true")
    assert resp.status_code == 200
    body = resp.json()
    assert body["behind"] == 0
    assert body["update_available"] is False
    assert body["channel"] is None
    assert body["branch"] == "feat/custom"
    assert body["source_version"] is None
    assert body["ahead_of_release"] is None

    # 5. Root configured to canary (pinned R2 release manifest), checkout at canary commit.
    env.git("checkout", "--detach", env.main_tip)
    _write_yaml(env.root / "config.yaml", _install_config(env.repo, "canary"))
    canary_record = {
        "schema": 1, "name": "canary", "repository": "NousResearch/hermes-agent",
        "policy": "preview", "state": "active", "identity": {}, "nextSequence": 2,
        "head": {"buildId": "canary-build", "sequence": 1},
    }
    canary_resolved = SimpleNamespace(
        requested=canary_record,
        terminal=canary_record,
        manifest={
            "schema": 1,
            "request": {
                "buildId": "canary-build",
                "channel": "canary",
                "sequence": 1,
                "repository": "NousResearch/hermes-agent",
                "commit": env.main_tip,
                "sourceVersion": "0.24.0",
                "version": "0.24.0+canary.20261204T000000Z",
                "identity": {},
                "bundleEnv": {},
                "publicBase": "https://hermes-assets.nousresearch.com",
            },
            "packages": [],
        },
    )
    monkeypatch.setattr(source_releases, "_resolve_channel", lambda name, repository: deepcopy(canary_resolved))
    resp = client.get("/api/hermes/update/check?profile=worker&force=true")
    assert resp.status_code == 200
    body = resp.json()
    assert body["behind"] == 0
    assert body["update_available"] is False
    assert body["channel"] == "canary"
    assert body["branch"] is None
    assert body["source_version"] == "0.24.0"
    assert body["ahead_of_release"] is False


def test_default_stable_pin_without_proof_is_not_reported_ahead(checkout_env, monkeypatch, tmp_path):
    """Forward-only keeps HEAD when it cannot prove HEAD contains the release; that pin is not proof."""
    from hermes_cli import source_check

    env = checkout_env
    shallow = tmp_path / "shallow-checkout"
    subprocess.check_call(["git", "clone", "--quiet", "--depth", "1", "--branch", "main",
                           env.repo.as_uri(), str(shallow)])
    env.git("remote", "set-url", "origin", _OFFICIAL_URL, cwd=shallow)
    client = _rest_client(shallow, env.root, env.worker, monkeypatch)

    # The release commit is outside this clone and the fixture's GitHub answers 404 for compare.
    body = client.get("/api/hermes/update/check?profile=worker&force=true").json()
    assert (body["behind"], body["update_available"], body["channel"], body["source_version"]) == (
        0, False, "stable", "0.23.6")
    assert body["ahead_of_release"] is None

    # What the previous checker cached for this same HEAD called the pin ahead; a plain check
    # (the 24 h cache path About uses) must not serve it.
    from hermes_cli.update_channel import install_id

    (cache_file,) = env.root.rglob(f"source-checks/{install_id(shallow)}.json")
    cached = json.loads(cache_file.read_text(encoding="utf-8"))
    cached["identity"]["channelProtocol"] = 3
    cached["status"]["aheadOfRelease"] = True
    cache_file.write_text(json.dumps(cached), encoding="utf-8")
    assert client.get("/api/hermes/update/check?profile=worker").json()["ahead_of_release"] is None

    monkeypatch.setattr(source_check, "_github_compare", lambda *a, **k: {"status": "ahead"})
    body = client.get("/api/hermes/update/check?profile=worker&force=true").json()
    assert (body["behind"], body["update_available"]) == (0, False)
    assert body["ahead_of_release"] is True


def test_held_and_behind_rest_checks_include_track_metadata(checkout_env, monkeypatch):
    env = checkout_env
    client = _rest_client(env.repo, env.root, env.worker, monkeypatch)

    monkeypatch.setattr("hermes_cli.source_check.check_for_updates", lambda **kw: {
        "behind": 0,
        "held": "downgrade",
        "channel": "stable",
        "sourceVersion": "0.22.2",
        "aheadOfRelease": False,
        "commits": [],
    })
    held_resp = client.get("/api/hermes/update/check?profile=worker&force=true")
    assert held_resp.status_code == 200
    held_body = held_resp.json()
    assert held_body["behind"] == 0
    assert held_body["held"] == "downgrade"
    assert held_body["channel"] == "stable"
    assert held_body["branch"] is None
    assert held_body["source_version"] == "0.22.2"
    assert held_body["ahead_of_release"] is False

    monkeypatch.setattr("hermes_cli.source_check.check_for_updates", lambda **kw: {
        "behind": -1,
        "channel": "stable",
        "sourceVersion": "0.24.0",
        "aheadOfRelease": False,
        "commits": [],
    })
    behind_resp = client.get("/api/hermes/update/check?profile=worker&force=true")
    assert behind_resp.status_code == 200
    behind_body = behind_resp.json()
    assert behind_body["update_available"] is True
    assert behind_body["channel"] == "stable"
    assert behind_body["branch"] is None
    assert behind_body["source_version"] == "0.24.0"
    assert behind_body["ahead_of_release"] is False


def test_uncomparable_rest_check_keeps_the_checker_reason(checkout_env, monkeypatch):
    env = checkout_env
    client = _rest_client(env.repo, env.root, env.worker, monkeypatch)
    reason = "Branch 'feat/local' has never been pushed; keeping it instead of switching to main."

    monkeypatch.setattr("hermes_cli.source_check.check_for_updates", lambda **kw: {
        "behind": None, "error": "branch-local-only", "localOnly": True, "message": reason,
    })
    body = client.get("/api/hermes/update/check?profile=worker&force=true").json()
    assert (body["behind"], body["message"]) == (None, reason)

    def raise_outage(**kw):
        raise OSError("network down")

    monkeypatch.setattr("hermes_cli.source_check.check_for_updates", raise_outage)
    body = client.get("/api/hermes/update/check?profile=worker&force=true").json()
    assert (body["behind"], body["message"]) == (None, "Couldn't reach the update source — try again later.")
