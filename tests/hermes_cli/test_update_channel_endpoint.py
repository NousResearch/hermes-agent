"""Contract and integration tests for POST /api/hermes/update/channel and channel_selectable (HADESK-648)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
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
    monkeypatch.setattr(actions, "get_version_info", lambda: SimpleNamespace(derived_version="0.24.0"))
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
    git("commit", "--allow-empty", "-m", "canary commit")
    canary_sha = git("rev-parse", "HEAD")
    git("commit", "--allow-empty", "-m", "main tip")
    main_tip = git("rev-parse", "HEAD")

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
                "commit": canary_sha,
                "sourceVersion": "0.24.0",
                "version": "0.24.0+canary.20261210T022429Z",
                "identity": {},
                "bundleEnv": {},
                "publicBase": "https://hermes-assets.nousresearch.com",
            },
            "packages": [],
        },
    )
    monkeypatch.setattr(source_releases, "_resolve_channel", lambda name, repository: deepcopy(canary_resolved))

    try:
        yield SimpleNamespace(
            repo=repo,
            root=root,
            worker=worker,
            release_sha=release_sha,
            canary_sha=canary_sha,
            main_tip=main_tip,
            git=git,
        )
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def test_post_update_channel_persists_to_root_config_and_returns_forced_check(checkout_env, monkeypatch):
    from hermes_cli.update_channel import install_id

    env = checkout_env
    client = _rest_client(env.repo, env.root, env.worker, monkeypatch)
    iid = install_id(env.repo)

    # Initial check reports channel_selectable=True for an unsealed git checkout.
    initial = client.get("/api/hermes/update/check?profile=worker&force=true")
    assert initial.status_code == 200
    assert initial.json()["channel_selectable"] is True

    # Switch to canary via a named profile: must persist in ROOT config.yaml, never worker's.
    r_canary = client.post("/api/hermes/update/channel?profile=worker", json={"channel": "canary"})
    assert r_canary.status_code == 200
    body_canary = r_canary.json()
    assert body_canary["channel"] == "canary"
    assert body_canary["channel_selectable"] is True
    assert body_canary["source_version"] == "0.24.0"

    root_cfg = yaml.safe_load((env.root / "config.yaml").read_text(encoding="utf-8"))
    assert root_cfg["update"]["installs"][iid]["channel"] == "canary"
    assert not (env.worker / "config.yaml").exists()

    # Switch to main: clears pinned release channel and follows main branch.
    r_main = client.post("/api/hermes/update/channel?profile=worker", json={"channel": "main"})
    assert r_main.status_code == 200
    body_main = r_main.json()
    assert body_main["channel"] is None
    assert body_main["branch"] == "main"
    assert body_main["channel_selectable"] is True
    assert body_main["behind"] == 0

    root_cfg = yaml.safe_load((env.root / "config.yaml").read_text(encoding="utf-8"))
    assert root_cfg["update"]["installs"][iid]["channel"] == "main"

    # Switch to stable: records explicit stable channel.
    r_stable = client.post("/api/hermes/update/channel?profile=worker", json={"channel": "stable"})
    assert r_stable.status_code == 200
    body_stable = r_stable.json()
    assert body_stable["channel"] == "stable"
    assert body_stable["source_version"] == "0.23.6"
    assert body_stable["channel_selectable"] is True

    root_cfg = yaml.safe_load((env.root / "config.yaml").read_text(encoding="utf-8"))
    assert root_cfg["update"]["installs"][iid]["channel"] == "stable"


def test_update_channel_endpoint_validation_and_fail_closed_guards(checkout_env, monkeypatch):
    from hermes_cli.web_routers import actions

    env = checkout_env
    client = _rest_client(env.repo, env.root, env.worker, monkeypatch)

    # Invalid channel names return 400.
    for bad in ({}, {"channel": ""}, {"channel": "beta"}, {"channel": "pm-preview"}, {"channel": 123}):
        resp = client.post("/api/hermes/update/channel", json=bad)
        assert resp.status_code == 400, f"expected 400 for {bad!r}, got {resp.status_code}"

    # Running hermes-update process blocks channel switches with 409 without mutating config.
    monkeypatch.setitem(actions._ACTION_PROCS, "hermes-update", SimpleNamespace(poll=lambda: None))
    resp = client.post("/api/hermes/update/channel", json={"channel": "canary"})
    assert resp.status_code == 409
    assert not (env.root / "config.yaml").exists()
    monkeypatch.delitem(actions._ACTION_PROCS, "hermes-update", raising=False)

    # Non-git install methods report channel_selectable=False and refuse switches with 409.
    for method in ("docker", "apt", "nix"):
        monkeypatch.setattr(actions, "detect_install_method", lambda _root, m=method: m)
        check_resp = client.get("/api/hermes/update/check?force=true")
        assert check_resp.status_code == 200
        assert check_resp.json()["channel_selectable"] is False
        post_resp = client.post("/api/hermes/update/channel", json={"channel": "canary"})
        assert post_resp.status_code == 409
    monkeypatch.setattr(actions, "detect_install_method", lambda _root: "git")

    # Externally managed runtimes report channel_selectable=False and refuse with 409.
    monkeypatch.setattr(actions, "_dashboard_local_update_managed_externally", lambda: True)
    assert client.get("/api/hermes/update/check?force=true").json()["channel_selectable"] is False
    assert client.post("/api/hermes/update/channel", json={"channel": "canary"}).status_code == 409
    monkeypatch.setattr(actions, "_dashboard_local_update_managed_externally", lambda: False)

    # Commit builds report channel_selectable=False and refuse with 409.
    monkeypatch.setattr(actions, "is_commit_build", lambda _root: True)
    assert client.get("/api/hermes/update/check?force=true").json()["channel_selectable"] is False
    assert client.post("/api/hermes/update/channel", json={"channel": "canary"}).status_code == 409
    monkeypatch.setattr(actions, "is_commit_build", lambda _root: False)

    # Managed runtime (HERMES_MANAGED=1) reports channel_selectable=False and refuses with 409.
    monkeypatch.setenv("HERMES_MANAGED", "1")
    assert client.get("/api/hermes/update/check?force=true").json()["channel_selectable"] is False
    assert client.post("/api/hermes/update/channel", json={"channel": "canary"}).status_code == 409
    monkeypatch.delenv("HERMES_MANAGED", raising=False)

    # Managed config pin on `update` locks channel selection (channel_selectable=False, POST -> 403).
    monkeypatch.setattr("hermes_cli.managed_scope.managed_config_keys", lambda: frozenset({"update"}))
    assert client.get("/api/hermes/update/check?force=true").json()["channel_selectable"] is False
    assert client.post("/api/hermes/update/channel", json={"channel": "canary"}).status_code == 403
    monkeypatch.setattr("hermes_cli.managed_scope.managed_config_keys", lambda: frozenset())

    # Packaged desktop install stamp refuses channel mutation with 409 and reports not selectable.
    stamp = env.repo / "install-stamp.json"
    stamp.write_text(json.dumps({"channel": "canary", "updateMechanism": "electron-updater"}), encoding="utf-8")
    assert client.get("/api/hermes/update/check?force=true").json()["channel_selectable"] is False
    assert client.post("/api/hermes/update/channel", json={"channel": "stable"}).status_code == 409
    stamp.unlink()


def test_external_update_lock_blocks_channel_switch_with_409(checkout_env, monkeypatch):
    from hermes_cli import update_channel, update_lock

    env = checkout_env
    client = _rest_client(env.repo, env.root, env.worker, monkeypatch)

    # A separate process (e.g. CLI `hermes update`) holds UpdateLock for this checkout.
    # Run it in a real child process because UpdateLock is re-entrant within the same PID.
    holder = subprocess.Popen(
        [
            sys.executable,
            "-c",
            (
                "import sys; from pathlib import Path; "
                "from hermes_cli.update_lock import UpdateLock; "
                "lock = UpdateLock(install_root=Path(sys.argv[1])); "
                "assert lock.acquire(), f'failed to acquire: {lock.holder}'; "
                "print('LOCKED', flush=True); "
                "sys.stdin.readline(); "
                "lock.release()"
            ),
            str(env.repo),
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env={**os.environ, "HERMES_HOME": str(env.root)},
    )
    try:
        assert holder.stdout is not None and holder.stdin is not None
        assert holder.stdout.readline().strip() == "LOCKED", holder.stderr.read() if holder.stderr else ""
        blocked = client.post("/api/hermes/update/channel?profile=worker", json={"channel": "canary"})
        assert blocked.status_code == 409
        assert not (env.root / "config.yaml").exists()
        holder.stdin.write("release\n")
        holder.stdin.flush()
        assert holder.wait(timeout=10) == 0
    finally:
        if holder.poll() is None:
            holder.kill()
            holder.wait(timeout=5)

    # While saving, POST /api/hermes/update/channel must HOLD UpdateLock across set_install_channel
    # (preventing a concurrent CLI updater from starting mid-write) and release it before the check.
    real_set = update_channel.set_install_channel
    lock_held_during_write: list[bool] = []
    lock_held_during_check: list[bool] = []

    def spy_set(channel: str, project_root=None):
        lock_held_during_write.append(
            update_lock.holds_checkout_lock(env.repo) and update_lock.update_marker_path().exists()
        )
        return real_set(channel, project_root)

    from hermes_cli import source_check

    real_check = source_check.check_for_updates

    def spy_check(**kw):
        lock_held_during_check.append(update_lock.update_in_progress(env.repo))
        return real_check(**kw)

    monkeypatch.setattr(update_channel, "set_install_channel", spy_set)
    monkeypatch.setattr(source_check, "check_for_updates", spy_check)

    ok = client.post("/api/hermes/update/channel?profile=worker", json={"channel": "canary"})
    assert ok.status_code == 200
    assert ok.json()["channel"] == "canary"
    assert lock_held_during_write == [True]
    assert lock_held_during_check == [False]


def test_unreachable_check_preserves_channel_and_selectable_so_user_can_switch_away(checkout_env, monkeypatch):
    env = checkout_env
    client = _rest_client(env.repo, env.root, env.worker, monkeypatch)

    monkeypatch.setattr("hermes_cli.source_check.check_for_updates", lambda **kw: {
        "behind": None,
        "channel": "canary",
        "branch": None,
        "error": "release-unavailable",
        "commits": [],
    })
    resp = client.get("/api/hermes/update/check?force=true")
    assert resp.status_code == 200
    body = resp.json()
    assert body["behind"] is None
    assert body["channel"] == "canary"
    assert body["branch"] is None
    assert body["channel_selectable"] is True
