"""Root-owned per-install update channels across profiles, REST, CLI, banner, doctor, metrics, and clones."""

from __future__ import annotations

import json
import subprocess
import threading
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urlsplit

import hermes_yaml as yaml
import pytest

pytestmark = pytest.mark.real_release_channels

_OFFICIAL_URL = "https://github.com/NousResearch/hermes-agent.git"
_STABLE_CHANNEL = "/releases/channels/stable.json"
_MAIN_CHANNEL = "/releases/channels/main.json"


def _source_main_record() -> dict:
    return {
        "schema": 1, "name": "main", "repository": "NousResearch/hermes-agent",
        "policy": "source-branch", "state": "active", "revision": 1, "nextSequence": 1,
        "identity": None, "head": None, "delivery": {"kind": "source-branch", "branch": "main"},
    }


def _stable_release_record(commit: str, version: str = "0.23.6") -> dict:
    return {
        "schema": 1, "name": "stable", "repository": "NousResearch/hermes-agent",
        "policy": "release", "state": "active", "revision": 1, "nextSequence": 1,
        "identity": {"version": version, "tag": f"v{version}", "commit": commit, "buildId": "a" * 32},
        "head": {"version": version, "tag": f"v{version}", "commit": commit, "buildId": "a" * 32},
        "delivery": {"kind": "release", "tag": f"v{version}"},
    }


def _write_yaml(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")


@pytest.fixture
def isolated_profile_env(tmp_path, monkeypatch):
    """Isolated <tmp>/.hermes root + profiles/worker, never resolving to the real ~/.hermes."""
    import hermes_constants

    fake_user_home = tmp_path / "userhome"
    root = fake_user_home / ".hermes"
    worker = root / "profiles" / "worker"
    worker.mkdir(parents=True)

    monkeypatch.setattr(Path, "home", lambda: fake_user_home)
    monkeypatch.setattr(hermes_constants, "_get_platform_default_hermes_home", lambda: root)
    monkeypatch.setattr(hermes_constants, "_default_hermes_root_memo", None)
    monkeypatch.setenv("HERMES_HOME", str(worker))
    monkeypatch.delenv("HERMES_REVISION", raising=False)
    monkeypatch.delenv("HERMES_MANAGED", raising=False)

    assert hermes_constants.get_default_hermes_root(home=worker) == root
    return SimpleNamespace(user_home=fake_user_home, root=root, worker=worker)


@pytest.fixture
def official_checkout(tmp_path, isolated_profile_env, monkeypatch):
    """Real official-origin git repo at commit 2 (ahead of v0.23.6 at commit 1, 1 behind origin/main at commit 3)."""
    from hermes_cli import github_api, source_releases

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
    git("commit", "--allow-empty", "-m", "local post-release commit")
    installed_sha = git("rev-parse", "HEAD")
    git("commit", "--allow-empty", "-m", "upstream main commit")
    upstream_sha = git("rev-parse", "HEAD")
    bare_origin = tmp_path / "origin.git"
    subprocess.check_call(["git", "clone", "--bare", "--quiet", str(repo), str(bare_origin)])
    git("reset", "--hard", installed_sha)
    git("remote", "add", "origin", _OFFICIAL_URL)

    from hermes_cli import source_check

    real_remote_git_run = source_check.remote_git_run

    def local_remote_git_run(args, **kwargs):
        rewritten = [str(bare_origin) if a == "origin" else a for a in args]
        return real_remote_git_run(rewritten, **kwargs)

    monkeypatch.setattr(source_check, "remote_git_run", local_remote_git_run)

    responses = {
        _STABLE_CHANNEL: (200, _stable_release_record(release_sha, "0.23.6")),
        _MAIN_CHANNEL: (200, _source_main_record()),
        "/repos/NousResearch/hermes-agent/releases/latest": (
            200, {"tag_name": "v0.23.6", "draft": False, "prerelease": False},
        ),
        "/repos/NousResearch/hermes-agent/commits/v0.23.6": (
            200, {"sha": release_sha},
        ),
        "/repos/NousResearch/hermes-agent/commits/main": (200, upstream_sha),
        f"/repos/NousResearch/hermes-agent/compare/{installed_sha}...{upstream_sha}": (
            200,
            {
                "ahead_by": 1,
                "commits": [
                    {
                        "sha": upstream_sha,
                        "commit": {
                            "message": "upstream main commit",
                            "author": {"name": "Maintainer"},
                            "committer": {"date": "2026-12-03T12:00:00+00:00"},
                        },
                    }
                ],
            },
        ),
    }

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            code, body = responses.get(urlsplit(self.path).path, (404, {}))
            self.send_response(code)
            self.end_headers()
            self.wfile.write((body if isinstance(body, str) else json.dumps(body)).encode())

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    monkeypatch.setattr(source_releases, "_PUBLIC_BASE", f"http://127.0.0.1:{server.server_port}")
    original = urllib.request.urlopen

    def local(request, *args, **kwargs):
        url = urlsplit(request.full_url)
        assert url.hostname in {"api.github.com", "hermes-assets.nousresearch.com", "raw.githubusercontent.com"}
        rewritten = urllib.request.Request(
            f"http://127.0.0.1:{server.server_port}{url.path}" + (f"?{url.query}" if url.query else ""),
            headers=dict(request.header_items()),
        )
        return original(rewritten, *args, **kwargs)

    monkeypatch.setattr(urllib.request, "urlopen", local)
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    monkeypatch.delenv("GH_TOKEN", raising=False)
    monkeypatch.setattr(github_api, "_gh_cli_token", lambda: None)

    try:
        yield SimpleNamespace(
            repo=repo,
            root=isolated_profile_env.root,
            worker=isolated_profile_env.worker,
            release_sha=release_sha,
            installed_sha=installed_sha,
            upstream_sha=upstream_sha,
            git=git,
        )
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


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
    monkeypatch.setattr(actions, "_server_path", lambda name: repo)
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


# ---- Red-on-base regression tests ----


def test_named_profile_source_check_and_rest_invalidate_poisoned_stable_cache(official_checkout, monkeypatch):
    from hermes_cli.source_check import check_for_updates
    from hermes_cli.update_channel import install_id

    env = official_checkout
    sha16 = install_id(env.repo)
    cache_file = env.worker / "source-checks" / f"{sha16}.json"

    # Seed the exact live poisoned cache: unconfigured root + absent profile record -> implicit stable (forwardOnly=True).
    seeded = check_for_updates(install_root=env.repo, home=env.worker)
    assert seeded["behind"] == 0
    assert seeded["updateAvailable"] is False
    assert seeded["channel"] == "stable"
    poisoned_bytes = cache_file.read_bytes()
    poisoned_json = json.loads(poisoned_bytes)
    assert poisoned_json["identity"]["channel"] == "stable"
    assert poisoned_json["identity"]["forwardOnly"] is True

    # Configure main on the root only (worker has no update.installs record).
    _write_yaml(env.root / "config.yaml", _install_config(env.repo, "main"))

    # Leg 1: non-forced Python source_check must invalidate the poisoned cache and follow root main.
    status = check_for_updates(install_root=env.repo, home=env.worker)
    assert status["behind"] == 1
    assert status["updateAvailable"] is True
    assert status["branch"] == "main"
    assert "channel" not in status
    refreshed = json.loads(cache_file.read_text(encoding="utf-8"))
    assert refreshed["identity"]["channel"] == "main"
    assert refreshed["identity"]["forwardOnly"] is False

    # Leg 2: re-seed the poisoned cache so REST GET independently proves cache invalidation under _config_profile_scope.
    cache_file.write_bytes(poisoned_bytes)
    client = _rest_client(env.repo, env.root, env.worker, monkeypatch)
    resp = client.get("/api/hermes/update/check?profile=worker")
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["behind"] == 1
    assert body["update_available"] is True
    assert body["branch"] == "main"
    refreshed_rest = json.loads(cache_file.read_text(encoding="utf-8"))
    assert refreshed_rest["identity"]["channel"] == "main"
    assert refreshed_rest["identity"]["forwardOnly"] is False


def test_root_channel_beats_conflicting_profile_record_across_check_and_cli(official_checkout, monkeypatch):
    from hermes_cli import update_cmd, update_cmd_check
    from hermes_cli.source_check import check_for_updates

    env = official_checkout
    _write_yaml(env.root / "config.yaml", _install_config(env.repo, "main"))
    _write_yaml(env.worker / "config.yaml", _install_config(env.repo, "stable"))

    status = check_for_updates(install_root=env.repo, home=env.worker, force=True)
    assert status["behind"] == 1
    assert status["updateAvailable"] is True
    assert status["branch"] == "main"

    monkeypatch.setattr(update_cmd._m(), "PROJECT_ROOT", env.repo)
    assert update_cmd._source_update_channel(SimpleNamespace(branch=None, channel=None)) == "main"
    assert update_cmd_check.channel_compare_branch("main", ["git"], env.repo) == "main"

    request = {"home": str(env.worker), "source": str(env.repo), "branch": "main"}
    target_ref, release_sha, target_is_head, _repo = update_cmd_check.select_apply_target(
        SimpleNamespace(branch=None, channel=None), "main", request, git_cmd=["git"], stop=lambda: None,
    )
    assert target_ref == "origin/main"
    assert release_sha is None
    assert target_is_head is False

    # Distinct precedence check: unconfigured root rides implicit forward-only stable even when profile pins stable.
    (env.root / "config.yaml").unlink()
    unconfigured_req = {"home": str(env.worker), "source": str(env.repo), "branch": "main"}
    target_ref2, release_sha2, target_is_head2, _repo2 = update_cmd_check.select_apply_target(
        SimpleNamespace(branch=None, channel=None), "main", unconfigured_req, git_cmd=["git"], stop=lambda: None,
    )
    assert target_is_head2 is True
    assert target_ref2 == env.installed_sha
    assert release_sha2 == env.installed_sha


def test_set_install_channel_and_adopt_retired_channel_write_only_root_config(official_checkout, monkeypatch):
    from hermes_cli import update_channel
    from hermes_cli.update_channel import adopt_retired_channel, install_id, set_install_channel
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override

    env = official_checkout
    other_repo = env.repo.parent / "other-checkout"
    other_repo.mkdir()
    other_key = install_id(other_repo)
    root_cfg = env.root / "config.yaml"
    worker_cfg = env.worker / "config.yaml"

    _write_yaml(root_cfg, {"update": {"installs": {other_key: {"path": str(other_repo), "channel": "stable"}}}})
    worker_cfg.write_text("# preserve worker\nmodel:\n  default: test-model\n", encoding="utf-8")
    worker_before = worker_cfg.read_bytes()

    assert update_channel.channel_config_path(env.worker) == root_cfg

    # 1. Under HERMES_HOME=<worker>
    key = set_install_channel("main", env.repo)
    assert key == install_id(env.repo)
    written = yaml.safe_load(root_cfg.read_text(encoding="utf-8"))
    assert written["update"]["installs"][key]["channel"] == "main"
    assert written["update"]["installs"][other_key]["channel"] == "stable"
    assert worker_cfg.read_bytes() == worker_before

    # 2. Under ContextVar override (multiplex / REST scope with HERMES_HOME=root)
    monkeypatch.setenv("HERMES_HOME", str(env.root))
    token = set_hermes_home_override(str(env.worker))
    try:
        assert update_channel.channel_config_path() == root_cfg
        set_install_channel("canary", env.repo)
    finally:
        reset_hermes_home_override(token)
    written2 = yaml.safe_load(root_cfg.read_text(encoding="utf-8"))
    assert written2["update"]["installs"][key]["channel"] == "canary"
    assert written2["update"]["installs"][other_key]["channel"] == "stable"
    assert worker_cfg.read_bytes() == worker_before

    # 3. adopt_retired_channel with request["home"] == worker writes root, not worker
    adopted = adopt_retired_channel({
        "source": str(env.repo),
        "home": str(env.worker),
        "channel_retirement": {
            "original": {"path": str(env.repo), "channel": "canary"},
            "destination": "stable",
        },
    })
    assert adopted is True
    written3 = yaml.safe_load(root_cfg.read_text(encoding="utf-8"))
    assert written3["update"]["installs"][key]["channel"] == "stable"
    assert worker_cfg.read_bytes() == worker_before


def test_symlinked_profile_dir_resolves_parent_root_channel(official_checkout, tmp_path):
    from hermes_cli.source_check import check_for_updates

    env = official_checkout
    external = tmp_path / "external_profile_target"
    external.mkdir()
    sym_profile = env.root / "profiles" / "symworker"
    sym_profile.symlink_to(external)

    _write_yaml(env.root / "config.yaml", _install_config(env.repo, "main"))
    status = check_for_updates(install_root=env.repo, home=sym_profile, force=True)
    assert status["behind"] == 1
    assert status["updateAvailable"] is True
    assert status["branch"] == "main"


def test_malformed_root_config_fails_closed_and_banner_omits_false_channel(official_checkout, monkeypatch, capsys):
    from hermes_cli import banner, update_cmd
    from hermes_cli.doctor_config import _check_channel_record_hygiene
    from hermes_cli.observability import shared_metrics_install
    from hermes_cli.source_check import check_for_updates

    env = official_checkout
    (env.root / "config.yaml").write_text("update: [broken\n", encoding="utf-8")
    _write_yaml(env.worker / "config.yaml", _install_config(env.repo, "main"))

    monkeypatch.setattr("hermes_cli.config.get_project_root", lambda: env.repo)
    monkeypatch.setattr(update_cmd._m(), "PROJECT_ROOT", env.repo)
    monkeypatch.setattr(shared_metrics_install, "_project_root", lambda: env.repo)

    with pytest.raises(RuntimeError, match="formatting error"):
        check_for_updates(install_root=env.repo, home=env.worker, force=True)
    with pytest.raises(RuntimeError, match="formatting error"):
        update_cmd._source_update_channel(SimpleNamespace(branch=None, channel=None))

    # Banner must return plain base version without fabricating "· stable" or "· main".
    label = banner.format_banner_version_label()
    assert label.startswith("Hermes Agent v")
    assert "· stable" not in label
    assert "· main" not in label

    # Shared metrics degrades cleanly to "unknown" rather than crashing or reading profile copy.
    assert shared_metrics_install.install_v4_snapshot_fields({})["release_channel"] == "unknown"

    # Doctor degrades to a warning instead of crashing.
    _check_channel_record_hygiene()
    out = capsys.readouterr().out
    assert "Channel-record hygiene unreadable" in out


def test_root_config_outage_only_drops_the_channel_from_display_reads(official_checkout, monkeypatch, capsys):
    """Remote Config can serve a named profile while the root has no login. The outage is a
    SystemExit, so the banner, metrics and doctor root reads must catch it by name."""
    from hermes_cli import banner, update_channel
    from hermes_cli.config_backend import ConfigBackendUnavailable
    from hermes_cli.doctor_config import _check_channel_record_hygiene
    from hermes_cli.observability import shared_metrics_install

    env = official_checkout

    def outage(home=None):
        raise ConfigBackendUnavailable("Remote Config: no Nous access token for the root (auth.json)")

    monkeypatch.setattr(update_channel, "read_channel_config", outage)
    monkeypatch.setattr("hermes_cli.config.get_project_root", lambda: env.repo)
    monkeypatch.setattr(shared_metrics_install, "_project_root", lambda: env.repo)

    label = banner.format_banner_version_label()
    assert label.startswith("Hermes Agent v") and "·" not in label
    assert shared_metrics_install.install_v4_snapshot_fields({})["release_channel"] == "unknown"
    _check_channel_record_hygiene()
    assert "Channel-record hygiene unreadable" in capsys.readouterr().out


def test_banner_reads_no_channel_while_user_config_is_ignored(official_checkout, monkeypatch):
    """--ignore-user-config / --safe-mode read no config.yaml, and refuse `hermes update`, so the
    banner names no track rather than reading the root or guessing the default."""
    from hermes_cli import banner, update_channel

    env = official_checkout
    reads = []
    monkeypatch.setenv("HERMES_IGNORE_USER_CONFIG", "1")
    monkeypatch.setattr(update_channel, "read_channel_config",
                        lambda home=None: reads.append(home) or _install_config(env.repo, "main"))
    monkeypatch.setattr("hermes_cli.config.get_project_root", lambda: env.repo)

    label = banner.format_banner_version_label()
    assert "·" not in label and reads == []


def test_root_config_outage_leaves_update_status_reports_unknown(official_checkout, monkeypatch, capsys):
    """`hermes --version` / `/version` and the REST check report no status on a root outage:
    the version lines still print, and REST answers its normal `behind: null` payload."""
    from hermes_cli import _startup_fast, update_channel
    from hermes_cli.config_backend import ConfigBackendUnavailable

    env = official_checkout

    def outage(home=None):
        raise ConfigBackendUnavailable("Remote Config: no Nous access token for the root (auth.json)")

    client = _rest_client(env.repo, env.root, env.worker, monkeypatch)
    monkeypatch.setattr(update_channel, "read_channel_config", outage)
    monkeypatch.setenv("HERMES_HOME", str(env.worker))

    _startup_fast.print_fast_version_info(check_updates=True)
    out = capsys.readouterr().out
    assert "Python:" in out and "Up to date" not in out

    response = client.get("/api/hermes/update/check", params={"profile": "worker", "force": "true"})
    assert response.status_code == 200
    assert response.json()["behind"] is None


def test_metrics_never_fetch_another_profiles_remote_root_config(official_checkout, monkeypatch):
    """Without config files the root's config is a network fetch, and the snapshot runs under the
    metrics session lock: a named profile reports `unknown`; the root reads its own loaded config."""
    from hermes_cli import config_backend, update_channel
    from hermes_cli.observability import shared_metrics_install

    env = official_checkout
    reads = []
    monkeypatch.setattr(config_backend, "supports_file_tooling", lambda: False)
    monkeypatch.setattr(update_channel, "read_channel_config",
                        lambda home=None: reads.append(home) or _install_config(env.repo, "stable"))
    monkeypatch.setattr(shared_metrics_install, "_project_root", lambda: env.repo)

    assert shared_metrics_install.install_v4_snapshot_fields({})["release_channel"] == "unknown"
    assert reads == []

    monkeypatch.setenv("HERMES_HOME", str(env.root))
    assert shared_metrics_install.install_v4_snapshot_fields({})["release_channel"] == "stable"
    assert reads == [None]

    # A stamped bundle's channel comes from its install stamp, which needs no config read.
    monkeypatch.setenv("HERMES_HOME", str(env.worker))
    monkeypatch.setattr(update_channel, "_read_stamp", lambda root: {"payload": "bundled", "tag": "v0.23.6"})
    assert shared_metrics_install.install_v4_snapshot_fields({})["release_channel"] == "stable"
    assert reads == [None]


def test_banner_and_shared_metrics_read_root_channel_from_named_profile(official_checkout, monkeypatch):
    from hermes_cli import banner
    from hermes_cli.observability import shared_metrics_install

    env = official_checkout
    _write_yaml(env.root / "config.yaml", _install_config(env.repo, "main"))
    _write_yaml(env.worker / "config.yaml", _install_config(env.repo, "stable"))

    monkeypatch.setattr("hermes_cli.config.get_project_root", lambda: env.repo)
    monkeypatch.setattr(banner, "get_git_banner_state",
                        lambda: {"upstream": "abc1234", "local": "abc1234", "ahead": 0})
    monkeypatch.setattr(shared_metrics_install, "_project_root", lambda: env.repo)
    monkeypatch.setattr(
        shared_metrics_install, "_version_info",
        lambda: SimpleNamespace(branch="main", commit=env.installed_sha, commit_date=1700000000),
    )

    # Root says main, the ignored worker record says stable: the banner shows main's upstream
    # label, which neither the profile record nor an omitted label would produce.
    label = banner.format_banner_version_label()
    assert label.endswith("· upstream abc1234")

    # Snapshot must report the root's "main", not the worker's "stable".
    fields = shared_metrics_install.install_v4_snapshot_fields({})
    assert fields["release_channel"] == "main"


def test_doctor_checks_root_records_and_warns_on_ignored_profile_installs(official_checkout, monkeypatch, capsys):
    from hermes_cli import update_channel
    from hermes_cli.doctor_config import _check_channel_record_hygiene
    from hermes_cli.update_channel import install_id

    env = official_checkout
    monkeypatch.setattr(update_channel, "install_root", lambda: env.repo)  # doctor runs from env.repo
    gone = env.repo.parent / "missing-install"
    sha16 = install_id(env.repo)
    _write_yaml(env.root / "config.yaml", {
        "update": {
            "installs": {
                sha16: {"path": str(env.repo), "channel": "main"},
                "deadbeefdeadbeef": {"path": str(gone), "channel": "main"},
            }
        }
    })
    # Mark live install healthy in root installs/<sha16>/facts.json
    facts_dir = env.root / "installs" / sha16
    facts_dir.mkdir(parents=True)
    (facts_dir / "facts.json").write_text(json.dumps({"root": str(env.repo)}), encoding="utf-8")

    # Worker holds an ignored legacy/cloned update.installs record.
    worker_cfg = env.worker / "config.yaml"
    _write_yaml(worker_cfg, _install_config(env.repo, "stable"))
    worker_before = worker_cfg.read_bytes()

    _check_channel_record_hygiene()
    out = capsys.readouterr().out

    # Reports stale entry from root config.yaml
    assert "Stale channel record: deadbeefdeadbeef" in out
    # Warns on ignored profile-local update.installs with remediation + clear instructions, read-only
    assert "ignored" in out.lower()
    assert "hermes update --set-channel stable" in out
    assert "update.installs" in out or "update:" in out
    assert worker_cfg.read_bytes() == worker_before


def test_doctor_offers_set_channel_only_for_the_running_checkout(official_checkout, tmp_path, monkeypatch, capsys):
    """A profile record for another checkout must not suggest a bare command: run here, it
    would set THIS checkout's channel."""
    from hermes_cli import update_channel
    from hermes_cli.doctor_config import _check_channel_record_hygiene

    env = official_checkout
    other = tmp_path / "other-checkout"
    other.mkdir()
    monkeypatch.setattr(update_channel, "install_root", lambda: env.repo)
    _write_yaml(env.root / "config.yaml", {})
    _write_yaml(env.worker / "config.yaml", {"update": {"installs": {
        update_channel.install_id(env.repo): {"path": str(env.repo), "channel": "stable"},
        update_channel.install_id(other): {"path": str(other), "channel": "main"},
    }}})

    _check_channel_record_hygiene()
    out = capsys.readouterr().out

    assert "`hermes update --set-channel stable`" in out
    assert "`hermes update --set-channel main`" not in out
    other_line = next(line for line in out.splitlines() if update_channel.install_id(other) in line)
    assert str(other) in other_line and "that checkout" in other_line

    # A record with no channel still says which checkout it names.
    _write_yaml(env.worker / "config.yaml", {"update": {"installs": {
        update_channel.install_id(other): {"path": str(other)}}}})
    _check_channel_record_hygiene()
    assert str(other) in capsys.readouterr().out


def test_ignored_profile_record_warns_without_changing_doctors_exit_status(official_checkout, monkeypatch, capsys):
    """Clones made before channels moved to the root copied its records verbatim, so most hits are
    harmless duplicates: they warn, and add no issue (doctor exits 1 on any issue)."""
    from hermes_cli import doctor, update_channel
    from hermes_cli.doctor_config import _check_config_drift

    env = official_checkout
    monkeypatch.setattr(update_channel, "install_root", lambda: env.repo)
    monkeypatch.setattr(doctor, "HERMES_HOME", env.worker)
    _write_yaml(env.root / "config.yaml", _install_config(env.repo, "main"))

    _write_yaml(env.worker / "config.yaml", {"display": {"skin": "default"}})
    clean = _check_config_drift(False)
    capsys.readouterr()
    _write_yaml(env.worker / "config.yaml", {"display": {"skin": "default"}, **_install_config(env.repo, "main")})
    copied = _check_config_drift(False)

    assert "Ignored profile channel record" in capsys.readouterr().out
    assert (copied.issues, copied.manual_issues) == (clean.issues, clean.manual_issues)


def test_doctor_never_calls_root_records_reached_through_a_profile_symlink_ignored(official_checkout, monkeypatch, capsys):
    """A profile config.yaml linked to the root's holds the authoritative records: removing them
    "from the profile" would drop the root's channel."""
    from hermes_cli import update_channel
    from hermes_cli.doctor_config import _check_channel_record_hygiene

    env = official_checkout
    monkeypatch.setattr(update_channel, "install_root", lambda: env.repo)
    _write_yaml(env.root / "config.yaml", _install_config(env.repo, "main"))
    (env.worker / "config.yaml").unlink(missing_ok=True)
    (env.worker / "config.yaml").symlink_to(env.root / "config.yaml")

    _check_channel_record_hygiene()
    assert "Ignored profile channel record" not in capsys.readouterr().out


def test_doctor_skips_ignored_record_advice_without_local_config_files(official_checkout, monkeypatch, capsys):
    """Remote Config serves an effective document: a record there may be inherited, and the
    profile config.yaml the advice names is a file that backend never reads."""
    from hermes_cli import config_backend, update_channel
    from hermes_cli.doctor_config import _check_channel_record_hygiene

    env = official_checkout
    monkeypatch.setattr(update_channel, "install_root", lambda: env.repo)
    monkeypatch.setattr(config_backend, "supports_file_tooling", lambda: False)
    _write_yaml(env.worker / "config.yaml", _install_config(env.repo, "main"))

    _check_channel_record_hygiene()
    assert "Ignored profile channel record" not in capsys.readouterr().out


def test_profile_clone_and_clone_all_strip_update_installs(isolated_profile_env, tmp_path, monkeypatch):
    from hermes_cli.profiles import create_profile
    from hermes_cli.update_channel import install_id

    env = isolated_profile_env
    repo = tmp_path / "install"
    repo.mkdir()
    root_cfg = env.root / "config.yaml"
    _write_yaml(root_cfg, {
        "model": {"default": "gpt-5"},
        "gateway": {"multiplex_profiles": True},
        "update": {"installs": {install_id(repo): {"path": str(repo), "channel": "main"}}},
    })
    monkeypatch.setenv("HERMES_HOME", str(env.root))

    cloned = create_profile("cloned", clone_config=True, no_alias=True)
    cloned_cfg = yaml.safe_load((cloned / "config.yaml").read_text(encoding="utf-8"))
    assert "update" not in cloned_cfg
    assert cloned_cfg["model"]["default"] == "gpt-5"
    assert "multiplex_profiles" not in (cloned_cfg.get("gateway") or {})

    cloned_all = create_profile("cloned-all", clone_all=True, no_alias=True)
    cloned_all_cfg = yaml.safe_load((cloned_all / "config.yaml").read_text(encoding="utf-8"))
    assert "update" not in cloned_all_cfg
    assert cloned_all_cfg["model"]["default"] == "gpt-5"

    # Source root config.yaml remains untouched.
    root_after = yaml.safe_load(root_cfg.read_text(encoding="utf-8"))
    assert root_after["update"]["installs"][install_id(repo)]["channel"] == "main"


# ---- Forward preservation guards ----


def test_standalone_custom_hermes_home_keeps_its_own_config(official_checkout, tmp_path, monkeypatch):
    from hermes_cli.update_channel import install_id, set_install_channel

    env = official_checkout
    standalone = tmp_path / "standalone_home"
    standalone.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(standalone))
    root_cfg = env.root / "config.yaml"
    assert not root_cfg.exists()

    set_install_channel("main", env.repo)
    assert not root_cfg.exists()
    written = yaml.safe_load((standalone / "config.yaml").read_text(encoding="utf-8"))
    assert written["update"]["installs"][install_id(env.repo)]["channel"] == "main"


def test_passive_opt_out_skips_root_config_read_even_if_root_is_malformed(official_checkout):
    from hermes_cli.source_check import check_for_updates

    env = official_checkout
    (env.root / "config.yaml").write_text("update: [broken\n", encoding="utf-8")
    _write_yaml(env.worker / "config.yaml", {"updates": {"check": False}})

    status = check_for_updates(install_root=env.repo, home=env.worker, passive=True)
    assert status["supported"] is False
    assert status["reason"] == "disabled"
