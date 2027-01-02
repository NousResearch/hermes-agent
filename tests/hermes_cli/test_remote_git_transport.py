"""Remote git probes replay whitelisted user HTTP proxy/transport config (#175694 point 2) and cache transient network failures briefly."""
from __future__ import annotations

import json
import os
import subprocess

from hermes_cli import source_check, source_releases


def _write_global_gitconfig(tmp_path, extra: str = "") -> object:
    cfg = tmp_path / "gitconfig"
    cfg.write_text(
        "[http \"https://github.com\"]\n"
        "    proxy = http://127.0.0.1:7890\n"
        "[http]\n"
        "    version = HTTP/1.1\n"
        "    lowSpeedLimit = 0\n"
        "    extraHeader = Authorization: secret-token\n"
        "[core]\n"
        "    hooksPath = /tmp/should-not-run\n"
        "[credential]\n"
        "    helper = store\n" + extra,
        encoding="utf-8",
    )
    return cfg


def _caller_env(cfg) -> dict[str, str]:
    return {
        "PATH": os.environ.get("PATH", ""),
        "GIT_CONFIG_GLOBAL": str(cfg),
        "GIT_CONFIG_NOSYSTEM": "1",
    }


def test_remote_git_env_replays_only_http_transport_whitelist(monkeypatch, tmp_path):
    cfg = _write_global_gitconfig(tmp_path)
    from hermes_cli._subprocess_compat import noninteractive_git_env

    monkeypatch.setattr(source_check, "source_git_env", lambda: noninteractive_git_env(_caller_env(cfg)))
    env = source_check.remote_source_git_env(_caller_env(cfg))

    assert env["GIT_CONFIG_GLOBAL"] == os.devnull
    assert env["GIT_TERMINAL_PROMPT"] == "0"

    seen_proxy = subprocess.run(["git", "config", "--get", "http.https://github.com.proxy"],
                                capture_output=True, text=True, env=env, check=False).stdout.strip()
    seen_ver = subprocess.run(["git", "config", "--get", "http.version"],
                              capture_output=True, text=True, env=env, check=False).stdout.strip()
    hooks = subprocess.run(["git", "config", "--get", "core.hooksPath"],
                           capture_output=True, text=True, env=env, check=False)
    extra_hdr = subprocess.run(["git", "config", "--get", "http.extraHeader"],
                               capture_output=True, text=True, env=env, check=False)
    cred = subprocess.run(["git", "config", "--get", "credential.helper"],
                          capture_output=True, text=True, env=env, check=False)

    assert seen_proxy == "http://127.0.0.1:7890"
    assert seen_ver == "HTTP/1.1"
    assert hooks.stdout.strip() in ("nul", os.devnull, "") and hooks.stdout.strip() != "/tmp/should-not-run"
    assert extra_hdr.returncode != 0 and extra_hdr.stdout == ""
    # noninteractive_git_env pins credential.helper= (empty) to disable helpers; never our "store".
    assert cred.stdout.strip() == "" and "store" not in cred.stdout


def test_remote_git_env_ignores_repo_local_and_preexisting_injected_keys(monkeypatch, tmp_path):
    cfg = _write_global_gitconfig(tmp_path)
    base = _caller_env(cfg)
    base["GIT_CONFIG_COUNT"] = "1"
    base["GIT_CONFIG_KEY_0"] = "http.extraHeader"
    base["GIT_CONFIG_VALUE_0"] = "Authorization: injected"

    from hermes_cli._subprocess_compat import noninteractive_git_env

    monkeypatch.setattr(source_check, "source_git_env", lambda: noninteractive_git_env(base))
    env = source_check.remote_source_git_env(base)
    # Pre-existing injected GIT_CONFIG_* entries from source_git_env do not survive unless in the whitelist.
    assert "Authorization: injected" not in " ".join(env.get(f"GIT_CONFIG_VALUE_{i}", "") for i in range(10))


def test_remote_git_env_no_config_returns_source_git_env_unchanged(monkeypatch):
    sentinel = {"PATH": "/bin", "GIT_CONFIG_GLOBAL": os.devnull}
    monkeypatch.setattr(source_check, "source_git_env", lambda: dict(sentinel))
    out = source_check.remote_source_git_env({"GIT_CONFIG_NOSYSTEM": "1"})
    assert out == sentinel


def test_remote_git_run_uses_remote_source_git_env(monkeypatch, tmp_path):
    from hermes_cli import _subprocess_compat

    captured = {}

    def fake_bounded(argv, *, timeout, cwd, env, raise_on_spawn_failure, owned):
        captured.update(argv=argv, timeout=timeout, cwd=cwd, env=env,
                        raise_on_spawn_failure=raise_on_spawn_failure, owned=owned)
        return subprocess.CompletedProcess(argv, 0, stdout="ok", stderr="")

    monkeypatch.setattr(source_check, "remote_source_git_env",
                        lambda: {**source_check.source_git_env(), "MARKER_TRANSPORT": "1"})
    monkeypatch.setattr(_subprocess_compat, "bounded_probe_run", fake_bounded)
    res = source_check.remote_git_run(["git", "ls-remote"], cwd=tmp_path, timeout=60)
    assert res is not None and res.returncode == 0
    assert captured["env"].get("MARKER_TRANSPORT") == "1"
    assert captured["owned"] is True and captured["timeout"] == 60


def test_merged_origin_tag_probe_runs_through_remote_git_run(monkeypatch):
    """Contract with #176007's _origin_tag_probe: our remote_git_run env change reaches the release tag probe."""
    calls = []

    def fake_run(argv, *, cwd, timeout):
        calls.append((list(argv), timeout))
        return subprocess.CompletedProcess(argv, 0, stdout="a" * 40 + "\trefs/tags/v1.0.0\n", stderr="")

    monkeypatch.setattr(source_check, "remote_git_run", fake_run)
    res = source_releases._origin_tag_probe(["git", "ls-remote", "origin"], None)
    assert res.returncode == 0
    assert len(calls) == 1 and calls[0][1] == 60


def test_transient_network_cache_ttl_is_120s_and_other_failures_stay_3600s(tmp_path):
    now = 1_000_000.0
    ident = {"repo": "x"}
    transient_messages = [
        "Could not resolve the stable source channel: No published stable release could be verified: Command ... timed out after 60 seconds",
        "Could not resolve the stable source channel: api.github.com did not answer within 10 seconds.",
        "Could not resolve the stable source channel: Connection to api.github.com failed (timeout)",
        "Could not resolve the stable source channel: GitHub is having trouble (HTTP 502 from api.github.com)",
        "`git ls-remote origin` failed: fatal: unable to access 'https://github.com/...': Could not resolve host: github.com",
        "`git ls-remote origin` failed: fatal: unable to access 'https://github.com/...': Failed to connect to github.com port 443",
    ]
    for i, msg in enumerate(transient_messages):
        cache_file = tmp_path / f"t{i}.json"
        status = {"supported": True, "error": "release-unavailable", "message": msg}
        cache_file.write_text(json.dumps({"identity": ident, "ts": now - 110, "status": status}), encoding="utf-8")
        assert source_check._cached_status(cache_file, ident, now) == status
        cache_file.write_text(json.dumps({"identity": ident, "ts": now - 130, "status": status}), encoding="utf-8")
        assert source_check._cached_status(cache_file, ident, now) is None

    non_transient = [
        "GitHub API rate limit reached (HTTP 403): anonymous requests are limited to 60 per hour",
        "api.github.com answered HTTP 401.",
        "`git ls-remote origin` failed: fatal: Authentication failed for 'https://github.com/...'",
        "Channel repository does not match this source installation",
    ]
    for i, msg in enumerate(non_transient):
        cache_file = tmp_path / f"nt{i}.json"
        status = {"supported": True, "error": "release-unavailable", "message": msg}
        cache_file.write_text(json.dumps({"identity": ident, "ts": now - 1800, "status": status}), encoding="utf-8")
        assert source_check._cached_status(cache_file, ident, now) == status

    ok_file = tmp_path / "ok.json"
    ok_status = {"supported": True, "behind": 0}
    ok_file.write_text(json.dumps({"identity": ident, "ts": now - 1800, "status": ok_status}), encoding="utf-8")
    assert source_check._cached_status(ok_file, ident, now) == ok_status
