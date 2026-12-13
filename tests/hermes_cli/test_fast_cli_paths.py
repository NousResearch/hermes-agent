"""Behavior-contract and parity tests for CLI cold-start fast paths."""

from __future__ import annotations

import io
import json
import os
import shutil
import subprocess
import sys
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace

import pytest

from hermes_cli import _startup_fast, config_cmd_fast, main, main_subcommands, skills_cmd_fast, tools_cmd_fast


def _write_settled_bootstrap(home: Path, root: Path | None = None) -> None:
    """Write a settled boot-bootstrap record matching the current checkout revision."""
    from pm.environments import install_state_dir

    install_dir = root if root is not None else Path(_startup_fast.project_root_str())
    head_sha = main_subcommands._read_git_head_sha_fast(install_dir)
    assert head_sha is not None
    rec = install_state_dir(install_dir) / "bootstrap" / "default.json"
    rec.parent.mkdir(parents=True, exist_ok=True)
    rec.write_text(
        json.dumps({
            "schemaVersion": 1,
            "identity": head_sha,
            "results": {"skills_sync": {"ok": True}},
        }),
        encoding="utf-8",
    )


def test_fast_help_matches_full_cli_parser_byte_for_byte(monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    full_parser, _ = main._build_cli_parser()
    fast_parser = main_subcommands.build_fast_help_parser()
    assert fast_parser.format_help() == full_parser.format_help()


def test_single_subcommand_parser_matches_full_parser_dispatch(monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    full_parser, _ = main._build_cli_parser()
    for cmd_name, argv in (
        ("config", ["config", "get", "model", "--json"]),
        ("skills", ["skills", "list", "--source", "local", "--enabled-only"]),
        ("tools", ["tools", "list", "--platform", "cli"]),
    ):
        assert main._single_subcommand_target(argv) == cmd_name
        single_parser, _ = main_subcommands.build_single_subcommand_parser(cmd_name, main)
        full_args = full_parser.parse_args(argv)
        single_args = single_parser.parse_args(argv)
        assert vars(single_args) == vars(full_args)

    # Global flags, help flags, and unknown commands stay on the full parser path.
    assert main._single_subcommand_target(["--help"]) is None
    assert main._single_subcommand_target(["-c", "config", "get", "model"]) is None
    assert main_subcommands.build_single_subcommand_parser("nonexistent-cmd", main) is None


def test_fast_config_get_parity_and_fail_closed_guards(monkeypatch, tmp_path, capsys):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    for var in (
        "HERMES_CONFIG_BACKEND",
        "HERMES_IGNORE_USER_CONFIG",
        "HERMES_SAFE_MODE",
        "HERMES_DEPLOYMENT",
        "HERMES_MANAGED_DIR",
        "OSC7577_TOKEN",
        "HERMES_REDACT_SECRETS",
    ):
        monkeypatch.delenv(var, raising=False)
    # Remove boot_bootstrap from sys.modules if loaded so settled-record check runs.
    monkeypatch.delitem(sys.modules, "hermes_cli.boot_bootstrap", raising=False)
    for mod in (
        "hermes_cli.update_cmd_fleet",
        "hermes_cli.update_cmd",
        "hermes_cli.update_receipt",
        "hermes_cli.update_serve_obligations",
        "hermes_cli.update_pause_record",
    ):
        monkeypatch.delitem(sys.modules, mod, raising=False)

    cfg_path = home / "config.yaml"
    cfg_path.write_text(
        "model:\n"
        "  default: gpt-4o\n"
        "  provider: custom\n"
        "  base_url: http://127.0.0.1:9999/v1\n"
        "display:\n"
        "  compact: true\n",
        encoding="utf-8",
    )

    # Without a settled boot-bootstrap record, fast path fails closed.
    assert config_cmd_fast.try_fast_config_get(["config", "get", "model"]) is False
    assert capsys.readouterr().out == ""

    _write_settled_bootstrap(home)

    # Parity vs canonical config.get_config_value for nested dict, scalar, and --json.
    from hermes_cli.config import get_config_value

    for argv, key, as_json in (
        (["config", "get", "model"], "model", False),
        (["config", "get", "model", "--json"], "model", True),
        (["config", "get", "display.compact"], "display.compact", False),
    ):
        assert config_cmd_fast.try_fast_config_get(argv) is True
        fast_out = capsys.readouterr().out
        get_config_value(key, as_json=as_json)
        canon_out = capsys.readouterr().out
        assert fast_out == canon_out

    # Fail-closed guards: uppercase env keys, unknown keys, secret-named keys, remote backend, .env, secrets:.
    assert config_cmd_fast.try_fast_config_get(["config", "get", "OPENAI_API_KEY"]) is False
    assert config_cmd_fast.try_fast_config_get(["config", "get", "nonexistent_phantom_key"]) is False
    assert config_cmd_fast.try_fast_config_get(["config", "get", "model.api_key"]) is False

    monkeypatch.setenv("HERMES_CONFIG_BACKEND", "remote")
    assert config_cmd_fast.try_fast_config_get(["config", "get", "model"]) is False
    monkeypatch.delenv("HERMES_CONFIG_BACKEND")

    (home / ".env").write_text("FOO=bar\n", encoding="utf-8")
    assert config_cmd_fast.try_fast_config_get(["config", "get", "model"]) is False
    (home / ".env").unlink()

    cfg_path.write_text("model:\n  default: sk-live-secret-token-value\n", encoding="utf-8")
    assert config_cmd_fast.try_fast_config_get(["config", "get", "model"]) is False

    cfg_path.write_text("secrets:\n  bitwarden:\n    enabled: true\nmodel:\n  default: gpt-4o\n", encoding="utf-8")
    assert config_cmd_fast.try_fast_config_get(["config", "get", "model"]) is False

    # None over a dict section (#58277) preserves defaults (both top-level and nested).
    from hermes_cli.config_defaults import DEFAULT_CONFIG

    assert config_cmd_fast._deep_merge_dicts(
        {"terminal": {"backend": "local"}, "nested": {"sub": {"a": 1}}},
        {"terminal": None, "nested": {"sub": None}},
    ) == {"terminal": {"backend": "local"}, "nested": {"sub": {"a": 1}}}
    assert config_cmd_fast._resolve_key_fast({"terminal": None}, DEFAULT_CONFIG, ["terminal"]) == DEFAULT_CONFIG["terminal"]
    cfg_path.write_text("model:\n", encoding="utf-8")
    assert config_cmd_fast.try_fast_config_get(["config", "get", "model"]) is True
    fast_model_out = capsys.readouterr().out
    get_config_value("model")
    assert fast_model_out == capsys.readouterr().out

    # Legacy top-level max_turns falls back to canonical config.py relocation.
    cfg_path.write_text("max_turns: 42\n", encoding="utf-8")
    assert config_cmd_fast.try_fast_config_get(["config", "get", "agent.max_turns"]) is False
    assert config_cmd_fast.try_fast_config_get(["config", "get", "agent"]) is False

    # Every canonical secret config key (including jwt and TERMINAL_SSH*) triggers fail-closed fallback.
    from hermes_cli.config import _ENV_CONFIG_KEYS, _SECRET_CONFIG_KEYS, _is_secret_config_key

    for secret_key in _SECRET_CONFIG_KEYS:
        assert config_cmd_fast._is_secret_key_name(secret_key), f"missing secret key coverage: {secret_key}"
    for env_key in (*_ENV_CONFIG_KEYS, "TERMINAL_SSH_PASS", "TERMINAL_SSH_PORT", "TERMINAL_SSH_CONFIG", "TERMINAL_SSH_KNOWN_HOSTS"):
        if _is_secret_config_key(env_key):
            assert config_cmd_fast._is_secret_key_name(env_key), f"missing env secret coverage: {env_key}"
    assert config_cmd_fast._value_may_contain_secret({"jwt": "opaque123"}) is True
    assert config_cmd_fast._value_may_contain_secret({"TERMINAL_SSH_PASS": "my_top_secret_ssh_pass"}) is True
    cfg_path.write_text("model:\n  default: gpt-4o\n  jwt: opaque123\n", encoding="utf-8")
    assert config_cmd_fast.try_fast_config_get(["config", "get", "model"]) is False
    cfg_path.write_text("skills:\n  TERMINAL_SSH_PASS: my_top_secret_ssh_pass\n", encoding="utf-8")
    assert config_cmd_fast.try_fast_config_get(["config", "get", "skills"]) is False

    # Partial section override preserves sibling defaults; non-dict ancestor returns _MISSING.
    assert (
        config_cmd_fast._resolve_key_fast({"terminal": {"backend": "docker"}}, DEFAULT_CONFIG, ["terminal", "timeout"])
        == DEFAULT_CONFIG["terminal"]["timeout"]
    )
    assert (
        config_cmd_fast._resolve_key_fast({"terminal": "not-a-dict"}, DEFAULT_CONFIG, ["terminal", "timeout"])
        is config_cmd_fast._MISSING
    )
    cfg_path.write_text("display:\n  compact: true\n", encoding="utf-8")
    assert config_cmd_fast.try_fast_config_get(["config", "get", "display.skin"]) is True
    fast_sibling_out = capsys.readouterr().out
    get_config_value("display.skin")
    assert fast_sibling_out == capsys.readouterr().out

    # Passive PM runtime warning still emits on stderr on pre-import fast paths.
    monkeypatch.setattr("hermes_cli.venv_sync.check_runtime", lambda _root: "runtime needs sync")
    assert config_cmd_fast.try_fast_config_get(["config", "get", "display.compact"]) is True
    captured = capsys.readouterr()
    assert captured.out.strip() == "true"
    assert "⚠ runtime needs sync" in captured.err


def test_preimport_local_query_expands_tilde_hermes_home(monkeypatch, tmp_path):
    fake_home = tmp_path / "userhome"
    root = fake_home / ".hermes"
    root.mkdir(parents=True)
    (root / "active_profile").write_text("work\n", encoding="utf-8")
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setenv("HERMES_HOME", "~/.hermes")
    monkeypatch.setenv("HERMES_DEV", "1")  # bypass container_mode_may_be_active() so the explicit sticky check runs
    assert main_subcommands.can_use_preimport_local_query() is None
    assert _startup_fast.try_fast_help(["--help"]) is False
    assert _startup_fast.try_fast_version(["--version"]) is False

    # Inside-container environment also respects sticky active_profile on --help / --version.
    monkeypatch.delenv("HERMES_DEV", raising=False)
    monkeypatch.setattr(_startup_fast, "is_container_startup_environment", lambda: True)
    assert _startup_fast.try_fast_help(["--help"]) is False
    assert _startup_fast.try_fast_version(["--version"]) is False


def test_fast_tools_list_matches_canonical_output_and_respects_patch_seam(monkeypatch, tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    (home / "config.yaml").write_text(
        "agent:\n"
        "  disabled_toolsets:\n"
        "    - search\n"
        "mcp_servers:\n"
        "  demo:\n"
        "    command: echo\n"
        "    enabled: false\n"
        "    tools:\n"
        "      exclude:\n"
        "        - dangerous_tool\n",
        encoding="utf-8",
    )
    args = SimpleNamespace(tools_action="list", platform="cli")

    # Canonical output (imports tools_config + tools_config_mcp).
    from hermes_cli.tools_config_mcp import tools_disable_enable_command

    buf_canon = io.StringIO()
    with redirect_stdout(buf_canon):
        tools_disable_enable_command(args)

    # When tools_config is already loaded, fast path defers to canonical (preserves monkeypatches).
    assert tools_cmd_fast.run_tools_list_fast(args) is False

    # With tools_config / tools_config_mcp unloaded, fast path runs and produces identical stdout.
    monkeypatch.delitem(sys.modules, "hermes_cli.tools_config", raising=False)
    monkeypatch.delitem(sys.modules, "hermes_cli.tools_config_mcp", raising=False)

    buf_fast = io.StringIO()
    with redirect_stdout(buf_fast):
        handled = tools_cmd_fast.run_tools_list_fast(args)
    assert handled is True
    assert "hermes_cli.tools_config" not in sys.modules
    assert buf_fast.getvalue() == buf_canon.getvalue()

    # Unknown or empty platform falls back to canonical handler (never silently defaults to cli).
    assert tools_cmd_fast._parse_fast_tools_list_argv(["tools", "list", "--platform", ""]) is None
    assert tools_cmd_fast._parse_fast_tools_list_argv(["tools", "list", "--platform="]) is None
    assert tools_cmd_fast.run_tools_list_fast(SimpleNamespace(tools_action="list", platform="")) is False
    assert tools_cmd_fast.run_tools_list_fast(SimpleNamespace(tools_action="list", platform="no-such-platform")) is False


def test_fast_skills_list_argv_parsing_and_guards(monkeypatch, tmp_path):
    assert skills_cmd_fast._parse_fast_skills_list_argv(["skills", "list"]) == ("all", False)
    assert skills_cmd_fast._parse_fast_skills_list_argv(["skills", "list", "--source", "local", "--enabled-only"]) == (
        "local",
        True,
    )
    assert skills_cmd_fast._parse_fast_skills_list_argv(["skills", "list", "--source=builtin"]) == ("builtin", False)
    assert skills_cmd_fast._parse_fast_skills_list_argv(["skills", "list", "--help"]) is None
    assert skills_cmd_fast._parse_fast_skills_list_argv(["skills", "list", "--source", "invalid"]) is None
    assert skills_cmd_fast._parse_fast_skills_list_argv(["skills", "search", "foo"]) is None

    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    (home / ".env").write_text("X=1\n", encoding="utf-8")
    assert skills_cmd_fast.try_fast_skills_list(["skills", "list"]) is False


def test_update_debt_stat_guards_detect_artifacts(monkeypatch, tmp_path):
    from hermes_cli import main_install_repair

    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr("hermes_constants.get_default_hermes_root", lambda: home)
    monkeypatch.setattr("hermes_cli.update_restart_recovery._host_state_dir", lambda: str(tmp_path / "host_state"))
    for mod in (*main_install_repair._FLEET_DEBT_MODULES, "hermes_cli.update_pause_record"):
        monkeypatch.delitem(sys.modules, mod, raising=False)

    assert main_install_repair._has_pending_fleet_restart_artifacts() is False
    assert main_install_repair._has_paused_gateway_records() is False

    # Fleet restart pending file triggers full recovery check.
    (home / "fleet_restart_pending").write_text("{}", encoding="utf-8")
    assert main_install_repair._has_pending_fleet_restart_artifacts() is True
    (home / "fleet_restart_pending").unlink()

    # Non-empty update receipts directory triggers full recovery check.
    receipts = home / "logs" / "update_receipts"
    receipts.mkdir(parents=True)
    (receipts / "receipt.json").write_text("{}", encoding="utf-8")
    assert main_install_repair._has_pending_fleet_restart_artifacts() is True
    (receipts / "receipt.json").unlink()
    assert main_install_repair._has_pending_fleet_restart_artifacts() is False

    # Paused gateway record triggers paused-gateway recovery.
    (home / ".hermes-update-paused-gateways.json").write_text("{}", encoding="utf-8")
    assert main_install_repair._has_paused_gateway_records() is True


def test_version_info_release_cache_roundtrip_and_invalidation(monkeypatch, tmp_path):
    git_bin = shutil.which("git")
    if git_bin is None:
        pytest.skip("git not installed")

    from hermes_cli import version_info

    home = tmp_path / "home"
    repo = tmp_path / "repo"
    home.mkdir()
    repo.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))

    git_env = {
        **{k: v for k, v in os.environ.items() if not k.startswith("GIT_")},
        "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_AUTHOR_NAME": "t",
        "GIT_AUTHOR_EMAIL": "t@example.invalid",
        "GIT_COMMITTER_NAME": "t",
        "GIT_COMMITTER_EMAIL": "t@example.invalid",
    }

    def _git(*args: str) -> None:
        subprocess.run(
            [git_bin, "-c", "commit.gpgsign=false", "-c", "tag.gpgsign=false", "-C", str(repo), *args],
            check=True,
            env=git_env,
            capture_output=True,
        )

    _git("init", "-q")
    _git("commit", "-q", "--allow-empty", "-m", "v1")
    _git("tag", "v1.0.0")
    _git("commit", "-q", "--allow-empty", "-m", "c1")
    _git("commit", "-q", "--allow-empty", "-m", "c2")

    cache_file = version_info._release_cache_path(repo)
    assert cache_file is not None
    assert cache_file.parent.name == "source-checks"
    assert cache_file.suffix != ".json"
    assert not cache_file.exists()

    info1 = version_info._git_version_info(repo)
    assert info1.base_version == "1.0.0"
    assert info1.distance == 2
    assert cache_file.is_file()
    assert list(cache_file.parent.glob("*.json")) == []

    # Cache hit returns identical base_version and distance without rev-list.
    info2 = version_info._git_version_info(repo)
    assert info2.base_version == "1.0.0"
    assert info2.distance == 2

    # A new commit changes HEAD -> invalidates cache cleanly.
    _git("commit", "-q", "--allow-empty", "-m", "c3")
    info3 = version_info._git_version_info(repo)
    assert info3.base_version == "1.0.0"
    assert info3.distance == 3

    # A new tag changes refs/tags/v* digest -> invalidates cache cleanly.
    _git("tag", "v1.1.0")
    info4 = version_info._git_version_info(repo)
    assert info4.base_version == "1.1.0"
    assert info4.distance == 0


def test_version_info_tagless_repo_runs_for_each_ref_once(monkeypatch, tmp_path):
    git_bin = shutil.which("git")
    if git_bin is None:
        pytest.skip("git not installed")

    from hermes_cli import version_info

    repo = tmp_path / "tagless"
    repo.mkdir()
    git_env = {
        **{k: v for k, v in os.environ.items() if not k.startswith("GIT_")},
        "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_AUTHOR_NAME": "t",
        "GIT_AUTHOR_EMAIL": "t@example.invalid",
        "GIT_COMMITTER_NAME": "t",
        "GIT_COMMITTER_EMAIL": "t@example.invalid",
    }
    for args in (("init", "-q"), ("commit", "-q", "--allow-empty", "-m", "init")):
        subprocess.run(
            [git_bin, "-c", "commit.gpgsign=false", "-C", str(repo), *args],
            check=True,
            env=git_env,
            capture_output=True,
        )

    calls: list[tuple[str, ...]] = []
    real_run_git = version_info._run_git

    def _recording_run_git(repo_dir: Path, *args: str) -> str | None:
        calls.append(args)
        return real_run_git(repo_dir, *args)

    monkeypatch.setattr(version_info, "_run_git", _recording_run_git)
    info = version_info._git_version_info(repo)
    assert info.base_version == "unknown"
    assert sum(1 for c in calls if c and c[0] == "for-each-ref") == 1


def test_cached_source_status_fast_validation(tmp_path):
    import time

    cache_file = tmp_path / "cache.json"
    identity = {
        "root": "/repo",
        "home": "/home",
        "head": "a" * 40,
        "origin": "https://github.com/NousResearch/hermes-agent",
        "branch": "main",
        "channel": "stable",
        "embedded": None,
        "branchOverride": False,
        "channelProtocol": 4,
        "forwardOnly": True,
    }
    now = time.time()

    # Fresh up-to-date status hits cleanly.
    cache_file.write_text(
        json.dumps({"identity": identity, "ts": now, "status": {"supported": True, "behind": 0, "updateAvailable": False}}),
        encoding="utf-8",
    )
    hit = _startup_fast._cached_source_status_fast(cache_file, identity)
    assert hit is not None and hit["behind"] == 0

    # Advertised update must fall back to full source_check (downgrade refusal runs there).
    cache_file.write_text(
        json.dumps({"identity": identity, "ts": now, "status": {"supported": True, "behind": 3, "updateAvailable": True}}),
        encoding="utf-8",
    )
    assert _startup_fast._cached_source_status_fast(cache_file, identity) is None

    # Expired TTL or mismatched identity falls back.
    cache_file.write_text(
        json.dumps({"identity": identity, "ts": now - 90_000, "status": {"supported": True, "behind": 0, "updateAvailable": False}}),
        encoding="utf-8",
    )
    assert _startup_fast._cached_source_status_fast(cache_file, identity) is None
    assert _startup_fast._cached_source_status_fast(cache_file, {**identity, "head": "b" * 40}) is None
