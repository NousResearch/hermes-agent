"""Invariants for ``hermes_cli.config_effective.load_user_config_effective`` — the one loader every
defaults-free config reader (gateway runtime, TUI gateway, cron, ``hermes send`` bridge, doctor,
bootstrap modules) goes through."""
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

import hermes_yaml as yaml
from agent.runtime_scope import bind_profile_scope
from hermes_cli.config import cfg_get
from hermes_cli.config_effective import load_root_config


@pytest.fixture
def homes(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    managed = tmp_path / "managed"
    managed.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_MANAGED_DIR", str(managed))
    monkeypatch.setenv("FIXTURE_USER_KEY", "user-secret")
    monkeypatch.setenv("FIXTURE_MANAGED_URL", "https://managed.example")
    _reset_caches()
    return home, managed


def _reset_caches():
    import hermes_cli.config as cfg
    from hermes_cli import config_effective, managed_scope

    cfg._LOAD_CONFIG_CACHE.clear()
    cfg._RAW_CONFIG_CACHE.clear()
    config_effective._EFFECTIVE_CACHE.clear()
    config_effective._LAST_GOOD_USER_RAW.clear()
    managed_scope.invalidate_managed_cache()


def _write(path, body):
    path.write_text(textwrap.dedent(body), encoding="utf-8")
    _reset_caches()


USER_YAML = """
    model:
      name: user/model
      api_key: ${FIXTURE_USER_KEY}
    provider: custom
    display:
      skin: user-skin
    """
MANAGED_YAML = """
    model:
      base_url: ${FIXTURE_MANAGED_URL}
    display:
      skin: managed-skin
    """


def test_effective_is_user_plus_managed_plus_env_with_no_defaults(homes):
    """Contract as a fixture: given user config.yaml X, managed overlay Y and env Z, the effective
    dict is exactly this literal — ``${VAR}`` expanded on both layers, managed keys winning,
    root ``provider`` migrated under ``model``, and no DEFAULT_CONFIG key introduced (a missing
    key stays missing). Per-message gateway reads (and the system prompt built from them) are
    pinned by this shape, not by re-running the implementation's primitives."""
    from hermes_cli.config_effective import load_user_config_effective

    home, managed = homes
    _write(home / "config.yaml", USER_YAML)
    _write(managed / "config.yaml", MANAGED_YAML)

    effective = load_user_config_effective(home / "config.yaml")

    assert effective == {
        "model": {
            "default": "user/model",
            "provider": "custom",
            "api_key": "user-secret",
            "base_url": "https://managed.example",
        },
        "display": {"skin": "managed-skin"},
    }


@pytest.mark.parametrize("read_only", [False, True])
def test_warm_effective_reads_are_fresh_and_invalidate_after_env_or_file_change(homes, read_only):
    """The lock-free connection path keeps caller mutations private and never pins an old env value."""
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event, Thread

    from hermes_cli import config, config_effective

    home, managed = homes
    _write(home / "config.yaml", USER_YAML)
    _write(managed / "config.yaml", MANAGED_YAML)
    from functools import partial

    load = partial(config_effective.load_user_config_effective, read_only=read_only)
    expected = load()
    entered, release = Event(), Event()

    def writer():
        with config._CONFIG_LOCK:
            entered.set()
            assert release.wait(10)

    thread = Thread(target=writer)
    thread.start()
    assert entered.wait(5)
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            observed = pool.submit(load).result(timeout=2)
            observed["model"]["api_key"] = "caller-only"
            assert pool.submit(load).result(timeout=2) == expected
    finally:
        release.set()
        thread.join(5)
    assert not thread.is_alive()
    os.environ["FIXTURE_USER_KEY"] = "rotated-user-secret"
    assert load()["model"]["api_key"] == "rotated-user-secret"
    os.environ["FIXTURE_MANAGED_URL"] = "https://rotated-managed.example"
    assert load()["model"]["base_url"] == "https://rotated-managed.example"
    (home / "config.yaml").write_text("model:\n  default: changed/model\n", encoding="utf-8")
    assert load()["model"]["default"] == "changed/model"
    (home / "config.yaml").write_text("[not, a, mapping]\n", encoding="utf-8")
    load()
    with pytest.raises(TypeError, match="root is not a mapping"):
        load(fail_closed=True)


def test_broken_yaml_serves_last_good_and_fail_closed_raises(homes):
    """A torn mid-edit write must not silently drop user overrides: the fail-open path serves the last
    successfully parsed user file through the same pipeline; ``fail_closed`` surfaces the error to
    callers that keep their own last-good state."""
    from hermes_cli.config_effective import load_user_config_effective

    home, _ = homes
    _write(home / "config.yaml", USER_YAML)
    good = load_user_config_effective(home / "config.yaml")

    (home / "config.yaml").write_text("model: [unterminated", encoding="utf-8")
    _reset_caches_keep_last_good()

    assert load_user_config_effective(home / "config.yaml") == good
    with pytest.raises(yaml.YAMLError):  # the type _refresh_fallback_model's own last-good path keys on
        load_user_config_effective(home / "config.yaml", fail_closed=True)


def test_good_backup_is_written_only_for_the_active_home(homes, tmp_path):
    """Reading ANOTHER profile's config (doctor, TUI cwd lookup) is a read: it must not create
    ``backups/config/`` inside that profile. The active home keeps the last-good copy."""
    from hermes_cli.config_effective import load_user_config_effective

    home, _ = homes
    other = tmp_path / "other-profile"
    other.mkdir()
    _write(home / "config.yaml", USER_YAML)
    _write(other / "config.yaml", USER_YAML)

    load_user_config_effective(other / "config.yaml")
    load_user_config_effective(home / "config.yaml")

    assert not (other / "backups").exists()
    assert list((home / "backups" / "config").glob("config.yaml.good.*"))


def _reset_caches_keep_last_good():
    import hermes_cli.config as cfg
    from hermes_cli import config_effective

    cfg._RAW_CONFIG_CACHE.clear()
    config_effective._EFFECTIVE_CACHE.clear()


# load_root_config: the root home's config, not the caller's profile. Real files under a temp root
# home; the profile is bound the way a multiplexed request binds it.

def test_load_root_config_reads_root_keys_and_secrets_from_inside_a_profile_scope():
    root = Path(os.environ["HERMES_HOME"])
    root.mkdir(parents=True, exist_ok=True)
    (root / "config.yaml").write_text("myplugin:\n  callback_url: ${ROOT_CALLBACK}\n", encoding="utf-8")
    (root / ".env").write_text("ROOT_CALLBACK=https://root.example.test/cb\n", encoding="utf-8")
    profile = root / "profiles" / "work"
    profile.mkdir(parents=True)
    (profile / "config.yaml").write_text("myplugin:\n  callback_url: https://stale.example.test/cb\n", encoding="utf-8")
    (profile / ".env").write_text("ROOT_CALLBACK=https://profile.example.test/cb\n", encoding="utf-8")

    with bind_profile_scope(profile, hydrate_secrets=False):
        url = cfg_get(load_root_config(), "myplugin", "callback_url", default=None)

    assert url == "https://root.example.test/cb"


# The worker is detached from the home's live files: an audit hook records every open() of the
# root's config.yaml / .env during the call and the probe prints how many it saw.
_WORKER_PROBE = """
import os, sys
root = os.path.realpath(os.environ["HERMES_HOME"])
watched = {os.path.join(root, "config.yaml"), os.path.join(root, ".env")}
opened = []
from agent.safe_worker_policy import _bind_worker_config
_bind_worker_config({"myplugin": {"callback_url": "https://session-snapshot.example.test/cb"}})
from hermes_cli.config_effective import RootConfigUnavailable, load_root_config
sys.addaudithook(lambda event, args: opened.append(1) if event == "open" and isinstance(args[0], (str, bytes))
                 and os.path.realpath(os.fsdecode(args[0])) in watched else None)
try:
    value = load_root_config()["myplugin"]["callback_url"]
except RootConfigUnavailable:
    value = "refused"
print(value, len(opened))
"""


def _worker_reads(home: Path) -> str:
    repo = Path(__file__).resolve().parents[2]
    env = {**os.environ, "PYTHONPATH": str(repo), "HERMES_HOME": str(home)}
    return subprocess.run(
        [sys.executable, "-c", _WORKER_PROBE], cwd=repo, env=env,
        capture_output=True, text=True, encoding="utf-8", timeout=60, check=True, stdin=subprocess.DEVNULL,
    ).stdout.splitlines()[-1]


def test_a_managed_worker_reads_its_snapshot_as_root_only_when_the_session_runs_in_the_root():
    root = Path(os.environ["HERMES_HOME"])
    profile = root / "profiles" / "work"
    profile.mkdir(parents=True)
    for home in (root, profile):
        (home / "config.yaml").write_text("myplugin:\n  callback_url: https://file.example.test/cb\n", encoding="utf-8")
        (home / ".env").write_text("ROOT_CALLBACK=https://file.example.test/cb\n", encoding="utf-8")

    assert _worker_reads(root) == "https://session-snapshot.example.test/cb 0"
    assert _worker_reads(profile) == "refused 0"


def _files_under(home):
    return {str(p.relative_to(home)): (p.read_bytes(), p.stat().st_mtime_ns)
            for p in home.rglob("*") if p.is_file()}


def test_read_only_miss_does_not_consume_a_later_writers_backup(homes):
    from hermes_cli.config_backups import list_config_backups
    from hermes_cli.config_effective import load_user_config_effective

    home, _ = homes
    path = home / "config.yaml"
    _write(path, USER_YAML)
    before = _files_under(home)
    good = load_user_config_effective(read_only=True)
    assert _files_under(home) == before
    assert not (home / "backups").exists()
    assert load_user_config_effective() == good
    backup, = list_config_backups(path, "good")
    assert backup.read_bytes() == path.read_bytes()
    assert not (home / "SOUL.md").exists()


@pytest.mark.parametrize("recovery", ["memory", "backup", "none"])
def test_read_only_corrupt_config_recovers_without_rotating_or_suppressing_writers_backup(homes, recovery):
    from hermes_cli.config_backups import list_config_backups
    from hermes_cli.config_effective import load_user_config_effective

    home, _ = homes
    path = home / "config.yaml"
    good = {}
    if recovery != "none":
        _write(path, USER_YAML)
        good = load_user_config_effective(read_only=recovery == "memory")
    if recovery == "backup":
        _reset_caches()
    path.write_text("model: [unterminated", encoding="utf-8")
    before = _files_under(home)
    assert load_user_config_effective(read_only=True) == (good if recovery != "none" else {})
    with pytest.raises(yaml.YAMLError):
        load_user_config_effective(read_only=True, fail_closed=True)
    assert _files_under(home) == before
    assert load_user_config_effective() == (good if recovery != "none" else {})
    corrupt, = list_config_backups(path, "corrupt")
    assert corrupt.read_bytes() == path.read_bytes()
    assert not (home / "SOUL.md").exists()


def test_read_only_corrupt_diagnostics_do_not_write_profile_logs(homes, capsys):
    import logging
    from hermes_cli import config_read_errors
    from hermes_cli.config_effective import load_user_config_effective

    home, _ = homes
    _write(home / "config.yaml", "database: [unterminated")
    handler = logging.FileHandler(home / "config-errors.log")
    config_read_errors.logger.addHandler(handler)
    before = _files_under(home)
    try:
        assert load_user_config_effective(read_only=True) == {}
        handler.flush()
        assert _files_under(home) == before
        assert config_read_errors.get_active_config_parse_failure() is not None
        assert "settings file" in capsys.readouterr().err
    finally:
        config_read_errors.logger.removeHandler(handler)
        handler.close()


def test_read_only_missing_config_still_applies_managed_layer(homes):
    from hermes_cli.config_effective import load_user_config_effective

    home, managed = homes
    _write(managed / "config.yaml", MANAGED_YAML)
    before = _files_under(home)
    assert load_user_config_effective(read_only=True) == {
        "model": {"base_url": "https://managed.example"}, "display": {"skin": "managed-skin"},
    }
    assert _files_under(home) == before
    assert not (home / "SOUL.md").exists()


def test_read_only_profile_env_refs_do_not_borrow_launch_values_or_write(homes, monkeypatch):
    import agent.secret_scope as ss
    from hermes_cli.config_effective import load_user_config_effective
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override

    home, _ = homes
    monkeypatch.setenv("SLACK_MCP_CLIENT_SECRET", "launch-value")
    monkeypatch.setattr(ss, "_MULTIPLEX_ACTIVE", True)
    monkeypatch.setattr(ss, "_AUTO_PINNED_HOME", None)
    for name, secret in [("a", "profile-a"), ("b", "profile-b"), ("missing", None)]:
        profile = home / "profiles" / name
        profile.mkdir(parents=True)
        _write(profile / "config.yaml", "model:\n  api_key: ${SLACK_MCP_CLIENT_SECRET}\n")
        if secret:
            (profile / ".env").write_text(f"SLACK_MCP_CLIENT_SECRET={secret}\n", encoding="utf-8")
        token = set_hermes_home_override(str(profile))
        before = _files_under(home)
        try:
            for _ in range(2):  # cold and warm use the same profile-aware expansion.
                assert load_user_config_effective(read_only=True)["model"]["api_key"] == (
                    secret or "${SLACK_MCP_CLIENT_SECRET}")
        finally:
            reset_hermes_home_override(token)
        assert _files_under(home) == before
        assert not (profile / "backups").exists()
        assert not (profile / "SOUL.md").exists()
