"""Tests for hermes_cli.config_store (Step 5 of #151791)."""

from __future__ import annotations

import os

import pytest

from hermes_cli import config as cfg
from hermes_cli import config_effective, config_strict_read
from hermes_cli.config_backend import versioned_cache_entry
from hermes_cli.config_env_refs import env_snapshot_current
from hermes_cli.config_read_errors import FailedConfigRead
from hermes_cli.config_store import ConfigLayer, ConfigStore, OnReadError


@pytest.fixture(autouse=True)
def _clean_caches(monkeypatch):
    ConfigStore.clear_all_caches()
    monkeypatch.delenv("HERMES_IGNORE_USER_CONFIG", raising=False)
    monkeypatch.delenv("HERMES_MANAGED_DIR", raising=False)
    yield
    ConfigStore.clear_all_caches()


def test_versioned_cache_entry_and_env_snapshot_current(monkeypatch):
    cache = {"/p/config.yaml": (10, 20, "payload", {"A": "1"})}
    assert versioned_cache_entry(cache, "/p/config.yaml", (10, 20)) == ("payload", {"A": "1"})
    assert versioned_cache_entry(cache, "/p/config.yaml", (10, 21)) is None
    assert versioned_cache_entry(cache, "/p/config.yaml", None) is None
    assert versioned_cache_entry(cache, "/missing", (10, 20)) is None

    monkeypatch.setenv("CS_SNAP_TEST", "hello")
    assert env_snapshot_current({"CS_SNAP_TEST": "hello"}) is True
    assert env_snapshot_current({"CS_SNAP_TEST": "world"}) is False


def test_config_store_for_home_reads_all_three_layers_without_mutating_hermes_home(tmp_path, monkeypatch):
    active_home = tmp_path / "active"
    other_home = tmp_path / "other"
    active_home.mkdir()
    other_home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(active_home))
    monkeypatch.delenv("CS_EXPAND_VAL", raising=False)

    (active_home / "config.yaml").write_text("model:\n  default: active-model\n", encoding="utf-8")
    (other_home / ".env").write_text("CS_EXPAND_VAL=expanded-from-other-env\n", encoding="utf-8")
    (other_home / "config.yaml").write_text(
        "model:\n  default: other-model\nterminal:\n  cwd: ${CS_EXPAND_VAL}\n",
        encoding="utf-8",
    )

    store = ConfigStore.for_home(other_home)
    assert store.home == other_home
    assert store.config_path == other_home / "config.yaml"
    assert store.exists() is True
    assert store.version_or_none() is not None

    raw = store.read(ConfigLayer.RAW, on_error=OnReadError.EMPTY)
    assert raw["model"]["default"] == "other-model"
    assert raw["terminal"]["cwd"] == "${CS_EXPAND_VAL}"  # unexpanded
    assert "display" not in raw  # no DEFAULT_CONFIG

    effective = store.read(ConfigLayer.EFFECTIVE)
    assert effective["model"]["default"] == "other-model"
    assert effective["terminal"]["cwd"] == "expanded-from-other-env"
    assert "display" not in effective  # no DEFAULT_CONFIG

    merged = store.read(ConfigLayer.MERGED)
    assert merged["model"]["default"] == "other-model"
    assert merged["terminal"]["cwd"] == "expanded-from-other-env"
    assert "display" in merged  # DEFAULT_CONFIG merged

    # Reading another profile's store must not create backups/ inside that profile.
    assert not (other_home / "backups").exists()
    # Active store remains untouched.
    assert ConfigStore.active().read(ConfigLayer.MERGED)["model"]["default"] == "active-model"


def test_config_store_active_matches_legacy_facades_and_readonly_identity(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    (home / "config.yaml").write_text("model:\n  default: facade-model\n", encoding="utf-8")

    store = ConfigStore.active()
    assert store.read(ConfigLayer.MERGED) == cfg.load_config()
    assert store.read(ConfigLayer.RAW, on_error=OnReadError.EMPTY) == cfg.read_raw_config()
    assert store.read(ConfigLayer.RAW, on_error=OnReadError.RAISE) == cfg.require_readable_config_before_write()
    assert store.read(ConfigLayer.EFFECTIVE) == config_effective.load_user_config_effective()
    assert store.read(ConfigLayer.RAW, on_error=OnReadError.RECOVER) == config_effective.load_user_config_raw_last_good()
    assert store.read_unbuffered() == cfg.read_user_config_raw()

    # Readonly merged returns the same cached dict object across repeated calls; mutable returns a fresh copy.
    ro1 = store.read(ConfigLayer.MERGED, readonly=True)
    ro2 = cfg.load_config_readonly()
    mut = store.read(ConfigLayer.MERGED, readonly=False)
    assert ro1 is ro2
    assert mut is not ro1


def test_config_store_error_policies_on_corrupt_yaml(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    config_file = home / "config.yaml"
    config_file.write_text("model:\n  default: last-good-model\n", encoding="utf-8")

    store = ConfigStore.active()
    # Seed last-good caches before corrupting the file.
    assert store.read(ConfigLayer.MERGED)["model"]["default"] == "last-good-model"
    assert store.read(ConfigLayer.EFFECTIVE)["model"]["default"] == "last-good-model"

    config_file.write_text(":::not valid yaml::: [\n", encoding="utf-8")
    # Bump mtime so the signature changes even within the same tick.
    st = config_file.stat()
    os.utime(config_file, ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000_000))

    # RAW + RAISE fails closed with RuntimeError (_refuse_overwrite).
    with pytest.raises(RuntimeError, match="formatting error"):
        store.read(ConfigLayer.RAW, on_error=OnReadError.RAISE)

    # Seed a cached FailedConfigRead via MERGED + RECOVER, then verify MERGED + RAISE still raises
    # directly (no TOCTOU, no stale fallback).
    recovered = store.read(ConfigLayer.MERGED, on_error=OnReadError.RECOVER)
    assert isinstance(recovered, FailedConfigRead)
    assert recovered["model"]["default"] == "last-good-model"
    with pytest.raises(Exception):
        store.read(ConfigLayer.MERGED, on_error=OnReadError.RAISE)

    # EFFECTIVE + RAISE fails closed.
    with pytest.raises(Exception):
        store.read(ConfigLayer.EFFECTIVE, on_error=OnReadError.RAISE)

    # RAW + EMPTY returns FailedConfigRead (empty dict subclass).
    raw_empty = store.read(ConfigLayer.RAW, on_error=OnReadError.EMPTY)
    assert isinstance(raw_empty, FailedConfigRead)
    assert raw_empty == {}

    # RAW + RECOVER / EFFECTIVE + RECOVER / MERGED + RECOVER serve last-known-good.
    assert store.read(ConfigLayer.RAW, on_error=OnReadError.RECOVER)["model"]["default"] == "last-good-model"
    assert store.read(ConfigLayer.EFFECTIVE, on_error=OnReadError.RECOVER)["model"]["default"] == "last-good-model"
    assert store.read(ConfigLayer.MERGED, on_error=OnReadError.RECOVER)["model"]["default"] == "last-good-model"


def test_config_store_for_home_isolates_secrets_across_profiles(tmp_path, monkeypatch):
    """Reading profile B via ConfigStore.for_home(B) inside profile A's scope must expand ${VAR}
    from B's own .env, never A's secret scope, and must not poison B's last-known-good fallback."""
    from agent.runtime_scope import bind_profile_scope

    home_a = tmp_path / "profile_a"
    home_b = tmp_path / "profile_b"
    home_a.mkdir()
    home_b.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home_a))
    monkeypatch.delenv("CS_SECRET_KEY", raising=False)

    (home_a / ".env").write_text("CS_SECRET_KEY=secret-A\n", encoding="utf-8")
    (home_b / ".env").write_text("CS_SECRET_KEY=secret-B\n", encoding="utf-8")
    (home_a / "config.yaml").write_text("model:\n  api_key: ${CS_SECRET_KEY}\n", encoding="utf-8")
    (home_b / "config.yaml").write_text("model:\n  api_key: ${CS_SECRET_KEY}\n", encoding="utf-8")

    with bind_profile_scope(home_a, hydrate_secrets=False):
        b_merged = ConfigStore.for_home(home_b).read(ConfigLayer.MERGED)
        b_effective = ConfigStore.for_home(home_b).read(ConfigLayer.EFFECTIVE)
        assert b_merged["model"]["api_key"] == "secret-B"
        assert b_effective["model"]["api_key"] == "secret-B"
        assert not (home_b / "backups").exists()

    # Corrupt B and verify B's own recovery never serves A's secret.
    cfg_b = home_b / "config.yaml"
    cfg_b.write_text(":::broken [\n", encoding="utf-8")
    st = cfg_b.stat()
    os.utime(cfg_b, ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000_000))
    with bind_profile_scope(home_b, hydrate_secrets=False):
        recovered = ConfigStore.active().read(ConfigLayer.MERGED)
        assert recovered["model"]["api_key"] == "secret-B"


def test_config_store_consistent_under_ignore_user_config_and_worker_snapshot(tmp_path, monkeypatch):
    from agent import safe_worker_policy

    root = tmp_path / "root"
    other = tmp_path / "other"
    root.mkdir()
    other.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(root))
    (root / "config.yaml").write_text("model:\n  default: root-live\n", encoding="utf-8")
    (other / "config.yaml").write_text("model:\n  default: other-live\n", encoding="utf-8")

    # Under HERMES_IGNORE_USER_CONFIG=1, both EFFECTIVE and MERGED ignore user config.yaml.
    monkeypatch.setenv("HERMES_IGNORE_USER_CONFIG", "1")
    assert "model" not in ConfigStore.for_home(other).read(ConfigLayer.EFFECTIVE)
    assert ConfigStore.for_home(other).read(ConfigLayer.MERGED)["model"] != {"default": "other-live"}
    monkeypatch.delenv("HERMES_IGNORE_USER_CONFIG", raising=False)

    # Inside a managed worker serving root: root().read_unbuffered() returns snapshot, not live disk;
    # behavioral for_home(other) refuses cross-profile reads, while explicit-path strict write guard
    # (RAW + RAISE) still reads the live file on disk for 3-way save rebasing and staged files.
    snap = {"model": {"default": "worker-frozen"}}
    monkeypatch.setattr(safe_worker_policy, "worker_config_snapshot", lambda: snap)
    assert ConfigStore.root().read_unbuffered() == snap
    assert ConfigStore.for_home(root).read("merged")["model"]["default"] == "worker-frozen"
    assert cfg.require_readable_config_before_write(root / "config.yaml") == {"model": {"default": "root-live"}}
    assert cfg.require_readable_config_before_write(other / "config.yaml") == {"model": {"default": "other-live"}}
    with pytest.raises(PermissionError):
        ConfigStore.for_home(other).read(ConfigLayer.MERGED)
    with pytest.raises(PermissionError):
        ConfigStore.for_home(other).read(ConfigLayer.EFFECTIVE)
    with pytest.raises(PermissionError):
        ConfigStore.for_home(other).read(ConfigLayer.RAW, on_error=OnReadError.EMPTY)
    with pytest.raises(PermissionError):
        ConfigStore.for_home(other).read_unbuffered()

    # Inside a managed worker serving a named profile: root().read_unbuffered() raises RootConfigUnavailable.
    monkeypatch.setenv("HERMES_HOME", str(other))
    monkeypatch.setattr("hermes_constants.get_default_hermes_root", lambda: root)
    with pytest.raises(config_effective.RootConfigUnavailable):
        ConfigStore.root().read_unbuffered()


def test_config_store_invalidate_and_clear_all_caches(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    config_file = home / "config.yaml"
    config_file.write_text("model:\n  default: cached-model\n", encoding="utf-8")

    store = ConfigStore.active()
    store.read(ConfigLayer.MERGED)
    store.read(ConfigLayer.EFFECTIVE)
    store.read(ConfigLayer.RAW, on_error=OnReadError.EMPTY)
    store.read(ConfigLayer.RAW, on_error=OnReadError.RAISE)

    path_key = str(config_file)
    assert path_key in cfg._LOAD_CONFIG_CACHE
    assert path_key in cfg._RAW_CONFIG_CACHE
    assert path_key in config_effective._EFFECTIVE_CACHE
    assert path_key in config_strict_read._STRICT_READ_CACHE

    store.invalidate()
    assert path_key not in cfg._LOAD_CONFIG_CACHE
    assert path_key not in cfg._RAW_CONFIG_CACHE
    assert path_key not in config_effective._EFFECTIVE_CACHE
    assert path_key not in config_strict_read._STRICT_READ_CACHE


def test_config_store_root_matches_load_root_config(tmp_path, monkeypatch):
    root = tmp_path / "root"
    root.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(root))
    (root / "config.yaml").write_text("model:\n  default: root-model\n", encoding="utf-8")

    assert ConfigStore.root().read(ConfigLayer.MERGED)["model"]["default"] == "root-model"
    assert config_effective.load_root_config()["model"]["default"] == "root-model"


def test_config_store_rejects_invalid_combinations():
    store = ConfigStore.active()
    with pytest.raises(ValueError, match="home or config_path"):
        ConfigStore(home="/tmp/a", config_path="/tmp/a/config.yaml")
    with pytest.raises(ValueError, match="MERGED"):
        store.read(ConfigLayer.MERGED, on_error=OnReadError.EMPTY)
    with pytest.raises(ValueError, match="EFFECTIVE"):
        store.read(ConfigLayer.EFFECTIVE, on_error=OnReadError.EMPTY)
