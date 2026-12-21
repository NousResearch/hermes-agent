"""Tests for HomeLayout (#151791 Step 10)."""

from __future__ import annotations

import os
import stat
from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

from hermes_cli.config_store import ConfigLayer, ConfigStore
from hermes_cli.home_layout import HomeLayout
from hermes_constants import (
    hermes_home_key,
    mark_named_profile_deleted,
    reset_hermes_home_override,
    set_hermes_home_override,
)


def test_construction_is_pure_zero_io_and_frozen(tmp_path):
    """Constructing HomeLayout never touches disk, never creates dirs, and is immutable."""
    missing = tmp_path / "does-not-exist"
    layout = HomeLayout.for_home(missing)

    assert layout.home == missing
    assert not missing.exists()

    # Accessing every pure path property performs zero filesystem creation.
    paths = [
        layout.config_file,
        layout.env_file,
        layout.op_env_file,
        layout.auth_file,
        layout.soul_file,
        layout.proxy_token_file,
        layout.backups_dir,
        layout.config_backups_dir,
        layout.vault_dir,
        layout.mcp_tokens_dir,
        layout.state_db,
        layout.sessions_dir,
        layout.memories_dir,
        layout.skills_dir,
        layout.plugins_dir,
        layout.skins_dir,
        layout.hooks_dir,
        layout.cron_dir,
        layout.webapp_dir,
        layout.browser_profile_dir,
        layout.sticker_cache_file,
        layout.cache_dir,
        layout.scratch_dir(),
        layout.logs_dir,
        layout.curator_logs_dir,
        layout.runtime_dir,
        layout.connector_downloads_dir,
        layout.profiles_dir,
        layout.tombstone_file,
    ]
    assert all(isinstance(p, Path) for p in paths)
    assert not missing.exists()

    with pytest.raises(FrozenInstanceError):
        layout.home = tmp_path  # type: ignore[misc]  # ty: ignore[invalid-assignment]


def test_active_tracks_context_override_dynamically(tmp_path, monkeypatch):
    """HomeLayout.active() never freezes HERMES_HOME at import time (Claude Code #81278 invariant)."""
    home_a = tmp_path / "home-a"
    home_b = tmp_path / "home-b"
    home_a.mkdir()
    home_b.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home_a))

    assert HomeLayout.active().config_file == home_a / "config.yaml"

    token = set_hermes_home_override(home_b)
    try:
        active = HomeLayout.active()
        assert active.home == home_b
        assert active.config_file == home_b / "config.yaml"
        assert active.env_file == home_b / ".env"
    finally:
        reset_hermes_home_override(token)

    assert HomeLayout.active().home == home_a


def test_symlinked_home_preserves_logical_spelling_with_canonical_key(tmp_path):
    """Logical home keeps symlink spelling while home_key canonicalizes (Codex #39504/#39732)."""
    real_home = tmp_path / "real-hermes"
    real_home.mkdir()
    link_home = tmp_path / "link-hermes"
    try:
        link_home.symlink_to(real_home)
    except OSError:
        pytest.skip("symlinks unavailable on this platform")

    via_link = HomeLayout.for_home(link_home)
    via_real = HomeLayout.for_home(real_home)

    assert via_link.home == link_home
    assert via_link.config_file == link_home / "config.yaml"
    assert via_link.home_key == via_real.home_key == hermes_home_key(real_home)


def test_for_profile_and_root_shared_profiles_dir(tmp_path, monkeypatch):
    """Named profiles resolve under <root>/profiles/<name> and share root's profiles_dir."""
    root = tmp_path / "hermes-root"
    root.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(root))

    default_layout = HomeLayout.for_profile("default", root=root)
    assert default_layout.home == root
    assert not default_layout.is_named_profile
    assert default_layout.profile_name == "default"

    work = HomeLayout.for_profile("work", root=root)
    assert work.home == root / "profiles" / "work"
    assert work.is_named_profile
    assert work.profile_name == "work"
    assert work.root_home == root
    assert work.profiles_dir == root / "profiles"

    # Explicit root different from process HERMES_HOME still identifies "default".
    other_root = tmp_path / "other-install"
    other_root.mkdir()
    other_default = HomeLayout.for_profile("default", root=other_root)
    assert other_default.home == other_root
    assert other_default.root_home == other_root
    assert other_default.profile_name == "default"
    assert not other_default.is_named_profile
    assert other_default.profiles_dir == other_root / "profiles"

    # Reject path traversal and invalid profile names fail-closed.
    for bad in ("", "../escape", "a/b", "bad name"):
        with pytest.raises(ValueError):
            HomeLayout.for_profile(bad, root=root)


def test_evictable_cache_pairs_never_include_credential_or_protected_stores():
    """CACHE_DIR_PAIRS must stay strictly disjoint from credential/protected subpaths."""
    from hermes_cli.home_data_layout import CREDENTIAL_STORE_DIRS, HERMES_PROTECTED_SUBPATHS

    protected = set(CREDENTIAL_STORE_DIRS) | set(HERMES_PROTECTED_SUBPATHS)
    for key, (new_subpath, old_name) in HomeLayout.CACHE_DIR_PAIRS.items():
        assert new_subpath not in protected, f"CACHE_DIR_PAIRS[{key!r}] new_subpath is protected"
        assert old_name not in protected, f"CACHE_DIR_PAIRS[{key!r}] old_name is protected"


def test_migrated_facades_match_home_layout_and_honor_hermes_constants_monkeypatch(tmp_path, monkeypatch):
    """Migrated facades stay in lockstep with HomeLayout and honor call-time monkeypatches."""
    import hermes_constants
    from hermes_cli import config as cfg, config_backups, web_server_messaging
    from hermes_cli.web_routers.files import _chat_image_dir

    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    layout = HomeLayout.for_home(home)

    assert cfg.get_config_path() == layout.config_file
    assert cfg.get_env_path() == layout.env_file
    assert config_backups.backups_dir(layout.config_file) == layout.config_backups_dir
    assert _chat_image_dir(home) == layout.image_cache_dir
    assert web_server_messaging._whatsapp_session_path() == layout.whatsapp_session_dir

    # Call-time lookup ensures patching hermes_constants.get_default_hermes_root takes effect.
    alt_root = tmp_path / "alt-root"
    monkeypatch.setattr(hermes_constants, "get_default_hermes_root", lambda *, home=None: alt_root)
    assert ConfigStore.root().config_path == alt_root / "config.yaml"


def test_legacy_dir_pairs_respect_populated_vs_empty_legacy_dirs(tmp_path):
    """Empty legacy dirs do not shadow new subpaths; populated legacy dirs win (#27602)."""
    home = tmp_path / "home"
    home.mkdir()
    layout = HomeLayout.for_home(home)

    # Absent legacy dir -> new subpath.
    assert layout.image_cache_dir == home / "cache" / "images"
    assert layout.pairing_dir == home / "platforms" / "pairing"

    # Empty legacy stub -> still new subpath.
    (home / "image_cache").mkdir()
    assert layout.image_cache_dir == home / "cache" / "images"

    # Populated legacy dir -> legacy path wins.
    (home / "image_cache" / "a.png").write_bytes(b"png")
    assert layout.image_cache_dir == home / "image_cache"

    # media_cache_dirs returns all 5 host media caches in canonical order.
    media = layout.media_cache_dirs()
    assert len(media) == 5
    assert media[0] == home / "image_cache"
    assert media[1:] == (
        home / "cache" / "audio",
        home / "cache" / "videos",
        home / "cache" / "documents",
        home / "cache" / "screenshots",
    )


def test_layout_and_config_store_composition(tmp_path, monkeypatch):
    """ConfigStore.layout binds cleanly to the store's home (one-directional dependency)."""
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    ConfigStore.clear_all_caches()

    layout = HomeLayout.for_home(home)
    store = ConfigStore.for_home(home)
    assert store.layout == layout

    store.set_key("display.skin", "noir")
    assert layout.config_file.exists()
    assert store.read(ConfigLayer.RAW)["display"]["skin"] == "noir"


def test_initialize_creates_skeleton_and_refuses_tombstoned_profile(tmp_path, monkeypatch):
    """Explicit initialize() creates REQUIRED_SUBDIRS and refuses deleted named profiles."""
    root = tmp_path / "root"
    root.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(root))

    root_layout = HomeLayout.for_home(root)
    ensured: set[str] = set()
    root_layout.initialize(ensured)
    for subdir in HomeLayout.REQUIRED_SUBDIRS:
        assert (root / subdir).is_dir()
    assert root_layout.soul_file.is_file()
    if os.name == "posix":
        assert stat.S_IMODE(root.stat().st_mode) == 0o700

    # A retired/tombstoned named profile must NEVER be resurrected by initialize().
    retired = HomeLayout.for_profile("old-work", root=root)
    mark_named_profile_deleted(retired.home)
    assert not retired.home.exists()
    with pytest.raises(FileNotFoundError):
        retired.initialize()
    assert not retired.home.exists()
