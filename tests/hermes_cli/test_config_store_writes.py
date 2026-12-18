"""Tests for key-level writes on ConfigStore (#151791 Step 6) and atomic multi-key YAML patching."""

from __future__ import annotations

from pathlib import Path

import hermes_yaml as yaml
import pytest

from hermes_cli import config as cfg
from hermes_cli import managed_scope
from hermes_cli.config_backend import (
    Changes,
    ConfigIgnoredError,
    ConfigLockedError,
    ConfigValueError,
    ConfigVersionConflictError,
    write_changes,
)
from hermes_cli.config_effective import RootConfigUnavailable
from hermes_cli.config_store import ConfigLayer, ConfigStore


@pytest.fixture
def isolated_home(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.delenv("HERMES_IGNORE_USER_CONFIG", raising=False)
    monkeypatch.delenv("HERMES_MANAGED_DIR", raising=False)
    ConfigStore.clear_all_caches()
    yield home
    ConfigStore.clear_all_caches()


@pytest.mark.platforms("linux")
@pytest.mark.parametrize("writer", ["store", "raw"])
@pytest.mark.parametrize("launch, marker, container", [
    ("true", None, False), ("home-manager", None, False), ("", None, False),
    ("", "nixos", False), ("home-manager", "nixos", False), ("", "home-manager", False),
    ("true", None, True),
])
def test_cross_profile_config_modes(isolated_home, monkeypatch, writer, launch, marker, container):
    import hermes_constants
    from hermes_cli.config_backend import write_config_key

    monkeypatch.setenv("HERMES_MANAGED", launch)
    monkeypatch.setattr(cfg, "_container_or_chmod_skipped", lambda: container)
    monkeypatch.setattr(hermes_constants, "_container_or_chmod_skipped", lambda: container)
    if launch:
        (isolated_home / ".managed").write_text(launch)
    target = isolated_home / "profiles" / "shared"
    target.mkdir(parents=True)
    if marker:
        (target / ".managed").write_text(marker)
    path = target / "config.yaml"
    path.write_text("model: test/model\n")
    initial = 0o664 if writer == "raw" and marker != "nixos" else 0o660
    path.chmod(initial)
    expected = initial if marker or container else (0o600 if writer == "store" else 0o660)

    for value in ("concise", "helpful"):
        if writer == "store":
            ConfigStore.for_home(target).set_key("display.personality", value)
        else:
            write_config_key(path, "display.personality", value)
        assert yaml.safe_load(path.read_text())["display"]["personality"] == value
        assert path.stat().st_mode & 0o777 == expected


def test_patch_keys_single_atomic_write_preserves_comments_and_env_refs(isolated_home, monkeypatch):
    """Multi-key patch_keys writes once atomically, keeps comments and ${VAR} untouched, and evicts caches."""
    config_path = isolated_home / "config.yaml"
    config_path.write_text(
        "# Top banner comment\n"
        "model:\n"
        "  default: old/model  # inline comment\n"
        "  api_key: ${OPENAI_API_KEY}\n"
        "display:\n"
        "  skin: default\n"
        "  obsolete: drop-me\n",
        encoding="utf-8",
    )

    store = ConfigStore.active()
    # Warm every in-process read cache before patching.
    assert store.read(ConfigLayer.MERGED)["model"]["default"] == "old/model"
    assert store.read(ConfigLayer.RAW)["display"]["obsolete"] == "drop-me"

    replace_calls = 0
    import utils.files as uf

    real_dump = uf._roundtrip_dump

    def counted_dump(*args, **kwargs):
        nonlocal replace_calls
        replace_calls += 1
        return real_dump(*args, **kwargs)

    monkeypatch.setattr(uf, "_roundtrip_dump", counted_dump)

    store.patch_keys(
        set_keys={"model.default": "new/model", "display.skin": "noir", "webapp.enabled": True},
        unset_keys=("display.obsolete",),
    )

    assert replace_calls == 1, "multi-key patch must perform exactly one atomic dump"
    text = config_path.read_text(encoding="utf-8")
    assert "# Top banner comment" in text
    assert "# inline comment" in text
    assert "${OPENAI_API_KEY}" in text

    reloaded = yaml.safe_load(text)
    assert reloaded["model"]["default"] == "new/model"
    assert reloaded["model"]["api_key"] == "${OPENAI_API_KEY}"
    assert reloaded["display"] == {"skin": "noir"}
    assert reloaded["webapp"] == {"enabled": True}

    # In-process caches were evicted immediately.
    assert store.read(ConfigLayer.MERGED)["model"]["default"] == "new/model"
    assert "obsolete" not in store.read(ConfigLayer.RAW)["display"]


def test_set_key_explicit_none_writes_yaml_null_while_unset_removes(isolated_home):
    """set_key(..., None) stores YAML null (explicit masking); unset_key deletes the key."""
    config_path = isolated_home / "config.yaml"
    config_path.write_text("display:\n  skin: noir\n  theme: dark\n", encoding="utf-8")

    store = ConfigStore.active()
    store.set_key("display.skin", None)
    data = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    assert "skin" in data["display"]
    assert data["display"]["skin"] is None
    assert data["display"]["theme"] == "dark"

    store.unset_key("display.skin")
    data_after = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    assert "skin" not in data_after["display"]
    assert data_after["display"]["theme"] == "dark"


def test_unset_key_on_missing_file_does_not_create_empty_config(isolated_home):
    config_path = isolated_home / "config.yaml"
    assert not config_path.exists()
    ConfigStore.active().unset_key("display.skin")
    assert not config_path.exists()


def test_write_changes_file_backend_preserves_explicit_null(isolated_home):
    """Direct config_backend.write_changes(Changes(set={k: None})) writes null, not delete."""
    config_path = isolated_home / "config.yaml"
    config_path.write_text("display:\n  skin: noir\n", encoding="utf-8")
    write_changes(config_path, Changes(set={"display.skin": None}))
    data = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    assert "skin" in data["display"] and data["display"]["skin"] is None


@pytest.mark.parametrize("bad_key", ["", "   ", " display.skin", ".display", "display.", "display..skin"])
def test_patch_keys_rejects_invalid_key_paths(isolated_home, bad_key):
    config_path = isolated_home / "config.yaml"
    config_path.write_text("display:\n  skin: default\n", encoding="utf-8")
    before = config_path.read_text(encoding="utf-8")

    with pytest.raises(ConfigValueError):
        ConfigStore.active().set_key(bad_key, "x")
    assert config_path.read_text(encoding="utf-8") == before


@pytest.mark.parametrize(("set_key", "unset_key"), [
    ("display.skin", "display.skin"),
    ("display.sections.tools", "display.sections"),
    ("display.sections", "display.sections.tools"),
])
def test_patch_keys_rejects_overlap_between_set_and_unset(isolated_home, set_key, unset_key):
    with pytest.raises(ConfigValueError, match="overlapping key"):
        ConfigStore.active().patch_keys(
            set_keys={set_key: "noir"},
            unset_keys=(unset_key,),
        )


def test_patch_keys_refuses_managed_keys_atomically(isolated_home, tmp_path, monkeypatch):
    """If ANY key in a multi-key batch is managed, nothing is written."""
    managed = tmp_path / "managed"
    managed.mkdir()
    (managed / "config.yaml").write_text("display:\n  skin: corp\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_MANAGED_DIR", str(managed))
    managed_scope.invalidate_managed_cache()

    config_path = isolated_home / "config.yaml"
    config_path.write_text("display:\n  theme: dark\n", encoding="utf-8")
    before = config_path.read_text(encoding="utf-8")

    with pytest.raises(ConfigLockedError) as exc_info:
        ConfigStore.active().patch_keys(
            set_keys={"display.theme": "light", "display.skin": "noir"},
        )
    assert exc_info.value.path == "display.skin"
    assert config_path.read_text(encoding="utf-8") == before

    # Unpinned sibling keys still write cleanly.
    ConfigStore.active().set_key("display.theme", "light")
    assert yaml.safe_load(config_path.read_text(encoding="utf-8"))["display"]["theme"] == "light"


def test_patch_keys_allows_package_manager_install_and_preserves_lkg_and_0600(isolated_home, monkeypatch):
    """Package-manager is_managed() (e.g. NixOS) must not break runtime key writers, and key writes
    must tighten new files to 0600 while preserving _LAST_EXPANDED_CONFIG_BY_PATH."""
    import os
    import stat

    config_path = isolated_home / "config.yaml"
    store = ConfigStore.active()
    store.set_key("display.skin", "noir")
    if os.name == "posix":
        assert stat.S_IMODE(config_path.stat().st_mode) == 0o600

    # Seed _LAST_EXPANDED_CONFIG_BY_PATH via a merged read, then patch another key.
    store.read(ConfigLayer.MERGED)
    assert str(config_path) in cfg._LAST_EXPANDED_CONFIG_BY_PATH
    store.set_key("display.theme", "dark")
    assert str(config_path) in cfg._LAST_EXPANDED_CONFIG_BY_PATH

    # Package-manager managed install still lets cli.save_config_value / ConfigStore.set_key persist.
    monkeypatch.setattr(cfg, "is_managed", lambda: True)
    from cli import save_config_value

    assert save_config_value("display.busy_input_mode", "queue") is True
    assert yaml.safe_load(config_path.read_text(encoding="utf-8"))["display"]["busy_input_mode"] == "queue"


def test_patch_keys_refuses_ignored_and_corrupt_config(isolated_home, monkeypatch):
    config_path = isolated_home / "config.yaml"
    config_path.write_text("display:\n  skin: default\n", encoding="utf-8")

    monkeypatch.setenv("HERMES_IGNORE_USER_CONFIG", "1")
    with pytest.raises(ConfigIgnoredError):
        ConfigStore.active().set_key("display.skin", "noir")
    monkeypatch.delenv("HERMES_IGNORE_USER_CONFIG")

    corrupt = "display: [unterminated\n"
    config_path.write_text(corrupt, encoding="utf-8")
    with pytest.raises(RuntimeError, match="has a formatting error"):
        ConfigStore.active().set_key("display.skin", "noir")
    assert config_path.read_text(encoding="utf-8") == corrupt


def test_patch_keys_worker_and_root_isolation(tmp_path, monkeypatch):
    from agent import safe_worker_policy

    root = tmp_path / "root"
    named = tmp_path / "named"
    root.mkdir()
    named.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(named))
    monkeypatch.setattr("hermes_constants.get_default_hermes_root", lambda: root)
    monkeypatch.setattr(safe_worker_policy, "worker_config_snapshot", lambda: {"model": {"default": "frozen"}})

    with pytest.raises(RootConfigUnavailable):
        ConfigStore.root().set_key("display.skin", "noir")
    with pytest.raises(PermissionError):
        ConfigStore.for_home(root).set_key("display.skin", "noir")


def test_migrated_callers_preserve_unrelated_sections_and_comments(isolated_home):
    """write_platform_config_field, plugins_cmd._write_config_value, and webapp_access._write_config
    all edit only their target keys in place without rewriting unrelated config or comments."""
    from hermes_cli import plugins_cmd, webapp_access

    config_path = isolated_home / "config.yaml"
    config_path.write_text(
        "# Keep my comment\n"
        "model:\n"
        "  default: custom/model\n"
        "  api_key: ${MY_KEY}\n",
        encoding="utf-8",
    )

    cfg.write_platform_config_field("telegram", "enabled", True)
    plugins_cmd._write_config_value("context", "engine", "lcm")
    webapp_access._write_config(enabled=True, host="127.0.0.1", port=9123, public_url="https://x.test")
    webapp_access._write_config(enabled=True, host="127.0.0.1", port=9123, public_url="")
    webapp_access.turn_off()

    text = config_path.read_text(encoding="utf-8")
    assert "# Keep my comment" in text
    assert "${MY_KEY}" in text
    data = yaml.safe_load(text)
    assert data["platforms"]["telegram"]["enabled"] is True
    assert data["context"]["engine"] == "lcm"
    assert data["webapp"]["enabled"] is False
    assert data["webapp"]["host"] == "127.0.0.1"
    assert data["webapp"]["port"] == 9123
    assert "public_url" not in data["webapp"]


def test_patch_keys_noop_skips_disk_rewrite(isolated_home, monkeypatch):
    """Setting keys to their existing values skips dumping/replacing config.yaml (Codex edit.rs pattern)."""
    config_path = isolated_home / "config.yaml"
    config_path.write_text("display:\n  skin: noir\n  enabled: true\n", encoding="utf-8")
    before_stat = config_path.stat()

    import utils.files as uf

    dumps = 0
    real_dump = uf._roundtrip_dump

    def counted_dump(*args, **kwargs):
        nonlocal dumps
        dumps += 1
        return real_dump(*args, **kwargs)

    monkeypatch.setattr(uf, "_roundtrip_dump", counted_dump)

    store = ConfigStore.active()
    store.patch_keys(set_keys={"display.skin": "noir", "display.enabled": True}, unset_keys=("display.missing",))
    assert dumps == 0
    assert config_path.stat().st_ino == before_stat.st_ino

    # Strict bool vs int check: 1 != True must still write.
    store.set_key("display.enabled", 1)
    assert dumps == 1
    assert yaml.safe_load(config_path.read_text(encoding="utf-8"))["display"]["enabled"] == 1


def test_patch_keys_expected_version_cas(isolated_home):
    """Optimistic CAS via expected_version refuses stale writes without modifying disk."""
    store = ConfigStore.active()
    assert store.cas_version() is None

    # Creating from absent succeeds when expected_version=None, fails on non-None.
    with pytest.raises(ConfigVersionConflictError) as exc_info:
        store.patch_keys(set_keys={"display.skin": "noir"}, expected_version=("stale",))
    assert exc_info.value.code == "config_version_conflict"
    assert not (isolated_home / "config.yaml").exists()

    store.patch_keys(set_keys={"display.skin": "noir"}, expected_version=None)
    v1 = store.cas_version()
    assert v1 is not None

    # Concurrent update advances the version; stale caller using v1 is refused cleanly.
    store.set_key("display.theme", "dark")
    with pytest.raises(ConfigVersionConflictError):
        store.patch_keys(set_keys={"display.skin": "light"}, expected_version=v1)
    data = yaml.safe_load((isolated_home / "config.yaml").read_text(encoding="utf-8"))
    assert data["display"] == {"skin": "noir", "theme": "dark"}

    # Fresh version succeeds.
    store.patch_keys(set_keys={"display.skin": "light"}, expected_version=store.cas_version())
    assert yaml.safe_load((isolated_home / "config.yaml").read_text(encoding="utf-8"))["display"]["skin"] == "light"


def test_patch_keys_expected_version_refused_on_remote_backend(isolated_home, monkeypatch):
    """Non-file backends reject expected_version explicitly instead of silently retrying stale edits."""
    from hermes_cli import config_backend as cb

    monkeypatch.setattr(cb, "supports_file_tooling", lambda: False)
    with pytest.raises(cb.ConfigWriteError) as exc_info:
        ConfigStore.active().patch_keys(set_keys={"display.skin": "noir"}, expected_version=("etag1",))
    assert exc_info.value.code == "config_cas_unsupported"


def test_patch_keys_preserves_symlink_target(isolated_home, tmp_path):
    """Writing through a symlinked config.yaml updates the target, preserves the symlink and ${VAR}."""
    dotfiles = tmp_path / "dotfiles"
    dotfiles.mkdir()
    real_cfg = dotfiles / "hermes.yaml"
    real_cfg.write_text("# dotfiles\nmodel:\n  api_key: ${SECRET_KEY}\n", encoding="utf-8")
    link = isolated_home / "config.yaml"
    try:
        link.symlink_to(real_cfg)
    except OSError:
        pytest.skip("symlinks unavailable on this platform")

    ConfigStore.active().set_key("display.skin", "noir")
    assert link.is_symlink()
    text = real_cfg.read_text(encoding="utf-8")
    assert "# dotfiles" in text
    assert "${SECRET_KEY}" in text
    assert yaml.safe_load(text)["display"]["skin"] == "noir"
    assert (dotfiles / "hermes.yaml.lock").exists()


def test_patch_keys_cross_process_concurrent_writers_never_drop_keys(isolated_home):
    """Two real OS processes concurrently patching distinct keys serialize via _config_file_lock."""
    import os
    import subprocess
    import sys

    config_path = isolated_home / "config.yaml"
    config_path.write_text("seed: true\n", encoding="utf-8")
    script = (
        "import sys; from hermes_cli.config_store import ConfigStore; "
        "prefix = sys.argv[1]; s = ConfigStore.active(); "
        "[s.set_key(f'workers.{prefix}.k{i}', i) for i in range(10)]"
    )
    repo_root = str(Path(__file__).resolve().parents[2])
    env = {
        **os.environ,
        "HERMES_HOME": str(isolated_home),
        "PYTHONPATH": repo_root + (os.pathsep + os.environ["PYTHONPATH"] if os.environ.get("PYTHONPATH") else ""),
    }
    p1 = subprocess.Popen([sys.executable, "-c", script, "proc_a"], env=env)
    p2 = subprocess.Popen([sys.executable, "-c", script, "proc_b"], env=env)
    assert p1.wait(timeout=30) == 0
    assert p2.wait(timeout=30) == 0

    data = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    assert data["seed"] is True
    assert data["workers"]["proc_a"] == {f"k{i}": i for i in range(10)}
    assert data["workers"]["proc_b"] == {f"k{i}": i for i in range(10)}
