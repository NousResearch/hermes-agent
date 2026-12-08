"""``onboarding.run`` lives in the root profile's config.yaml: unset runs onboarding only on a
machine that never used Hermes, an explicit bool wins, and a backend launched under a named profile reads and writes
the same root file."""

from __future__ import annotations

from pathlib import Path

import pytest

from hermes_cli import onboarding_run, profiles
from hermes_cli.config import read_user_config_raw
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_seed import seed_messages, seed_session


@pytest.fixture
def root(tmp_path, monkeypatch) -> Path:
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(home))
    return home


def _add_chat(home: Path) -> None:
    with open_persistence(profile_scope(home=home)) as store:
        seed_session(store, "old-session", "desktop")
        seed_messages(store, "old-session", {"role": "user", "content": "hello"})


def _launch_under(monkeypatch, root: Path, name: str) -> Path:
    """A pooled backend launched under ``-p <name>``: HERMES_HOME is the profile's home."""
    home = profiles.create_profile(name, no_alias=True)
    monkeypatch.setenv("HERMES_HOME", str(home))
    assert onboarding_run.get_default_hermes_root() == root
    return home


def test_fresh_install_runs(root):
    with open_persistence(profile_scope(home=root)) as store:
        store.ready()  # a boot leaves an empty state.db behind

    assert onboarding_run.should_run() is True


def test_an_empty_session_row_is_not_use(root):
    # Desktop resume and onboarding.start both write a session row before any message.
    with open_persistence(profile_scope(home=root)) as store:
        seed_session(store, "minted", "desktop")

    assert onboarding_run.should_run() is True


def test_root_with_a_chat_does_not_run(root):
    _add_chat(root)

    assert onboarding_run.should_run() is False


def test_a_user_profile_is_history(root):
    profiles.create_profile("work", no_alias=True)
    assert onboarding_run.should_run() is False


def test_a_managed_run_false_wins_on_a_fresh_install(root, tmp_path, monkeypatch):
    # IT can pin onboarding off through the managed overlay; the root file stays unset.
    from hermes_cli import managed_scope

    managed = tmp_path / "managed"
    managed.mkdir()
    (managed / "config.yaml").write_text("onboarding:\n  run: false\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_MANAGED_DIR", str(managed))
    managed_scope.invalidate_managed_cache()

    assert onboarding_run.should_run() is False


def test_explicit_true_runs_despite_history(root):
    _add_chat(root)
    onboarding_run.set_run(True)

    assert onboarding_run.should_run() is True


def test_set_run_false_persists_and_keeps_comments(root):
    (root / "config.yaml").write_text("# my notes\nmodel:\n  default: some-model  # pinned\n", encoding="utf-8")

    onboarding_run.set_run(False)

    text = (root / "config.yaml").read_text(encoding="utf-8-sig")
    assert "# my notes" in text and "# pinned" in text
    assert read_user_config_raw(root / "config.yaml")["model"] == {"default": "some-model"}
    assert onboarding_run.should_run() is False


def test_named_profile_launch_uses_the_root_file(root, monkeypatch):
    work = _launch_under(monkeypatch, root, "work")

    onboarding_run.set_run(True)

    assert read_user_config_raw(root / "config.yaml")["onboarding"]["run"] is True
    assert "run" not in (read_user_config_raw(work / "config.yaml").get("onboarding") or {})
    assert onboarding_run.should_run() is True

    (work / "config.yaml").write_text("onboarding:\n  run: true\n", encoding="utf-8")
    onboarding_run.set_run(False)
    assert onboarding_run.should_run() is False


@pytest.mark.parametrize("step", [None, "invalid", "preferences", "model"])
@pytest.mark.parametrize("run", [True, False])
def test_sessionless_initial_latch_preserves_peer_state(root, step, run):
    from hermes_cli.config import atomic_config_write

    section = {"run": run}
    if step is not None:
        section["step"] = step
    atomic_config_write(root / "config.yaml", {"onboarding": section, "model": {"default": "keep"}})
    before = (root / "config.yaml").read_bytes()

    onboarding_run.set_run(True, sessionless=True)

    config = read_user_config_raw(root / "config.yaml")
    if run:
        expected_step = step if step in ("preferences", "model") else "preferences"
        assert config["onboarding"] == {"run": True, "step": expected_step}
    else:
        assert (root / "config.yaml").read_bytes() == before
    assert config["model"] == {"default": "keep"}


def test_classic_run_again_still_reopens_without_starting_the_guide(root):
    onboarding_run.set_run(False)
    onboarding_run.set_run(True)

    assert onboarding_run.should_run() is True
    assert onboarding_run.guide_progress() == {"step": "preferences", "started": False}


def test_latch_first_install_creating_config_stamps_current_version(root):
    from hermes_cli import post_update
    from hermes_cli.config_defaults import DEFAULT_CONFIG
    from hermes_cli.config_version_stamp import check_config_version

    latest = int(DEFAULT_CONFIG["_config_version"])
    assert onboarding_run.latch_first_install() is True

    config = read_user_config_raw(root / "config.yaml")
    assert config["_config_version"] == latest
    assert config["onboarding"]["run"] is True
    assert check_config_version() == (latest, latest)
    assert post_update.step_migrate_config() == {"ok": True, "skipped": "up-to-date"}


def test_set_run_on_existing_unstamped_config_leaves_version_untouched(root):
    (root / "config.yaml").write_text("model:\n  default: some-model\n", encoding="utf-8")

    onboarding_run.set_run(False)

    config = read_user_config_raw(root / "config.yaml")
    assert "_config_version" not in config
    assert config["onboarding"]["run"] is False


def test_named_profile_root_creation_sends_browser_notice_to_root(root, monkeypatch):
    from hermes_cli.left_core_migration import claim_kept_notices

    work = root / "profiles" / "work"
    work.mkdir(parents=True)
    (root / ".env").write_text("AGENT_BROWSER_PROFILE=rel-profile\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(work))

    onboarding_run.set_run(True)

    assert claim_kept_notices() == []
    monkeypatch.setenv("HERMES_HOME", str(root))
    notices = claim_kept_notices()
    assert len(notices) == 1
    assert "browser.user_data_dir" in notices[0]


def test_set_run_lost_creation_race_preserves_peer_config_version(root, monkeypatch):
    from hermes_cli import config_version_stamp
    from hermes_cli.left_core_migration import claim_kept_notices

    (root / ".env").write_text("AGENT_BROWSER_PROFILE=rel-profile\n", encoding="utf-8")
    real_stamp = config_version_stamp.stamp_new_config

    def _race_peer_create(home, cfg, *, pinned_out=None):
        result = real_stamp(home, cfg, pinned_out=pinned_out)
        (root / "config.yaml").write_text("_config_version: 50\nmodel:\n  default: peer-model\n", encoding="utf-8")
        return result

    monkeypatch.setattr(config_version_stamp, "stamp_new_config", _race_peer_create)

    onboarding_run.set_run(True)

    config = read_user_config_raw(root / "config.yaml")
    assert config["_config_version"] == 50
    assert config["model"] == {"default": "peer-model"}
    assert config["onboarding"]["run"] is True
    assert "browser" not in config
    assert claim_kept_notices() == []


def test_set_run_write_refusal_queues_no_browser_notice(root, monkeypatch):
    from hermes_cli.config_backend import ConfigIgnoredError
    from hermes_cli.left_core_migration import claim_kept_notices

    (root / ".env").write_text("AGENT_BROWSER_PROFILE=rel-profile\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_IGNORE_USER_CONFIG", "1")

    with pytest.raises(ConfigIgnoredError):
        onboarding_run.set_run(True)

    assert not (root / "config.yaml").exists()
    assert claim_kept_notices() == []


@pytest.mark.platforms("posix")
def test_set_run_dangling_symlink_creates_stamped_target_and_keeps_symlink(root, tmp_path):
    from hermes_cli.config_defaults import DEFAULT_CONFIG
    from hermes_cli.left_core_migration import claim_kept_notices

    target_dir = tmp_path / "external"
    target_dir.mkdir()
    target = target_dir / "config.yaml"
    link = root / "config.yaml"
    link.symlink_to(target)
    (root / ".env").write_text(
        "AGENT_BROWSER_ENGINE=lightpanda\nAGENT_BROWSER_PROFILE=rel-profile\n",
        encoding="utf-8",
    )

    onboarding_run.set_run(True)

    assert link.is_symlink()
    assert link.resolve() == target.resolve()
    config = read_user_config_raw(link)
    assert config["_config_version"] == int(DEFAULT_CONFIG["_config_version"])
    assert config["onboarding"]["run"] is True
    assert config["browser"]["engine"] == "lightpanda"
    assert "user_data_dir" in config["browser"]
    notices = claim_kept_notices()
    assert len(notices) == 1
    assert "browser.user_data_dir" in notices[0]


@pytest.mark.platforms("linux", "macos")
def test_set_run_unsupported_hardlink_uses_atomic_noreplace_rename(root, monkeypatch):
    import errno
    import os
    from hermes_cli import config_version_stamp
    from hermes_cli.config_defaults import DEFAULT_CONFIG
    from hermes_cli.left_core_migration import claim_kept_notices

    (root / ".env").write_text(
        "AGENT_BROWSER_ENGINE=lightpanda\nAGENT_BROWSER_PROFILE=rel-profile\n",
        encoding="utf-8",
    )

    def _no_hardlink(src, dst):
        raise OSError(errno.EOPNOTSUPP, "hard links unsupported")

    monkeypatch.setattr(os, "link", _no_hardlink)

    onboarding_run.set_run(True)

    config = read_user_config_raw(root / "config.yaml")
    assert config["_config_version"] == int(DEFAULT_CONFIG["_config_version"])
    assert config["onboarding"]["run"] is True
    assert config["browser"]["engine"] == "lightpanda"
    assert len(claim_kept_notices()) == 1

    # Peer-create race under the same no-hardlink path must still see EEXIST and keep peer's version.
    (root / "config.yaml").unlink()
    real_stamp = config_version_stamp.stamp_new_config

    def _race_peer_create(home, cfg, *, pinned_out=None):
        result = real_stamp(home, cfg, pinned_out=pinned_out)
        (root / "config.yaml").write_text("_config_version: 50\nmodel:\n  default: peer-model\n", encoding="utf-8")
        return result

    monkeypatch.setattr(config_version_stamp, "stamp_new_config", _race_peer_create)
    onboarding_run.set_run(True)

    raced = read_user_config_raw(root / "config.yaml")
    assert raced["_config_version"] == 50
    assert raced["model"] == {"default": "peer-model"}
    assert raced["onboarding"]["run"] is True
    assert claim_kept_notices() == []


@pytest.mark.platforms("linux")
def test_set_run_missing_libc_renameat2_uses_raw_syscall_fallback(root, monkeypatch):
    import ctypes
    import errno
    import os
    from hermes_cli import config_version_stamp
    from hermes_cli.config_defaults import DEFAULT_CONFIG
    from hermes_cli.left_core_migration import claim_kept_notices

    (root / ".env").write_text("AGENT_BROWSER_ENGINE=lightpanda\n", encoding="utf-8")
    real_cdll = ctypes.CDLL
    real_libc = real_cdll(None, use_errno=True)

    class _LibcWithoutRenameat2:
        syscall = real_libc.syscall

    monkeypatch.setattr(os, "link", lambda s, d: (_ for _ in ()).throw(OSError(errno.EOPNOTSUPP, "no hardlinks")))
    monkeypatch.setattr(ctypes, "CDLL", lambda *a, **kw: _LibcWithoutRenameat2())

    onboarding_run.set_run(True)

    config = read_user_config_raw(root / "config.yaml")
    assert config["_config_version"] == int(DEFAULT_CONFIG["_config_version"])
    assert config["onboarding"]["run"] is True
    assert config["browser"]["engine"] == "lightpanda"

    (root / "config.yaml").unlink()
    real_stamp = config_version_stamp.stamp_new_config

    def _race_peer_create(home, cfg, *, pinned_out=None):
        result = real_stamp(home, cfg, pinned_out=pinned_out)
        (root / "config.yaml").write_text("_config_version: 50\nmodel:\n  default: peer-model\n", encoding="utf-8")
        return result

    monkeypatch.setattr(config_version_stamp, "stamp_new_config", _race_peer_create)
    onboarding_run.set_run(True)

    raced = read_user_config_raw(root / "config.yaml")
    assert raced["_config_version"] == 50
    assert raced["model"] == {"default": "peer-model"}
    assert raced["onboarding"]["run"] is True
    assert claim_kept_notices() == []


@pytest.mark.platforms("posix")
def test_set_run_unsupported_hardlink_and_noreplace_rename_fails_closed(root, monkeypatch):
    import errno
    import os
    from utils import files as files_mod
    from hermes_cli.left_core_migration import claim_kept_notices

    (root / ".env").write_text("AGENT_BROWSER_PROFILE=rel-profile\n", encoding="utf-8")

    def _no_hardlink(src, dst):
        raise OSError(errno.EOPNOTSUPP, "hard links unsupported")

    def _no_rename_noreplace(src, dst):
        raise OSError(errno.EINVAL, "RENAME_NOREPLACE unsupported")

    monkeypatch.setattr(os, "link", _no_hardlink)
    monkeypatch.setattr(files_mod, "_rename_noreplace", _no_rename_noreplace)

    with pytest.raises(OSError) as exc_info:
        onboarding_run.set_run(True)

    assert exc_info.value.errno == errno.EINVAL
    assert not (root / "config.yaml").exists()
    assert claim_kept_notices() == []
