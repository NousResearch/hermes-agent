"""--clone-all leaves the host's own trees at the Hermes root (portal-recovery/, lost+found/) behind."""
import os
from pathlib import Path

import pytest

import hermes_yaml as yaml
from hermes_cli.profiles import create_profile


@pytest.fixture
def profile_env(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    (tmp_path / ".hermes").mkdir()
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))
    return tmp_path


@pytest.mark.platforms("posix")
@pytest.mark.skipif(getattr(os, "geteuid", lambda: 1)() == 0, reason="root bypasses chmod 0o000")
def test_clone_all_skips_unreadable_host_managed_root_dirs(profile_env):
    """Hermes Cloud keeps root-owned files under the Hermes root's portal-recovery/ (and a
    volume has a root-only lost+found/). The agent cannot read them, so copying them aborted
    the whole clone. They belong to the host: leave them out, at the root only."""
    default_home = profile_env / ".hermes"
    (default_home / "config.yaml").write_text("model: test", encoding="utf-8")
    snapshot = default_home / "portal-recovery" / "snapshots" / "last-ready" / "config.yaml"
    snapshot.parent.mkdir(parents=True)
    snapshot.write_text("host-recovery: true\n", encoding="utf-8")
    lost_found = default_home / "lost+found"
    lost_found.mkdir()
    (lost_found / "orphan.bin").write_text("orphan", encoding="utf-8")
    nested = default_home / "skills" / "demo" / "portal-recovery" / "notes.md"
    nested.parent.mkdir(parents=True)
    nested.write_text("user content", encoding="utf-8")
    snapshot.chmod(0o000)
    lost_found.chmod(0o000)
    try:
        profile_dir = create_profile("coder", clone_all=True, no_alias=True)
    finally:
        lost_found.chmod(0o700)
        snapshot.chmod(0o600)

    assert yaml.safe_load((profile_dir / "config.yaml").read_text(encoding="utf-8-sig"))["model"] == "test"
    assert not (profile_dir / "portal-recovery").exists()
    assert not (profile_dir / "lost+found").exists()
    assert (profile_dir / "skills" / "demo" / "portal-recovery" / "notes.md").read_text(encoding="utf-8-sig") == "user content"


@pytest.mark.platforms("windows")
def test_clone_all_leaves_excluded_root_junctions_behind(profile_env):
    """An excluded root entry that is an NTFS junction (pnpm's node_modules/, a linked
    portal-recovery/) stays out of the clone like a plain dir; a skill junction is still kept."""
    import _winapi
    default_home = profile_env / ".hermes"
    (default_home / "config.yaml").write_text("model: test", encoding="utf-8")
    external = profile_env / "external"
    for name in ("node_modules", "portal-recovery", "skill-foo"):
        (external / name).mkdir(parents=True)
    (default_home / "skills").mkdir()
    for link, target in (("node_modules", "node_modules"), ("portal-recovery", "portal-recovery"),
                         ("skills/foo", "skill-foo")):
        _winapi.CreateJunction(str(external / target), str(default_home / link))

    clone = create_profile("coder", clone_all=True, no_alias=True)

    assert not os.path.lexists(clone / "node_modules")
    assert not os.path.lexists(clone / "portal-recovery")
    assert (clone / "skills" / "foo").resolve() == (external / "skill-foo").resolve()


def test_device_grants_never_follow_a_profile_copy(profile_env):
    from hermes_cli.backup import _iter_backup_files

    root = profile_env / ".hermes"
    (root / "config.yaml").write_text("model: test", encoding="utf-8")
    source = create_profile("work", no_alias=True)
    for home in (root, source):
        (home / "linked-devices").mkdir()
        (home / "linked-devices" / "grants.db").touch()
    clone = create_profile("coder", clone_from="work", clone_all=True, no_alias=True)
    assert not (clone / "linked-devices" / "grants.db").exists()
    selected = {rel.as_posix() for _, rel in _iter_backup_files(root, profile_env / "out.zip")}
    assert "profiles/work/config.yaml" in selected
    assert not any(rel.endswith("linked-devices/grants.db") for rel in selected)


def test_clone_all_from_a_named_profile_keeps_its_portal_recovery_dir(profile_env):
    """Only the Hermes root's portal-recovery/ is the host's; in a named profile it is user data."""
    (profile_env / ".hermes" / "config.yaml").write_text("model: test", encoding="utf-8")
    source = create_profile("work", no_alias=True)
    (source / "portal-recovery").mkdir()
    (source / "portal-recovery" / "notes.md").write_text("user content", encoding="utf-8")

    clone = create_profile("coder", clone_from="work", clone_all=True, no_alias=True)

    assert (clone / "portal-recovery" / "notes.md").read_text(encoding="utf-8-sig") == "user content"
