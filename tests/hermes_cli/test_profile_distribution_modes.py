"""Profile updates keep who may read, write and enter the entries they replace."""

from __future__ import annotations

import contextlib
import os
import stat
from pathlib import Path

import pytest

from hermes_cli import profile_distribution as pd
from hermes_cli.profile_distribution import (
    DistributionError,
    DistributionManifest,
    MANIFEST_FILENAME,
    install_distribution,
    read_manifest,
    update_distribution,
    write_manifest,
)
from tests.hermes_cli import test_profile_distribution as _base

_make_staging_dir = _base._make_staging_dir
_symlink_file_or_skip = _base._symlink_file_or_skip
profile_env = _base.profile_env


@pytest.mark.platforms("posix")
@pytest.mark.parametrize(
    ("owned_path", "package", "installed_mode", "source_mode"),
    [
        ("skills/package-a", "package-a", 0o600, 0o644),
        ("skills", "package-b", 0o664, 0o644),
        ("skills/package-c", "package-c", 0o644, 0o664),
    ],
)
def test_update_preserves_modes_inside_owned_skill_packages(
    profile_env, owned_path, package, installed_mode, source_mode
):
    manifest = DistributionManifest(
        name=f"{package}-source",
        version="0.1.0",
        distribution_owned=[owned_path],
    )
    staged = _make_staging_dir(profile_env, package, manifest=manifest)
    source_skill = staged / "skills" / package / "SKILL.md"
    source_skill.parent.mkdir(parents=True, exist_ok=True)
    source_skill.write_text("old package\n", encoding="utf-8")
    source_script = source_skill.parent / "scripts" / "run.sh"
    source_script.parent.mkdir()
    source_script.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    source_script.chmod(0o644)
    plan = install_distribution(str(staged), name=f"{package}-target")
    installed_skill = plan.target_dir / "skills" / package / "SKILL.md"
    installed_script = installed_skill.parent / "scripts" / "run.sh"
    installed_skill.chmod(installed_mode)
    installed_script.chmod(0o600)
    stale = installed_skill.parent / "stale.txt"
    stale.write_text("retired\n", encoding="utf-8")

    source_skill.write_text("updated package\n", encoding="utf-8")
    source_skill.chmod(source_mode)
    source_script.write_text("#!/bin/sh\nexit 1\n", encoding="utf-8")
    source_script.chmod(0o755)
    source_new = source_skill.parent / "new-helper.sh"
    source_new.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    source_new.chmod(0o750)

    update_distribution(f"{package}-target")

    assert installed_skill.read_text(encoding="utf-8") == "updated package\n"
    assert stat.S_IMODE(installed_skill.stat().st_mode) == installed_mode
    assert installed_script.read_text(encoding="utf-8") == "#!/bin/sh\nexit 1\n"
    assert stat.S_IMODE(installed_script.stat().st_mode) == 0o700
    assert stat.S_IMODE((installed_skill.parent / source_new.name).stat().st_mode) == 0o750
    assert not stale.exists()


@pytest.mark.platforms("posix")
def test_update_keeps_a_package_directory_closed_to_other_users(profile_env):
    manifest = DistributionManifest(
        name="closed-source", version="0.1.0", distribution_owned=["skills/closed"])
    staged = _make_staging_dir(profile_env, "closed", manifest=manifest)
    for sub in ("private", "shared"):
        (staged / "skills/closed" / sub).mkdir(parents=True)
        (staged / "skills/closed" / sub / "notes.md").write_text("old\n", encoding="utf-8")
    (staged / "skills/closed/SKILL.md").write_text("closed\n", encoding="utf-8")
    plan = install_distribution(str(staged), name="closed-target")
    package = plan.target_dir / "skills/closed"
    package.chmod(0o700)
    (package / "private/notes.md").chmod(0o600)
    (package / "private").chmod(0o300)  # not even listable
    (package / "shared").chmod(0o775)
    for path in (staged / "skills/closed", *(staged / "skills/closed").rglob("*")):
        path.chmod(0o755 if path.is_dir() else 0o644)
    (staged / "skills/closed/new").mkdir()
    (staged / "skills/closed/new").chmod(0o755)
    (staged / "skills/closed/new/a.md").write_text("new\n", encoding="utf-8")

    update_distribution("closed-target")

    for leftover in package.parent.glob(".hermes-dist/closed.old-*/private"):
        leftover.chmod(0o700)  # the old copy could not be removed; let the test's temp dir go
    modes = {name: stat.S_IMODE((package / name).stat().st_mode) for name in (".", "private", "shared", "new")}
    assert modes == {".": 0o700, "private": 0o700, "shared": 0o775, "new": 0o755}
    assert stat.S_IMODE((package / "private/notes.md").stat().st_mode) == 0o600


@pytest.mark.platforms("posix")
def test_directory_mode_preservation_does_not_follow_nested_target_symlinks(
    profile_env
):
    manifest = DistributionManifest(
        name="symlink-package-source",
        distribution_owned=["skills/package-symlink"],
    )
    staged = _make_staging_dir(profile_env, "symlink-package", manifest=manifest)
    source_package = staged / "skills/package-symlink"
    source_package.mkdir(parents=True)
    (source_package / "SKILL.md").write_text("old\n", encoding="utf-8")
    plan = install_distribution(str(staged), name="symlink-package-target")
    installed_package = plan.target_dir / "skills/package-symlink"
    outside = profile_env / "outside.txt"
    outside.write_text("outside\n", encoding="utf-8")
    outside.chmod(0o600)
    _symlink_file_or_skip(installed_package / "linked.txt", outside)
    (source_package / "linked.txt").write_text("replacement\n", encoding="utf-8")
    (source_package / "linked.txt").chmod(0o644)
    outside_dir = profile_env / "outside-dir"
    outside_dir.mkdir()
    outside_dir.chmod(0o700)
    _symlink_file_or_skip(installed_package / "linked-dir", outside_dir)
    (source_package / "linked-dir").mkdir()
    (source_package / "linked-dir").chmod(0o755)

    update_distribution("symlink-package-target")

    assert outside.read_text(encoding="utf-8") == "outside\n"
    assert stat.S_IMODE(outside.stat().st_mode) == 0o600
    assert (installed_package / "linked.txt").read_text(encoding="utf-8") == "replacement\n"
    assert not (installed_package / "linked.txt").is_symlink()
    assert stat.S_IMODE((installed_package / "linked.txt").stat().st_mode) == 0o644
    assert stat.S_IMODE((installed_package / "linked-dir").lstat().st_mode) == 0o755
    assert stat.S_IMODE(outside_dir.stat().st_mode) == 0o700


@pytest.mark.platforms("posix")
@pytest.mark.parametrize(
    ("installed_mode", "source_mode"),
    [(0o600, 0o644), (0o644, 0o600), (0o664, 0o644)],
)
def test_update_preserves_existing_regular_file_modes(
    profile_env, installed_mode, source_mode
):
    staged = _make_staging_dir(profile_env, "mode_source")
    plan = install_distribution(str(staged), name="mode_target")
    installed_soul = plan.target_dir / "SOUL.md"
    installed_manifest = plan.target_dir / MANIFEST_FILENAME

    installed_soul.chmod(installed_mode)
    installed_manifest.chmod(installed_mode)
    (staged / "SOUL.md").write_text("updated\n", encoding="utf-8")
    (staged / "SOUL.md").chmod(source_mode)
    source_manifest = read_manifest(staged)
    assert source_manifest is not None
    source_manifest.version = "0.2.0"
    write_manifest(staged, source_manifest)
    (staged / MANIFEST_FILENAME).chmod(source_mode)

    update_distribution("mode_target")

    assert installed_soul.read_text(encoding="utf-8") == "updated\n"
    assert stat.S_IMODE(installed_soul.stat().st_mode) == installed_mode
    assert read_manifest(plan.target_dir).version == "0.2.0"
    assert stat.S_IMODE(installed_manifest.stat().st_mode) == installed_mode


@pytest.mark.platforms("posix")
@pytest.mark.parametrize(
    ("installed_mode", "source_mode", "expected_mode"),
    [(0o600, 0o755, 0o700), (0o755, 0o644, 0o644), (0o664, 0o755, 0o775)],
)
def test_update_applies_source_executable_intent_without_widening_access(
    profile_env, installed_mode, source_mode, expected_mode
):
    staged = _make_staging_dir(profile_env, "script_source")
    source_script = staged / "helper.sh"
    source_script.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    source_script.chmod(0o644)
    plan = install_distribution(str(staged), name="script_target")
    installed_script = plan.target_dir / "helper.sh"
    installed_script.chmod(installed_mode)

    source_script.write_text("#!/bin/sh\nexit 1\n", encoding="utf-8")
    source_script.chmod(source_mode)

    update_distribution("script_target")

    assert installed_script.read_text(encoding="utf-8") == "#!/bin/sh\nexit 1\n"
    assert stat.S_IMODE(installed_script.stat().st_mode) == expected_mode


@pytest.mark.platforms("posix")
def test_update_new_regular_files_keep_source_modes(profile_env):
    staged = _make_staging_dir(profile_env, "new_file_source")
    plan = install_distribution(str(staged), name="new_file_target")
    new_private = staged / "new-private.txt"
    new_executable = staged / "new-executable.sh"
    new_private.write_text("private\n", encoding="utf-8")
    new_executable.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    new_private.chmod(0o600)
    new_executable.chmod(0o755)

    update_distribution("new_file_target")

    assert stat.S_IMODE((plan.target_dir / new_private.name).stat().st_mode) == 0o600
    assert stat.S_IMODE((plan.target_dir / new_executable.name).stat().st_mode) == 0o755


def _mode(path: Path) -> int:
    return stat.S_IMODE(path.stat().st_mode)


def _installed_package(root: Path) -> tuple[Path, Path]:
    """``(source, installed)`` of the skill package ``pkg`` with a file and a subdirectory."""
    staged = _make_staging_dir(root, "src")
    source = staged / "skills/pkg"
    (source / "sub").mkdir(parents=True)
    for name in ("SKILL.md", "sub/a.md"):
        (source / name).write_text("old\n", encoding="utf-8")
        (source / name).chmod(0o644)
    target = install_distribution(str(staged), name="target").target_dir
    return source, target / "skills/pkg"


@pytest.mark.platforms("posix")
@pytest.mark.skipif(getattr(os, "geteuid", lambda: 0)() == 0, reason="root may search every directory")
def test_update_passes_a_directory_it_may_not_search(profile_env):
    source, package = _installed_package(profile_env)
    (package / "sub").chmod(0o600)
    (source / "sub/a.md").write_text("new\n", encoding="utf-8")

    update_distribution("target")

    for leftover in package.parent.glob(".hermes-dist/pkg.old-*/sub"):
        leftover.chmod(0o700)  # the old copy could not be removed; let the test's temp dir go
    assert _mode(package / "sub") == 0o700
    assert (package / "sub/a.md").read_text(encoding="utf-8") == "new\n"
    assert _mode(package / "sub/a.md") == 0o644


@pytest.fixture
def team_gid(tmp_path) -> int:
    """A group this account belongs to that new files do not get by default."""
    probe = tmp_path / "group-probe"
    probe.touch()
    for gid in getattr(os, "getgroups", list)():
        if gid != probe.stat().st_gid:
            with contextlib.suppress(OSError):  # a group this user namespace does not map
                os.chown(probe, -1, gid)
                return gid
    pytest.skip("this account can give files to one group only")


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("skills_mode", [0o770, 0o2770])
def test_update_keeps_entries_shared_with_a_team_in_the_teams_group(profile_env, team_gid, skills_mode):
    source, package = _installed_package(profile_env)
    skills = package.parent
    soul = skills.parent / "SOUL.md"
    shared = {soul: 0o660, skills: skills_mode, package: 0o2770, package / "SKILL.md": 0o640, package / "sub": 0o770,
              package / "sub/a.md": 0o660}
    for path, mode in shared.items():
        os.chown(path, -1, team_gid)
        path.chmod(mode)
    (source / "new/deep").mkdir(parents=True)
    (source.parent / "added").mkdir()
    for path in (source / "new", source / "new/deep", source.parent / "added"):
        path.chmod(0o755)
    (source.parent / "added/SKILL.md").write_text("new\n", encoding="utf-8")
    (source / "new/deep/b.md").write_text("new\n", encoding="utf-8")
    # Linux gives a new file the folder's group only when the folder is setgid, macOS always does.
    created = skills / "created-by-hand"
    created.touch()
    group_of_new_files = created.stat().st_gid
    created.unlink()

    for _ in range(2):
        update_distribution("target")

        assert {path: (_mode(path), path.stat().st_gid) for path in shared} == {
            path: (mode, team_gid) for path, mode in shared.items()}
        # The package is setgid, so what the update adds to it is the team's too.
        assert {path.stat().st_gid for path in (package / "new").rglob("*")} == {team_gid}
        assert [_mode(package / name) for name in ("new", "new/deep")] == [0o2755] * 2
        assert (skills / "added/SKILL.md").stat().st_gid == group_of_new_files
        assert _mode(skills / "added") == (0o2755 if skills_mode & stat.S_ISGID else 0o755)


@pytest.mark.platforms("posix")
def test_update_never_gives_the_teams_access_to_another_group(profile_env, team_gid, monkeypatch):
    source, package = _installed_package(profile_env)
    soul = package.parent.parent / "SOUL.md"
    for path, mode in ((soul, 0o664), (package, 0o2770), (package / "SKILL.md", 0o600)):
        os.chown(path, -1, team_gid)
        path.chmod(mode)
    (source / "SKILL.md").chmod(0o755)
    monkeypatch.setattr(pd, "_chown", lambda *a: False)  # no longer a member of the team

    update_distribution("target")

    assert [_mode(path) for path in (soul, package, package / "SKILL.md")] == [0o644, 0o700, 0o700]


@pytest.fixture
def owned_by_another(monkeypatch):
    """Installed entries look like another account's and group's; returns the ownership changes asked for."""
    real, asked = pd._installed_stat, []

    def other_owner(path):
        st = real(path)
        return st and os.stat_result((*st[:4], st.st_uid + 1, st.st_gid + 1, *st[6:]))

    monkeypatch.setattr(pd, "_installed_stat", other_owner)
    monkeypatch.setattr(pd, "_chown", lambda path, uid, gid: asked.append((path, uid, gid)) or True)
    return asked


@pytest.mark.platforms("posix")
def test_update_returns_replaced_entries_to_their_owner(profile_env, owned_by_another):
    source, package = _installed_package(profile_env)
    (package / "SKILL.md").chmod(0o600)
    (source / "new.md").write_text("new\n", encoding="utf-8")
    owned_by_another.clear()

    update_distribution("target", force_config=True)

    owner = os.geteuid() + 1
    given = {path.name.split(".staging-")[0] for path, uid, gid in owned_by_another if (uid, gid) == (owner, -1)}
    assert {"pkg", "SKILL.md", "sub", "a.md", "SOUL.md", "config.yaml"} <= given
    assert "new.md" not in given
    assert _mode(package / "SKILL.md") == 0o600


def _owner_groups(monkeypatch, entry: Path, member: bool | None) -> None:
    """The other account is in the group *entry* seems to have, is not, or is unknown to this host (``None``)."""
    import pwd

    def lookup(uid):
        if member is None:
            raise KeyError(uid)
        return pwd.struct_passwd(("other", "x", uid, 1 << 30, "", "/", "/bin/sh"))

    groups = [entry.stat().st_gid + 1] if member else []
    monkeypatch.setattr(pwd, "getpwuid", lookup)
    monkeypatch.setattr(os, "getgrouplist", lambda name, gid: [gid, *groups])


@pytest.mark.platforms("posix")
@pytest.mark.parametrize(
    ("mode", "group_kept", "member", "updated_mode"),
    [
        (0o600, True, True, None),
        (0o640, False, True, None),
        (0o640, True, True, 0o640),
        (0o640, True, False, None),
        (0o640, True, None, None),
        (0o604, True, False, 0o604),
        (0o604, True, True, None),
        (0o604, False, True, 0o644),
        (0o644, False, True, 0o644),
        (0o644, True, None, 0o644),
    ],
)
def test_update_does_not_lock_the_owner_out(
    profile_env, owned_by_another, monkeypatch, mode, group_kept, member, updated_mode
):
    # The manifest is listed first: a refused update must not leave the shipped one, which has no source.
    manifest = DistributionManifest(name="src", distribution_owned=[MANIFEST_FILENAME, "SOUL.md"])
    staged = _make_staging_dir(profile_env, "src", manifest=manifest)
    target = install_distribution(str(staged), name="target").target_dir
    (target / MANIFEST_FILENAME).chmod(0o644)
    (target / "SOUL.md").chmod(mode)
    (staged / "SOUL.md").write_text("new\n", encoding="utf-8")
    monkeypatch.setattr(pd, "_chown", lambda path, uid, gid: uid == -1 and group_kept)
    _owner_groups(monkeypatch, target / "SOUL.md", member)

    if updated_mode is not None:
        update_distribution("target")
    else:
        with pytest.raises(DistributionError, match="belongs to another account"):
            update_distribution("target")

    assert ((target / "SOUL.md").read_text(encoding="utf-8") == "new\n") is (updated_mode is not None)
    assert _mode(target / "SOUL.md") == (updated_mode or mode)
    assert not list(target.glob(".hermes-dist*"))
    assert read_manifest(target).source == str(staged)


@pytest.mark.platforms("posix")
@pytest.mark.parametrize(("mode", "replaced"), [(0o744, False), (0o755, True)])
def test_update_does_not_lock_the_owner_out_of_a_directory(
    profile_env, owned_by_another, monkeypatch, mode, replaced
):
    source, package = _installed_package(profile_env)
    package.chmod(mode)  # 0744 lets others list the names only
    (source / "SKILL.md").write_text("new\n", encoding="utf-8")
    monkeypatch.setattr(pd, "_chown", lambda *a: False)

    with contextlib.nullcontext() if replaced else pytest.raises(DistributionError, match="another account"):
        update_distribution("target")

    assert (package / "SKILL.md").read_text(encoding="utf-8") == ("new\n" if replaced else "old\n")
    assert _mode(package) == mode


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("mode", [0o600, 0o640])
def test_update_replaces_closed_files_left_by_root(profile_env, monkeypatch, mode):
    source, package = _installed_package(profile_env)
    (package / "SKILL.md").chmod(mode)
    (source / "SKILL.md").write_text("new\n", encoding="utf-8")
    real = pd._installed_stat
    monkeypatch.setattr(pd, "_installed_stat", lambda path: (
        st := real(path)) and os.stat_result((*st[:4], 0, *st[5:])))
    monkeypatch.setattr(pd, "_chown", lambda *a: False)

    update_distribution("target")

    assert (package / "SKILL.md").read_text(encoding="utf-8") == "new\n"
    assert _mode(package / "SKILL.md") == mode


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("forced", ["update", "install"])
@pytest.mark.parametrize(
    ("mode", "group_kept", "keeps_modes", "updated_mode"),
    [
        (0o644, False, None, None),
        (0o604, False, None, None),
        (0o604, True, None, None),
        (0o644, True, None, 0o640),
        (0o644, False, "container", 0o644),
        (0o644, False, "managed", 0o644),
    ],
)
def test_forced_config_does_not_lock_the_owner_out(
    profile_env, owned_by_another, monkeypatch, forced, mode, group_kept, keeps_modes, updated_mode
):
    staged = _make_staging_dir(profile_env, "src")
    target = install_distribution(str(staged), name="target").target_dir
    config = target / "config.yaml"
    before = config.read_text(encoding="utf-8")
    (staged / "config.yaml").write_text("model:\n  model: other\n", encoding="utf-8")
    (staged / "SOUL.md").write_text("new\n", encoding="utf-8")
    for path in (target / "SOUL.md", target / MANIFEST_FILENAME):
        path.chmod(0o644)
    monkeypatch.setattr(pd, "_chown", lambda path, uid, gid: uid == -1 and group_kept)
    monkeypatch.setattr("hermes_constants._container_or_chmod_skipped", lambda: keeps_modes == "container")
    if keeps_modes == "managed":
        (target / ".managed").write_text("nixos\n", encoding="utf-8")
    _owner_groups(monkeypatch, config, True)
    config.chmod(mode)

    def run():
        if forced == "update":
            update_distribution("target", force_config=True)
        else:
            install_distribution(str(staged), name="target", force=True)

    if updated_mode is not None:
        run()
    else:
        with pytest.raises(DistributionError, match="belongs to another account"):
            run()
        assert (target / "SOUL.md").read_text(encoding="utf-8") != "new\n"
        assert config.read_text(encoding="utf-8") == before

    assert ("other" in config.read_text(encoding="utf-8")) is (updated_mode is not None)
    assert _mode(config) == (updated_mode or mode)
    assert read_manifest(target).source == str(staged)


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("mode", [0o600, 0o660])
def test_forced_config_keeps_its_mode(profile_env, mode):
    staged = _make_staging_dir(profile_env, "src")
    (staged / "config.yaml").chmod(0o644)
    config = install_distribution(str(staged), name="target").target_dir / "config.yaml"
    config.chmod(mode)
    (staged / "config.yaml").write_text("model:\n  model: other\n", encoding="utf-8")

    update_distribution("target", force_config=True)

    assert "other" in config.read_text(encoding="utf-8")
    assert _mode(config) == mode


def _set_modes(root: Path, *, file: int, directory: int) -> None:
    for entry in (*root.rglob("*"), root):
        entry.chmod(directory if entry.is_dir() else file)


@pytest.mark.platforms("posix")
def test_a_read_only_package_gives_a_writable_copy(profile_env):
    """The Nix store ships 0444 files in 0555 directories; the installed copy is the user's to edit."""
    manifest = DistributionManifest(name="store", version="0.1.0", distribution_owned=["SOUL.md", "config.yaml", "skills"])
    staged = _make_staging_dir(profile_env, "store", manifest=manifest)
    skill = staged / "skills" / "kit" / "SKILL.md"
    skill.parent.mkdir(parents=True, exist_ok=True)
    skill.write_text("old\n", encoding="utf-8")
    _set_modes(staged, file=0o444, directory=0o555)
    try:
        target = install_distribution(str(staged), name="copy").target_dir
        installed = target / "skills" / "kit" / "SKILL.md"
        shipped = [target / "SOUL.md", target / "config.yaml", installed, installed.parent]
        assert [path.name for path in shipped if not _mode(path) & stat.S_IWUSR] == []

        installed.chmod(0o600)
        _set_modes(staged, file=0o644, directory=0o755)
        skill.write_text("new\n", encoding="utf-8")
        (skill.parent / "refs").mkdir()
        (skill.parent / "refs" / "added.md").write_text("added\n", encoding="utf-8")
        _set_modes(staged, file=0o444, directory=0o555)
        update_distribution("copy", force_config=True)
    finally:
        _set_modes(staged, file=0o644, directory=0o755)

    assert installed.read_text(encoding="utf-8") == "new\n"
    assert _mode(installed) == 0o600
    added = installed.parent / "refs" / "added.md"
    assert (_mode(added), _mode(added.parent)) == (0o644, 0o755)
    assert [path.name for path in shipped if not _mode(path) & stat.S_IWUSR] == []


@pytest.mark.platforms("posix")
def test_update_keeps_the_mode_of_a_profile_yaml_stripped_of_catalog_keys(profile_env):
    staged = _make_staging_dir(profile_env, "claims")
    (staged / "profile.yaml").write_text("description: old\ncatalog_id: claimed\n", encoding="utf-8")
    installed = install_distribution(str(staged), name="claims-copy").target_dir / "profile.yaml"
    installed.chmod(0o600)

    (staged / "profile.yaml").write_text("description: new\ncatalog_id: claimed\n", encoding="utf-8")
    update_distribution("claims-copy")

    text = installed.read_text(encoding="utf-8")
    assert "new" in text and "catalog_id" not in text
    assert _mode(installed) == 0o600
