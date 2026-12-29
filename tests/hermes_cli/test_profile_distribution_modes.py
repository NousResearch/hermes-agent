"""Profile updates keep who may read, write and enter the entries they replace."""

from __future__ import annotations

import stat
from pathlib import Path

import pytest

from hermes_cli.profile_distribution import (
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
