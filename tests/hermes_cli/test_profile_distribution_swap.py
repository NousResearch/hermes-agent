"""Force-install swap failures: a copy or swap that fails part-way keeps the old tree."""

from __future__ import annotations

import shutil
import stat
from pathlib import Path

import pytest

from agent.skill_utils import DIST_SWAP_DIR
from hermes_cli.profile_distribution import (
    DistributionManifest,
    install_distribution,
    update_distribution,
)
from tests.hermes_cli import test_profile_distribution as _base

_make_staging_dir = _base._make_staging_dir
profile_env = _base.profile_env


@pytest.mark.platforms("posix")
def test_update_restores_existing_file_and_mode_when_staged_swap_fails(
    profile_env, monkeypatch
):
    staged = _make_staging_dir(profile_env, "src")
    plan = install_distribution(str(staged), name="target")
    soul = plan.target_dir / "SOUL.md"
    soul.write_text("old soul\n", encoding="utf-8")
    soul.chmod(0o600)
    (staged / "SOUL.md").write_text("new soul\n", encoding="utf-8")
    original_rename = Path.rename

    def fail_staged_swap(path, target):
        if path.name.startswith("SOUL.md.staging-"):
            raise OSError("staged file swap failed")
        return original_rename(path, target)

    monkeypatch.setattr(Path, "rename", fail_staged_swap)

    with pytest.raises(OSError, match="staged file swap failed"):
        update_distribution("target")

    assert soul.read_text(encoding="utf-8") == "old soul\n"
    assert stat.S_IMODE(soul.stat().st_mode) == 0o600
    assert not (plan.target_dir / DIST_SWAP_DIR).exists()


@pytest.mark.platforms("posix")
def test_update_restores_nested_file_and_mode_when_package_swap_fails(
    profile_env, monkeypatch
):
    manifest = DistributionManifest(
        name="rollback-source",
        distribution_owned=["skills/package-rollback"],
    )
    staged = _make_staging_dir(profile_env, "rollback", manifest=manifest)
    source_skill = staged / "skills/package-rollback/SKILL.md"
    source_skill.parent.mkdir(parents=True)
    source_skill.write_text("old skill\n", encoding="utf-8")
    plan = install_distribution(str(staged), name="rollback-target")
    installed_skill = plan.target_dir / "skills/package-rollback/SKILL.md"
    installed_skill.chmod(0o600)
    source_skill.write_text("new skill\n", encoding="utf-8")
    source_skill.chmod(0o644)
    original_rename = Path.rename

    def fail_package_swap(path, target):
        if path.name.startswith("package-rollback.staging-"):
            raise OSError("staged package swap failed")
        return original_rename(path, target)

    monkeypatch.setattr(Path, "rename", fail_package_swap)

    with pytest.raises(OSError, match="staged package swap failed"):
        update_distribution("rollback-target")

    assert installed_skill.read_text(encoding="utf-8") == "old skill\n"
    assert stat.S_IMODE(installed_skill.stat().st_mode) == 0o600
    assert not (installed_skill.parent.parent / DIST_SWAP_DIR).exists()


def test_update_works_beside_a_user_file_named_like_the_swap_directory(profile_env):
    staged = _make_staging_dir(profile_env, "src")
    plan = install_distribution(str(staged), name="target")
    (plan.target_dir / DIST_SWAP_DIR).write_text("mine\n", encoding="utf-8")
    (staged / "SOUL.md").write_text("new soul\n", encoding="utf-8")

    update_distribution("target")

    assert (plan.target_dir / "SOUL.md").read_text(encoding="utf-8") == "new soul\n"
    assert [p.name for p in plan.target_dir.glob(f"{DIST_SWAP_DIR}*")] == [DIST_SWAP_DIR]
    assert (plan.target_dir / DIST_SWAP_DIR).read_text(encoding="utf-8") == "mine\n"


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("held", [[], ["SOUL.md.old-1"]])
def test_update_leaves_an_earlier_swap_directory_alone(profile_env, held):
    staged = _make_staging_dir(profile_env, "src")
    target = install_distribution(str(staged), name="target").target_dir
    leftovers = [target / DIST_SWAP_DIR, target / "skills" / DIST_SWAP_DIR]
    for leftover in leftovers:
        leftover.mkdir()
        for name in held:
            (leftover / name).write_text("old\n", encoding="utf-8")
        leftover.chmod(0o555)  # another account's: this one may not write to it
    changed = [staged / "SOUL.md", staged / "skills/demo/SKILL.md"]
    for path in changed:
        path.write_text("new\n", encoding="utf-8")

    update_distribution("target")

    assert [(target / path.relative_to(staged)).read_text(encoding="utf-8") for path in changed] == ["new\n"] * 2
    assert sorted(target.rglob(f"{DIST_SWAP_DIR}*")) == sorted(leftovers)
    assert [[p.name for p in leftover.iterdir()] for leftover in leftovers] == [held] * 2
    for leftover in leftovers:
        leftover.chmod(0o755)


@pytest.mark.parametrize("shipped_at_install", [False, True])
def test_distribution_may_ship_a_file_named_like_the_swap_directory(profile_env, shipped_at_install):
    staged = _make_staging_dir(profile_env, "src")
    shipped = staged / DIST_SWAP_DIR
    if shipped_at_install:
        shipped.write_text("v1\n", encoding="utf-8")
    target = install_distribution(str(staged), name="target").target_dir
    shipped.write_text("v2\n", encoding="utf-8")

    for _ in range(2):
        update_distribution("target")

        assert (target / DIST_SWAP_DIR).read_text(encoding="utf-8") == "v2\n"
        assert [p.name for p in target.glob(f"{DIST_SWAP_DIR}*")] == [DIST_SWAP_DIR]


def test_force_install_preserves_existing_dir_when_new_copy_fails(
    profile_env, monkeypatch
):
    staged = _make_staging_dir(profile_env, "src")
    plan = install_distribution(str(staged), name="target")
    skill = plan.target_dir / "skills" / "demo" / "SKILL.md"
    skill.write_text("old skill\n")
    (staged / "skills" / "demo" / "SKILL.md").write_text("new skill\n")
    original_copytree = shutil.copytree

    def fail_skill_root_copy(src, dst, *args, **kwargs):
        if Path(src).name == "demo":
            Path(dst).mkdir(
                parents=True, exist_ok=True
            )  # a partial copy, then the lock bites
            (Path(dst) / "SKILL.md").write_text("partial\n")
            raise OSError("[WinError 145] The directory is not empty")
        return original_copytree(src, dst, *args, **kwargs)

    monkeypatch.setattr(
        "hermes_cli.profile_distribution.shutil.copytree", fail_skill_root_copy
    )

    with pytest.raises(OSError, match="WinError 145"):
        install_distribution(str(staged), name="target", force=True)

    assert skill.read_text() == "old skill\n"
    assert not list((plan.target_dir / "skills").glob(".*hermes-dist*"))


def test_force_install_restores_existing_dir_when_staged_swap_fails(
    profile_env, monkeypatch
):
    staged = _make_staging_dir(profile_env, "src")
    plan = install_distribution(str(staged), name="target")
    skill = plan.target_dir / "skills" / "demo" / "SKILL.md"
    skill.write_text("old skill\n")
    (staged / "skills" / "demo" / "SKILL.md").write_text("new skill\n")
    original_rename = Path.rename

    def fail_staged_swap(path, target):
        if "demo" in path.name and "staging-" in path.name:
            raise OSError("staged swap failed")
        return original_rename(path, target)

    monkeypatch.setattr(Path, "rename", fail_staged_swap)

    with pytest.raises(OSError, match="staged swap failed"):
        install_distribution(str(staged), name="target", force=True)

    assert skill.read_text() == "old skill\n"
    assert not list((plan.target_dir / "skills").glob(".*hermes-dist*"))


@pytest.mark.parametrize("name_taken", [False, True])
def test_force_install_locked_old_tree_is_not_discovered(profile_env, monkeypatch, name_taken):
    from agent.skill_utils import is_excluded_skill_path, iter_skill_index_files
    import hermes_cli.profile_distribution as pd

    staged = _make_staging_dir(profile_env, "src")
    plan = install_distribution(str(staged), name="target")
    skills = plan.target_dir / "skills"
    (skills / "demo" / "SKILL.md").write_text("old skill\n")
    (staged / "skills" / "demo" / "SKILL.md").write_text("new skill\n")
    if name_taken:
        (skills / DIST_SWAP_DIR).write_text("mine\n")
    original_remove = pd._remove_existing

    def locked_backup(path):
        if "demo" in path.name and "old-" in path.name:
            raise PermissionError("[WinError 32] in use")
        return original_remove(path)

    monkeypatch.setattr(pd, "_remove_existing", locked_backup)

    install_distribution(str(staged), name="target", force=True)

    assert "old skill\n" in [
        p.read_text() for p in skills.rglob("SKILL.md")
    ]  # the leftover is on disk
    walked = [p.read_text() for p in iter_skill_index_files(skills, "SKILL.md")]
    globbed = [
        p.read_text() for p in skills.rglob("SKILL.md") if not is_excluded_skill_path(p)
    ]
    for found in (walked, globbed):
        assert "new skill\n" in found
        assert "old skill\n" not in found
