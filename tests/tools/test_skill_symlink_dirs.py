"""``skill_manage create`` must never place a new skill directory inside an existing skill.

A skill dir nested under another skill scans as a duplicate. ``create(name, category)`` with a
category that is itself a skill used to land ``skills/heal/<name>/SKILL.md`` inside the real
skill, and when that skill was a symlink into a checkout, left an untracked file there (#141050).
"""

import json
from pathlib import Path

import pytest


@pytest.fixture
def isolated_home(tmp_path, monkeypatch):
    """Fresh HERMES_HOME with an empty local skills dir and no external roots."""
    home = tmp_path / ".hermes"
    (home / "skills").mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(home))

    import hermes_constants
    monkeypatch.setattr(hermes_constants, "_hermes_home_cache", None, raising=False)

    from agent import skill_utils as su
    su._external_dirs_cache_clear()

    from tools import skills_tool
    monkeypatch.setattr(skills_tool, "SKILLS_DIR", home / "skills")
    yield home
    su._external_dirs_cache_clear()


def _skill_md(name: str) -> str:
    return (
        f"---\nname: {name}\n"
        f"description: Use when testing nested skill creation.\n"
        f"---\n\n# {name}\n\nBody.\n"
    )


def _existing_skill(home: Path, checkout: Path, *, symlinked: bool, name: str = "heal") -> Path:
    """An existing skill ``<home>/skills/<name>``; returns its real directory."""
    real = (checkout if symlinked else home / "skills") / name
    real.mkdir(parents=True)
    (real / "SKILL.md").write_text(_skill_md(name), encoding="utf-8")
    if symlinked:
        (home / "skills" / name).symlink_to(real, target_is_directory=True)
    return real


@pytest.mark.parametrize("symlinked", [
    pytest.param(False, id="plain"),
    pytest.param(True, id="symlinked", marks=pytest.mark.require_symlinks),
])
def test_create_refuses_target_inside_an_existing_skill_dir(isolated_home, tmp_path, symlinked):
    """A category that is an existing skill would nest the new skill inside it."""
    from tools.skill_manager_tool import skill_manage

    real = _existing_skill(isolated_home, tmp_path / "checkout", symlinked=symlinked)

    res = json.loads(skill_manage("create", "nested", category="heal", content=_skill_md("nested")))
    assert not res.get("success"), res
    assert "inside the existing skill" in res["error"]
    assert not (real / "nested").exists()


def test_create_in_a_plain_category_still_works(isolated_home):
    """A category directory without SKILL.md is not a skill: creation proceeds."""
    from tools.skill_manager_tool import skill_manage

    res = json.loads(skill_manage("create", "fresh", category="devops", content=_skill_md("fresh")))
    assert res.get("success"), res
    assert (isolated_home / "skills" / "devops" / "fresh" / "SKILL.md").is_file()
