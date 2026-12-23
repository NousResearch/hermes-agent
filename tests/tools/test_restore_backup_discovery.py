"""What ``skills repair-official --restore`` replaced stays hidden; a user skill nested in it stays loadable."""

import json
import shutil

import pytest

from hermes_constants import get_hermes_home
from tools.skills_sync_optional import restore_official_optional_skill
from tools.skills_tool import skill_view


def _write(path, name, body):
    path.mkdir(parents=True, exist_ok=True)
    (path / "SKILL.md").write_text(f"---\nname: {name}\ndescription: demo\n---\n{body}\n", encoding="utf-8")


@pytest.mark.parametrize("old", ["widget", "other/widget", None])  # None: "widget" was only a category folder
def test_repair_hides_only_the_replaced_copy(tmp_path, monkeypatch, old):
    skills = get_hermes_home() / "skills"
    monkeypatch.setenv("HERMES_OPTIONAL_SKILLS", str(tmp_path / "optional"))
    _write(tmp_path / "optional" / "widget", "widget", "official")
    _write(tmp_path / "optional" / "outline", "outline", "official outline")
    if old:
        _write(skills / old, "widget", "my edit")
    _write(skills / (old or "widget") / "outline", "outline", "my own skill")

    restore_official_optional_skill("widget", restore=True)
    assert "official" in json.loads(skill_view("widget"))["content"]
    assert "my own skill" in json.loads(skill_view("outline"))["content"]

    # Uninstalling the restored skill must not bring the replaced copy back.
    shutil.rmtree(skills / "widget")
    assert not json.loads(skill_view("widget"))["success"]
    assert "my own skill" in json.loads(skill_view("outline"))["content"]

    # Repairing the nested skill replaces it where it is: earlier backups never move.
    before = set(skills.glob(".restore-backups/**/SKILL.md"))
    restore_official_optional_skill("outline", restore=True)
    assert set(skills.glob(".restore-backups/**/SKILL.md")) == before
    assert "official outline" in json.loads(skill_view("outline"))["content"]
    shutil.rmtree(skills / "outline")
    assert not json.loads(skill_view("outline"))["success"]
