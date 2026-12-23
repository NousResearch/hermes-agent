"""What ``skills repair-official --restore`` replaced stays hidden; a user skill nested in it stays loadable."""

import json
import shutil

import pytest

from hermes_constants import get_hermes_home
from tools.skills_sync_optional import restore_official_optional_skill
from tools.skills_tool import skill_view


def test_failed_repair_keeps_original_discoverable(tmp_path, monkeypatch):
    from tools import skills_sync

    def fail_copy(src, dest):
        raise OSError("copy failed")

    monkeypatch.setenv("HERMES_OPTIONAL_SKILLS", str(tmp_path / "optional"))
    _write(tmp_path / "optional" / "widget", "widget", "official")
    _write(get_hermes_home() / "skills" / "widget", "widget", "my edit")
    monkeypatch.setattr(skills_sync, "_copy_dir", fail_copy)
    with pytest.raises(OSError, match="copy failed"):
        restore_official_optional_skill("widget", restore=True)
    assert "my edit" in json.loads(skill_view("widget"))["content"]


def test_record_failure_rolls_back_repair(tmp_path, monkeypatch):
    from tools import skills_sync_optional

    def fail_record(*args):
        raise OSError("record full")

    skills = get_hermes_home() / "skills"
    monkeypatch.setenv("HERMES_OPTIONAL_SKILLS", str(tmp_path / "optional"))
    _write(tmp_path / "optional" / "widget", "widget", "official")
    _write(skills / "other" / "widget", "widget", "edited copy")
    _write(skills / "widget" / "outline", "outline", "independent")
    monkeypatch.setattr(skills_sync_optional, "_record_replaced", fail_record)
    with pytest.raises(OSError, match="record full"):
        restore_official_optional_skill("widget", restore=True)
    assert not (skills / "widget" / "SKILL.md").exists()
    assert (skills / "widget" / "outline" / "SKILL.md").exists()
    assert (skills / "other" / "widget" / "SKILL.md").exists()
    assert "edited copy" in json.loads(skill_view("widget"))["content"]


def test_nested_name_with_long_header_is_not_shadowed():
    skills = get_hermes_home() / "skills"
    _write(skills / "outline", "outline", "active")
    _write(skills / ".restore-backups" / "old" / "widget" / "outline",
           "my-outline\n# " + "x" * 4100, "nested document")
    assert "nested document" in json.loads(skill_view("my-outline"))["content"]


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
