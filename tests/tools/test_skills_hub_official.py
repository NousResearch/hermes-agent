"""Local optional skill metadata lookup."""

from pathlib import Path

from tools.skills_hub_official import OptionalSkillSource


def test_inspect_stops_reading_after_first_matching_name(tmp_path, monkeypatch):
    src = OptionalSkillSource()
    src._optional_dir = tmp_path
    for folder in ("first", "second"):
        path = tmp_path / folder / "SKILL.md"
        path.parent.mkdir()
        path.write_text("---\nname: target\n---\n", encoding="utf-8")

    read_text = Path.read_text

    def read_skill(file, *args, **kwargs):
        assert file != tmp_path / "second" / "SKILL.md"
        return read_text(file, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", read_skill)
    assert src.inspect("official/target").identifier == "official/first"
