"""The SKILL.md parse memo must skip unchanged files, re-parse edited ones, and never leak a shared value."""
import json

import pytest

from tools import skills_tool as st


@pytest.fixture
def skills_home(tmp_path, monkeypatch):
    skills = tmp_path / ".hermes" / "skills"
    skills.mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(skills.parent))
    monkeypatch.setattr(st, "SKILLS_DIR", skills)
    st.clear_skills_cache()
    yield skills
    st.clear_skills_cache()


def _write(skills, rel, name, desc="d"):
    (skills / rel).mkdir(parents=True, exist_ok=True)
    md = skills / rel / "SKILL.md"
    md.write_text(f"---\nname: {name}\ndescription: {desc}\n---\n\nBody\n", encoding="utf-8")
    return md


def _count_parses(monkeypatch, marker):
    """Install a fresh counting parser; returns the list that grows on every parse of text containing *marker*."""
    real, seen = st._parse_frontmatter, []

    def counting(text):
        if marker in text:
            seen.append(1)
        return real(text)

    monkeypatch.setattr(st, "_parse_frontmatter", counting)
    return seen


def _lookup_and_rescan(name):
    assert json.loads(st.skill_view(name))["success"] is True  # declared-name lookup walks every file
    st._SKILLS_CACHE.clear()  # TTL-style rescan: drops catalog rows, keeps the parse memo
    return {s["name"] for s in st.find_all_skills()}


def test_unchanged_file_is_not_reparsed_but_edited_file_is(skills_home, monkeypatch):
    _write(skills_home, "cat/dir-a", "alpha")
    other = _write(skills_home, "cat/dir-b", "beta")
    seen = _count_parses(monkeypatch, "name: beta")
    _lookup_and_rescan("alpha")
    assert seen  # warm-up parses the other skill
    seen.clear()
    for _ in range(3):
        assert "beta" in _lookup_and_rescan("alpha")
    assert seen == []  # unchanged content: name lookup and catalog rescan both reuse the parse

    seen = _count_parses(monkeypatch, "name: beta")  # a replaced parser never gets the old results
    _lookup_and_rescan("alpha")
    assert seen

    other.write_text("---\nname: gamma\ndescription: d\n---\n\nBody\n", encoding="utf-8")
    seen = _count_parses(monkeypatch, "name: gamma")
    names = _lookup_and_rescan("gamma")
    assert seen and "gamma" in names and "beta" not in names


def test_memo_served_description_is_isolated_from_caller_mutation(skills_home, monkeypatch):
    seen = _count_parses(monkeypatch, "name: alpha")
    _write(skills_home, "cat/dir-a", "alpha", desc="[initial]")
    st.find_all_skills()[0]["description"].append("caller-only")
    seen.clear()
    st._SKILLS_CACHE.clear()
    assert st.find_all_skills()[0]["description"] == ["initial"]
    assert seen == []  # served from the memo, yet untouched by the earlier caller's mutation


def test_memo_holds_a_library_of_thousands_of_skills(skills_home, monkeypatch):
    _write(skills_home, "cat/target", "target")
    for i in range(2100):  # two entries per skill (declared name, catalog row)
        _write(skills_home, f"cat/skill-{i}", f"skill-{i}", desc="bulk")
    seen = _count_parses(monkeypatch, "description: bulk")
    _lookup_and_rescan("target")
    assert seen
    seen.clear()
    assert len(_lookup_and_rescan("target")) == 2101
    assert seen == []
