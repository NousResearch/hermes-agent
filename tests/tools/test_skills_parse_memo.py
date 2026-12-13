"""The skill_view / catalog parse memo must never serve stale or foreign-parser results."""
import json

import pytest

from tools import skills_tool as st


@pytest.fixture
def skills_home(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    skills = home / "skills"
    skills.mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(st, "SKILLS_DIR", skills)
    st.clear_skills_cache()
    st._PARSE_MEMO.clear()
    yield skills
    st.clear_skills_cache()
    st._PARSE_MEMO.clear()


def _write(skills, rel, name, desc="d"):
    d = skills / rel
    d.mkdir(parents=True, exist_ok=True)
    (d / "SKILL.md").write_text(f"---\nname: {name}\ndescription: {desc}\n---\n\nBody\n", encoding="utf-8")
    return d / "SKILL.md"


def test_declared_name_lookup_sees_in_place_rename(skills_home):
    md = _write(skills_home, "cat/dir-a", "alpha")
    assert json.loads(st.skill_view("alpha"))["success"] is True
    # Same path, same size class, rewritten in place: the memo must re-parse.
    md.write_text("---\nname: bravo\ndescription: d\n---\n\nBody\n", encoding="utf-8")
    assert json.loads(st.skill_view("alpha"))["success"] is False
    assert json.loads(st.skill_view("bravo"))["success"] is True


def test_catalog_rescan_sees_description_edit(skills_home):
    md = _write(skills_home, "cat/dir-a", "alpha", desc="first")
    assert st.find_all_skills()[0]["description"] == "first"
    md.write_text("---\nname: alpha\ndescription: second\n---\n", encoding="utf-8")
    st.clear_skills_cache()
    assert st.find_all_skills()[0]["description"] == "second"


def test_patched_parser_is_not_served_cached_result(skills_home, monkeypatch):
    _write(skills_home, "cat/dir-a", "alpha")
    assert json.loads(st.skill_view("alpha"))["success"] is True
    monkeypatch.setattr(st, "_parse_frontmatter", lambda content: ({"name": "patched"}, ""))
    assert st._declared_skill_name(skills_home / "cat/dir-a/SKILL.md") == "patched"


def test_large_name_lookup_does_not_retain_body(skills_home):
    md = _write(skills_home, "cat/a", "alpha")
    assert st._declared_skill_name(md) == "alpha"
    assert len(st._PARSE_MEMO[("name", str(md))][0]) == 32
    md.write_text(md.read_text() + "x" * 262144)
    assert st._declared_skill_name(md) == "alpha"
    assert all(len(entry[0]) < 262144 for entry in st._PARSE_MEMO.values())
    st.clear_skills_cache()
    assert not st._PARSE_MEMO


def test_memo_is_bounded(skills_home, monkeypatch):
    monkeypatch.setattr(st, "_PARSE_MEMO_MAX", 3)
    for i in range(5):
        _write(skills_home, f"cat/d{i}", f"s{i}")
    st.skill_view("no-such")
    assert len(st._PARSE_MEMO) <= 3
