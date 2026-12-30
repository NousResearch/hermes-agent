"""The boot warm-up of the auto-load lookup saves parsing, never freshness."""
from __future__ import annotations

from agent import skill_commands
from tools import skills_tool


def _skill(root, folder, name, body):
    path = root / "skills" / "deep" / folder / "SKILL.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"---\nname: {name}\ndescription: d\n---\n{body}\n", encoding="utf-8")


def test_warm_lookup_reparses_only_edited_skills(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / "config.yaml").write_text("skills:\n  auto_load: [wanted]\n", encoding="utf-8")
    _skill(tmp_path, "one", "wanted", "old body")
    _skill(tmp_path, "two", "other", "other body")
    skill_commands.warm_auto_load_lookup()

    parsed = []
    real = skills_tool._safe_frontmatter
    monkeypatch.setattr(skills_tool, "_safe_frontmatter", lambda *a, **k: parsed.append(k.get("content")) or real(*a, **k))
    assert "old body" in skill_commands.build_auto_load_prompt()[0]
    assert not any("other body" in (text or "") for text in parsed)

    _skill(tmp_path, "one", "renamed", "old body")
    _skill(tmp_path, "two", "wanted", "new body")
    text, loaded, missing = skill_commands.build_auto_load_prompt()
    assert "new body" in text and "old body" not in text and loaded == ["wanted"] and not missing
