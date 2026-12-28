"""Tests for tools/skill_linter.py — the advisory SKILL.md convention linter."""

from pathlib import Path

from tools.skill_linter import (
    ERROR,
    WARNING,
    lint_content,
    lint_skill,
)

# A clean, peer-shaped SKILL.md that should produce zero findings.
CLEAN = """---
name: my-skill
description: Search arXiv papers by keyword, author, or ID.
version: 1.0.0
author: Hermes Agent
license: MIT
metadata:
  hermes:
    tags: [arxiv, research]
    related_skills: []
---

# My Skill

## Overview
Does a thing.

## When to Use
- When the user wants X.

## Procedure
1. Use `read_file` to load it.
"""


def _rules(findings):
    return {f.rule for f in findings}


def test_clean_skill_has_no_findings():
    assert lint_content(CLEAN) == []


def test_description_too_long_is_warning():
    long_desc = "x" * 80
    content = CLEAN.replace(
        "Search arXiv papers by keyword, author, or ID.", long_desc
    )
    findings = lint_content(content)
    assert "description-length" in _rules(findings)
    assert all(f.severity == WARNING for f in findings)


def test_marketing_words_flagged():
    content = CLEAN.replace(
        "Search arXiv papers by keyword, author, or ID.",
        "A powerful comprehensive tool.",
    )
    findings = lint_content(content)
    assert "description-marketing" in _rules(findings)


def test_shell_utility_reference_in_prose_flagged():
    content = CLEAN.replace("Use `read_file` to load it.", "Use `grep` to find it.")
    findings = lint_content(content)
    assert "shell-utility-reference" in _rules(findings)


def test_shell_utility_inside_code_block_not_flagged():
    # A fenced code block legitimately shows grep; prose check must skip it.
    content = CLEAN + "\n```bash\ngrep -r foo .\n```\n"
    findings = lint_content(content)
    assert "shell-utility-reference" not in _rules(findings)


def test_missing_metadata_block_warns():
    content = """---
name: bare-skill
description: Does a thing briefly.
---

# Bare Skill

## When to Use
- now
"""
    findings = lint_content(content)
    rules = _rules(findings)
    assert "missing-metadata" in rules


def test_missing_when_to_use_section_warns():
    content = CLEAN.replace("## When to Use\n- When the user wants X.\n", "")
    findings = lint_content(content)
    assert "missing-section" in _rules(findings)


def test_bad_name_format_is_error():
    content = CLEAN.replace("name: my-skill", "name: My_Skill!")
    findings = lint_content(content)
    assert "name-format" in _rules(findings)
    assert any(f.severity == ERROR for f in findings)


def test_name_dir_mismatch_is_error(tmp_path):
    skill_dir = tmp_path / "actual-dir"
    skill_dir.mkdir()
    findings = lint_content(CLEAN, skill_dir=skill_dir)  # name is my-skill
    assert "name-dir-mismatch" in _rules(findings)
    assert any(f.severity == ERROR for f in findings)


def test_dangling_reference_link_flagged(tmp_path):
    skill_dir = tmp_path / "my-skill"
    skill_dir.mkdir()
    content = CLEAN + "\nSee references/missing.md for detail.\n"
    findings = lint_content(content, skill_dir=skill_dir)
    assert "dangling-reference" in _rules(findings)


def test_present_reference_link_not_flagged(tmp_path):
    skill_dir = tmp_path / "my-skill"
    (skill_dir / "references").mkdir(parents=True)
    (skill_dir / "references" / "detail.md").write_text("x")
    content = CLEAN + "\nSee references/detail.md for detail.\n"
    findings = lint_content(content, skill_dir=skill_dir)
    assert "dangling-reference" not in _rules(findings)


def test_posix_primitive_without_platforms_warns(tmp_path):
    skill_dir = tmp_path / "my-skill"
    (skill_dir / "scripts").mkdir(parents=True)
    (skill_dir / "scripts" / "run.py").write_text("import fcntl\nfcntl.flock(1, 2)\n")
    findings = lint_content(CLEAN, skill_dir=skill_dir)
    assert "platforms-gating" in _rules(findings)


def test_posix_primitive_with_platforms_ok(tmp_path):
    skill_dir = tmp_path / "my-skill"
    (skill_dir / "scripts").mkdir(parents=True)
    (skill_dir / "scripts" / "run.py").write_text("import fcntl\n")
    content = CLEAN.replace(
        "version: 1.0.0", "version: 1.0.0\nplatforms: [linux, macos]"
    )
    findings = lint_content(content, skill_dir=skill_dir)
    assert "platforms-gating" not in _rules(findings)


def test_forbidden_file_flagged(tmp_path):
    skill_dir = tmp_path / "my-skill"
    skill_dir.mkdir()
    (skill_dir / "README.md").write_text("# readme")
    findings = lint_content(CLEAN, skill_dir=skill_dir)
    assert "forbidden-file" in _rules(findings)


def test_invalid_platforms_value_warns():
    content = CLEAN.replace(
        "version: 1.0.0", "version: 1.0.0\nplatforms: [linux, solaris]"
    )
    findings = lint_content(content)
    assert "platforms-value" in _rules(findings)


def _with_conditions(yaml_lines: str) -> str:
    return CLEAN.replace("    related_skills: []\n", "    related_skills: []\n" + yaml_lines)


def test_requires_toolsets_typo_is_error_with_suggestion():
    # The bundled research-paper-writing shape: `files` is not a toolset (`file` is), so the
    # prompt builder hid the skill from every session with no signal.
    findings = lint_content(_with_conditions("    requires_toolsets: [terminal, files]\n"))
    hits = [f for f in findings if f.rule == "unknown-toolset"]
    assert len(hits) == 1 and hits[0].severity == ERROR
    assert "'files'" in hits[0].message and "'file'" in hits[0].message


def test_requires_toolsets_registered_names_are_silent():
    content = _with_conditions("    requires_toolsets: [terminal, file, browser]\n"
                               "    fallback_for_toolsets: [web]\n"
                               "    requires_tools: [read_file, terminal]\n"
                               "    fallback_for_tools: [web_search]\n")
    assert not [f for f in lint_content(content) if f.rule in ("unknown-toolset", "unknown-tool")]


def test_unknown_toolset_without_close_match_is_warning():
    findings = lint_content(_with_conditions("    fallback_for_toolsets: [zzqx-plugin-lane]\n"))
    hits = [f for f in findings if f.rule == "unknown-toolset"]
    assert len(hits) == 1 and hits[0].severity == WARNING
    assert "did you mean" not in hits[0].message


def test_unresolvable_fallback_says_the_skill_stays_listed():
    # fallback_for_* hides the skill only while the named primary IS available, so a name that
    # never resolves leaves it listed everywhere: the opposite of a dangling requires_*.
    findings = lint_content(_with_conditions("    fallback_for_toolsets: [webb]\n"
                                             "    fallback_for_tools: [web_serch]\n"))
    hits = [f for f in findings if f.rule in ("unknown-toolset", "unknown-tool")]
    assert len(hits) == 2
    assert all("stays listed" in f.message and "hidden" not in f.message for f in hits)


def test_plugin_registered_toolset_is_silent(monkeypatch):
    from tools import toolsets
    monkeypatch.setattr(toolsets, "_get_plugin_toolset_names", lambda: {"zzqx-plugin-lane"})
    findings = lint_content(_with_conditions("    requires_toolsets: [zzqx-plugin-lane]\n"))
    assert "unknown-toolset" not in _rules(findings)


def test_unknown_tool_is_warning_with_suggestion():
    findings = lint_content(_with_conditions("    requires_tools: [read_fil]\n"))
    hits = [f for f in findings if f.rule == "unknown-tool"]
    assert len(hits) == 1 and hits[0].severity == WARNING
    assert "'read_file'" in hits[0].message


def test_registry_provided_tool_is_silent(monkeypatch):
    from tools.registry import registry
    monkeypatch.setattr(registry, "get_all_tool_names", lambda: ["mcp_zzqx_lookup"])
    findings = lint_content(_with_conditions("    requires_tools: [mcp_zzqx_lookup]\n"))
    assert "unknown-tool" not in _rules(findings)


def test_shipped_skills_only_name_conditions_that_resolve():
    # A shipped skill gated on a name nothing registers is hidden from every session.
    root = Path(__file__).resolve().parents[2]
    skills = [p for tree in ("skills", "optional-skills") for p in sorted((root / tree).rglob("SKILL.md"))]
    assert skills
    dangling = [f"{p.relative_to(root)}: {f.message}" for p in skills
                for f in lint_content(p.read_text(encoding="utf-8"))
                if f.rule in ("unknown-toolset", "unknown-tool")]
    assert not dangling


def test_condition_lists_that_are_empty_or_malformed_do_not_raise():
    for yaml_lines in ("    requires_toolsets:\n", "    requires_toolsets: []\n",
                       "    requires_toolsets: [~, 123]\n", "    requires_tools: terminal\n"):
        findings = lint_content(_with_conditions(yaml_lines))
        assert not [f for f in findings if f.rule in ("unknown-toolset", "unknown-tool")]


def test_lint_skill_reads_from_disk(tmp_path):
    skill_dir = tmp_path / "my-skill"
    skill_dir.mkdir()
    skill_md = skill_dir / "SKILL.md"
    skill_md.write_text(CLEAN)
    findings = lint_skill(skill_md)
    assert findings == []


def test_author_caps_warned():
    content = CLEAN.replace("author: Hermes Agent", "author: hermes agent")
    findings = lint_content(content)
    assert "author-caps" in _rules(findings)


def test_incident_log_shape_flagged_and_rule_shape_not():
    # A body narrating incidents by PR number is a log, not a lesson; the same lesson stated as a
    # rule + why with no numbers passes. Density-gated so one citation in a long body is fine.
    log = CLEAN.replace(
        "1. Use `read_file` to load it.",
        "In #12345 the watcher died; #23456 was the same; see PR #34567 and issue #45678 for the fix.",
    )
    rule = CLEAN.replace(
        "1. Use `read_file` to load it.",
        "Launch the watcher from a directory that outlives the watch; a deleted cwd reads as a stall.",
    )
    assert "incident-log-shape" in _rules(lint_content(log))
    assert "incident-log-shape" not in _rules(lint_content(rule))


def test_references_sprawl_flagged_above_cap(tmp_path):
    from tools.skill_linter import _MAX_REFERENCE_FILES
    skill_dir = tmp_path / "my-skill"
    refs = skill_dir / "references"
    refs.mkdir(parents=True)
    for i in range(_MAX_REFERENCE_FILES + 1):
        (refs / f"note-{i}.md").write_text("x")
    (skill_dir / "SKILL.md").write_text(CLEAN)
    assert "references-sprawl" in _rules(lint_skill(skill_dir / "SKILL.md"))
    (refs / f"note-{_MAX_REFERENCE_FILES}.md").unlink()
    assert "references-sprawl" not in _rules(lint_skill(skill_dir / "SKILL.md"))


def test_oversized_body_flagged_above_budget_and_not_below():
    # skill_view loads SKILL.md whole and it rides in context for the rest of the session, so the
    # body has a soft budget. Threshold-relative on purpose: the number is a calibration, not a
    # contract. The finding names the size so the author sees how far over they are.
    from tools.skill_linter import _BODY_SOFT_BUDGET_CHARS
    filler = "- Prefer the native tool; the shell path loses the structured result.\n"
    over = CLEAN + filler * (_BODY_SOFT_BUDGET_CHARS // len(filler) + 1)
    under = CLEAN + filler * (_BODY_SOFT_BUDGET_CHARS // len(filler) // 2)
    found = [f for f in lint_content(over) if f.rule == "oversized-body"]
    assert found and found[0].severity == WARNING
    assert "oversized-body" not in _rules(lint_content(under))
