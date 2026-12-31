"""Tests for tools/skill_linter.py — the advisory SKILL.md convention linter."""

from pathlib import Path

import pytest

from agent.prompt_builder import _skill_should_show
from agent.skill_utils import extract_skill_conditions, parse_frontmatter
from tools import toolsets
from tools.registry import discover_builtin_tools, registry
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


def _condition_findings(content: str) -> list:
    return [f for f in lint_content(content) if f.rule in ("unknown-toolset", "unknown-tool")]


def _shown_with_everything(content: str) -> bool:
    """The prompt builder's own verdict in a session that has every registered tool and toolset."""
    discover_builtin_tools()
    conditions = extract_skill_conditions(parse_frontmatter(content)[0])
    return _skill_should_show(
        conditions, set(registry.get_all_tool_names()), set(registry.get_registered_toolset_names()))


@pytest.fixture
def mcp_server():
    """An MCP server named ``zzqx``, registered the way tools/mcp does it: toolset ``mcp-zzqx``, alias ``zzqx``."""
    registry.register(name="mcp_zzqx_lookup", toolset="mcp-zzqx", schema={"name": "mcp_zzqx_lookup"},
                      handler=lambda args, **kwargs: "")
    registry.register_toolset_alias("zzqx", "mcp-zzqx")
    yield
    registry.deregister("mcp_zzqx_lookup")


# A bare string is one name to the gate, so the scalar form is the same typo.
@pytest.mark.parametrize("value", ["[terminal, files]", "files"])
def test_requires_toolsets_typo_is_error_with_suggestion(value):
    # The bundled research-paper-writing shape: `files` is not a toolset (`file` is), so the
    # prompt builder hid the skill from every session with no signal.
    findings = lint_content(_with_conditions(f"    requires_toolsets: {value}\n"))
    hits = [f for f in findings if f.rule == "unknown-toolset"]
    assert len(hits) == 1 and hits[0].severity == ERROR
    assert "'files'" in hits[0].message and "'file'" in hits[0].message


def test_requires_toolsets_registered_names_are_silent():
    content = _with_conditions("    requires_toolsets: [terminal, file, browser]\n"
                               "    fallback_for_toolsets: [web]\n"
                               "    requires_tools: [read_file, terminal, kanban_schedule]\n"
                               "    fallback_for_tools: [web_search]\n")
    assert not [f for f in lint_content(content) if f.rule in ("unknown-toolset", "unknown-tool")]


def test_unknown_toolset_without_close_match_is_warning():
    findings = lint_content(_with_conditions("    fallback_for_toolsets: [zzqx-plugin-lane]\n"))
    hits = [f for f in findings if f.rule == "unknown-toolset"]
    assert len(hits) == 1 and hits[0].severity == WARNING
    assert "did you mean" not in hits[0].message


@pytest.mark.parametrize("name", ["all", "*", "search", "debugging", "hermes-cli"])
def test_name_that_only_selects_tools_is_error(name):
    # Valid in a toolset selection, but no tool registers under it, so the prompt never matches it.
    content = _with_conditions(f"    requires_toolsets: ['{name}']\n")
    hits = _condition_findings(content)
    assert [f.severity for f in hits] == [ERROR]
    assert not _shown_with_everything(content)


def test_selection_name_suggests_the_toolset_its_tools_register_under():
    hits = _condition_findings(_with_conditions("    requires_toolsets: [search]\n"))
    assert len(hits) == 1 and "name 'web' instead" in hits[0].message


def test_mcp_server_alias_is_error_naming_the_registered_toolset(mcp_server):
    hits = _condition_findings(_with_conditions("    requires_toolsets: [zzqx]\n"))
    assert [f.severity for f in hits] == [ERROR] and "'mcp-zzqx'" in hits[0].message
    assert not _condition_findings(_with_conditions("    requires_toolsets: [mcp-zzqx]\n"))


def test_another_mcp_server_is_not_a_near_miss(mcp_server):
    # Server names come from the user's config: `mcp-zzqy` may be real on the author's machine.
    hits = _condition_findings(_with_conditions("    requires_toolsets: [mcp-zzqy]\n"))
    assert [f.severity for f in hits] == [WARNING]


def test_every_registered_toolset_is_silent_and_lint_agrees_with_the_gate():
    discover_builtin_tools()
    registered = set(registry.get_registered_toolset_names())
    assert "browser-use" in registered - set(toolsets.TOOLSETS)  # registered, yet absent from the static table
    for name in sorted(registered | set(toolsets.TOOLSETS)):
        content = _with_conditions(f"    requires_toolsets: ['{name}']\n")
        if _shown_with_everything(content):
            assert not _condition_findings(content), name
        elif not _condition_findings(content):  # silent only for a toolset whose tools are not loaded here
            assert not any(registry.get_toolset_for_tool(t) for t in toolsets.resolve_toolset(name)), name


def test_unmatched_fallback_entry_only_speaks_for_itself():
    # An unmatched fallback_for_* entry cannot hide the skill, but a valid one beside it still does.
    for key, value, bad in (("fallback_for_toolsets", "[web, webb]", "webb"),
                            ("fallback_for_tools", "[web_search, web_serch]", "web_serch")):
        content = _with_conditions(f"    {key}: {value}\n")
        hits = _condition_findings(content)
        assert len(hits) == 1 and f"names '{bad}'" in hits[0].message
        assert "this entry will not hide the fallback skill" in hits[0].message
        assert not _shown_with_everything(content)
        assert _shown_with_everything(_with_conditions(f"    {key}: [{bad}]\n"))


def test_plugin_registered_toolset_is_silent():
    registry.register(name="zzqx_lane", toolset="zzqx-plugin-lane", schema={"name": "zzqx_lane"},
                      handler=lambda args, **kwargs: "")
    try:
        assert not _condition_findings(_with_conditions("    requires_toolsets: [zzqx-plugin-lane]\n"))
    finally:
        registry.deregister("zzqx_lane")


@pytest.mark.parametrize("value", ["[read_fil]", "read_fil"])
def test_unknown_tool_is_warning_with_suggestion(value):
    findings = lint_content(_with_conditions(f"    requires_tools: {value}\n"))
    hits = [f for f in findings if f.rule == "unknown-tool"]
    assert len(hits) == 1 and hits[0].severity == WARNING
    assert "'read_file'" in hits[0].message


def test_registry_provided_tool_is_silent(monkeypatch):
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


def test_conditions_that_hold_no_names_are_silent():
    for yaml_lines in ("    requires_toolsets:\n", "    requires_toolsets: []\n",
                       "    requires_toolsets: 5\n", "    requires_tools: terminal\n"):
        content = _with_conditions(yaml_lines)
        assert _shown_with_everything(content) and not _condition_findings(content)


def test_non_string_entries_are_read_the_way_the_gate_reads_them():
    # The gate compares str(entry), so `[~, 123]` hides the skill behind 'None' and '123'.
    content = _with_conditions("    requires_toolsets: [~, 123]\n")
    assert not _shown_with_everything(content)
    assert len(_condition_findings(content)) == 2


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
