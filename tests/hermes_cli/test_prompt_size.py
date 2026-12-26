"""Tests for the ``hermes prompt-size`` diagnostic (issue #34667)."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from hermes_cli.prompt_size import (
    _SKILLS_BLOCK_RE,
    _build_inspection_agent,
    _compute_skills_breakdown,
    context_budget,
    compute_prompt_breakdown,
    render_breakdown,
    skills_summary,
)


def _seed_memory(hermes_home, memory_text="", user_text=""):
    mem_dir = hermes_home / "memories"
    mem_dir.mkdir(parents=True, exist_ok=True)
    if memory_text:
        (mem_dir / "MEMORY.md").write_text(memory_text, encoding="utf-8")
    if user_text:
        (mem_dir / "USER.md").write_text(user_text, encoding="utf-8")


def _seed_skill(hermes_home, name, description):
    skill_dir = hermes_home / "skills" / "demo" / name
    skill_dir.mkdir(parents=True, exist_ok=True)
    (skill_dir / "SKILL.md").write_text(
        f"---\nname: {name}\ndescription: {description}\n---\n# {name}\nbody\n",
        encoding="utf-8",
    )


@pytest.fixture
def isolated_home(tmp_path, monkeypatch):
    hermes_home = tmp_path / ".hermes"
    hermes_home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    monkeypatch.chdir(tmp_path)  # avoid picking up the repo's AGENTS.md
    return hermes_home


def test_skills_breakdown_shape_sorted_and_attributed(isolated_home):
    """Per-skill breakdown reports index-line + on-disk SKILL.md bytes.

    Seeded before the first build (skills prompt is cached per-process).
    """
    _seed_skill(isolated_home, "small-skill", "short desc")
    _seed_skill(isolated_home, "big-skill", "a much longer description " * 20)
    data = compute_prompt_breakdown("cli")
    skills = data["skills_breakdown"]
    names = {s["name"] for s in skills}
    assert {"small-skill", "big-skill"} <= names
    for s in skills:
        assert set(s) >= {"name", "index_line_bytes", "skill_md_bytes", "path"}
        assert s["index_line_bytes"] > 0
    # Sorted largest-first by on-disk SKILL.md size.
    md_sizes = [s["skill_md_bytes"] or 0 for s in skills]
    assert md_sizes == sorted(md_sizes, reverse=True)
    # On-disk bytes match the real file; big-skill's SKILL.md is the larger.
    by_name = {s["name"]: s for s in skills}
    big = by_name["big-skill"]
    assert big["path"] and Path(big["path"]).stat().st_size == big["skill_md_bytes"]
    assert big["skill_md_bytes"] > by_name["small-skill"]["skill_md_bytes"]
    # Per-skill index lines are a subset of the whole <available_skills> block,
    # so they never exceed it (on-disk SKILL.md bytes are separate and don't).
    assert sum(s["index_line_bytes"] for s in skills) <= data["skills_index"]["bytes"]

    # The category budget and skills summary ride along, every category present in order.
    budget = data["context"]
    assert budget["estimated"] is True
    assert [c["id"] for c in budget["categories"]] == [
        "system_prompt", "tool_definitions", "memory", "skills", "conversation"]
    assert budget["static_tokens"] == budget["total_tokens"]  # no conversation in a fresh session
    assert budget["categories"][-1]["tokens"] == 0
    summary = data["skills_summary"]
    assert summary["installed_count"] >= 2
    assert summary["loaded_count"] >= 2
    assert summary["total_skill_md_bytes"] >= sum(s["skill_md_bytes"] or 0 for s in skills)


def test_skills_breakdown_attributes_demoted_category_shared_line(isolated_home):
    """A real posture-demoted category retains every skill in the breakdown."""
    from agent.prompt_builder import build_skills_system_prompt

    _seed_skill(isolated_home, "alpha-skill", "alpha description")
    _seed_skill(isolated_home, "beta-skill", "beta description")
    prompt = build_skills_system_prompt(compact_categories=frozenset({"demo"}))
    skills_match = _SKILLS_BLOCK_RE.search(prompt)
    assert skills_match is not None
    skills_block = skills_match.group(0)
    shared_line = next(
        line for line in skills_block.splitlines() if "demo [names only]" in line
    )

    entries = _compute_skills_breakdown(skills_block)
    by_name = {entry["name"]: entry for entry in entries}
    assert set(by_name) == {"alpha-skill", "beta-skill"}

    shared_line_bytes = len(shared_line.encode("utf-8"))
    assert sum(entry["index_line_bytes"] for entry in entries) == shared_line_bytes
    for entry in entries:
        assert entry["index_line_total_bytes"] == shared_line_bytes
        assert entry["index_line_shared_bytes"] > 0
        assert entry["index_line_skill_count"] == 2


# ── context budget / skills summary (pure, synthetic inputs) ──────────────


def test_context_budget_estimates_by_category_and_share():
    """ASCII tokens are ceil(bytes/4); every category is present; shares use the window."""
    text = "x" * 400  # 400 ASCII bytes -> 100 estimated tokens
    budget = context_budget(
        system_prompt=text, tool_schemas=[{"type": "function", "function": {"name": "t"}}],
        memory="", skills_index="", conversation=[], context_length=1000)

    by_id = {c["id"]: c for c in budget["categories"]}
    assert [c["id"] for c in budget["categories"]] == [
        "system_prompt", "tool_definitions", "memory", "skills", "conversation"]
    assert by_id["system_prompt"]["tokens"] == 100
    assert by_id["tool_definitions"]["tokens"] > 0
    assert by_id["memory"]["tokens"] == by_id["skills"]["tokens"] == by_id["conversation"]["tokens"] == 0
    assert by_id["system_prompt"]["percent_of_window"] == 10.0
    assert budget["static_tokens"] == budget["total_tokens"] == 100 + by_id["tool_definitions"]["tokens"]
    assert budget["static_percent_of_window"] == budget["percent_of_window"]
    # Top contributors are the nonzero categories, largest first.
    assert next(c["id"] for c in budget["top_contributors"]) == "system_prompt"
    top = [c["tokens"] for c in budget["top_contributors"]]
    assert top == sorted(top, reverse=True)
    assert all(c["tokens"] > 0 for c in budget["top_contributors"])


def test_context_budget_counts_conversation_outside_static_and_uses_bytes_not_chars():
    """Cyrillic counts by UTF-8 bytes (~chars/2), and conversation is not static overhead."""
    budget = context_budget(
        system_prompt="ж" * 4,  # 8 UTF-8 bytes -> 2 estimated tokens, not 1 char/4
        tool_schemas=[], memory="", skills_index="",
        conversation=[{"role": "user", "content": "y" * 400}], context_length=1000)

    by_id = {c["id"]: c for c in budget["categories"]}
    assert by_id["system_prompt"]["tokens"] == 2
    assert by_id["conversation"]["tokens"] >= 100
    assert budget["static_tokens"] == 2
    assert budget["total_tokens"] == 2 + by_id["conversation"]["tokens"]


def test_context_budget_unknown_window_omits_shares():
    """No window known: percent is None, never a fake 0%."""
    budget = context_budget(system_prompt="abc", tool_schemas=[], memory="", skills_index="",
                            conversation=[], context_length=0)
    assert budget["context_length"] == 0
    assert budget["percent_of_window"] is None
    assert all(c["percent_of_window"] is None for c in budget["categories"])


def test_skills_summary_counts_installed_vs_loaded_and_caps_top():
    breakdown = [{"name": f"skill-{i}", "skill_md_bytes": 1000 - i, "index_line_bytes": 50}
                 for i in range(12)]
    installed = {f"/skills/skill-{i}/SKILL.md": 1000 - i for i in range(12)}
    installed["/skills/hidden/SKILL.md"] = 42  # installed but not in this session's index

    summary = skills_summary(breakdown, installed)
    assert summary["installed_count"] == 13
    assert summary["loaded_count"] == 12
    assert summary["total_skill_md_bytes"] == sum(installed.values())
    assert summary["index_bytes"] == 12 * 50
    assert len(summary["top"]) == 10
    assert summary["top"][0] == {"name": "skill-0", "skill_md_bytes": 1000, "index_line_bytes": 50}


def test_render_breakdown_shows_labelled_estimates_and_skills_bloat():
    """The text report labels token counts as estimates and shows the bloat summary."""
    context = context_budget(system_prompt="x" * 400, tool_schemas=[], memory="", skills_index="",
                             conversation=[], context_length=2000)
    data = {
        "platform": "cli", "model": "m",
        "system_prompt": {"chars": 400, "bytes": 400},
        "skills_index": {"chars": 0, "bytes": 0}, "memory": {"chars": 0, "bytes": 0},
        "user_profile": {"chars": 0, "bytes": 0},
        "tools": {"count": 0, "json_bytes": 0}, "sections": [],
        "skills_breakdown": [], "toolsets_breakdown": [],
        "context": context,
        "skills_summary": {"installed_count": 3, "loaded_count": 2, "total_skill_md_bytes": 5120,
                           "index_bytes": 100, "top": [{"name": "big", "skill_md_bytes": 4096, "index_line_bytes": 60}]},
    }
    out = render_breakdown(data)
    assert "ESTIMATES" in out
    assert "System prompt" in out and "100 tok" in out
    assert "5.0% of window" in out  # 100 / 2000
    assert "Skills bloat: 3 installed, 2 loaded" in out
    assert "1 installed skill(s) are not in the index" in out
    assert "Top 10 by SKILL.md size" in out and "big" in out

    # Unknown window: the share column is empty and the report says why instead of printing 0%.
    data["context"] = context_budget(system_prompt="x" * 400, tool_schemas=[], memory="",
                                     skills_index="", conversation=[], context_length=0)
    out = render_breakdown(data)
    assert "context window unknown" in out
    assert "of window" not in out
