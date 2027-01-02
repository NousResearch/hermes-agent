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
    compute_prompt_breakdown,
    render_breakdown,
)


def _seed_memory(hermes_home, memory_text="", user_text=""):
    mem_dir = hermes_home / "memories"
    mem_dir.mkdir(parents=True, exist_ok=True)
    if memory_text:
        (mem_dir / "MEMORY.md").write_text(memory_text, encoding="utf-8")
    if user_text:
        (mem_dir / "USER.md").write_text(user_text, encoding="utf-8")


def _seed_skill(hermes_home, name, description, body="body"):
    skill_dir = hermes_home / "skills" / "demo" / name
    skill_dir.mkdir(parents=True, exist_ok=True)
    (skill_dir / "SKILL.md").write_text(
        f"---\nname: {name}\ndescription: {description}\n---\n# {name}\n{body}\n",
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


def test_requested_platform_filters_disabled_skills(isolated_home, monkeypatch):
    """The requested platform scopes the measured skills index."""
    from agent.skill_commands import build_auto_load_prompt
    from agent.system_prompt import build_system_prompt_parts

    unique_body = "UNIQUE_TELEGRAM_DISABLED_AUTO_LOAD_BODY"
    _seed_skill(isolated_home, "shared", "available on every platform")
    _seed_skill(
        isolated_home,
        "telegram-hidden",
        "excluded from telegram prompt-size measurements",
        body=unique_body,
    )
    (isolated_home / "config.yaml").write_text(
        "skills:\n"
        "  auto_load:\n"
        "    - telegram-hidden\n"
        "  platform_disabled:\n"
        "    telegram:\n"
        "      - telegram-hidden\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("HERMES_PLATFORM", "cli")
    monkeypatch.delenv("HERMES_SESSION_PLATFORM", raising=False)
    monkeypatch.setattr(
        "tools.toolsets._get_platform_tools",
        lambda _cfg, _platform: {"skills"},
    )

    def skills_block_for(platform):
        parts = build_system_prompt_parts(_build_inspection_agent(platform))
        match = _SKILLS_BLOCK_RE.search(parts.get("volatile", ""))
        match = match or _SKILLS_BLOCK_RE.search(parts.get("stable", ""))
        assert match is not None
        return match.group(0)

    assert "telegram-hidden" in skills_block_for("cli")
    assert "telegram-hidden" not in skills_block_for("Telegram")

    cli_parts = build_system_prompt_parts(_build_inspection_agent("cli"))
    assert unique_body in cli_parts.get("stable", "")
    telegram_parts = build_system_prompt_parts(_build_inspection_agent("Telegram"))
    assert unique_body not in telegram_parts.get("stable", "")

    ambient_prompt, ambient_loaded, ambient_missing = build_auto_load_prompt(task_id="ambient")
    assert unique_body in ambient_prompt
    assert ambient_loaded == ["telegram-hidden"] and ambient_missing == []
    explicit_prompt, explicit_loaded, explicit_missing = build_auto_load_prompt(
        task_id="explicit", platform="  Telegram ",
    )
    assert explicit_prompt == "" and explicit_loaded == [] and explicit_missing == ["telegram-hidden"]


def test_requested_platform_allows_auto_load_skill_disabled_on_ambient(isolated_home, monkeypatch):
    """A requested platform that allows an auto-load skill is not blocked by the ambient platform's disable."""
    from agent.skill_commands import build_auto_load_prompt
    from agent.system_prompt import build_system_prompt_parts
    from tools.skills_tool import skill_view

    unique_body = "UNIQUE_CLI_DISABLED_TELEGRAM_AUTO_LOAD_BODY"
    _seed_skill(isolated_home, "shared", "available on every platform")
    _seed_skill(
        isolated_home,
        "cli-hidden",
        "excluded from cli prompt-size measurements",
        body=unique_body,
    )
    (isolated_home / "config.yaml").write_text(
        "skills:\n"
        "  auto_load:\n"
        "    - cli-hidden\n"
        "  platform_disabled:\n"
        "    cli:\n"
        "      - cli-hidden\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("HERMES_PLATFORM", "cli")
    monkeypatch.delenv("HERMES_SESSION_PLATFORM", raising=False)
    monkeypatch.setattr(
        "tools.toolsets._get_platform_tools",
        lambda _cfg, _platform: {"skills"},
    )

    def stable_and_index(platform):
        parts = build_system_prompt_parts(_build_inspection_agent(platform))
        stable = parts.get("stable", "")
        match = _SKILLS_BLOCK_RE.search(parts.get("volatile", ""))
        match = match or _SKILLS_BLOCK_RE.search(stable)
        assert match is not None
        return stable, match.group(0)

    telegram_stable, telegram_index = stable_and_index("Telegram")
    assert "shared" in telegram_index
    assert "cli-hidden" in telegram_index
    assert unique_body in telegram_stable

    cli_stable, cli_index = stable_and_index("cli")
    assert "shared" in cli_index
    assert "cli-hidden" not in cli_index
    assert unique_body not in cli_stable

    explicit_prompt, explicit_loaded, explicit_missing = build_auto_load_prompt(
        task_id="reverse-explicit", platform="  Telegram ",
    )
    assert unique_body in explicit_prompt
    assert explicit_loaded == ["cli-hidden"] and explicit_missing == []

    blank_prompt, blank_loaded, blank_missing = build_auto_load_prompt(
        task_id="reverse-blank", platform="   ",
    )
    assert blank_prompt == "" and blank_loaded == [] and blank_missing == ["cli-hidden"]

    allowed_view = json.loads(skill_view("cli-hidden", preprocess=False, platform="  Telegram "))
    assert allowed_view["success"] is True and unique_body in allowed_view["content"]
    refused_view = json.loads(skill_view("cli-hidden", preprocess=False, platform=" cli "))
    assert refused_view["success"] is False


def test_globally_disabled_auto_load_skill_is_rejected_on_every_platform(isolated_home, monkeypatch):
    """skills.disabled applies on every platform even when the requested platform has no disable entry."""
    from agent.skill_commands import build_auto_load_prompt
    from agent.system_prompt import build_system_prompt_parts

    unique_body = "UNIQUE_GLOBALLY_DISABLED_AUTO_LOAD_BODY"
    _seed_skill(isolated_home, "shared", "available on every platform")
    _seed_skill(
        isolated_home,
        "globally-hidden",
        "disabled on every platform",
        body=unique_body,
    )
    (isolated_home / "config.yaml").write_text(
        "skills:\n"
        "  auto_load:\n"
        "    - globally-hidden\n"
        "  disabled:\n"
        "    - globally-hidden\n"
        "  platform_disabled:\n"
        "    cli:\n"
        "      - globally-hidden\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("HERMES_PLATFORM", "cli")
    monkeypatch.delenv("HERMES_SESSION_PLATFORM", raising=False)
    monkeypatch.setattr(
        "tools.toolsets._get_platform_tools",
        lambda _cfg, _platform: {"skills"},
    )

    for platform in ("Telegram", "cli"):
        parts = build_system_prompt_parts(_build_inspection_agent(platform))
        stable = parts.get("stable", "")
        match = _SKILLS_BLOCK_RE.search(parts.get("volatile", ""))
        match = match or _SKILLS_BLOCK_RE.search(stable)
        assert match is not None
        assert "shared" in match.group(0)
        assert "globally-hidden" not in match.group(0)
        assert unique_body not in stable
        prompt, loaded, missing = build_auto_load_prompt(task_id=f"global-{platform}", platform=platform)
        assert prompt == "" and loaded == [] and missing == ["globally-hidden"]
