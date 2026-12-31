"""Cron skill prompts must carry each skill's resolved directory.

External skills (skills.external_dirs) do not live under HERMES_HOME/skills.
Without the absolute directory, cron agents guess ~/.hermes/skills/<cat>/<name>
and fail to run bundled scripts. The interactive path already injects it.
"""

from pathlib import Path

import pytest


@pytest.fixture
def cron_env(tmp_path, monkeypatch):
    hermes_home = tmp_path / ".hermes"
    (hermes_home / "skills").mkdir(parents=True)
    external = tmp_path / "external-skills"
    external.mkdir()
    (hermes_home / "config.yaml").write_text(
        f"skills:\n  external_dirs:\n    - {external}\n", encoding="utf-8"
    )
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    from tools import skills_tool
    monkeypatch.setattr(skills_tool, "SKILLS_DIR", hermes_home / "skills", raising=False)
    from cron import scheduler
    return hermes_home / "skills", external, scheduler


def _skill_text(name: str) -> str:
    return f"---\nname: {name}\ndescription: test skill\n---\n\nBody of {name}: run scripts/write.py.\n"


def _plant(root: Path, name: str) -> Path:
    d = root / "communication" / name
    (d / "scripts").mkdir(parents=True)
    (d / "SKILL.md").write_text(_skill_text(name), encoding="utf-8")
    (d / "scripts" / "write.py").write_text("print('ok')\n", encoding="utf-8")
    return d


def test_each_attached_skill_is_followed_by_its_own_directory(cron_env):
    local, external, scheduler = cron_env
    ext_dir = _plant(external, "ext-writer")
    local_dir = _plant(local, "local-writer")
    prompt = scheduler._build_job_prompt(
        {"id": "job-multi", "skills": ["ext-writer", "local-writer"], "prompt": "run"}
    )
    # Bodies are deferred to skill_view for a job that can call it; each skill's entry is still
    # followed by its own resolved directory.
    ext_block, local_block = prompt.split('name="ext-writer"', 1)[1].split('name="local-writer"', 1)
    for block, skill_dir in ((ext_block, ext_dir), (local_block, local_dir)):
        assert block.count("[Skill directory: ") == 1
        assert f"[Skill directory: {skill_dir}]\nResolve any relative paths" in block


def test_no_directory_is_claimed_for_a_skill_without_one(cron_env):
    """A flat ``<name>.md`` skill has no directory of its own."""
    local, _external, scheduler = cron_env
    (local / "flat-writer.md").write_text(_skill_text("flat-writer"), encoding="utf-8")
    prompt = scheduler._build_job_prompt(
        {"id": "job-flat", "skills": ["flat-writer"], "prompt": "run"}
    )
    assert 'name="flat-writer"' in prompt
    assert "[Skill directory: " not in prompt
