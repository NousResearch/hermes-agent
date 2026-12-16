"""Which skills the stale-source check owns, and every skill_view shape that must carry its warning.

A skill written into ``skills.create_dir`` is the agent's own skill exactly like one in the profile
skills dir, so it gets a baseline when written and a warning when its source moves. A skill under
``skills.external_dirs`` is owned elsewhere: it is never checked and never warned about. The warning
also rides on explicit ``file_path`` views (``SKILL.md`` or a linked file) and on their repeat stubs.
"""

import json

import pytest

from tools import skill_sources

SKILL = """\
---
name: {name}
description: Skill for a source-scope test.
metadata:
  hermes:
{block}---

# Body
"""


def _write_skill(root, name, source=None):
    block = f"    sources:\n      - path: {source}\n        retrieved: 2026-12-01\n" if source else "    tags: [x]\n"
    skill_dir = root / name
    (skill_dir / "references").mkdir(parents=True, exist_ok=True)
    (skill_dir / "SKILL.md").write_text(SKILL.format(name=name, block=block), encoding="utf-8")
    (skill_dir / "references" / "notes.md").write_text("notes\n", encoding="utf-8")
    return skill_dir


@pytest.fixture
def home(tmp_path, monkeypatch):
    """A disposable profile with both a ``create_dir`` and an ``external_dirs`` root configured."""
    hermes_home = tmp_path / "profile"
    (hermes_home / "skills").mkdir(parents=True)
    create_dir, external = tmp_path / "brain", tmp_path / "vault"
    create_dir.mkdir()
    external.mkdir()
    (hermes_home / "config.yaml").write_text(
        f"skills:\n  create_dir: {create_dir}\n  external_dirs:\n    - {external}\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    from agent import skill_utils
    skill_utils._external_dirs_cache_clear()
    yield hermes_home, create_dir, external
    skill_utils._external_dirs_cache_clear()


def _view(name, file_path=None, task_id="task-scope"):
    from tools.skills_tool import _skill_view_with_bump
    args = {"name": name, **({"file_path": file_path} if file_path else {})}
    return json.loads(_skill_view_with_bump(args, task_id=task_id))


def test_create_dir_skill_is_baselined_and_warned_external_never_is(home, tmp_path):
    hermes_home, create_dir, external = home
    source = tmp_path / "guide.txt"
    source.write_text("v1\n", encoding="utf-8")
    _write_skill(create_dir, "brain-skill", source)
    _write_skill(external, "vault-skill", tmp_path / "missing-elsewhere.txt")

    rows = skill_sources.check_sources(local_only=True)  # the skill-write hook's baseline call
    assert [(r["skill"], r["status"]) for r in rows] == [("brain-skill", "baseline_recorded")]
    # Baselines stay in the profile's own sidecar, never inside the shared create_dir.
    assert skill_sources.state_path().parent == hermes_home / "skills"
    assert not (create_dir / skill_sources.STATE_FILENAME).exists()

    source.write_text("v2\n", encoding="utf-8")
    assert "changed since this skill was written" in _view("brain-skill")["source_note"]
    assert "source_note" not in _view("vault-skill")


def test_file_path_views_and_their_repeats_keep_the_warning(home, tmp_path):
    hermes_home, _create_dir, _external = home
    _write_skill(hermes_home / "skills", "local-skill", tmp_path / "gone.txt")
    _write_skill(hermes_home / "skills", "plain-skill")  # ordinary control: no sources

    for file_path in ("SKILL.md", "references/notes.md"):
        first = _view("local-skill", file_path)
        assert first["content"] and "could not be read" in first["source_note"], file_path
        repeat = _view("local-skill", file_path)  # the repeated linked-file view
        assert repeat["dedup"] and "could not be read" in repeat["source_note"], file_path
        assert "current and complete" not in json.dumps(repeat)

    assert "source_note" not in _view("plain-skill", "references/notes.md")
    control = _view("plain-skill", "references/notes.md")
    assert control["dedup"] and "current and complete" in control["message"]
    assert "source_note" not in control
