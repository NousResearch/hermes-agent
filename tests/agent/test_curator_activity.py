"""Regression tests for curator skill activity timestamps."""

import importlib
import json
from datetime import datetime, timedelta, timezone, UTC
from pathlib import Path

import pytest


def _write_skill(skills_dir: Path, name: str) -> None:
    skill_dir = skills_dir / name
    skill_dir.mkdir(parents=True, exist_ok=True)
    (skill_dir / "SKILL.md").write_text(
        f"---\nname: {name}\ndescription: test skill\n---\n\n# {name}\n",
        encoding="utf-8",
    )


@pytest.fixture
def curator_modules(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    (home / "skills").mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)

    from tools import skill_usage
    from agent import curator

    importlib.reload(skill_usage)
    importlib.reload(curator)
    return home, skill_usage, curator


def test_recent_view_activity_prevents_false_stale_transition(curator_modules, monkeypatch):
    home, skill_usage, curator = curator_modules
    skills_dir = home / "skills"
    _write_skill(skills_dir, "recently-viewed")

    now = datetime(2026, 4, 30, tzinfo=UTC)
    created_at = (now - timedelta(days=60)).isoformat()
    last_viewed_at = (now - timedelta(days=1)).isoformat()
    skill_usage.save_usage({
        "recently-viewed": {
            "created_at": created_at,
            "last_viewed_at": last_viewed_at,
            "view_count": 1,
            "state": "active",
        }
    })
    monkeypatch.setattr(curator, "get_stale_after_days", lambda: 30)
    monkeypatch.setattr(curator, "get_archive_after_days", lambda: 90)

    counts = curator.apply_automatic_transitions(now=now)

    assert counts["marked_stale"] == 0
    assert skill_usage.get_record("recently-viewed")["state"] == "active"


_NOW = datetime(2026, 4, 30, tzinfo=UTC)


def _record(days_ago: int) -> dict:
    stamp = (_NOW - timedelta(days=days_ago)).isoformat()
    return {"created_by": "agent", "created_at": stamp, "last_used_at": stamp, "use_count": 1, "state": "active"}


def _profile(home: Path, shared: Path | None, days_ago: int, **skills_cfg: str) -> Path:
    """A profile home whose own sidecar records a use of ``shared-skill``; returns that sidecar."""
    (home / "skills").mkdir(parents=True, exist_ok=True)
    mounts = [] if shared is None else [str(shared)]
    (home / "config.yaml").write_text(json.dumps({"skills": {"external_dirs": mounts, **skills_cfg}}), encoding="utf-8")
    usage = home / "skills" / ".usage.json"
    usage.write_text(json.dumps({"shared-skill": _record(days_ago)}), encoding="utf-8")
    return usage


@pytest.fixture
def idle_shared_skill(curator_modules, monkeypatch):
    """``shared-skill``, last used by its owning profile 100 days ago, past the archive cutoff."""
    home, skill_usage, curator = curator_modules
    _write_skill(home / "skills", "shared-skill")
    skill_usage.save_usage({"shared-skill": _record(100)})
    monkeypatch.setattr(curator, "get_stale_after_days", lambda: 30)
    monkeypatch.setattr(curator, "get_archive_after_days", lambda: 90)
    return home, skill_usage, curator


def test_use_by_a_profile_that_mounts_the_tree_keeps_the_skill(idle_shared_skill):
    home, skill_usage, curator = idle_shared_skill
    sibling = _profile(home / "profiles" / "b", home / "skills", days_ago=1)
    before = sibling.read_bytes()

    counts = curator.apply_automatic_transitions(now=_NOW)

    assert (counts["archived"], counts["marked_stale"]) == (0, 0)
    assert (home / "skills" / "shared-skill" / "SKILL.md").exists()
    assert skill_usage.curated_report()[0]["last_activity_at"] == _record(1)["last_used_at"]
    assert sibling.read_bytes() == before


def test_named_profile_counts_use_by_the_default_profile(idle_shared_skill, monkeypatch):
    root, _skill_usage, curator = idle_shared_skill
    owner = root / "profiles" / "owner"
    _profile(owner, None, days_ago=100)
    _write_skill(owner / "skills", "shared-skill")
    (root / "skills" / "shared-skill" / "SKILL.md").unlink()
    _profile(root, owner / "skills", days_ago=1)
    monkeypatch.setenv("HERMES_HOME", str(owner))

    assert curator.apply_automatic_transitions(now=_NOW)["archived"] == 0
    assert (owner / "skills" / "shared-skill" / "SKILL.md").exists()


def test_same_name_use_that_is_not_of_this_copy_does_not_count(idle_shared_skill):
    """One profile never mounts the tree; the other does, but its own local copy wins the name."""
    home, _skill_usage, curator = idle_shared_skill
    _profile(home / "profiles" / "unrelated", None, days_ago=1)
    _profile(home / "profiles" / "shadowing", home / "skills", days_ago=1)
    _write_skill(home / "profiles" / "shadowing" / "skills", "shared-skill")

    assert curator.apply_automatic_transitions(now=_NOW)["archived"] == 1


@pytest.mark.parametrize(("create_dir", "archived"), [("elsewhere", 1), ("skills", 0)])
def test_copy_in_the_other_profiles_create_dir_counts_only_when_it_is_this_tree(idle_shared_skill, create_dir, archived):
    home, _skill_usage, curator = idle_shared_skill
    _write_skill(home / "elsewhere", "shared-skill")
    _profile(home / "profiles" / "b", home / "skills", days_ago=1, create_dir=str(home / create_dir))

    assert curator.apply_automatic_transitions(now=_NOW)["archived"] == archived


def test_unreadable_sibling_does_not_hide_another_siblings_use(idle_shared_skill):
    home, _skill_usage, curator = idle_shared_skill
    _profile(home / "profiles" / "a", home / "skills", days_ago=1).write_text("{broken", encoding="utf-8")
    _profile(home / "profiles" / "b", home / "skills", days_ago=1)

    assert curator.apply_automatic_transitions(now=_NOW)["archived"] == 0
