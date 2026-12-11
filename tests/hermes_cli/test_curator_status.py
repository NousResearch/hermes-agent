"""Tests for `hermes curator status` output.

Covers:
- y0shualee's "least recently active" semantic (view/patch/use all count as activity).
- The most-used / least-used rankings by activity_count so users can see which
  skills actually get exercised.
"""

from __future__ import annotations

import io
import json
from argparse import Namespace
from contextlib import redirect_stdout
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest


@pytest.fixture
def curator_status_env(tmp_path, monkeypatch):
    """Isolated HERMES_HOME with real agent-created skills on disk."""
    home = tmp_path / ".hermes"
    skills = home / "skills"
    skills.mkdir(parents=True)
    (home / "logs").mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)

    import importlib
    from tools import skill_usage
    importlib.reload(skill_usage)
    from agent import curator
    importlib.reload(curator)
    from hermes_cli import curator as curator_cli
    importlib.reload(curator_cli)

    def _write_skill(name: str) -> None:
        d = skills / name
        d.mkdir()
        (d / "SKILL.md").write_text(
            "---\n"
            f"name: {name}\n"
            "description: test\n"
            "version: 1.0.0\n"
            "metadata:\n"
            "  hermes:\n"
            "    agent_created: true\n"
            "---\n"
            f"# {name}\n"
        )

    return {
        "home": home,
        "skills": skills,
        "make_skill": _write_skill,
        "skill_usage": skill_usage,
        "curator_cli": curator_cli,
    }


# ---------------------------------------------------------------------------
# Unmanaged blind spot + adopt verb
# ---------------------------------------------------------------------------


def test_list_unmanaged_itemizes_and_explains(curator_status_env):
    """`status` gives the count; this gives the names plus WHY each is
    unmanaged, so the user can decide what to adopt."""
    env = curator_status_env
    env["make_skill"]("legacy-one")
    env["make_skill"]("managed-one")
    env["skill_usage"].mark_agent_created("managed-one")

    buf = io.StringIO()
    with redirect_stdout(buf):
        rc = env["curator_cli"]._cmd_list_unmanaged(Namespace())
    out = buf.getvalue()

    assert rc == 0
    assert "legacy-one" in out
    assert "managed-one" not in out
    assert "no marker" in out or "created_by:null" in out
    assert "curator adopt" in out


def test_project_state_requires_current_evidence_and_stays_outside_skill(curator_status_env, capsys):
    from agent.curator_revision import record_observation

    env = curator_status_env
    name = "local-reporting"
    env["make_skill"](name)
    env["skill_usage"].mark_agent_created(name)
    skill = env["skills"] / name / "SKILL.md"
    original = skill.read_bytes()

    def capture(line, evidence):
        final = json.dumps({"observation": {"skill": name, "snapshot": line}})
        return record_observation(final, "session", evidence)

    assert not capture("Work stopped.", [("user", "Work stopped."), ("user", "Check the next report.")])
    assert not capture("Work stopped.", [("user", "Do not stop. Work stopped. is an example only.")])
    assert not capture("Score: 87%", [
        ("user", "Measure the new result."),
        ("tool", json.dumps({"exit_code": 1, "output": "Score: 87%"})),
    ])
    token = f"Incumbent: ghp_{'x' * 36}"
    assert not capture(token, [("user", token)])
    assert not capture("Incumbent: /absolute/private/path", [("user", "Incumbent: /absolute/private/path")])
    assert capture("Incumbent: build-v4", [("user", "Incumbent: build-v4")])
    assert capture("Work stopped.", [("user", "Work stopped.")])
    assert not capture("Work stopped.", [("user", "Work stopped.")])
    assert capture("Score: 87%", [
        ("user", "Measure the new result."),
        ("tool", json.dumps({"exit_code": 0, "output": "Build completed.\nScore: 87%\n"})),
    ])

    root = env["home"] / ".curator_revisions"
    path = root / "project-state.json"
    rows = json.loads(path.read_text(encoding="utf-8"))["snapshots"]
    assert [(row["field"], row["value"], row["source"]) for row in rows] == [
        ("score", "87%", "tool"), ("status", "stopped", "user"), ("incumbent", "build-v4", "user"),
    ]
    for row in rows:
        assert set(row) == {"skill", "field", "value", "source", "as_of", "expires_at"}
        assert row["skill"] == name
        assert datetime.fromisoformat(row["expires_at"]) - datetime.fromisoformat(row["as_of"]) == timedelta(days=30)
    assert skill.read_bytes() == original
    assert not (root / "inbox.json").exists()
    assert env["curator_cli"]._cmd_status(Namespace()) == 0
    output = capsys.readouterr().out
    assert str(path) in output and "3 unexpired snapshot(s)" in output
    assert "87%" not in output and "build-v4" not in output


def test_expired_project_state_is_hidden_and_pruned_on_real_run(curator_status_env, capsys):
    from agent import curator
    from agent.curator_revision import record_observation

    env = curator_status_env
    name = "local-reporting"
    env["make_skill"](name)
    env["skill_usage"].mark_agent_created(name)
    line = "Status: paused"
    final = json.dumps({"observation": {"skill": name, "snapshot": line}})
    assert record_observation(final, "session", [("user", line)])
    path = env["home"] / ".curator_revisions" / "project-state.json"
    stored = json.loads(path.read_text(encoding="utf-8"))
    expired = datetime(2020, 2, 1, tzinfo=UTC)
    stored["snapshots"][0].update(as_of=(expired - timedelta(days=30)).isoformat(), expires_at=expired.isoformat())
    path.write_text(json.dumps(stored), encoding="utf-8")

    assert env["curator_cli"]._cmd_status(Namespace()) == 0
    assert "project state" not in capsys.readouterr().out
    curator.run_curator_review(synchronous=True, dry_run=True, consolidate=False)
    assert json.loads(path.read_text(encoding="utf-8")) == stored
    curator.run_curator_review(synchronous=True, consolidate=False)
    assert json.loads(path.read_text(encoding="utf-8")) == {"snapshots": []}


def test_archive_status_and_skill_discovery_round_trip(curator_status_env, capsys):
    from agent.curator_revision import record_observation
    from agent.prompt_builder import build_skills_system_prompt
    from tools.skills_tool import skill_view

    env = curator_status_env
    name = "curator-roundtrip-skill"
    env["make_skill"](name)
    env["skill_usage"].mark_agent_created(name)
    cli = env["curator_cli"]
    args = Namespace(skill=name)
    skill = env["skills"] / name / "SKILL.md"
    original = skill.read_bytes()

    assert name in build_skills_system_prompt(skills_dir_override=env["skills"])
    assert json.loads(skill_view(name, preprocess=False))["success"]
    line = "Work stopped."
    final = json.dumps({"observation": {"skill": name, "snapshot": line}})
    result = json.dumps({"exit_code": 0, "output": line})
    assert record_observation(final, "tool-session", [("user", "Check the status."), ("tool", result)])
    assert cli._cmd_status(Namespace()) == 0
    assert "work closure:" not in capsys.readouterr().out
    assert record_observation(final, "user-session", [("user", line)])
    assert cli._cmd_status(Namespace()) == 0
    assert f"hermes curator archive {name}" in capsys.readouterr().out
    assert name in build_skills_system_prompt(skills_dir_override=env["skills"])
    assert cli._cmd_archive(args) == 0
    archive = env["skills"] / ".archive"
    (archive / "empty-dir").mkdir()
    (archive / "legacy-category").mkdir()
    (archive / name).rename(archive / "legacy-category" / name)
    capsys.readouterr()
    assert name not in build_skills_system_prompt(skills_dir_override=env["skills"])
    assert not json.loads(skill_view(name, preprocess=False))["success"]
    assert cli._cmd_status(Namespace()) == 0
    assert "archived skill packages: 1" in capsys.readouterr().out
    assert cli._cmd_list_archived(Namespace()) == 0
    assert capsys.readouterr().out.strip() == name

    assert cli._cmd_restore(args) == 0
    assert skill.read_bytes() == original
    assert name in build_skills_system_prompt(skills_dir_override=env["skills"])
    assert json.loads(skill_view(name, preprocess=False))["success"]
    capsys.readouterr()
    assert cli._cmd_status(Namespace()) == 0
    output = capsys.readouterr().out
    assert "archived skill packages: 0" in output
    assert "work closure:" not in output


@pytest.mark.parametrize("legacy_alias", [False, True])
def test_restore_starts_a_new_inactivity_window(curator_status_env, capsys, legacy_alias):
    from agent import curator

    env = curator_status_env
    name = "old-restored-skill"
    env["make_skill"](name)
    usage = env["skill_usage"]
    prior = (datetime.now(UTC) - timedelta(days=100)).isoformat()
    assert usage.save_usage({name: {
        "created_by": "agent", "created_at": prior, "last_used_at": prior, "use_count": 3,
    }})
    assert usage.archive_skill(name)[0]
    label = name
    if legacy_alias:
        label = "old-skill-folder"
        archive = env["skills"] / ".archive"
        (archive / name).rename(archive / label)
    assert env["curator_cli"]._cmd_restore(Namespace(skill=label)) == 0

    assert curator.apply_automatic_transitions()["archived"] == 0
    capsys.readouterr()
    assert env["curator_cli"]._cmd_prune(Namespace(days=1, dry_run=True)) == 0
    assert "nothing to prune" in capsys.readouterr().out

    restored = usage.get_record(name)
    assert restored["state"] == "active"
    assert restored["created_at"] == prior and restored["last_used_at"] == prior
    assert restored["use_count"] == 3
    next_cutoff = datetime.fromisoformat(restored["restored_at"]) + timedelta(days=curator.get_archive_after_days() + 1)
    assert curator.apply_automatic_transitions(now=next_cutoff)["archived"] == 1


