"""Tests for `hermes curator status` output.

Covers:
- y0shualee's "least recently active" semantic (view/patch/use all count as activity).
- The most-used / least-used rankings by activity_count so users can see which
  skills actually get exercised.
"""

from __future__ import annotations

import io
from argparse import Namespace
from contextlib import redirect_stdout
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




def _bulk_adopt(env) -> tuple[int, str]:
    out = io.StringIO()
    with redirect_stdout(out):
        code = env["curator_cli"]._cmd_adopt(Namespace(skill=[], all_unmanaged=True, dry_run=False, yes=False))
    return code, out.getvalue()


def test_bulk_adopt_reads_each_skill_a_fixed_number_of_times(curator_status_env, monkeypatch):
    env, usage = curator_status_env, curator_status_env["skill_usage"]
    monkeypatch.setattr(env["curator_cli"], "_confirm", lambda *a, **k: True)
    reads = []
    real = usage.read_skill_name
    monkeypatch.setattr(usage, "read_skill_name", lambda p, fallback: reads.append(p) or real(p, fallback))
    names = [f"skill-{i:02d}" for i in range(24)]
    for name in names:
        env["make_skill"](name)
    code, out = _bulk_adopt(env)
    assert code == 0 and "adopted 24/24" in out
    assert all(usage.is_curator_managed(n) for n in names)
    assert 0 < len(reads) <= 6 * len(names)


@pytest.mark.parametrize("owner", ["hub", "bundled", "deleted"])
def test_bulk_adopt_rechecks_ownership_after_the_prompt(curator_status_env, monkeypatch, owner):
    """The list is built before the confirmation prompt; a skill that gains an owner (or goes away)
    while the user is reading it must still be refused."""
    import json
    import shutil
    env, skills = curator_status_env, curator_status_env["skills"]
    for name in ("mine", "taken"):
        env["make_skill"](name)

    def _confirm(*a, **k):
        if owner == "hub":
            (skills / ".hub").mkdir()
            (skills / ".hub" / "lock.json").write_text(json.dumps({"installed": {"taken": {}}}), encoding="utf-8")
        elif owner == "bundled":
            (skills / ".bundled_manifest").write_text("taken:abc\n", encoding="utf-8")
        else:
            shutil.rmtree(skills / "taken")
        return True

    monkeypatch.setattr(env["curator_cli"], "_confirm", _confirm)
    code, out = _bulk_adopt(env)
    assert code == 1 and "adopted 1/2" in out
    assert env["skill_usage"].is_curator_managed("mine")
    assert "taken" not in env["skill_usage"].load_usage()


def test_bulk_adopt_leaves_a_damaged_sidecar_alone(curator_status_env, monkeypatch):
    env = curator_status_env
    monkeypatch.setattr(env["curator_cli"], "_confirm", lambda *a, **k: True)
    env["make_skill"]("mine")
    sidecar = env["skills"] / ".usage.json"
    sidecar.write_text("{broken", encoding="utf-8")
    code, out = _bulk_adopt(env)
    assert code == 1 and "could not mark 'mine'" in out
    assert sidecar.read_text(encoding="utf-8") == "{broken"
