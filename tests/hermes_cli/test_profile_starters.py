"""Bundled starter agents: preview runs nothing, adoption lands as a new agent with tasks paused."""

from __future__ import annotations

import pytest

pytest.importorskip("croniter")

from cron import jobs
from hermes_cli.profile_distribution import install_distribution


@pytest.fixture
def hermes_root(tmp_path, monkeypatch):
    monkeypatch.setattr("pathlib.Path.home", lambda: tmp_path)
    home = tmp_path / ".hermes"
    home.mkdir()
    (home / "SOUL.md").write_text("My own agent.\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(home))
    return home


def _tree(root):
    return {str(p.relative_to(root)): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()}


def test_every_starter_previews_offline_with_its_tasks_paused(hermes_root):
    from hermes_cli.profile_starters import list_starters, render_preview

    before = _tree(hermes_root.parent)
    starters = list_starters()
    assert {"topic-digest", "weekly-review"} <= {s.key for s in starters}
    for starter in starters:
        text = render_preview(starter)
        assert starter.example_result.splitlines()[0] in text
        assert starter.tasks and all(f"[{t.schedule}]  paused" in text and t.prompt in text for t in starter.tasks)
        assert f"hermes profile install starter:{starter.key}" in text
    assert _tree(hermes_root.parent) == before


def test_adopting_a_starter_without_credentials_leaves_the_current_agent_alone(hermes_root):
    before = _tree(hermes_root)
    plan = install_distribution("starter:topic-digest")
    assert plan.target_dir == hermes_root / "profiles" / "topic-digest"
    assert plan.manifest.source == "starter:topic-digest"
    assert {k: v for k, v in _tree(hermes_root).items() if not k.startswith("profiles/")} == before
    with jobs.use_cron_store(plan.target_dir):
        shipped = jobs.load_jobs()
    assert shipped and all(j["enabled"] is False and j["state"] == "paused" for j in shipped)
    assert not (plan.target_dir / ".env").exists()
