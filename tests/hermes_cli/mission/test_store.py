"""Hermetic tests for the mission store (file protocol, state, tunables)."""

from __future__ import annotations

import json

from hermes_cli.mission.store import MissionStore


def test_init_creates_complete_layout(tmp_path):
    store = MissionStore.init("my-goal", "Ship the thing", root=tmp_path)
    assert store.goal.read_text(encoding="utf-8").startswith("# Goal: Ship the thing")
    for path in (
        store.plan,
        store.status,
        store.log,
        store.inbox,
        store.root / "INDEX.md",
        store.state_file,
        store.run / "executor.lock",
        store.run / "evaluator.lock",
    ):
        assert path.exists(), path
    assert store.directives.is_dir() and store.artifacts.is_dir()
    state = json.loads(store.state_file.read_text(encoding="utf-8"))
    assert state["cycle"] == 0
    assert state["evaluator_profile"] == "pmm-evaluator"
    assert state["yolo"] is False


def test_init_is_idempotent(tmp_path, monkeypatch):
    import hermes_cli.mission.store as store_mod

    class FrozenDatetime:
        @staticmethod
        def now():
            from datetime import datetime as _dt

            return _dt(2026, 12, 18, 12, 0)

    monkeypatch.setattr(store_mod, "datetime", FrozenDatetime)
    first = MissionStore.init("slug", root=tmp_path)
    first.goal.write_text("# Goal: real charter\n", encoding="utf-8")
    again = MissionStore.init("slug", root=tmp_path)
    # frozen clock: same directory; artifacts survive a re-init
    assert again.root == first.root
    assert again.goal.read_text(encoding="utf-8") == "# Goal: real charter\n"


def test_init_rejects_path_separators(tmp_path):
    import pytest

    with pytest.raises(ValueError, match="invalid mission slug"):
        MissionStore.init("../escape", root=tmp_path)


def test_tunable_edits_survive_supervisor_saves(tmp_path):
    store = MissionStore.init("slug", root=tmp_path)
    state = store.load_state()
    # external edit while a supervisor holds its own in-memory state
    disk = json.loads(store.state_file.read_text(encoding="utf-8"))
    disk["stall_minutes"] = 2
    store.state_file.write_text(json.dumps(disk), encoding="utf-8")
    # a save with stale in-memory tunables must not clobber the disk edit
    state["cycle"] = 3
    store.save_state(state)
    merged = store.load_state()
    assert merged["stall_minutes"] == 2
    assert merged["cycle"] == 3


def test_flags_and_directive_numbering(tmp_path):
    store = MissionStore.init("slug", root=tmp_path)
    assert not store.has_flag("SLEEP")
    store.set_flag("SLEEP")
    assert store.has_flag("SLEEP")
    store.clear_flag("SLEEP")
    assert not store.has_flag("SLEEP")
    assert store.next_directive_no() == 0
    (store.directives / "0000-bootstrap.md").write_text("x", encoding="utf-8")
    (store.directives / "0007-later.md").write_text("x", encoding="utf-8")
    assert store.next_directive_no() == 8


def test_goal_unfilled_detection(tmp_path):
    store = MissionStore.init("slug", root=tmp_path)
    assert store.goal_is_unfilled()
    store.goal.write_text(
        "# Goal: real\n\n## Constraints\n- stay inside the mission dir\n",
        encoding="utf-8",
    )
    assert not store.goal_is_unfilled()
