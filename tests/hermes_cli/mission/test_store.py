"""Hermetic tests for the mission store (file protocol, state, tunables)."""

from __future__ import annotations

import json
import threading

import pytest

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
        store.run / "supervisor.lock",
    ):
        assert path.exists(), path
    assert store.directives.is_dir() and store.artifacts.is_dir()
    state = json.loads(store.state_file.read_text(encoding="utf-8"))
    assert state["cycle"] == 0
    assert state["evaluator_profile"] == "mission-evaluator"
    assert state["profile"] == "default"
    assert state["yolo"] is False
    assert state["pending_eval"] is None
    # the charter template carries the resource discipline block
    assert "Resource constraints" in store.goal.read_text(encoding="utf-8")


def test_init_same_timestamp_preserves_artifacts(tmp_path, monkeypatch):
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


def test_init_next_minute_creates_new_mission(tmp_path, monkeypatch):
    """Documented semantics: the timestamp is part of the directory name."""
    import hermes_cli.mission.store as store_mod

    def frozen(at: str):
        class FrozenDatetime:
            @staticmethod
            def now():
                from datetime import datetime as _dt

                return _dt.strptime(at, "%Y-%m-%d %H:%M")

        return FrozenDatetime

    with monkeypatch.context() as patch_first:
        patch_first.setattr(store_mod, "datetime", frozen("2026-12-18 12:00"))
        first = MissionStore.init("slug", root=tmp_path)
    with monkeypatch.context() as patch_second:
        patch_second.setattr(store_mod, "datetime", frozen("2026-12-18 12:01"))
        second = MissionStore.init("slug", root=tmp_path)
    assert first.root != second.root


def test_init_rejects_path_separators(tmp_path):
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


def test_set_tunables_rejects_supervisor_owned_keys(tmp_path):
    store = MissionStore.init("slug", root=tmp_path)
    with pytest.raises(ValueError, match="not tunable"):
        store.set_tunables({"cycle": 5})
    with pytest.raises(ValueError, match="not tunable"):
        store.set_tunables({"executor_session": "local-x"})
    # tunable keys still pass
    store.set_tunables({"stall_minutes": 2, "evaluator_profile": "review"})
    assert store.load_state()["stall_minutes"] == 2


def test_set_tunables_refuses_malformed_state(tmp_path):
    store = MissionStore.init("slug", root=tmp_path)
    store.state_file.write_text("{not json", encoding="utf-8")
    with pytest.raises(ValueError, match="refusing to overwrite"):
        store.set_tunables({"stall_minutes": 2})
    # the malformed file was left for the operator to fix
    assert store.state_file.read_text(encoding="utf-8") == "{not json"


def test_concurrent_set_tunables_serialize(tmp_path):
    store = MissionStore.init("slug", root=tmp_path)
    errors: list[Exception] = []

    def writer(key: str, value: int) -> None:
        try:
            for _ in range(20):
                store.set_tunables({key: value})
        except Exception as exc:  # pragma: no cover - surfaced by assertion
            errors.append(exc)

    threads = [
        threading.Thread(
            target=writer, args=("stall_minutes" if i % 2 else "max_turns", i)
        )
        for i in range(4)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10)
    assert not errors
    state = store.load_state()
    assert state["stall_minutes"] in (1, 3)
    assert state["max_turns"] in (0, 2)
    # no shared tmp leftovers
    assert not list(store.run.glob("state.tmp"))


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
    # directive_path resolves by number, slugs are free
    assert store.directive_path(7).name == "0007-later.md"
    assert store.directive_path(8).name == "0008.md"
    assert not store.directive_path(8).exists()


def test_archive_escalation_retires_resolved_files(tmp_path):
    store = MissionStore.init("slug", root=tmp_path)
    (store.run / "ESCALATION.md").write_text("need human\n", encoding="utf-8")
    store.archive_escalation()
    assert not (store.run / "ESCALATION.md").exists()
    assert list(store.run.glob("ESCALATION.resolved-*.md"))
    # archiving without an escalation is a no-op
    store.archive_escalation()


def test_goal_unfilled_detection_covers_all_placeholders(tmp_path):
    store = MissionStore.init("slug", root=tmp_path)
    assert store.goal_is_unfilled()
    # clearing only the constraints placeholder is not enough
    store.goal.write_text(
        "# Goal: real\n\n## Constraints\n- stay inside the mission dir\n\n"
        "## Acceptance criteria\n- <each objectively checkable>\n",
        encoding="utf-8",
    )
    assert store.goal_is_unfilled()
    store.goal.write_text(
        "# Goal: real\n\n## Constraints\n- stay inside the mission dir\n\n"
        "## Acceptance criteria\n- artifacts/x exists\n\n"
        "## Done means\n- criteria pass\n",
        encoding="utf-8",
    )
    assert not store.goal_is_unfilled()


def test_promote_sanitizes_path_separators_in_titles(tmp_path):
    """A directive title containing '/' (e.g. "m-red/p-green re-verified")
    must promote to a single sanitized filename, not a nonexistent
    subdirectory (production crash: supervisor died with FileNotFoundError
    at promote time, 2026-12-19)."""
    store = MissionStore.init("s", "t", root=tmp_path)
    staging = store.staging_dir(18, attempt=1, invocation=1)
    staging.mkdir(parents=True)
    (staging / "directive.md").write_text(
        "0018 — m-red/p-green re-verified fresh; fix delta path A\nverdict: CONTINUE\n",
        encoding="utf-8",
    )
    promoted = store.promote_staged_directive(18, attempt=1, invocation=1)
    assert promoted.exists()
    assert promoted.parent == store.directives
    assert promoted.name == "0018-m-red-p-green-re-verified-fresh-fix-delt.md"
    assert "/" not in promoted.name  # single filename component, always


def test_partial_state_never_reaches_admission_or_persists(tmp_path):
    """Regression (2026-12-22, P0 mission crash-loop): a partial state.json
    (as first written by mission start's read-modify-write before any
    supervisor save) must never (a) reach the supervisor via
    admission_snapshot missing required keys, nor (b) persist as-partial
    after a locked transition write."""
    store = MissionStore.init("partial-regression", root=tmp_path)
    # simulate the partial file exactly as the P0 mission had it
    store.state_file.write_text(
        json.dumps(
            {
                "eval_invocations": 0,
                "pending_eval": None,
                "profile": "default",
                "spine": "systemd",
            }
        ),
        encoding="utf-8",
    )
    # (a) admission snapshot carries the full schema
    state, _sleep, _pause = store.admission_snapshot()
    assert "cycle" in state, "admission_snapshot must merge default keys"
    assert state["cycle"] == 0
    # (b) a locked RMW transition heals the disk to the full schema
    store.set_operator_transition({"last_stop": "resumed"})
    disk = json.loads(store.state_file.read_text(encoding="utf-8"))
    assert "cycle" in disk, "RMW write must converge partial disk to full schema"
    assert "run_budget_seconds" in disk
    assert disk["last_stop"] == "resumed"
