"""Board-level agent profile allowlist behavior."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_boards as kbb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd


@pytest.fixture
def policy_home(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_KANBAN_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    for name in ("HERMES_KANBAN_DB", "HERMES_KANBAN_BOARD", "HERMES_KANBAN_TASK"):
        monkeypatch.delenv(name, raising=False)
    kb._INITIALIZED_PATHS.clear()
    kb.init_db()
    for name in ("lead", "security"):
        profile = home / "profiles" / name
        profile.mkdir(parents=True)
        (profile / "config.yaml").write_text("{}\n", encoding="utf-8")
    return home


@pytest.mark.parametrize("policy", ["absent", "null"])
def test_legacy_and_null_policy_are_unrestricted(policy_home, policy):
    kb.create_board("alpha")
    path = kbb.board_metadata_path("alpha")
    metadata = json.loads(path.read_text(encoding="utf-8-sig"))
    if policy == "absent":
        metadata.pop("allowed_profiles", None)
    else:
        metadata["allowed_profiles"] = None
    path.write_text(json.dumps(metadata), encoding="utf-8")

    assert kbb.board_profile_policy_state("alpha") == "unrestricted"
    assert kbb.profile_eligible_for_board("security", "alpha") is True
    assert "security" in kbb.effective_board_profiles("alpha")


def test_restricted_empty_and_cleared_policy(policy_home):
    kb.create_board("alpha")
    kb.write_board_metadata("alpha", allowed_profiles=["lead"])

    assert kbb.profile_eligible_for_board("lead", "alpha") is True
    assert kbb.profile_eligible_for_board("security", "alpha") is False
    assert kbb.effective_board_profiles("alpha") == ["lead"]

    kb.write_board_metadata("alpha", allowed_profiles=[])
    assert kbb.board_profile_policy_state("alpha") == "empty"
    assert kbb.effective_board_profiles("alpha") == []
    assert kbb.profile_eligible_for_board("lead", "alpha") is False

    kb.write_board_metadata("alpha", allowed_profiles=None)
    assert kbb.board_profile_policy_state("alpha") == "unrestricted"
    assert kbb.profile_eligible_for_board("security", "alpha") is True


def test_effective_profiles_intersect_global_dispatch_policy(policy_home):
    kb.create_board("alpha")
    kb.write_board_metadata("alpha", allowed_profiles=["lead", "security"])
    (policy_home / "config.yaml").write_text(
        "kanban:\n  dispatch_profiles: [lead]\n", encoding="utf-8",
    )

    assert kbb.effective_board_profiles("alpha") == ["lead"]


def test_create_and_assign_reject_globally_ineligible_profile(policy_home):
    (policy_home / "config.yaml").write_text(
        "kanban:\n  dispatch_profiles: [lead]\n", encoding="utf-8",
    )
    with kbc.connect_closing() as conn:
        with pytest.raises(ValueError, match="not eligible"):
            kb.create_task(conn, title="blocked", assignee="security")
        task_id = kb.create_task(conn, title="handoff", assignee="lead")
        with pytest.raises(ValueError, match="not eligible"):
            kb.assign_task(conn, task_id, "security")


def test_create_uses_the_connection_board_not_the_ambient_board(policy_home):
    kb.create_board("alpha")
    kb.write_board_metadata("alpha", allowed_profiles=["lead"])
    with kbc.connect_closing(board="alpha") as conn:
        with pytest.raises(ValueError, match="not eligible"):
            kb.create_task(conn, title="wrong board", assignee="security")


def test_assign_uses_the_connection_board_not_the_ambient_board(policy_home):
    kb.create_board("alpha")
    kb.write_board_metadata("alpha", allowed_profiles=["lead"])
    with kbc.connect_closing(board="alpha") as conn:
        task_id = kb.create_task(conn, title="handoff", assignee="lead", board="alpha")
        with pytest.raises(ValueError, match="not eligible"):
            kb.assign_task(conn, task_id, "security")
        task = kb.get_task(conn, task_id)
        assert task is not None and task.assignee == "lead"


def test_dispatch_rejects_profile_removed_from_board_policy(policy_home):
    kb.create_board("alpha")
    with kbc.connect_closing(board="alpha") as conn:
        task_id = kb.create_task(conn, title="revoked", assignee="security", board="alpha")
        kb.write_board_metadata("alpha", allowed_profiles=["lead"])
        result = kbd.dispatch_once(conn, dry_run=False, spawn_fn=lambda *_: 4242)

    assert result.spawned == []
    assert result.skipped_nonspawnable == [task_id]


@pytest.mark.parametrize("lane", ["ready", "review"])
def test_claim_rejects_profile_removed_from_effective_policy(policy_home, lane):
    kb.create_board("alpha")
    kb.write_board_metadata("alpha", allowed_profiles=["lead"])
    with kbc.connect_closing(board="alpha") as conn:
        task_id = kb.create_task(conn, title=f"{lane} claim", assignee="lead", board="alpha")
        if lane == "review":
            implementation = kb.claim_task(conn, task_id)
            assert implementation is not None
            assert kb.request_review(
                conn, task_id, summary="ready", reviewer="lead",
                expected_run_id=implementation.current_run_id,
            )
        runs_before = len(kb.list_runs(conn, task_id))
        kb.write_board_metadata("alpha", allowed_profiles=["security"])
        (policy_home / "config.yaml").write_text(
            "kanban:\n  dispatch_profiles: [security]\n", encoding="utf-8",
        )

        if lane == "ready":
            assert kb.claim_task(conn, task_id) is None
        else:
            assert kb.claim_review_task(conn, task_id) is None

        task = kb.get_task(conn, task_id)
        assert task is not None and task.status == lane
        assert len(kb.list_runs(conn, task_id)) == runs_before


@pytest.mark.parametrize("raw", [
    "{broken",
    '{"allowed_profiles": "lead"}',
    '{"allowed_profiles": ["lead", 1]}',
])
def test_invalid_policy_fails_closed_and_metadata_edit_cannot_clear_it(policy_home, raw):
    kb.create_board("alpha")
    path = kbb.board_metadata_path("alpha")
    path.write_text(raw, encoding="utf-8")

    assert kbb.board_profile_policy_state("alpha") == "invalid"
    assert kbb.effective_board_profiles("alpha") == []
    assert kbb.profile_eligible_for_board("lead", "alpha") is False
    with kbc.connect_closing(board="alpha") as conn:
        with pytest.raises(ValueError, match="not eligible"):
            kb.create_task(conn, title="blocked", assignee="lead", board="alpha")
    with pytest.raises(ValueError, match="invalid"):
        kb.write_board_metadata("alpha", name="Rename only")
    assert path.read_text(encoding="utf-8-sig") == raw
