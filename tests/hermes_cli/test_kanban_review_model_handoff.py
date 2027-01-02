"""Regressions for review-phase launch-policy isolation of card model/provider/reasoning pins (#149355)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from gateway.session_kanban import build_kanban_policy, kanban_launch_policy
from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli.kanban_worker_preflight import refuse_unresolved_model, task_model


@pytest.fixture
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    kb._INITIALIZED_PATHS.clear()
    db_path = tmp_path / "kanban.db"
    conn = kbc.connect(db_path)
    try:
        yield conn, db_path, tmp_path
    finally:
        conn.close()


def _fake_connection(profile_root: Path):
    authority = SimpleNamespace(profile_id=str(profile_root))
    actor = SimpleNamespace(profile_id=str(profile_root), capabilities=("session:create",))
    return SimpleNamespace(native_owner=True, authority=authority, actor=actor)


def _claim_params(db_path: Path, task: kb.Task) -> dict:
    return {
        "board": "default",
        "db": str(db_path),
        "task_id": task.id,
        "run_id": int(task.current_run_id),
        "claim_lock": task.claim_lock,
    }


def test_review_run_ignores_implementer_pins_and_rework_preserves_them(env, monkeypatch: pytest.MonkeyPatch):
    """Implement -> review -> request_changes -> rework: reviewer uses its own config; coder keeps pins."""
    conn, db_path, tmp_path = env
    builder_home = tmp_path / "profiles" / "builder"
    reviewer_home = tmp_path / "profiles" / "reviewer"
    builder_home.mkdir(parents=True)
    reviewer_home.mkdir(parents=True)
    monkeypatch.setattr(
        "hermes_cli.profiles.resolve_profile_env",
        lambda name: str(reviewer_home if name == "reviewer" else builder_home),
    )

    task_id = kb.create_task(
        conn,
        title="Implement and review",
        assignee="builder",
        workspace_kind="dir",
        workspace_path=str(tmp_path),
        model_override="model-builder-pin",
        provider_override="openrouter",
        reasoning_effort="xhigh",
    )
    impl1 = kb.claim_task(conn, task_id, claimer="builder:1")
    assert impl1 is not None

    builder_cfg = {
        "model": {"default": "model-builder-default", "provider": "anthropic"},
        "agent": {"reasoning_effort": "low"},
    }
    impl_policy, _ = build_kanban_policy(_fake_connection(builder_home), _claim_params(db_path, impl1), builder_cfg)
    impl_req = json.loads(impl_policy.request_json)
    assert impl_policy.model == "model-builder-pin"
    assert impl_req.get("provider") == "openrouter"
    assert impl_req.get("reasoning") == "xhigh"

    # Hand off to reviewer: card keeps its DB overrides, but review launch policy ignores all three.
    assert kb.request_review(
        conn,
        task_id,
        reviewer="reviewer",
        summary="Ready for review.",
        expected_run_id=impl1.current_run_id,
    )
    review = kb.claim_review_task(conn, task_id, claimer="reviewer:1")
    assert review is not None
    reviewer_cfg = {
        "model": {"default": "model-reviewer-own", "provider": "anthropic"},
        "agent": {"reasoning_effort": "medium"},
    }
    rev_policy, _ = build_kanban_policy(_fake_connection(reviewer_home), _claim_params(db_path, review), reviewer_cfg)
    rev_req = json.loads(rev_policy.request_json)
    assert rev_policy.model == "model-reviewer-own"
    assert rev_req.get("model") is None
    assert rev_req.get("provider") is None
    assert rev_req.get("reasoning") is None

    # Send back via request_changes: builder's original pins are STILL intact on rework!
    assert kb.request_changes(
        conn,
        task_id,
        reason="Add edge-case test.",
        expected_run_id=review.current_run_id,
    ) == (True, "builder")

    impl2 = kb.claim_task(conn, task_id, claimer="builder:2")
    assert impl2 is not None
    assert impl2.model_override == "model-builder-pin"
    assert impl2.provider_override == "openrouter"
    assert impl2.reasoning_effort == "xhigh"
    rework_policy, _ = build_kanban_policy(_fake_connection(builder_home), _claim_params(db_path, impl2), builder_cfg)
    rework_req = json.loads(rework_policy.request_json)
    assert rework_policy.model == "model-builder-pin"
    assert rework_req.get("provider") == "openrouter"
    assert rework_req.get("reasoning") == "xhigh"


@pytest.mark.parametrize("reviewer_arg", ["builder", None])
def test_same_profile_and_implicit_review_also_ignore_implementer_pin(env, monkeypatch, reviewer_arg):
    """Phase detection does not depend on assignee inequality: same-profile and reviewer=None both isolate."""
    conn, db_path, tmp_path = env
    profile_home = tmp_path / "profiles" / "builder"
    profile_home.mkdir(parents=True)
    monkeypatch.setattr("hermes_cli.profiles.resolve_profile_env", lambda _name: str(profile_home))

    task_id = kb.create_task(
        conn,
        title="Same-profile review",
        assignee="builder",
        workspace_kind="dir",
        workspace_path=str(tmp_path),
        model_override="model-impl-only",
        provider_override="openrouter",
        reasoning_effort="high",
    )
    impl = kb.claim_task(conn, task_id, claimer="builder:1")
    assert impl is not None
    assert kb.request_review(
        conn, task_id, reviewer=reviewer_arg, summary="Self review.", expected_run_id=impl.current_run_id
    )
    review = kb.claim_review_task(conn, task_id, claimer="builder:rev")
    assert review is not None
    cfg = {"model": {"default": "model-profile-default", "provider": "anthropic"}}
    policy, _ = build_kanban_policy(_fake_connection(profile_home), _claim_params(db_path, review), cfg)
    req = json.loads(policy.request_json)
    assert policy.model == "model-profile-default"
    assert req.get("provider") is None
    assert req.get("reasoning") is None


def test_reasoning_only_pin_ignored_on_review_and_kept_on_rework(env):
    """A card with reasoning_effort only (no model_override) isolates review and keeps rework effort."""
    conn, _db_path, tmp_path = env
    task_id = kb.create_task(
        conn,
        title="Reasoning only",
        assignee="builder",
        reasoning_effort="xhigh",
    )
    task = kb.get_task(conn, task_id)
    assert task is not None
    cfg = {"model": {"default": "model-default", "provider": "anthropic"}}

    impl_policy = kanban_launch_policy(task, str(tmp_path), cfg, is_review=False)
    assert json.loads(impl_policy.request_json).get("reasoning") == "xhigh"

    rev_policy = kanban_launch_policy(task, str(tmp_path), cfg, is_review=True)
    assert json.loads(rev_policy.request_json).get("reasoning") is None


def test_preflight_checks_reviewer_own_config_even_when_card_has_model_pin(env, monkeypatch):
    """refuse_unresolved_model and task_model must not skip checking reviewer config on a pinned card."""
    conn, db_path, tmp_path = env
    reviewer_home = tmp_path / "profiles" / "reviewer"
    reviewer_home.mkdir(parents=True)
    unresolved_cfg = {"model": {"provider": "custom", "base_url": "https://api.example.test/v1"}}
    (reviewer_home / "config.yaml").write_text(
        "model:\n  provider: custom\n  base_url: https://api.example.test/v1\n",
        encoding="utf-8",
    )

    monkeypatch.setenv("HERMES_KANBAN_DB", str(db_path))
    monkeypatch.setattr("hermes_cli.profiles.resolve_profile_env", lambda _name: str(reviewer_home))
    monkeypatch.setattr("hermes_cli.kanban_worker_preflight.trial_model", lambda: "", raising=False)
    monkeypatch.setattr("hermes_cli.anon_auth.trial_model", lambda: "")

    task_id = kb.create_task(
        conn,
        title="Pinned card to unconfigured reviewer",
        assignee="builder",
        model_override="model-builder-pin",
    )
    impl = kb.claim_task(conn, task_id, claimer="builder:1")
    assert impl is not None

    # Implementer run with pin resolves cleanly even with unresolved profile config.
    model, unresolved = task_model(impl, unresolved_cfg, is_review=False)
    assert (model, unresolved) == ("model-builder-pin", False)
    refuse_unresolved_model(impl, str(tmp_path), board=None)

    # Hand off to reviewer with unresolved config: review run must NOT use model-builder-pin.
    assert kb.request_review(
        conn, task_id, reviewer="reviewer", summary="Review please.", expected_run_id=impl.current_run_id
    )
    review = kb.claim_review_task(conn, task_id, claimer="reviewer:1")
    assert review is not None

    rev_model, rev_unresolved = task_model(review, unresolved_cfg, is_review=True)
    assert rev_model == ""
    assert rev_unresolved is True

    with pytest.raises(RuntimeError) as exc_info:
        refuse_unresolved_model(review, str(tmp_path), board=None)
    msg = str(exc_info.value)
    assert "hermes -p reviewer model" in msg
    assert "set-model" not in msg
