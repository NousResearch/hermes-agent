"""Behavior contracts for scoped, compare-and-pause cron delegation."""

from __future__ import annotations

import contextlib
import contextvars
import dataclasses
import json
import os
import threading
from datetime import timedelta
from pathlib import Path
from unittest.mock import MagicMock

import pytest

import hermes_yaml as yaml
from agent.delegation_context import DELEGATED_CHILD_ENV_MARKER, delegated_child_context
from cron import executions, jobs, scheduler
from cron.execution_identity import enter_cron_execution, exit_cron_execution
from cron.plugin_api import (
    ScopedPauseConflictError,
    ScopedPauseDeniedError,
    ScopedPauseResult,
    ScopedPauseTargetSnapshot,
    agent_scheduling_allowed,
    inspect_scoped_pause_target,
    pause_scoped_cron_target,
    scoped_pause_targets,
)
from hermes_constants import get_hermes_home, reset_hermes_home_override, set_hermes_home_override
from hermes_time import now as hermes_now


def _write_config(home: Path, doc: object) -> None:
    home.mkdir(parents=True, exist_ok=True)
    if isinstance(doc, str):
        (home / "config.yaml").write_text(doc, encoding="utf-8")
    else:
        (home / "config.yaml").write_text(yaml.safe_dump(doc), encoding="utf-8")


def _write_jobs(home: Path, records: list[dict]) -> Path:
    cron_dir = home / "cron"
    cron_dir.mkdir(parents=True, exist_ok=True)
    path = cron_dir / "jobs.json"
    path.write_text(
        json.dumps({"jobs": records, "updated_at": hermes_now().isoformat()}, indent=2),
        encoding="utf-8",
    )
    return path


def _make_job(
    job_id: str,
    *,
    name: str = "Temp poll",
    prompt: str = "Check status",
    enabled: bool = True,
    state: str = "scheduled",
    last_status: str | None = "ok",
    last_run_at: str | None = None,
    paused_at: str | None = None,
    paused_reason: str | None = None,
    extra: dict | None = None,
) -> dict:
    now_iso = hermes_now().isoformat()
    next_iso = (hermes_now() + timedelta(minutes=15)).isoformat()
    rec = {
        "id": job_id,
        "name": name,
        "prompt": prompt,
        "skills": [],
        "skill": None,
        "model": None,
        "provider": None,
        "base_url": None,
        "script": None,
        "no_agent": False,
        "monitor_script": None,
        "monitor_url": None,
        "monitor_state": None,
        "context_from": None,
        "schedule": {"kind": "interval", "minutes": 15, "display": "every 15m"},
        "schedule_display": "every 15m",
        "repeat": {"times": None, "completed": 1},
        "enabled": enabled,
        "state": state,
        "paused_at": paused_at,
        "paused_reason": paused_reason,
        "created_at": now_iso,
        "next_run_at": None if state == "completed" else next_iso,
        "last_run_at": last_run_at or now_iso,
        "last_status": last_status,
        "last_error": None,
        "last_delivery_error": None,
        "last_delivery_unverified": None,
        "last_failure": None,
        "failure_streak": 0,
        "deliver": "local",
        "origin": None,
        "enabled_toolsets": None,
        "workdir": None,
    }
    if extra:
        rec.update(extra)
    return rec


def _enter_auditor(caller_id: str = "auditor-1", execution_id: str = "exec-auditor-1"):
    return enter_cron_execution(
        {"id": caller_id, "name": "Recurring Auditor"},
        execution_id,
        {"source": "builtin", "scheduled_instant": None, "started_at": hermes_now().isoformat()},
    )


def test_default_config_is_off_and_does_not_enable_broad_scheduling():
    from hermes_cli.config_defaults import DEFAULT_CONFIG

    assert DEFAULT_CONFIG["cron"]["scoped_pause_targets"] == {}

    home = get_hermes_home()
    _write_config(home, {"cron": {"scoped_pause_targets": {"auditor-1": ["poll-1"]}}})
    assert agent_scheduling_allowed() is False
    cfg = {"cron": {"scoped_pause_targets": {"auditor-1": ["poll-1"]}}}
    assert "cronjob" in scheduler._resolve_cron_disabled_toolsets(cfg)


def test_default_off_without_config_or_policy():
    home = get_hermes_home()
    _write_jobs(home, [_make_job("auditor-1"), _make_job("poll-1")])
    token = _enter_auditor("auditor-1")
    try:
        assert scoped_pause_targets() == ()
        with pytest.raises(ScopedPauseDeniedError) as exc_info:
            inspect_scoped_pause_target("poll-1")
        assert isinstance(exc_info.value, PermissionError)
        assert exc_info.value.reason == "policy_unavailable"

        _write_config(home, {})
        assert scoped_pause_targets() == ()
        with pytest.raises(ScopedPauseDeniedError) as exc_info:
            inspect_scoped_pause_target("poll-1")
        assert exc_info.value.reason == "target_not_allowed"

        # Broad allow_agent_scheduling never substitutes for explicit scoped_pause_targets.
        _write_config(home, {"cron": {"allow_agent_scheduling": True}})
        assert scoped_pause_targets() == ()
        with pytest.raises(ScopedPauseDeniedError) as exc_info:
            pause_scoped_cron_target("poll-1", expected_revision="sha256:" + "0" * 64)
        assert exc_info.value.reason == "target_not_allowed"
    finally:
        exit_cron_execution(token)

    stored = jobs.get_job("poll-1")
    assert stored is not None and stored["enabled"] is True and stored["state"] == "scheduled"


def test_authorized_auditor_inspects_and_pauses_target_with_unchanged_revision(monkeypatch):
    home = get_hermes_home()
    _write_config(home, {"cron": {"scoped_pause_targets": {"auditor-1": ["poll-1"]}}})
    _write_jobs(home, [_make_job("auditor-1"), _make_job("poll-1"), _make_job("sibling-1")])

    notified = []
    monkeypatch.setattr(scheduler, "_notify_provider_jobs_changed", lambda: notified.append(True))

    token = _enter_auditor("auditor-1")
    try:
        assert scoped_pause_targets() == ("poll-1",)
        snap = inspect_scoped_pause_target("poll-1")
        assert isinstance(snap, ScopedPauseTargetSnapshot)
        assert snap.job_id == "poll-1"
        assert snap.revision.startswith("sha256:") and len(snap.revision) == 71
        assert snap.state == "scheduled"
        assert snap.enabled is True
        assert snap.last_status == "ok"
        assert snap.last_delivery_unverified is False
        assert snap.repeat_completed == 1
        assert snap.repeat_times is None
        assert snap.active is False

        result = pause_scoped_cron_target(
            "poll-1",
            expected_revision=snap.revision,
            reason="Verified objective complete and required delivery confirmed.",
        )
        assert isinstance(result, ScopedPauseResult)
        assert result.job_id == "poll-1"
        assert result.paused is True
        assert result.already_paused is False
        assert result.previous_revision == snap.revision
        assert result.revision != snap.revision
        assert result.state == "paused"
        assert result.enabled is False
        assert result.paused_at is not None
        assert notified == [True]

        # Re-using the stale pre-pause revision is rejected.
        with pytest.raises(ScopedPauseConflictError) as stale_exc:
            pause_scoped_cron_target("poll-1", expected_revision=snap.revision)
        assert stale_exc.value.reason == "revision_mismatch"

        # Pausing with the new already-paused revision is an idempotent no-op.
        snap_after = inspect_scoped_pause_target("poll-1")
        assert snap_after is not None and snap_after.revision == result.revision
        idem = pause_scoped_cron_target("poll-1", expected_revision=snap_after.revision, reason="second")
        assert idem.paused is False
        assert idem.already_paused is True
        assert idem.revision == result.revision
        assert idem.paused_at == result.paused_at
    finally:
        exit_cron_execution(token)

    stored_poll = jobs.get_job("poll-1")
    assert stored_poll is not None
    assert stored_poll["enabled"] is False
    assert stored_poll["state"] == "paused"
    assert (
        stored_poll["paused_reason"]
        == "Paused by authorized cron job auditor-1: Verified objective complete and required delivery confirmed."
    )
    # Sibling job and executions.db untouched.
    stored_sibling = jobs.get_job("sibling-1")
    assert stored_sibling is not None and stored_sibling["enabled"] is True
    assert not (home / "cron" / "executions.db").exists()


def test_api_never_leaks_secrets_or_private_job_state(monkeypatch):
    from agent import runtime_scope

    home = get_hermes_home()
    secret_env = "SUPER_SECRET_API_TOKEN_987654"
    (home / ".env").write_text(f"MY_PRIVATE_TOKEN={secret_env}\n", encoding="utf-8")
    _write_config(home, {"cron": {"scoped_pause_targets": {"auditor-1": ["poll-1"]}}})

    monkeypatch.setattr(
        runtime_scope,
        "bind_profile_scope",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("secret scope binding must not run")),
    )

    private_markers = [
        secret_env,
        "PRIVATE_PROMPT_BODY_XYZ",
        "PRIVATE_JOB_NAME_XYZ",
        "PRIVATE_SCRIPT_PATH_XYZ",
        "https://private.internal/token=abc",
        "PRIVATE_MONITOR_STATE_XYZ",
        "telegram:-100999888777",
        "CHAT_ID_PRIVATE_999",
        "THREAD_ID_PRIVATE_888",
        "/private/workdir/secret",
        "https://private-base.internal/v1",
        "PRIVATE_ERROR_TRACEBACK_XYZ",
        "PRIVATE_DELIVERY_ERR_XYZ",
        "PRIVATE_FAILURE_DETAIL_XYZ",
        "PRIVATE_PAUSED_REASON_XYZ",
        "private-host-name:12345",
    ]
    stale_time = (hermes_now() - timedelta(hours=5)).isoformat()
    _write_jobs(home, [
        _make_job("auditor-1"),
        _make_job(
            "poll-1",
            name="PRIVATE_JOB_NAME_XYZ",
            prompt="PRIVATE_PROMPT_BODY_XYZ",
            paused_reason="PRIVATE_PAUSED_REASON_XYZ",
            extra={
                "script": "PRIVATE_SCRIPT_PATH_XYZ",
                "monitor_url": "https://private.internal/token=abc",
                "monitor_state": {"raw": "PRIVATE_MONITOR_STATE_XYZ"},
                "deliver": "telegram:-100999888777",
                "failure_deliver": "telegram:-100999888777",
                "origin": {
                    "platform": "telegram",
                    "chat_id": "CHAT_ID_PRIVATE_999",
                    "thread_id": "THREAD_ID_PRIVATE_888",
                },
                "workdir": "/private/workdir/secret",
                "base_url": "https://private-base.internal/v1",
                "last_error": "PRIVATE_ERROR_TRACEBACK_XYZ",
                "last_delivery_error": "PRIVATE_DELIVERY_ERR_XYZ",
                "last_delivery_unverified": ["telegram:-100999888777"],
                "last_failure": {"at": stale_time, "detail": "PRIVATE_FAILURE_DETAIL_XYZ"},
                "fire_claim": {"at": stale_time, "by": "private-host-name:12345:abc"},
                "run_claim": {"at": stale_time, "by": "private-host-name:12345:def"},
            },
        ),
    ])

    token = _enter_auditor("auditor-1")
    try:
        snap = inspect_scoped_pause_target("poll-1")
        assert snap is not None
        assert snap.last_delivery_unverified is True
        res = pause_scoped_cron_target("poll-1", expected_revision=snap.revision, reason="done")
        blob = json.dumps({"snap": dataclasses.asdict(snap), "res": dataclasses.asdict(res)})
        for marker in private_markers:
            assert marker not in blob, f"Private marker leaked: {marker}"
    finally:
        exit_cron_execution(token)


def test_wrong_context_and_env_fallback_are_denied(monkeypatch):
    home = get_hermes_home()
    _write_config(home, {"cron": {"scoped_pause_targets": {"auditor-1": ["poll-1"]}}})
    _write_jobs(home, [_make_job("auditor-1"), _make_job("poll-1")])

    monkeypatch.setenv("HERMES_CRON_JOB_ID", "auditor-1")
    monkeypatch.setenv("CRON_JOB_ID", "auditor-1")
    assert scoped_pause_targets() == ()
    with pytest.raises(ScopedPauseDeniedError) as exc_info:
        inspect_scoped_pause_target("poll-1")
    assert exc_info.value.reason == "not_in_cron"

    with pytest.raises(ScopedPauseDeniedError) as exc_info:
        pause_scoped_cron_target("poll-1", expected_revision="sha256:" + "0" * 64)
    assert exc_info.value.reason == "not_in_cron"


def test_delegated_child_and_subprocess_marker_cannot_inherit_pause_authority(monkeypatch):
    home = get_hermes_home()
    _write_config(home, {"cron": {"scoped_pause_targets": {"auditor-1": ["poll-1"]}}})
    _write_jobs(home, [_make_job("auditor-1"), _make_job("poll-1")])

    token = _enter_auditor("auditor-1")
    try:
        snap = inspect_scoped_pause_target("poll-1")
        assert snap is not None

        with delegated_child_context("child-session"):
            assert scoped_pause_targets() == ()
            with pytest.raises(ScopedPauseDeniedError) as exc_info:
                inspect_scoped_pause_target("poll-1")
            assert exc_info.value.reason == "delegated_child"
            with pytest.raises(ScopedPauseDeniedError) as exc_info:
                pause_scoped_cron_target("poll-1", expected_revision=snap.revision)
            assert exc_info.value.reason == "delegated_child"

        from cron.execution_identity import current_cron_execution

        monkeypatch.setenv(DELEGATED_CHILD_ENV_MARKER, "1")
        # Existing cron identity APIs stay ContextVar-based when only the env marker is set.
        assert current_cron_execution() is not None
        assert current_cron_execution().job_id == "auditor-1"
        # Scoped pause still denies when the subprocess delegation marker is present.
        assert scoped_pause_targets() == ()
        with pytest.raises(ScopedPauseDeniedError) as exc_info:
            pause_scoped_cron_target("poll-1", expected_revision=snap.revision)
        assert exc_info.value.reason == "delegated_child"
    finally:
        exit_cron_execution(token)

    assert jobs.get_job("poll-1")["enabled"] is True


def test_copied_context_cannot_pause_after_execution_ends_or_job_fires_again():
    home = get_hermes_home()
    _write_config(home, {"cron": {"scoped_pause_targets": {"auditor-1": ["poll-1"]}}})
    _write_jobs(home, [_make_job("auditor-1"), _make_job("poll-1")])

    token = _enter_auditor("auditor-1")
    try:
        snap = inspect_scoped_pause_target("poll-1")
        assert snap is not None
        retained = contextvars.copy_context()  # what a timed-out hook worker keeps
    finally:
        exit_cron_execution(token)

    def attempt():
        assert scoped_pause_targets() == ()
        with pytest.raises(ScopedPauseDeniedError) as exc_info:
            pause_scoped_cron_target("poll-1", expected_revision=snap.revision)
        return exc_info.value.reason

    assert retained.run(attempt) == "execution_ended"

    # The same job firing again binds a new execution; the stale copy stays denied.
    token2 = _enter_auditor("auditor-1", execution_id="exec-auditor-2")
    try:
        assert retained.run(attempt) == "execution_ended"
    finally:
        exit_cron_execution(token2)

    assert jobs.get_job("poll-1")["enabled"] is True


def test_authority_revoked_while_waiting_for_locks_blocks_the_write(monkeypatch):
    home = get_hermes_home()
    _write_config(home, {"cron": {"scoped_pause_targets": {"auditor-1": ["poll-1"]}}})
    _write_jobs(home, [_make_job("auditor-1"), _make_job("poll-1")])

    from cron import scoped_pause as scoped_pause_module
    from cron.execution_identity import _CURRENT

    token = _enter_auditor("auditor-1")
    try:
        snap = inspect_scoped_pause_target("poll-1")
        original = scoped_pause_module._target_active_reason

        def end_execution_after_lock_checks(*args, **kwargs):
            result = original(*args, **kwargs)
            _CURRENT.get().ended.set()  # the owning execution ends while the write holds its locks
            return result

        monkeypatch.setattr(scoped_pause_module, "_target_active_reason", end_execution_after_lock_checks)
        with pytest.raises(ScopedPauseDeniedError) as exc_info:
            pause_scoped_cron_target("poll-1", expected_revision=snap.revision)
        assert exc_info.value.reason == "execution_ended"
    finally:
        exit_cron_execution(token)

    assert jobs.get_job("poll-1")["enabled"] is True


def test_unauthorized_caller_self_pause_names_wildcards_labels_and_prefixes_are_rejected():
    home = get_hermes_home()
    _write_config(home, {"cron": {"scoped_pause_targets": {"auditor-1": ["poll-1"]}}})
    _write_jobs(home, [
        _make_job("auditor-1"),
        _make_job("other-cron"),
        _make_job("poll-1", name="temp-poll"),
        _make_job("poll-2", name="poll-1"),  # name collides with allowed ID
    ])

    tok_other = _enter_auditor("other-cron")
    try:
        assert scoped_pause_targets() == ()
        with pytest.raises(ScopedPauseDeniedError) as exc_info:
            inspect_scoped_pause_target("poll-1")
        assert exc_info.value.reason == "target_not_allowed"
        assert "auditor-1" not in str(exc_info.value)
    finally:
        exit_cron_execution(tok_other)

    tok_auditor = _enter_auditor("auditor-1")
    try:
        with pytest.raises(ScopedPauseDeniedError) as exc_info:
            inspect_scoped_pause_target("auditor-1")
        assert exc_info.value.reason == "self_target"

        with pytest.raises(ScopedPauseDeniedError) as exc_info:
            pause_scoped_cron_target("auditor-1", expected_revision="sha256:" + "a" * 64)
        assert exc_info.value.reason == "self_target"

        with pytest.raises(ScopedPauseDeniedError) as exc_info:
            inspect_scoped_pause_target("poll-2")
        assert exc_info.value.reason == "target_not_allowed"

        with pytest.raises(ScopedPauseDeniedError) as exc_info:
            inspect_scoped_pause_target("temp-poll")
        assert exc_info.value.reason == "target_not_allowed"

        for bad_target in (
            "",
            " poll-1",
            "poll-1 ",
            "*",
            "poll-*",
            "poll-?",
            "poll-[1]",
            "label:temp",
            "prefix:poll",
            "name:temp-poll",
            "../poll-1",
            "a/b",
            None,
            123,
        ):
            with pytest.raises(ScopedPauseDeniedError) as exc_info:
                inspect_scoped_pause_target(bad_target)  # type: ignore[arg-type]
            assert exc_info.value.reason == "invalid_target_id", bad_target

        snap = inspect_scoped_pause_target("poll-1")
        assert snap is not None and snap.job_id == "poll-1"
        pause_scoped_cron_target("poll-1", expected_revision=snap.revision)
    finally:
        exit_cron_execution(tok_auditor)

    assert jobs.get_job("poll-1")["enabled"] is False
    assert jobs.get_job("poll-2")["enabled"] is True


@pytest.mark.parametrize("bad_doc, expected_reason", [
    ("cron: {scoped_pause_targets: [broken", "policy_unavailable"),
    ("- just-a-list\n", "policy_unavailable"),
    ({"cron": "not-a-dict"}, "policy_malformed"),
    ({"cron": None}, "policy_malformed"),
    ({"cron": {"scoped_pause_targets": None}}, "policy_malformed"),
    ({"cron": {"scoped_pause_targets": ["poll-1"]}}, "policy_malformed"),
    ({"cron": {"scoped_pause_targets": "poll-1"}}, "policy_malformed"),
    ({"cron": {"scoped_pause_targets": {"auditor-1": "poll-1"}}}, "policy_malformed"),
    ({"cron": {"scoped_pause_targets": {"auditor-1": {"poll-1": True}}}}, "policy_malformed"),
    ({"cron": {"scoped_pause_targets": {"*": ["poll-1"]}}}, "policy_malformed"),
    ({"cron": {"scoped_pause_targets": {"auditor-1": ["*"]}}}, "policy_malformed"),
    ({"cron": {"scoped_pause_targets": {"auditor-1": ["poll-*"]}}}, "policy_malformed"),
    ({"cron": {"scoped_pause_targets": {"auditor-1": ["label:temp"]}}}, "policy_malformed"),
    ({"cron": {"scoped_pause_targets": {"auditor-1": ["prefix:poll"]}}}, "policy_malformed"),
    ({"cron": {"scoped_pause_targets": {"auditor-1": ["auditor-1"]}}}, "policy_malformed"),
    ({"cron": {"scoped_pause_targets": {"auditor-1": ["poll-1", "auditor-1"]}}}, "policy_malformed"),
    ({"cron": {"scoped_pause_targets": {"auditor-1": ["poll-1", "poll-1"]}}}, "policy_malformed"),
    ({"cron": {"scoped_pause_targets": {"auditor-1": [123]}}}, "policy_malformed"),
    ({"cron": {"scoped_pause_targets": {"auditor-1": ["../poll-1"]}}}, "policy_malformed"),
    ({"cron": {"scoped_pause_targets": {"auditor-1": ["poll-1"], "bad*": ["poll-2"]}}}, "policy_malformed"),
    ({"cron": {"scoped_pause_targets": {"auditor-1": ["${SCOPED_PAUSE_ENV_TARGET}"]}}}, "policy_malformed"),
])
def test_malformed_or_unreadable_config_fails_closed(bad_doc, expected_reason, monkeypatch):
    monkeypatch.setenv("SCOPED_PAUSE_ENV_TARGET", "poll-1")
    home = get_hermes_home()
    _write_config(home, {"cron": {"scoped_pause_targets": {"auditor-1": ["poll-1"]}}})
    _write_jobs(home, [_make_job("auditor-1"), _make_job("poll-1")])

    token = _enter_auditor("auditor-1")
    try:
        snap = inspect_scoped_pause_target("poll-1")
        assert snap is not None

        _write_config(home, bad_doc)
        assert scoped_pause_targets() == ()
        with pytest.raises(ScopedPauseDeniedError) as exc_info:
            pause_scoped_cron_target("poll-1", expected_revision=snap.revision)
        assert exc_info.value.reason == expected_reason
    finally:
        exit_cron_execution(token)

    assert jobs.get_job("poll-1")["enabled"] is True


def test_config_backend_unavailable_fails_closed(monkeypatch):
    from hermes_cli import config_backend, config_effective

    home = get_hermes_home()
    _write_config(home, {"cron": {"scoped_pause_targets": {"auditor-1": ["poll-1"]}}})
    _write_jobs(home, [_make_job("auditor-1"), _make_job("poll-1")])

    def fail_backend(*a, **kw):
        raise config_backend.ConfigBackendUnavailable("backend down")

    token = _enter_auditor("auditor-1")
    try:
        snap = inspect_scoped_pause_target("poll-1")
        assert snap is not None
        monkeypatch.setattr(config_effective, "load_user_config_effective", fail_backend)
        assert scoped_pause_targets() == ()
        with pytest.raises(ScopedPauseDeniedError) as exc_info:
            pause_scoped_cron_target("poll-1", expected_revision=snap.revision)
        assert exc_info.value.reason == "policy_unavailable"
    finally:
        exit_cron_execution(token)


def test_cross_profile_scope_and_store_writes_are_rejected(tmp_path):
    from hermes_cli.plugins import PluginContext, PluginManager, PluginManifest

    profile_a = get_hermes_home()
    profile_b = tmp_path / "profiles" / "profile-b"
    profile_b.mkdir(parents=True)

    _write_config(profile_a, {"cron": {"scoped_pause_targets": {"auditor-1": ["poll-1"]}}})
    _write_config(profile_b, {"cron": {"scoped_pause_targets": {"auditor-1": ["poll-1"]}}})
    _write_jobs(profile_a, [_make_job("auditor-1"), _make_job("poll-1")])
    _write_jobs(profile_b, [_make_job("auditor-1"), _make_job("poll-1")])

    ctx_a = PluginContext(
        PluginManifest(name="audit-a"),
        PluginManager(scope_key=str(profile_a), owner_home=profile_a),
    )
    ctx_b = PluginContext(
        PluginManifest(name="audit-b"),
        PluginManager(scope_key=str(profile_b), owner_home=profile_b),
    )

    token = _enter_auditor("auditor-1")
    try:
        snap_a = ctx_a.inspect_scoped_cron_pause_target("poll-1")
        assert snap_a is not None
        assert ctx_a.cron_scoped_pause_targets() == ("poll-1",)

        assert ctx_b.cron_scoped_pause_targets() == ()
        with pytest.raises(ScopedPauseDeniedError) as exc_info:
            ctx_b.pause_scoped_cron_target("poll-1", expected_revision=snap_a.revision)
        assert exc_info.value.reason == "profile_mismatch"

        home_token = set_hermes_home_override(profile_b)
        try:
            assert scoped_pause_targets() == ()
            with pytest.raises(ScopedPauseDeniedError) as exc_info:
                pause_scoped_cron_target("poll-1", expected_revision=snap_a.revision)
            assert exc_info.value.reason == "profile_mismatch"
        finally:
            reset_hermes_home_override(home_token)

        with jobs.use_cron_store(profile_b):
            with pytest.raises(ScopedPauseDeniedError) as exc_info:
                pause_scoped_cron_target("poll-1", expected_revision=snap_a.revision)
            assert exc_info.value.reason == "profile_mismatch"

        res = ctx_a.pause_scoped_cron_target("poll-1", expected_revision=snap_a.revision)
        assert res.paused is True
    finally:
        exit_cron_execution(token)

    assert jobs.get_job("poll-1")["enabled"] is False
    with jobs.use_cron_store(profile_b):
        assert jobs.get_job("poll-1")["enabled"] is True


def test_changed_replaced_missing_ambiguous_terminal_corrupt_and_lock_unavailable(monkeypatch):
    home = get_hermes_home()
    _write_config(home, {"cron": {"scoped_pause_targets": {"auditor-1": ["poll-1", "done-1", "dup-1", "gone-1"]}}})
    _write_jobs(home, [
        _make_job("auditor-1"),
        _make_job("poll-1", prompt="v1"),
        _make_job("done-1", enabled=False, state="completed"),
        _make_job("dup-1", prompt="first"),
        _make_job("dup-1", prompt="second"),
    ])

    token = _enter_auditor("auditor-1")
    try:
        assert inspect_scoped_pause_target("gone-1") is None
        with pytest.raises(ScopedPauseConflictError) as exc_info:
            pause_scoped_cron_target("gone-1", expected_revision="sha256:" + "0" * 64)
        assert exc_info.value.reason == "missing_target"

        with pytest.raises(ScopedPauseConflictError) as exc_info:
            inspect_scoped_pause_target("dup-1")
        assert exc_info.value.reason == "ambiguous_target"
        with pytest.raises(ScopedPauseConflictError) as exc_info:
            pause_scoped_cron_target("dup-1", expected_revision="sha256:" + "0" * 64)
        assert exc_info.value.reason == "ambiguous_target"

        done_snap = inspect_scoped_pause_target("done-1")
        assert done_snap is not None and done_snap.state == "completed"
        with pytest.raises(ScopedPauseConflictError) as exc_info:
            pause_scoped_cron_target("done-1", expected_revision=done_snap.revision)
        assert exc_info.value.reason == "target_terminal"

        snap_v1 = inspect_scoped_pause_target("poll-1")
        assert snap_v1 is not None
        jobs.update_job("poll-1", {"prompt": "v2"})
        with pytest.raises(ScopedPauseConflictError) as exc_info:
            pause_scoped_cron_target("poll-1", expected_revision=snap_v1.revision)
        assert exc_info.value.reason == "revision_mismatch"

        snap_v2 = inspect_scoped_pause_target("poll-1")
        assert snap_v2 is not None
        replacement = _make_job("poll-1", prompt="v2")
        replacement["created_at"] = (hermes_now() + timedelta(seconds=5)).isoformat()
        _write_jobs(home, [_make_job("auditor-1"), replacement])
        with pytest.raises(ScopedPauseConflictError) as exc_info:
            pause_scoped_cron_target("poll-1", expected_revision=snap_v2.revision)
        assert exc_info.value.reason == "revision_mismatch"

        with pytest.raises(ScopedPauseConflictError) as exc_info:
            pause_scoped_cron_target("poll-1", expected_revision="")
        assert exc_info.value.reason == "invalid_revision"

        # Non-ASCII revision mismatches cleanly instead of raising TypeError.
        with pytest.raises(ScopedPauseConflictError) as exc_info:
            pause_scoped_cron_target("poll-1", expected_revision="sha256:é" + "0" * 63)
        assert exc_info.value.reason == "revision_mismatch"

        @contextlib.contextmanager
        def denied_fire_lock(_job_id: str):
            yield False

        snap_live = inspect_scoped_pause_target("poll-1")
        assert snap_live is not None
        real_fire_lock = jobs._fire_job_lock
        monkeypatch.setattr(jobs, "_fire_job_lock", denied_fire_lock)
        try:
            with pytest.raises(ScopedPauseConflictError) as exc_info:
                pause_scoped_cron_target("poll-1", expected_revision=snap_live.revision)
            assert exc_info.value.reason == "lock_unavailable"
        finally:
            monkeypatch.setattr(jobs, "_fire_job_lock", real_fire_lock)

        # Degraded _jobs_lock (fire fence succeeds, .jobs.lock degrades to in-process only) must fail closed.
        real_acquire_flock = jobs._acquire_flock
        monkeypatch.setattr(
            jobs,
            "_acquire_flock",
            lambda fd, timeout: False if str(getattr(fd, "name", "")).endswith(".jobs.lock") else real_acquire_flock(fd, timeout),
        )
        try:
            with pytest.raises(ScopedPauseConflictError) as exc_info:
                pause_scoped_cron_target("poll-1", expected_revision=snap_live.revision)
            assert exc_info.value.reason == "lock_unavailable"
        finally:
            monkeypatch.setattr(jobs, "_acquire_flock", real_acquire_flock)

        # Store write error wraps cleanly into ScopedPauseConflictError.
        real_save_jobs = jobs.save_jobs
        monkeypatch.setattr(jobs, "save_jobs", lambda *_a, **_kw: (_ for _ in ()).throw(OSError("disk full")))
        try:
            with pytest.raises(ScopedPauseConflictError) as exc_info:
                pause_scoped_cron_target("poll-1", expected_revision=snap_live.revision)
            assert exc_info.value.reason == "store_write_failed"
        finally:
            monkeypatch.setattr(jobs, "save_jobs", real_save_jobs)

        corrupt_text = "{not valid json"
        (home / "cron" / "jobs.json").write_text(corrupt_text, encoding="utf-8")
        with pytest.raises(ScopedPauseConflictError) as exc_info:
            pause_scoped_cron_target("poll-1", expected_revision=snap_v2.revision)
        assert exc_info.value.reason == "store_corrupt"
        assert (home / "cron" / "jobs.json").read_text(encoding="utf-8") == corrupt_text
    finally:
        exit_cron_execution(token)


def test_running_claimed_pending_slot_and_active_ledger_targets_are_rejected_and_never_cancelled(monkeypatch):
    home = get_hermes_home()
    _write_config(home, {"cron": {"scoped_pause_targets": {"auditor-1": ["poll-1"]}}})
    _write_jobs(home, [_make_job("auditor-1"), _make_job("poll-1")])

    cancel_run_spy = MagicMock()
    request_cancel_spy = MagicMock()
    import cron.cancellation as cancellation_mod
    monkeypatch.setattr(cancellation_mod, "cancel_run", cancel_run_spy)
    monkeypatch.setattr(cancellation_mod, "request_cancel", request_cancel_spy)

    token = _enter_auditor("auditor-1")
    try:
        snap = inspect_scoped_pause_target("poll-1")
        assert snap is not None
        monkeypatch.setattr(scheduler, "is_job_running", lambda jid, home=None: jid == "poll-1")
        assert inspect_scoped_pause_target("poll-1").active is True
        with pytest.raises(ScopedPauseConflictError) as exc_info:
            pause_scoped_cron_target("poll-1", expected_revision=snap.revision)
        assert exc_info.value.reason == "target_running"
        monkeypatch.setattr(scheduler, "is_job_running", lambda jid, home=None: False)

        live_claim = {"at": hermes_now().isoformat(), "by": f"host:{os.getpid()}:tok1"}
        _write_jobs(home, [_make_job("auditor-1"), _make_job("poll-1", extra={"fire_claim": live_claim})])
        snap_claimed = inspect_scoped_pause_target("poll-1")
        assert snap_claimed is not None and snap_claimed.active is True
        with pytest.raises(ScopedPauseConflictError) as exc_info:
            pause_scoped_cron_target("poll-1", expected_revision=snap_claimed.revision)
        assert exc_info.value.reason == "target_claimed"

        _write_jobs(home, [_make_job("auditor-1"), _make_job("poll-1", extra={"run_claim": live_claim})])
        snap_run_claim = inspect_scoped_pause_target("poll-1")
        assert snap_run_claim is not None and snap_run_claim.active is True
        with pytest.raises(ScopedPauseConflictError) as exc_info:
            pause_scoped_cron_target("poll-1", expected_revision=snap_run_claim.revision)
        assert exc_info.value.reason == "target_claimed"

        live_pending = {
            "scheduled_at": hermes_now().isoformat(),
            "at": hermes_now().isoformat(),
            "by": f"host:{os.getpid()}",
        }
        _write_jobs(home, [_make_job("auditor-1"), _make_job("poll-1", extra={"pending_slot": live_pending})])
        snap_pending = inspect_scoped_pause_target("poll-1")
        assert snap_pending is not None and snap_pending.active is True
        with pytest.raises(ScopedPauseConflictError) as exc_info:
            pause_scoped_cron_target("poll-1", expected_revision=snap_pending.revision)
        assert exc_info.value.reason == "target_claimed"

        _write_jobs(home, [_make_job("auditor-1"), _make_job("poll-1")])
        exec_row = executions.create_execution("poll-1", source="builtin")
        snap_ledger = inspect_scoped_pause_target("poll-1")
        assert snap_ledger is not None and snap_ledger.active is True
        with pytest.raises(ScopedPauseConflictError) as exc_info:
            pause_scoped_cron_target("poll-1", expected_revision=snap_ledger.revision)
        assert exc_info.value.reason == "target_claimed"

        executions.finish_execution(exec_row["id"], success=True)
        snap_idle = inspect_scoped_pause_target("poll-1")
        assert snap_idle is not None and snap_idle.active is False
        res = pause_scoped_cron_target("poll-1", expected_revision=snap_idle.revision)
        assert res.paused is True
    finally:
        exit_cron_execution(token)

    assert cancel_run_spy.call_count == 0
    assert request_cancel_spy.call_count == 0
    cancels_dir = home / "cron" / "cancels"
    assert not cancels_dir.exists() or list(cancels_dir.iterdir()) == []


def test_atomic_race_between_claim_for_fire_and_scoped_pause():
    """Either claim_job_for_fire wins OR pause_scoped_cron_target wins — never both."""
    home = get_hermes_home()
    _write_config(home, {"cron": {"scoped_pause_targets": {"auditor-1": ["poll-1"]}}})

    pause_wins = 0
    claim_wins = 0
    for iteration in range(12):
        _write_jobs(home, [_make_job("auditor-1"), _make_job("poll-1", prompt=f"iter-{iteration}")])
        token = _enter_auditor("auditor-1", execution_id=f"exec-race-{iteration}")
        try:
            snap = inspect_scoped_pause_target("poll-1")
            assert snap is not None
            barrier = threading.Barrier(2)
            outcomes: dict[str, object] = {}

            def run_pause():
                try:
                    barrier.wait(timeout=5.0)
                    outcomes["pause"] = pause_scoped_cron_target("poll-1", expected_revision=snap.revision)
                except ScopedPauseConflictError as exc:
                    outcomes["pause"] = exc

            def run_claim():
                barrier.wait(timeout=5.0)
                outcomes["claim"] = jobs.claim_job_for_fire("poll-1")

            ctx_pause = contextvars.copy_context()
            ctx_claim = contextvars.copy_context()
            t1 = threading.Thread(target=ctx_pause.run, args=(run_pause,))
            t2 = threading.Thread(target=ctx_claim.run, args=(run_claim,))
            t1.start()
            t2.start()
            t1.join(timeout=10.0)
            t2.join(timeout=10.0)

            claim_won = outcomes["claim"] is True
            pause_won = isinstance(outcomes["pause"], ScopedPauseResult) and outcomes["pause"].paused
            assert claim_won != pause_won, f"iter {iteration}: claim={outcomes['claim']!r}, pause={outcomes['pause']!r}"
            stored = jobs.get_job("poll-1")
            assert stored is not None
            if pause_won:
                pause_wins += 1
                assert stored["enabled"] is False
                assert stored["state"] == "paused"
                assert not stored.get("fire_claim")
            else:
                claim_wins += 1
                assert isinstance(outcomes["pause"], ScopedPauseConflictError)
                assert outcomes["pause"].reason in {"target_claimed", "revision_mismatch"}
                assert stored["enabled"] is True
                assert stored.get("fire_claim") is not None
        finally:
            exit_cron_execution(token)

    assert pause_wins + claim_wins == 12


def test_atomic_race_between_update_job_and_scoped_pause():
    """A concurrent edit either lands after pause or causes pause to reject with revision_mismatch."""
    home = get_hermes_home()
    _write_config(home, {"cron": {"scoped_pause_targets": {"auditor-1": ["poll-1"]}}})

    for iteration in range(12):
        _write_jobs(home, [_make_job("auditor-1"), _make_job("poll-1", prompt=f"v1-{iteration}")])
        token = _enter_auditor("auditor-1", execution_id=f"exec-edit-race-{iteration}")
        try:
            snap = inspect_scoped_pause_target("poll-1")
            assert snap is not None
            barrier = threading.Barrier(2)
            outcomes: dict[str, object] = {}

            def run_pause():
                try:
                    barrier.wait(timeout=5.0)
                    outcomes["pause"] = pause_scoped_cron_target("poll-1", expected_revision=snap.revision)
                except ScopedPauseConflictError as exc:
                    outcomes["pause"] = exc

            def run_edit():
                barrier.wait(timeout=5.0)
                outcomes["edit"] = jobs.update_job("poll-1", {"prompt": f"v2-{iteration}"})

            ctx_pause = contextvars.copy_context()
            ctx_edit = contextvars.copy_context()
            t1 = threading.Thread(target=ctx_pause.run, args=(run_pause,))
            t2 = threading.Thread(target=ctx_edit.run, args=(run_edit,))
            t1.start()
            t2.start()
            t1.join(timeout=10.0)
            t2.join(timeout=10.0)

            stored = jobs.get_job("poll-1")
            assert stored is not None
            assert stored["prompt"] == f"v2-{iteration}"
            if isinstance(outcomes["pause"], ScopedPauseConflictError):
                assert outcomes["pause"].reason == "revision_mismatch"
                assert stored["enabled"] is True
            else:
                assert isinstance(outcomes["pause"], ScopedPauseResult)
                assert outcomes["pause"].paused is True
                assert stored["enabled"] is False
        finally:
            exit_cron_execution(token)


def test_plugin_host_wire_preserves_scoped_pause_exceptions_and_dataclasses():
    from hermes_cli.plugin_host_wire import decode, encode, error_payload, raise_remote, restore

    for cls, reason in (
        (ScopedPauseDeniedError, "target_not_allowed"),
        (ScopedPauseConflictError, "revision_mismatch"),
    ):
        payload = error_payload(cls("blocked", reason=reason))
        with pytest.raises(cls) as exc_info:
            raise_remote(payload)
        assert exc_info.value.reason == reason

    snap = ScopedPauseTargetSnapshot(
        job_id="poll-1",
        revision="sha256:" + "a" * 64,
        state="scheduled",
        enabled=True,
        created_at="2026-12-26T00:00:00+00:00",
        next_run_at="2026-12-26T00:15:00+00:00",
        last_run_at="2026-12-26T00:00:00+00:00",
        last_status="ok",
        last_delivery_unverified=False,
        repeat_completed=1,
        repeat_times=None,
        paused_at=None,
        active=False,
    )
    assert restore(decode(encode(snap)), ScopedPauseTargetSnapshot) == snap

    res = ScopedPauseResult(
        job_id="poll-1",
        paused=True,
        already_paused=False,
        previous_revision="sha256:" + "a" * 64,
        revision="sha256:" + "b" * 64,
        state="paused",
        enabled=False,
        paused_at="2026-12-26T00:01:00+00:00",
    )
    assert restore(decode(encode(res)), ScopedPauseResult) == res


def test_handoff_pending_and_corrupt_executions_ledger_fail_closed():
    import time

    home = get_hermes_home()
    _write_config(home, {"cron": {"scoped_pause_targets": {"auditor-1": ["poll-1"]}}})
    _write_jobs(home, [_make_job("auditor-1"), _make_job("poll-1")])

    # Seed a claimed execution with a dead PID + foreign process_id, but active handoff grace.
    row = executions.create_execution("poll-1", source="builtin")
    with executions._transaction() as conn:
        conn.execute(
            """UPDATE executions
               SET process_id='other-proc', pid=99999999, process_started_at=1,
                   handoff_pending=1, handoff_started_at=?
               WHERE id=?""",
            (time.time(), row["id"]),
        )

    token = _enter_auditor("auditor-1")
    try:
        snap = inspect_scoped_pause_target("poll-1")
        assert snap is not None and snap.active is True
        with pytest.raises(ScopedPauseConflictError) as exc_info:
            pause_scoped_cron_target("poll-1", expected_revision=snap.revision)
        assert exc_info.value.reason == "target_claimed"

        # Corrupt executions.db must fail closed on both inspect and pause.
        (home / "cron" / "executions.db").write_bytes(b"not a sqlite database")
        with pytest.raises(ScopedPauseConflictError) as exc_info:
            inspect_scoped_pause_target("poll-1")
        assert exc_info.value.reason == "store_corrupt"
        with pytest.raises(ScopedPauseConflictError) as exc_info:
            pause_scoped_cron_target("poll-1", expected_revision=snap.revision)
        assert exc_info.value.reason == "store_corrupt"
    finally:
        exit_cron_execution(token)


def test_frozen_worker_uses_snapshot_for_own_profile(monkeypatch):
    from agent import safe_worker_policy

    home = get_hermes_home()
    # No config.yaml on disk — a frozen worker answers from its own config snapshot.
    _write_jobs(home, [_make_job("auditor-1"), _make_job("poll-1")])
    monkeypatch.setattr(
        safe_worker_policy,
        "worker_config_snapshot",
        lambda: {"cron": {"scoped_pause_targets": {"auditor-1": ["poll-1"]}}},
    )

    token = _enter_auditor("auditor-1")
    try:
        assert scoped_pause_targets() == ("poll-1",)
        snap = inspect_scoped_pause_target("poll-1")
        assert snap is not None
        res = pause_scoped_cron_target("poll-1", expected_revision=snap.revision)
        assert res.paused is True
    finally:
        exit_cron_execution(token)


def test_remote_plugin_context_restores_scoped_pause_types_and_guards_unloaded():
    from hermes_cli.plugin_host_child import RemotePluginContext
    from hermes_cli.plugin_host_wire import decode, encode

    snap = ScopedPauseTargetSnapshot(
        job_id="poll-1",
        revision="sha256:" + "c" * 64,
        state="scheduled",
        enabled=True,
        created_at="2026-12-26T00:00:00+00:00",
        next_run_at="2026-12-26T00:15:00+00:00",
        last_run_at="2026-12-26T00:00:00+00:00",
        last_status="ok",
        last_delivery_unverified=False,
        repeat_completed=1,
        repeat_times=None,
        paused_at=None,
        active=False,
    )
    res = ScopedPauseResult(
        job_id="poll-1",
        paused=True,
        already_paused=False,
        previous_revision=snap.revision,
        revision="sha256:" + "d" * 64,
        state="paused",
        enabled=False,
        paused_at="2026-12-26T00:01:00+00:00",
    )

    replies = {
        "cron_scoped_pause_targets": ["poll-1"],
        "inspect_scoped_cron_pause_target": decode(encode(snap)),
        "pause_scoped_cron_target": decode(encode(res)),
    }

    class _StubRuntime:
        def ctx_call(self, _key, _load, method, *args, **kwargs):
            return replies[method]

    rctx = RemotePluginContext(_StubRuntime(), "audit", {"load": 1, "ctx_methods": list(replies)})
    assert rctx.cron_scoped_pause_targets() == ("poll-1",)
    assert rctx.inspect_scoped_cron_pause_target("poll-1") == snap
    assert rctx.pause_scoped_cron_target("poll-1", expected_revision=snap.revision) == res

    replies["cron_scoped_pause_targets"] = None
    replies["pause_scoped_cron_target"] = None
    assert rctx.cron_scoped_pause_targets() == ()
    with pytest.raises(RuntimeError):
        rctx.pause_scoped_cron_target("poll-1", expected_revision=snap.revision)


def test_paused_reason_strips_control_chars_and_attributes_caller():
    home = get_hermes_home()
    _write_config(home, {"cron": {"scoped_pause_targets": {"auditor-1": ["poll-1"]}}})
    _write_jobs(home, [_make_job("auditor-1"), _make_job("poll-1")])

    token = _enter_auditor("auditor-1")
    try:
        snap = inspect_scoped_pause_target("poll-1")
        assert snap is not None
        res = pause_scoped_cron_target(
            "poll-1",
            expected_revision=snap.revision,
            reason="verified\x1b[31m\x00\ndone",
        )
        assert res.paused is True
    finally:
        exit_cron_execution(token)

    stored = jobs.get_job("poll-1")
    assert stored is not None
    assert stored["paused_reason"] == "Paused by authorized cron job auditor-1: verified [31m done"
    assert "\x1b" not in stored["paused_reason"]
    assert "\x00" not in stored["paused_reason"]
