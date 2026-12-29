"""Cron RBAC runtime (req 10a/10b): job runs with the creator's current role."""

import pytest

from cron.scheduler import _resolve_cron_enabled_toolsets


def _config(roles=None, subjects=None):
    return {
        "toolset_rbac": {
            "toolset_roles": roles or {
                "owner": ["*"],
                "member": ["web", "todo"],
                "guest": ["todo"],
            },
            "subjects": subjects if subjects is not None else {
                "telegram": {"123": "member", "999": "guest"},
                "local": {"local:owner": "owner"},
            },
        },
        "platform_toolsets": {"cron": ["web", "todo", "skills", "terminal"]},
    }


def _job(origin_platform="telegram", origin_user_id="123", toolsets=None, modifier=("telegram", "123")):
    job = {"enabled_toolsets": toolsets if toolsets is not None else ["web", "todo", "skills", "terminal"]}
    if origin_platform is not None:
        job["origin"] = {"platform": origin_platform, "user_id": origin_user_id, "chat_id": "c1"}
    if modifier is not None:
        job["last_modified_by"] = {
            "surface": modifier[0], "subject_id": modifier[1], "verified": True, "provenance": "t"}
    return job


def test_creator_role_caps_job_toolsets():
    cfg = _config()
    job = _job()
    assert _resolve_cron_enabled_toolsets(job, cfg) == ["web", "todo"]


def test_creator_role_change_at_runtime_restricts():
    cfg = _config(subjects={
        "telegram": {"123": "guest"},
        "local": {"local:owner": "owner"},
    })
    assert _resolve_cron_enabled_toolsets({"enabled_toolsets": ["web", "todo"], **{k: v for k, v in _job().items() if k != "enabled_toolsets"}}, cfg) == ["todo"]


def test_owner_role_keeps_platform_and_job_toolsets():
    cfg = _config()
    job = _job(origin_platform="local", origin_user_id="local:owner", modifier=("local", "local:owner"))
    assert _resolve_cron_enabled_toolsets(job, cfg) == ["web", "todo", "skills", "terminal"]


def test_missing_origin_denies_run():
    cfg = _config()
    job = _job(origin_platform=None)
    with pytest.raises(RuntimeError, match="no verified creator identity"):
        _resolve_cron_enabled_toolsets(job, cfg)


def test_missing_last_modified_by_denies_run():
    cfg = _config()
    job = _job(modifier=None)
    with pytest.raises(RuntimeError, match="last_modified_by"):
        _resolve_cron_enabled_toolsets(job, cfg)


def test_unverified_origin_format_denies_run():
    cfg = _config()
    job = _job(origin_platform="telegram", origin_user_id="not valid id")
    with pytest.raises(RuntimeError, match="no verified creator identity"):
        _resolve_cron_enabled_toolsets(job, cfg)


def test_gating_off_preserves_existing_behavior():
    cfg = {"platform_toolsets": {"cron": ["web", "todo", "terminal"]}}
    job = {"enabled_toolsets": ["web", "terminal"]}
    assert _resolve_cron_enabled_toolsets(job, cfg) == ["web", "terminal"]
    job_empty = {"enabled_toolsets": []}
    assert _resolve_cron_enabled_toolsets(job_empty, cfg) == []


def test_control_peer_without_peer_is_not_owner():
    from gateway.cron_fire import _control_peer_subject
    subject = _control_peer_subject(None)
    assert subject.verified is False
