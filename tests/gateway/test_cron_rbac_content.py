"""Cron RBAC job content (req 10c): creator/owner writes, last_modified_by intersection."""

import pytest

from gateway.toolset_access import (
    AccessSubject, cron_role_cap, cron_write_allowed, load_toolset_policy)


def _policy():
    return load_toolset_policy({
        "toolset_rbac": {
            "toolset_roles": {
                "owner": ["*"],
                "member": ["web", "todo"],
                "guest": ["todo"],
            },
            "subjects": {
                "telegram": {"123": "member", "999": "guest"},
                "local": {"local:owner": "owner"},
            },
        }
    })


MEMBER = AccessSubject("telegram", "123", True, "messaging")
OWNER = AccessSubject("local", "local:owner", True, "os-process")
GUEST = AccessSubject("telegram", "999", True, "messaging")
FOREIGN = AccessSubject("telegram", "555", True, "messaging")


def _job():
    return {
        "origin": {"platform": "telegram", "user_id": "123", "chat_id": "c1"},
        "last_modified_by": {"surface": "telegram", "subject_id": "123", "verified": True, "provenance": "messaging"},
    }


def test_creator_can_update_and_trigger():
    policy = _policy()
    job = _job()
    assert cron_write_allowed(policy, MEMBER, job) is True
    assert cron_write_allowed(policy, OWNER, job) is True


def test_foreigner_cannot_create_update_or_trigger():
    policy = _policy()
    job = _job()
    assert cron_write_allowed(policy, FOREIGN, job) is False
    assert cron_write_allowed(policy, GUEST, job) is False
    assert cron_write_allowed(policy, None, None) is False


def test_create_requires_verified_subject_with_role_entry():
    policy = _policy()
    assert cron_write_allowed(policy, MEMBER, None) is True
    assert cron_write_allowed(policy, AccessSubject("telegram", "123", False, "x"), None) is False
    assert cron_write_allowed(policy, FOREIGN, None) is False


def test_modifier_role_caps_job_at_runtime():
    from cron.scheduler import _resolve_cron_enabled_toolsets
    cfg = {
        "toolset_rbac": {
            "toolset_roles": {"owner": ["*"], "member": ["web", "todo"], "guest": ["todo"]},
            "subjects": {
                "telegram": {"123": "member", "999": "guest"},
                "local": {"local:owner": "owner"},
            },
        },
        "platform_toolsets": {"cron": ["web", "todo", "skills", "terminal"]},
    }
    # Creator/owner wildcard, but last modifier is guest -> job runs with guest rights only.
    job = {
        "enabled_toolsets": ["web", "todo", "skills"],
        "origin": {"platform": "local", "user_id": "local:owner", "chat_id": ""},
        "last_modified_by": {"surface": "telegram", "subject_id": "999", "verified": True, "provenance": "messaging"},
    }
    assert _resolve_cron_enabled_toolsets(job, cfg) == ["todo"]


def test_unverified_modifier_denies_run():
    from cron.scheduler import _resolve_cron_enabled_toolsets
    cfg = {
        "toolset_rbac": {
            "toolset_roles": {"owner": ["*"], "member": ["web", "todo"]},
            "subjects": {"telegram": {"123": "member"}, "local": {"local:owner": "owner"}},
        },
        "platform_toolsets": {"cron": ["web", "todo"]},
    }
    job = {
        "enabled_toolsets": ["web"],
        "origin": {"platform": "telegram", "user_id": "123"},
        "last_modified_by": {"surface": "telegram", "subject_id": "123", "verified": False},
    }
    with pytest.raises(RuntimeError, match="last_modified_by"):
        _resolve_cron_enabled_toolsets(job, cfg)


def test_role_cap_wildcard_owner_is_unbounded():
    ok, cap = cron_role_cap(_policy(), OWNER)
    assert ok and cap is None
    ok, cap = cron_role_cap(_policy(), MEMBER)
    assert ok and cap == frozenset({"web", "todo"})
