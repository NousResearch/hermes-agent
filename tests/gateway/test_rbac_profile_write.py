"""Profile-wide write RBAC at P2 (req 18): memory/skill_manage owner-only."""

import json

from gateway.toolset_access import (
    AccessSubject, load_toolset_policy, profile_write_refusal)

MEMBER = AccessSubject("telegram", "123", True, "messaging")
OWNER = AccessSubject("local", "local:owner", True, "os-process")


def _policy():
    return load_toolset_policy({
        "toolset_rbac": {
            "toolset_roles": {"owner": ["*"], "member": ["skills", "memory", "web"]},
            "subjects": {
                "local": {"local:owner": "owner"},
                "telegram": {"123": "member"},
            },
        }
    })


def test_profile_write_refusal_blocks_non_owner_write_tools():
    policy = _policy()
    assert profile_write_refusal(policy, MEMBER, "memory") is not None
    assert profile_write_refusal(policy, MEMBER, "skill_manage") is not None
    assert profile_write_refusal(policy, OWNER, "memory") is None
    assert profile_write_refusal(policy, OWNER, "skill_manage") is None


def test_read_tools_are_not_profile_writes():
    policy = _policy()
    assert profile_write_refusal(policy, MEMBER, "skill_view") is None
    assert profile_write_refusal(policy, MEMBER, "skills_list") is None


def test_handle_function_call_denies_non_owner_skill_manage():
    from tools.calls import handle_function_call
    policy = _policy()
    result = handle_function_call(
        "skill_manage",
        {"operations": [{"action": "create", "name": "x", "content": "y"}]},
        rbac_subject=MEMBER, rbac_policy=policy,
    )
    payload = json.loads(result)
    assert "restricted to the owner" in (payload.get("error") or "")


def test_gating_off_allows_everything():
    assert profile_write_refusal(None, None, "memory") is None
    assert profile_write_refusal(None, None, "skill_manage") is None
