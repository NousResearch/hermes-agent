"""Subagent RBAC (req 8, design §5): child inherits parent subject/role, subset of parent."""

from types import SimpleNamespace

from gateway.toolset_access import AccessSubject, apply_role, load_toolset_policy
from agent.subagents.toolsets import _resolve_child_toolsets
from agent.background_review import _fork_enabled_toolsets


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


def _parent(subject, toolsets, policy):
    return SimpleNamespace(
        enabled_toolsets=list(toolsets),
        disabled_toolsets=None,
        valid_tool_names=set(),
        _toolset_policy=policy,
        _rbac_subject=subject,
    )


def test_child_toolsets_are_parent_intersect_role():
    policy = _policy()
    parent = _parent(MEMBER, ["terminal", "web", "todo"], policy)
    enabled, _disabled = _resolve_child_toolsets(parent, ["terminal", "web", "todo"], "leaf")
    assert set(enabled) <= {"web", "todo"}
    assert "terminal" not in enabled


def test_child_inherits_parent_toolsets_within_role():
    policy = _policy()
    parent = _parent(MEMBER, ["terminal", "web", "todo"], policy)
    enabled, _disabled = _resolve_child_toolsets(parent, None, "leaf")
    assert set(enabled) == {"web", "todo"}


def test_owner_parent_keeps_toolsets():
    policy = _policy()
    parent = _parent(OWNER, ["terminal", "web"], policy)
    enabled, _disabled = _resolve_child_toolsets(parent, ["terminal", "web"], "leaf")
    assert set(enabled) == {"terminal", "web"}


def test_parent_without_verified_subject_gets_no_tools():
    policy = _policy()
    parent = _parent(None, ["web", "todo"], policy)
    enabled, _disabled = _resolve_child_toolsets(parent, None, "leaf")
    assert enabled == []


def test_disabled_parent_lookup_is_never_owner():
    policy = _policy()
    assert "subagent" not in policy.subjects
    subagent_subject = AccessSubject("subagent", "parent", True, "subagent")
    assert apply_role(policy, subagent_subject, "subagent", ["web", "todo"]) == []


def test_background_review_fork_inherits_capped_toolsets():
    policy = _policy()
    parent = _parent(MEMBER, ["terminal", "web", "todo"], policy)
    assert _fork_enabled_toolsets(parent) == ["web", "todo"]
    no_subject = _parent(None, ["web", "todo"], policy)
    assert _fork_enabled_toolsets(no_subject) == []
    off = SimpleNamespace(enabled_toolsets=["web", "todo"], _toolset_policy=None)
    assert _fork_enabled_toolsets(off) == ["web", "todo"]
