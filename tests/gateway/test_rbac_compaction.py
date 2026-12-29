"""Compaction/hygiene/curator RBAC (req 15, 18, design §6)."""

import json

from gateway.toolset_access import (
    AccessSubject, bind_source_agent_rbac, load_toolset_policy, permits_profile_write)

MEMBER = AccessSubject("telegram", "123", True, "messaging")
OWNER = AccessSubject("local", "local:owner", True, "os-process")


def _config():
    return {
        "toolset_rbac": {
            "toolset_roles": {"owner": ["*"], "member": ["web", "todo"]},
            "subjects": {
                "local": {"local:owner": "owner"},
                "telegram": {"123": "member"},
            },
        }
    }


class _Agent:
    _toolset_policy = None
    _rbac_subject = None


class _Runner:
    def _rbac_subject_for_source(self, source):
        return MEMBER


def test_compaction_agent_carries_origin_subject_and_policy(monkeypatch):
    import hermes_cli.config as hc
    monkeypatch.setattr(hc, "load_config", _config)
    agent = _Agent()
    bind_source_agent_rbac(_Runner(), agent, object())
    assert agent._toolset_policy is not None
    assert agent._rbac_subject == MEMBER


def test_non_owner_local_subject_is_not_owner():
    policy = load_toolset_policy(_config())
    assert permits_profile_write(policy, MEMBER) is False
    assert permits_profile_write(policy, OWNER) is True


def test_memory_write_denied_for_non_owner(monkeypatch):
    import hermes_cli.config as hc
    from tools import calls, memory_tool as mt
    monkeypatch.setattr(hc, "load_config", _config)
    token_subject = calls._rbac_subject.set(MEMBER)
    token_policy = calls._rbac_policy.set(load_toolset_policy(_config()))
    try:
        result = mt.memory_tool(action="add", target="memory", content="x", store=None)
    finally:
        calls._rbac_subject.reset(token_subject)
        calls._rbac_policy.reset(token_policy)
    assert "restricted to the owner" in result


def test_curator_skips_for_non_owner(monkeypatch):
    import hermes_cli.config as hc
    from agent import curator
    monkeypatch.setattr(hc, "load_config", _config)
    # Default local subject is not the configured owner (owner entry uses local:owner).
    result = curator.run_curator_review(trigger="test", synchronous=True)
    assert result.get("skipped") is True
    assert "not owner" in result.get("summary_so_far", "")
