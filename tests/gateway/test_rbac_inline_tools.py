"""RBAC for inline tools (B1/H1): memory writes, session_search and delegate_task.

Inline tools bypass ``handle_function_call``; the agent loop binds the agent's own
subject/policy around them and the inline executor table enforces the same P2 check.
A missing subject is denied under an active policy (no synthetic OS fallback).
"""

import json

from agent.inline_tool_executors import (
    INLINE_TOOL_EXECUTORS, InlineToolContext, agent_rbac_scope, rbac_refusal)
from gateway.toolset_access import AccessSubject, load_policy_from_config

MEMBER = AccessSubject("telegram", "123", True, "messaging")
OWNER = AccessSubject("local", "local:owner", True, "os-process")


def _config(member_toolsets):
    return {
        "toolset_rbac": {
            "toolset_roles": {"owner": ["*"], "member": list(member_toolsets)},
            "subjects": {
                "telegram": {"123": "member"},
                "local": {"local:owner": "owner"},
            },
            "default_role": "member",
        }
    }


def _policy(member_toolsets=("web", "todo")):
    return load_policy_from_config(_config(member_toolsets))


class _Agent:
    def __init__(self, subject, policy):
        self.session_id = "sess-inline"
        self._rbac_subject = subject
        self._toolset_policy = policy
        self._memory_store = None
        self._memory_manager = None
        self.valid_tool_names = ["memory", "session_search", "delegate_task"]

    def _get_session_db_for_recall(self):
        raise AssertionError("session_search executor reached despite RBAC deny")

    def _dispatch_delegate_task(self, *args, **kwargs):
        raise AssertionError("delegate_task executor reached despite RBAC deny")


def _ctx():
    return InlineToolContext(effective_task_id="task-inline")


def test_inline_memory_write_denied_for_non_owner():
    policy = _policy(member_toolsets=("web", "todo", "memory"))
    agent = _Agent(MEMBER, policy)
    with agent_rbac_scope(agent):
        raw = INLINE_TOOL_EXECUTORS["memory"](
            agent, {"action": "add", "content": "note"}, _ctx())
    payload = json.loads(raw)
    assert "restricted to the owner" in payload["error"]
    assert agent._memory_store is None


def test_inline_memory_write_without_subject_is_denied():
    policy = _policy(member_toolsets=("memory",))
    agent = _Agent(None, policy)
    with agent_rbac_scope(agent):
        raw = INLINE_TOOL_EXECUTORS["memory"](
            agent, {"action": "add", "content": "note"}, _ctx())
    assert "error" in json.loads(raw)


def test_memory_tool_refusal_never_synthesizes_os_subject():
    policy = _policy(member_toolsets=("memory",))
    from tools import calls
    from tools.memory_tool import memory_tool
    with calls._rbac_bound(None, policy):
        raw = memory_tool(action="add", content="note", target="memory", store=object())
    payload = json.loads(raw)
    assert "restricted to the owner" in payload["error"]


def test_inline_memory_owner_still_reaches_memory_tool():
    policy = _policy(member_toolsets=("memory",))
    agent = _Agent(OWNER, policy)
    with agent_rbac_scope(agent):
        raw = INLINE_TOOL_EXECUTORS["memory"](
            agent, {"action": "add", "content": "note"}, _ctx())
    payload = json.loads(raw)
    assert "restricted to the owner" not in (payload.get("error") or "")


def test_inline_session_search_denied_for_non_owner():
    policy = _policy()
    agent = _Agent(MEMBER, policy)
    with agent_rbac_scope(agent):
        raw = INLINE_TOOL_EXECUTORS["session_search"](agent, {"query": "x"}, _ctx())
    payload = json.loads(raw)
    assert "not permitted" in payload["error"]


def test_inline_delegate_task_denied_for_non_owner():
    policy = _policy()
    agent = _Agent(MEMBER, policy)
    assert rbac_refusal(agent, "delegate_task") is not None
    with agent_rbac_scope(agent):
        raw = INLINE_TOOL_EXECUTORS["delegate_task"](agent, {}, _ctx())
    payload = json.loads(raw)
    assert "not permitted" in payload["error"]


def test_gating_off_allows_inline_tools():
    agent = _Agent(None, None)
    assert rbac_refusal(agent, "session_search") is None
    assert rbac_refusal(agent, "delegate_task") is None
