"""Two-checkpoint RBAC contract (design §4, Req 7): P1 build filtering, P2 execution
denial despite a manipulated ``valid_tool_names``, and the agent-cache role pin.

P1: a session without a verified identity builds an EMPTY toolset list while a
``toolset_rbac`` block is active; a verified member gets only the role's toolsets.
P2: ``handle_function_call`` refuses a tool whose toolset the role does not permit,
even when the caller passes ``enabled_tools`` as if the tool were still present
(manipulated ``valid_tool_names``), and a nested ``_ToolGrant`` keeps the parent
subject/policy so ``call_nested_tool`` cannot escape.
Cache: the role pin is part of ``_agent_config_signature``; a role change rebuilds the
agent, the same role reuses the cached one.
"""

import json
import logging
import threading
from types import SimpleNamespace

import pytest

from gateway.config import Platform
from gateway.run_turn import GatewayTurnMixin
from gateway.session import SessionSource
from gateway.toolset_access import AccessSubject, load_policy_from_config, role_key

LOGGER = "gateway.toolset_access"
OWNER_SUBJECT = AccessSubject("telegram", "999", True, "messaging")
MEMBER_SUBJECT = AccessSubject("telegram", "123", True, "messaging")


def _config():
    return {
        "toolset_rbac": {
            "toolset_roles": {"owner": ["*"], "member": ["web", "todo"]},
            "subjects": {"telegram": {"999": "owner", "123": "member"}},
            "default_role": "member",
        },
        "platform_toolsets": {"telegram": ["web", "terminal", "todo"]},
        "agent": {},
    }


def _warnings(caplog):
    return [r for r in caplog.records if r.levelno == logging.WARNING]


class _BuildRunner(GatewayTurnMixin):
    def _delivery_adapter_for(self, source):
        return None


def test_build_without_verified_identity_is_empty():
    cfg = _config()
    source = SessionSource(platform=Platform.TELEGRAM, chat_id="chat-1", user_id=None)
    assert _BuildRunner()._resolve_enabled_toolsets_for_source(cfg, source, "telegram") == []


def test_build_filters_to_role_and_never_widens():
    cfg = _config()
    member = SessionSource(platform=Platform.TELEGRAM, chat_id="chat-1", user_id="123")
    owner = SessionSource(platform=Platform.TELEGRAM, chat_id="chat-1", user_id="999")
    assert _BuildRunner()._resolve_enabled_toolsets_for_source(cfg, member, "telegram") == ["todo", "web"]
    assert _BuildRunner()._resolve_enabled_toolsets_for_source(cfg, owner, "telegram") == ["terminal", "todo", "web"]


def test_handle_function_call_denies_outside_role_despite_valid_names(caplog):
    from tools import calls
    policy = load_policy_from_config(_config())
    with caplog.at_level(logging.WARNING, logger="tools.calls"):
        raw = calls.handle_function_call(
            "read_file", {"path": "notes.txt"}, enabled_tools=["read_file", "web_search"],
            enabled_toolsets=["file", "web"], rbac_subject=MEMBER_SUBJECT, rbac_policy=policy,
        )
    payload = json.loads(raw)
    assert "not permitted" in payload["error"]
    assert _warnings(caplog)  # deny is logged


def test_handle_function_call_allows_positive_toolset():
    from tools import calls
    policy = load_policy_from_config(_config())
    raw = calls.handle_function_call(
        "todo_list", {}, rbac_subject=MEMBER_SUBJECT, rbac_policy=policy,
    )
    assert "not permitted" not in raw


def test_nested_grant_carries_subject_and_cannot_escape():
    from tools import calls
    policy = load_policy_from_config(_config())
    parent = calls._ToolGrant(
        "execute_code", calls.CallIds(session_id="s1"), None, ["file", "web"], None, None, None,
        rbac_subject=MEMBER_SUBJECT, rbac_policy=policy,
    )
    child = calls._ToolGrant(
        "execute_code", calls.CallIds(session_id="s1"), None, ["file", "web"], None, parent, None,
        rbac_subject=OWNER_SUBJECT, rbac_policy=policy,
    )
    # parent's subject (member) decides: the child cannot swap in an owner subject.
    assert parent.permits("read_file") is False
    assert parent.permits("web_search") is True
    assert child.permits("read_file") is False


def test_mcp_alias_and_canonical_resolution():
    from tools import calls
    assert calls._rbac_toolset_for_tool("mcp__srv__search") == "mcp-srv"


class _FreshAgent:
    def __init__(self, session_id):
        self.session_id = session_id
        self.enabled_toolsets = ["web", "todo"]
        self.disabled_toolsets = None


def _turn_harness(monkeypatch, cfg, user_id):
    from gateway import session_execution

    monkeypatch.setattr(session_execution, "turn_device", lambda turn: None)
    monkeypatch.setattr(session_execution, "user_device_build_scope", lambda device: __import__("contextlib").nullcontext())

    class Runner(GatewayTurnMixin):
        _delivery_adapter_for = lambda self, source: None

    runner = Runner()
    runner._agent_cache = {}
    runner._agent_cache_lock = threading.Lock()
    runner._extract_cache_busting_config = lambda user_config: {}
    runner._refresh_fallback_model = lambda: None
    runner._apply_fallback_chain_to_agent = lambda agent, fb: None
    runner._init_cached_agent_for_turn = staticmethod(lambda agent, depth: None)
    runner._spawn_release_thread = lambda *a, **k: None
    runner._adapter_for_source = lambda source: None
    runner._enforce_agent_cache_cap = lambda: None
    runner._idle_compact_after_for_source = lambda source, cfg: 0
    runner._release_evicted_agent_soft = lambda *a, **k: None
    from gateway.run import GatewayRunner
    runner._agent_config_signature = lambda *a, **k: GatewayRunner._agent_config_signature(*a, **k)

    source = SessionSource(platform=Platform.TELEGRAM, chat_id="chat-1", user_id=user_id)
    ctx = SimpleNamespace(
        session_key="agent:main:telegram:dm:chat-1", session_id="sess-1", source=source,
        user_config=cfg, enabled_toolsets=["web", "todo"], disabled_toolsets=None,
        abandoned=None, _interrupt_depth=0, interim_assistant_messages_enabled=False,
        _run_still_current=lambda: True,
    )

    built = []

    class Turn(session_execution.GatewaySessionAgentMixin):
        def __init__(self):
            self._runner = runner
            self._ctx = ctx

        def _build_fresh_agent(self, *args, **kwargs):
            agent = _FreshAgent("sess-1")
            built.append(agent)
            return agent

    route = {"model": "test-model", "runtime": {"api_key": "k", "provider": "openrouter"}}
    return runner, Turn(), route, built


def test_role_change_rebuilds_same_role_hits_cache(monkeypatch):
    cfg = _config()
    _runner, turn, route, built = _turn_harness(monkeypatch, cfg, user_id="123")

    first, reused = turn._resolve_turn_agent(route, "telegram", "", 10, None, {})
    assert not reused and len(built) == 1
    assert first._rbac_subject.subject_id == "123"
    assert first._toolset_policy is not None

    second, reused = turn._resolve_turn_agent(route, "telegram", "", 10, None, {})
    assert reused and second is first and len(built) == 1  # same role -> cache hit

    # Same subject, role changed in config -> new signature -> rebuild.
    cfg["toolset_rbac"]["subjects"]["telegram"]["123"] = "owner"
    third, reused = turn._resolve_turn_agent(route, "telegram", "", 10, None, {})
    assert not reused and third is not first and len(built) == 2


def test_role_key_separates_roles_and_unbound_subjects():
    policy = load_policy_from_config(_config())
    assert role_key(policy, MEMBER_SUBJECT) == "role:member"
    assert role_key(policy, OWNER_SUBJECT) == "role:owner"
    assert role_key(policy, None) == "unverified:"
    assert role_key(None, MEMBER_SUBJECT) == ""
