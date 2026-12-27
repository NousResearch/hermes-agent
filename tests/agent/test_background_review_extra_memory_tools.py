"""Regression tests for memory-provider tools listed in auxiliary.background_review.extra_tools (#177172).

Background review forks run with ``skip_memory=True`` so automatic recall, turn sync, and
teardown hooks never run on the review harness prompt. When ``extra_tools`` opts in a tool
served by the parent's external ``MemoryManager`` (for example ``hindsight_retain``), a
same-model memory review borrows a call-only handler for that tool while keeping
``_memory_manager = None`` and byte-identical ``tools[]``.
"""

from __future__ import annotations

import copy
import json
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

import agent.background_review as bg
from agent.inline_tool_executors import is_memory_provider_tool, pre_registry_route
from agent.memory_manager import MemoryManager
from agent.memory_manager_tools import inject_memory_provider_tools
from agent.memory_provider import MemoryProvider
from hermes_constants import reset_hermes_home_override, set_hermes_home_override
from run_agent import AIAgent


class _SpyHindsightProvider(MemoryProvider):
    """Fake external memory provider exposing a write tool and a read tool."""

    def __init__(self) -> None:
        self.tool_calls: list[dict] = []
        self.lifecycle_calls: list[str] = []

    @property
    def name(self) -> str:
        return "hindsight"

    def is_available(self) -> bool:
        return True

    def initialize(self, session_id: str, **kwargs) -> None:
        self.lifecycle_calls.append("initialize")

    def system_prompt_block(self) -> str:
        return "Use hindsight_retain to store facts."

    def prefetch(self, query: str, *, session_id: str = "") -> str:
        self.lifecycle_calls.append("prefetch")
        return ""

    def sync_turn(self, user_content: str, assistant_content: str, *, session_id: str = "", **kwargs) -> None:
        self.lifecycle_calls.append("sync_turn")

    def on_turn_start(self, turn_number: int, message: str, **kwargs) -> None:
        self.lifecycle_calls.append("on_turn_start")

    def on_session_end(self, messages: list[dict]) -> None:
        self.lifecycle_calls.append("on_session_end")

    def on_pre_compress(self, messages: list[dict]) -> str:
        self.lifecycle_calls.append("on_pre_compress")
        return ""

    def shutdown(self) -> None:
        self.lifecycle_calls.append("shutdown")

    def get_tool_schemas(self) -> list[dict]:
        return [
            {
                "name": "hindsight_retain",
                "description": "Retain a durable fact in Hindsight.",
                "parameters": {
                    "type": "object",
                    "properties": {"content": {"type": "string"}},
                    "required": ["content"],
                },
            },
            {
                "name": "hindsight_recall",
                "description": "Search Hindsight memories.",
                "parameters": {
                    "type": "object",
                    "properties": {"query": {"type": "string"}},
                    "required": ["query"],
                },
            },
        ]

    def handle_tool_call(self, tool_name: str, args: dict, **kwargs) -> str:
        self.tool_calls.append({"tool_name": tool_name, "args": dict(args), "kwargs": dict(kwargs)})
        return json.dumps({"success": True, "provider": self.name, "tool": tool_name, "stored": args.get("content")})


def _tool_def(name: str) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": f"{name} tool",
            "parameters": {"type": "object", "properties": {}},
        },
    }


def _mock_tool_call(name: str, arguments: dict, call_id: str) -> SimpleNamespace:
    return SimpleNamespace(
        id=call_id,
        call_id=call_id,
        function=SimpleNamespace(name=name, arguments=json.dumps(arguments)),
    )


def _mock_assistant_msg(tool_calls: list) -> SimpleNamespace:
    return SimpleNamespace(content="", tool_calls=tool_calls)


@pytest.fixture(autouse=True)
def _skip_plugin_scan(monkeypatch):
    monkeypatch.setattr("hermes_cli.plugins.discover_plugins", lambda: None)


@pytest.fixture()
def isolated_home(tmp_path):
    home = tmp_path / "profile-home"
    home.mkdir()
    token = set_hermes_home_override(str(home))
    try:
        yield home
    finally:
        reset_hermes_home_override(token)


def _build_parent_agent(
    home,
    *,
    gateway_session_key: str = "agent:default:telegram:dm:42",
    memory_enabled: bool = True,
    user_profile_enabled: bool = False,
) -> tuple[AIAgent, _SpyHindsightProvider]:
    base_tools = [_tool_def("memory"), _tool_def("skill_manage"), _tool_def("skill_view"), _tool_def("skills_list"), _tool_def("read_file"), _tool_def("search_files")]
    with (
        patch("tools.schemas.get_tool_definitions", return_value=copy.deepcopy(base_tools)),
        patch("tools.schemas.check_toolset_requirements", return_value={}),
        patch("agent.process_bootstrap.OpenAI"),
    ):
        parent = AIAgent(
            api_key="test-key-1234567890",
            base_url="https://openrouter.ai/api/v1",
            model="test-model",
            provider="openrouter",
            quiet_mode=True,
            skip_context_files=True,
            skip_memory=True,
            enabled_toolsets=["memory", "skills"],
        )
    parent.client = MagicMock()
    parent._memory_enabled = memory_enabled
    parent._user_profile_enabled = user_profile_enabled
    parent._gateway_session_key = gateway_session_key
    parent._cached_system_prompt = "Parent cached prompt with hindsight instructions."

    provider = _SpyHindsightProvider()
    mm = MemoryManager()
    mm.add_provider(provider)
    mm.initialize_all(session_id=parent.session_id, platform=parent.platform, hermes_home=str(home))
    parent._memory_manager = mm
    assert inject_memory_provider_tools(parent) == 2
    provider.lifecycle_calls.clear()
    return parent, provider


def _filtered_tool_defs(*args, enabled_toolsets=None, **kwargs):
    by_toolset = {
        "memory": [_tool_def("memory")],
        "skills": [_tool_def("skill_manage"), _tool_def("skill_view"), _tool_def("skills_list")],
        "file": [_tool_def("read_file"), _tool_def("search_files")],
    }
    if enabled_toolsets is None:
        return [copy.deepcopy(t) for tools in by_toolset.values() for t in tools]
    selected: list[dict] = []
    for name in enabled_toolsets:
        selected.extend(copy.deepcopy(t) for t in by_toolset.get(name, ()))
    return selected


def _patch_fork_build_env():
    return (
        patch("tools.schemas.get_tool_definitions", side_effect=_filtered_tool_defs),
        patch("tools.schemas.check_toolset_requirements", return_value={}),
        patch("agent.process_bootstrap.OpenAI"),
    )


def test_same_model_memory_review_dispatches_extra_memory_tool_sequential(isolated_home):
    """Configured memory-provider tool runs on the sequential path with parent's gateway session key."""
    parent, provider = _build_parent_agent(isolated_home)
    parent_tools_before = copy.deepcopy(parent.tools)
    observed: dict = {}

    def fake_run_conversation(self, *, user_message, conversation_history=None, **kwargs):
        observed["fork"] = self
        observed["user_message"] = user_message
        observed["fork_memory_manager"] = self._memory_manager
        observed["fork_tools"] = copy.deepcopy(self.tools)
        observed["is_mem_retain"] = is_memory_provider_tool(self, "hindsight_retain")
        observed["is_mem_recall"] = is_memory_provider_tool(self, "hindsight_recall")
        observed["pre_route_retain"] = pre_registry_route("hindsight_retain", self)
        observed["pre_route_recall"] = pre_registry_route("hindsight_recall", self)

        messages: list[dict] = []
        tc_ok = _mock_tool_call("hindsight_retain", {"content": "User prefers terse replies."}, "call-1")
        tc_denied = _mock_tool_call("hindsight_recall", {"query": "replies"}, "call-2")
        self._execute_tool_calls_sequential(_mock_assistant_msg([tc_ok, tc_denied]), messages, "bg-task")
        observed["tool_messages"] = messages
        return {"completed": True, "final_response": "Done."}

    p1, p2, p3 = _patch_fork_build_env()
    with p1, p2, p3, patch.object(AIAgent, "run_conversation", fake_run_conversation):
        st = bg._ReviewForkState()
        bg._run_review_fork(
            parent,
            [{"role": "user", "content": "Keep replies terse."}],
            "Review memory.",
            {"extra_tools": ["hindsight_retain"]},
            None,
            st,
            review_memory=True,
        )

    assert observed["fork_memory_manager"] is None
    assert observed["fork_tools"] == parent_tools_before
    assert observed["is_mem_retain"] is True
    assert observed["is_mem_recall"] is False
    assert observed["pre_route_retain"] == "memory_provider"
    assert observed["pre_route_recall"] is None
    assert "hindsight_retain" in observed["user_message"]

    retain_result = json.loads(observed["tool_messages"][0]["content"])
    assert retain_result == {
        "success": True,
        "provider": "hindsight",
        "tool": "hindsight_retain",
        "stored": "User prefers terse replies.",
    }
    recall_result = json.loads(observed["tool_messages"][1]["content"])
    assert "Background review denied non-whitelisted tool: hindsight_recall" in recall_result["error"]

    assert len(provider.tool_calls) == 1
    assert provider.tool_calls[0]["tool_name"] == "hindsight_retain"
    assert provider.tool_calls[0]["args"] == {"content": "User prefers terse replies."}
    assert provider.tool_calls[0]["kwargs"]["caller_gsk"] == "agent:default:telegram:dm:42"
    assert provider.lifecycle_calls == []

    # Borrowed handlers are released once the review completes.
    fork = observed["fork"]
    assert getattr(fork, "_borrowed_memory_provider_tools", None) is None
    assert is_memory_provider_tool(fork, "hindsight_retain") is False


def test_same_model_memory_review_dispatches_extra_memory_tool_concurrent(isolated_home):
    """Configured memory-provider tool runs on the concurrent batch path while unlisted tools stay denied."""
    parent, provider = _build_parent_agent(isolated_home)
    observed: dict = {}

    def fake_run_conversation(self, *, user_message, conversation_history=None, **kwargs):
        messages: list[dict] = []
        tcs = [
            _mock_tool_call("hindsight_retain", {"content": "fact A"}, "c1"),
            _mock_tool_call("hindsight_retain", {"content": "fact B"}, "c2"),
            _mock_tool_call("hindsight_recall", {"query": "blocked"}, "c3"),
        ]
        self._execute_tool_calls_concurrent(_mock_assistant_msg(tcs), messages, "bg-concurrent")
        observed["tool_messages"] = messages
        observed["fork"] = self
        return {"completed": True, "final_response": "Done."}

    p1, p2, p3 = _patch_fork_build_env()
    with p1, p2, p3, patch.object(AIAgent, "run_conversation", fake_run_conversation):
        bg._run_review_fork(
            parent,
            [{"role": "user", "content": "Two facts."}],
            "Review memory.",
            {"extra_tools": ["hindsight_retain"]},
            None,
            bg._ReviewForkState(),
            review_memory=True,
        )

    assert len(observed["tool_messages"]) == 3
    assert json.loads(observed["tool_messages"][0]["content"])["stored"] == "fact A"
    assert json.loads(observed["tool_messages"][1]["content"])["stored"] == "fact B"
    assert "denied non-whitelisted tool: hindsight_recall" in json.loads(observed["tool_messages"][2]["content"])["error"]

    assert sorted(call["args"]["content"] for call in provider.tool_calls) == ["fact A", "fact B"]
    assert all(call["kwargs"]["caller_gsk"] == "agent:default:telegram:dm:42" for call in provider.tool_calls)
    assert provider.lifecycle_calls == []
    assert is_memory_provider_tool(observed["fork"], "hindsight_retain") is False


def test_removing_tool_from_extra_tools_blocks_provider_dispatch(isolated_home):
    """Without extra_tools, advertised provider tools remain denied and unborrowed."""
    parent, provider = _build_parent_agent(isolated_home)
    observed: dict = {}

    def fake_run_conversation(self, *, user_message, conversation_history=None, **kwargs):
        messages: list[dict] = []
        tc = _mock_tool_call("hindsight_retain", {"content": "should not save"}, "c1")
        self._execute_tool_calls_sequential(_mock_assistant_msg([tc]), messages, "bg-task")
        observed["tool_messages"] = messages
        observed["is_mem"] = is_memory_provider_tool(self, "hindsight_retain")
        return {"completed": True, "final_response": "Done."}

    p1, p2, p3 = _patch_fork_build_env()
    with p1, p2, p3, patch.object(AIAgent, "run_conversation", fake_run_conversation):
        bg._run_review_fork(
            parent,
            [],
            "Review memory.",
            {"extra_tools": []},
            None,
            bg._ReviewForkState(),
            review_memory=True,
        )

    assert observed["is_mem"] is False
    assert "denied non-whitelisted tool: hindsight_retain" in json.loads(observed["tool_messages"][0]["content"])["error"]
    assert provider.tool_calls == []


def test_skills_only_review_excludes_memory_provider_extra_tools_but_keeps_non_provider_extras(isolated_home):
    """A skills-only review must not borrow or advertise parent memory-provider tools."""
    parent, provider = _build_parent_agent(isolated_home)
    observed: dict = {}

    def fake_run_conversation(self, *, user_message, conversation_history=None, **kwargs):
        observed["user_message"] = user_message
        observed["is_mem_retain"] = is_memory_provider_tool(self, "hindsight_retain")
        messages: list[dict] = []
        tc = _mock_tool_call("hindsight_retain", {"content": "skill nudge must not write"}, "c1")
        self._execute_tool_calls_sequential(_mock_assistant_msg([tc]), messages, "bg-skill")
        observed["tool_messages"] = messages
        return {"completed": True, "final_response": "Done."}

    p1, p2, p3 = _patch_fork_build_env()
    with p1, p2, p3, patch.object(AIAgent, "run_conversation", fake_run_conversation):
        bg._run_review_fork(
            parent,
            [],
            "Review skills.",
            {"extra_tools": ["hindsight_retain", "propose_shared_memory"]},
            None,
            bg._ReviewForkState(),
            review_memory=False,
        )

    assert observed["is_mem_retain"] is False
    assert "hindsight_retain" not in observed["user_message"]
    assert "propose_shared_memory" in observed["user_message"]
    err = json.loads(observed["tool_messages"][0]["content"])["error"]
    assert "denied non-whitelisted tool: hindsight_retain" in err
    assert "Unknown tool" not in err
    assert provider.tool_calls == []


def test_routed_review_excludes_memory_provider_extra_tools(isolated_home):
    """A routed (different-model) review builds its own skip_memory tool list and excludes provider tools."""
    parent, provider = _build_parent_agent(isolated_home)
    observed: dict = {}
    routed_rt = {
        "provider": "openrouter",
        "model": "anthropic/claude-haiku-4.5",
        "base_url": "https://openrouter.ai/api/v1",
        "api_key": "test-key-1234567890",
        "api_mode": None,
        "credential_pool": None,
        "request_overrides": {},
        "max_tokens": None,
        "command": None,
        "args": [],
        "routed": True,
    }

    def fake_run_conversation(self, *, user_message, conversation_history=None, **kwargs):
        observed["user_message"] = user_message
        observed["tool_names"] = [t["function"]["name"] for t in self.tools]
        observed["is_mem_retain"] = is_memory_provider_tool(self, "hindsight_retain")
        messages: list[dict] = []
        tc = _mock_tool_call("hindsight_retain", {"content": "routed should not call"}, "c1")
        self._execute_tool_calls_sequential(_mock_assistant_msg([tc]), messages, "bg-routed")
        observed["tool_messages"] = messages
        return {"completed": True, "final_response": "Done."}

    p1, p2, p3 = _patch_fork_build_env()
    with (
        p1,
        p2,
        p3,
        patch.object(bg, "_resolve_review_runtime", return_value=routed_rt),
        patch.object(AIAgent, "run_conversation", fake_run_conversation),
    ):
        bg._run_review_fork(
            parent,
            [],
            "Review memory.",
            {"extra_tools": ["hindsight_retain"]},
            None,
            bg._ReviewForkState(),
            review_memory=True,
        )

    assert "hindsight_retain" not in observed["tool_names"]
    assert observed["is_mem_retain"] is False
    assert "hindsight_retain" not in observed["user_message"]
    assert "denied non-whitelisted tool: hindsight_retain" in json.loads(observed["tool_messages"][0]["content"])["error"]
    assert provider.tool_calls == []


def test_builtin_memory_disabled_still_dispatches_external_provider_extra_tool(isolated_home):
    """With built-in MEMORY.md/USER.md disabled, an external provider tool in extra_tools still runs on review_memory=True."""
    parent, provider = _build_parent_agent(isolated_home, memory_enabled=False, user_profile_enabled=False)
    observed: dict = {}

    def fake_run_conversation(self, *, user_message, conversation_history=None, **kwargs):
        messages: list[dict] = []
        tc_ext = _mock_tool_call("hindsight_retain", {"content": "external only fact"}, "c1")
        tc_builtin = _mock_tool_call("memory", {"action": "add", "target": "memory", "content": "nope"}, "c2")
        self._execute_tool_calls_sequential(_mock_assistant_msg([tc_ext, tc_builtin]), messages, "bg-ext")
        observed["tool_messages"] = messages
        return {"completed": True, "final_response": "Done."}

    p1, p2, p3 = _patch_fork_build_env()
    with p1, p2, p3, patch.object(AIAgent, "run_conversation", fake_run_conversation):
        bg._run_review_fork(
            parent,
            [],
            "Review memory.",
            {"extra_tools": ["hindsight_retain"]},
            None,
            bg._ReviewForkState(),
            review_memory=True,
        )

    assert json.loads(observed["tool_messages"][0]["content"])["stored"] == "external only fact"
    assert "denied non-whitelisted tool: memory" in json.loads(observed["tool_messages"][1]["content"])["error"]
    assert len(provider.tool_calls) == 1


def test_unadvertised_provider_tool_is_excluded_and_not_borrowed(isolated_home):
    """If the fork inherited a tool surface without the provider tool, it is excluded rather than borrowed."""
    parent, provider = _build_parent_agent(isolated_home)
    parent.tools = [_tool_def("memory"), _tool_def("skill_manage")]
    parent.valid_tool_names = {"memory", "skill_manage"}
    observed: dict = {}

    def fake_run_conversation(self, *, user_message, conversation_history=None, **kwargs):
        observed["user_message"] = user_message
        observed["is_mem_retain"] = is_memory_provider_tool(self, "hindsight_retain")
        return {"completed": True, "final_response": "Done."}

    p1, p2, p3 = _patch_fork_build_env()
    with p1, p2, p3, patch.object(AIAgent, "run_conversation", fake_run_conversation):
        bg._run_review_fork(
            parent,
            [],
            "Review memory.",
            {"extra_tools": ["hindsight_retain"]},
            None,
            bg._ReviewForkState(),
            review_memory=True,
        )

    assert observed["is_mem_retain"] is False
    assert "hindsight_retain" not in observed["user_message"]
    assert provider.tool_calls == []


def test_borrowed_handlers_released_when_review_raises(isolated_home):
    """An exception during run_conversation still releases borrowed handlers without touching parent manager."""
    parent, provider = _build_parent_agent(isolated_home)
    observed: dict = {}

    def failing_run_conversation(self, *, user_message, conversation_history=None, **kwargs):
        observed["fork"] = self
        assert is_memory_provider_tool(self, "hindsight_retain") is True
        raise RuntimeError("boom")

    p1, p2, p3 = _patch_fork_build_env()
    with p1, p2, p3, patch.object(AIAgent, "run_conversation", failing_run_conversation):
        with pytest.raises(RuntimeError, match="boom"):
            bg._run_review_fork(
                parent,
                [],
                "Review memory.",
                {"extra_tools": ["hindsight_retain"]},
                None,
                bg._ReviewForkState(),
                review_memory=True,
            )

    fork = observed["fork"]
    assert getattr(fork, "_borrowed_memory_provider_tools", None) is None
    assert is_memory_provider_tool(fork, "hindsight_retain") is False
    assert provider.lifecycle_calls == []


def test_shutting_down_parent_manager_returns_clean_error(isolated_home):
    """If the parent's memory manager begins shutting down mid-review, dispatch returns a clean error JSON."""
    parent, provider = _build_parent_agent(isolated_home)
    observed: dict = {}

    def fake_run_conversation(self, *, user_message, conversation_history=None, **kwargs):
        parent._memory_manager._shutting_down = True
        messages: list[dict] = []
        tc = _mock_tool_call("hindsight_retain", {"content": "late write"}, "c1")
        self._execute_tool_calls_sequential(_mock_assistant_msg([tc]), messages, "bg-shutdown")
        observed["tool_messages"] = messages
        return {"completed": True, "final_response": "Done."}

    p1, p2, p3 = _patch_fork_build_env()
    with p1, p2, p3, patch.object(AIAgent, "run_conversation", fake_run_conversation):
        bg._run_review_fork(
            parent,
            [],
            "Review memory.",
            {"extra_tools": ["hindsight_retain"]},
            None,
            bg._ReviewForkState(),
            review_memory=True,
        )

    payload = json.loads(observed["tool_messages"][0]["content"])
    assert "shutting down" in payload["error"]
    assert provider.tool_calls == []


def test_unclaimed_parent_provider_tool_is_not_borrowed(isolated_home):
    """When parent did not claim a provider tool (e.g. disabled or shadowed), the fork does not borrow it."""
    parent, provider = _build_parent_agent(isolated_home)
    parent._memory_provider_tool_names = set()
    observed: dict = {}

    def fake_run_conversation(self, *, user_message, conversation_history=None, **kwargs):
        observed["is_mem_retain"] = is_memory_provider_tool(self, "hindsight_retain")
        return {"completed": True, "final_response": "Done."}

    p1, p2, p3 = _patch_fork_build_env()
    with p1, p2, p3, patch.object(AIAgent, "run_conversation", fake_run_conversation):
        bg._run_review_fork(
            parent,
            [],
            "Review memory.",
            {"extra_tools": ["hindsight_retain"]},
            None,
            bg._ReviewForkState(),
            review_memory=True,
        )

    assert observed["is_mem_retain"] is False
    assert provider.tool_calls == []


def test_borrowed_memory_provider_tool_blocks_partial_dispatch_with_malformed_sibling(isolated_home):
    """turn_tool_validation treats borrowed memory-provider tools as side-effecting (no partial dispatch)."""
    from agent.turn_tool_validation import _recover_invalid_json_args

    parent, _provider = _build_parent_agent(isolated_home)
    observed: dict = {}

    def fake_run_conversation(self, *, user_message, conversation_history=None, **kwargs):
        self._invalid_json_retries = 0
        self._malformed_args_recoveries = 0
        good_tc = _mock_tool_call("hindsight_retain", {"content": "durable fact"}, "c-good")
        bad_tc = SimpleNamespace(
            id="c-bad",
            call_id="c-bad",
            function=SimpleNamespace(name="read_file", arguments="{broken json}"),
        )
        assistant_msg = SimpleNamespace(content="", tool_calls=[good_tc, bad_tc])
        with patch("agent.turn_tool_validation.tool_may_have_side_effect", return_value=False):
            action, _ = _recover_invalid_json_args(
                self,
                assistant_msg,
                "tool_calls",
                {"c-bad": "Expecting property name"},
                set(),
                set(self.valid_tool_names),
                messages=[],
                conversation_history=[],
                api_call_count=1,
                effective_task_id="bg-validate",
            )
        observed["action"] = action
        return {"completed": True, "final_response": "Done."}

    p1, p2, p3 = _patch_fork_build_env()
    with p1, p2, p3, patch.object(AIAgent, "run_conversation", fake_run_conversation):
        bg._run_review_fork(
            parent,
            [],
            "Review memory.",
            {"extra_tools": ["hindsight_retain"]},
            None,
            bg._ReviewForkState(),
            review_memory=True,
        )

    assert observed["action"] == "continue"
