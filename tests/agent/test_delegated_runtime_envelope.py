"""Delegated turn envelope: one lease, a narrow epilogue, and a revoke on every exit."""

from __future__ import annotations

import ast
import inspect
import json
import logging
import queue
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from agent.delegated_runtime import DelegatedRuntimeSpec, get_delegated_runtime


class _Agent(SimpleNamespace):
    """Stand-in that can be weak-referenced. ``types.SimpleNamespace`` cannot."""


def _state(**overrides: Any) -> SimpleNamespace:
    state = SimpleNamespace(
        user_message="hello",
        original_user_message="hello-original",
        messages=[{"role": "user", "content": "hello"}],
        effective_task_id="task-1",
        _should_review_memory=True,
        turn_id="turn-42",
        api_call_count=0,
        active_system_prompt="sys-initial",
    )
    for key, value in overrides.items():
        setattr(state, key, value)
    return state


def _agent(**overrides: Any) -> _Agent:
    agent = _Agent(
        session_id="sess-1",
        model="model-a",
        platform=None,
        session_cwd="/work",
        _persist_disabled=False,
    )
    for key, value in overrides.items():
        setattr(agent, key, value)
    return agent


def _dummy_turn(agent: Any, **kwargs: Any) -> dict[str, Any]:
    del agent
    return {"final_response": "", "messages": list(kwargs.get("messages") or [])}


class _Marking(dict):
    """Counts writes of ``delivered`` and false-to-true flips."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.writes = 0
        self.flips = 0

    def __setitem__(self, key: Any, value: Any) -> None:
        if key == "delivered":
            self.writes += 1
            if value is True and self.get("delivered") is not True:
                self.flips += 1
        super().__setitem__(key, value)


@pytest.fixture()
def spies(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    issued: list[tuple[Any, dict[str, Any]]] = []
    revoked: list[Any] = []
    hooks: list[tuple[Any, dict[str, Any]]] = []
    finalize_calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
    lease = SimpleNamespace(token="tok-1")

    def issue(agent: Any, **kwargs: Any) -> SimpleNamespace:
        issued.append((agent, kwargs))
        return lease

    def revoke(token: Any) -> None:
        revoked.append(token)

    def hook(name: str, hook_logger: Any, **kwargs: Any) -> list[Any]:
        del hook_logger
        hooks.append((name, kwargs))
        return []

    def finalize(*args: Any, **kwargs: Any) -> None:
        finalize_calls.append((args, kwargs))

    monkeypatch.setattr("agent.delegated_mcp_scope.issue_lease", issue)
    monkeypatch.setattr("agent.delegated_mcp_scope.revoke_lease", revoke)
    monkeypatch.setattr("agent.turn_finalizer._invoke_hook_safely", hook)
    monkeypatch.setattr("agent.turn_finalizer.finalize_turn", finalize)
    monkeypatch.setattr("agent.conversation_loop.finalize_turn", finalize)
    return SimpleNamespace(
        issued=issued,
        revoked=revoked,
        hooks=hooks,
        finalize_calls=finalize_calls,
        lease=lease,
    )


def _spec(run_turn, **overrides: Any) -> DelegatedRuntimeSpec:
    fields: dict[str, Any] = {"api_mode": "envelope_rt", "run_turn": run_turn}
    fields.update(overrides)
    return DelegatedRuntimeSpec(**fields)


def _imported_modules(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ""
            names.append(base)
            for alias in node.names:
                names.append(f"{base}.{alias.name}" if base else alias.name)
    return names


def test_success_post_llm_call_once_no_finalize(spies: SimpleNamespace) -> None:
    from agent.conversation_loop import _delegated_runtime_turn

    agent = _agent()
    state = _state()
    result_messages = [{"role": "assistant", "content": "delegated reply"}]
    result = {
        "final_response": "delegated reply",
        "messages": result_messages,
        "api_calls": 2,
    }
    seen: dict[str, Any] = {}

    def run_turn(agent_arg: Any, **kwargs: Any) -> dict[str, Any]:
        seen["kwargs"] = kwargs
        seen["lease_token"] = agent_arg._delegated_mcp_lease.token
        seen["messages_is_state"] = kwargs["messages"] is state.messages
        return result

    returned = _delegated_runtime_turn(agent, state, _spec(run_turn))

    assert returned is result
    assert seen["lease_token"] == "tok-1"
    assert seen["messages_is_state"] is True
    assert seen["kwargs"]["turn_id"] is state.turn_id
    assert seen["kwargs"]["user_message"] == "hello"
    assert seen["kwargs"]["original_user_message"] == "hello-original"
    assert seen["kwargs"]["effective_task_id"] == "task-1"
    assert seen["kwargs"]["should_review_memory"] is True
    assert "tok-1" not in seen["kwargs"]["user_message"]
    assert "tok-1" not in json.dumps(state.messages)
    assert "tok-1" not in json.dumps(seen["kwargs"]["messages"])
    assert "tok-1" not in state.active_system_prompt

    assert spies.issued[0][0] is agent
    assert spies.issued[0][1] == {
        "turn_id": "turn-42",
        "host_id": "stdio",
        "project": None,
        "cwd": "/work",
    }
    assert len(spies.hooks) == 1
    assert spies.hooks[0][0] == "post_llm_call"
    history = spies.hooks[0][1]["conversation_history"]
    assert history == result_messages
    assert history is not result_messages
    assert spies.hooks[0][1] == {
        "session_id": "sess-1",
        "task_id": "task-1",
        "turn_id": "turn-42",
        "user_message": "hello-original",
        "assistant_response": "delegated reply",
        "conversation_history": history,
        "model": "model-a",
        "platform": None,
        "side_question_token": None,
        "review_signals": None,
    }
    assert spies.finalize_calls == []
    assert agent._delegated_mcp_lease is None
    assert spies.revoked == ["tok-1"]
    assert state.api_call_count == 0

    spies.issued.clear()
    spies.revoked.clear()
    spies.hooks.clear()
    state.turn_id = 42
    int_seen: dict[str, Any] = {}

    def run_turn_int(agent_arg: Any, **kwargs: Any) -> dict[str, Any]:
        del agent_arg
        int_seen["turn_id"] = kwargs["turn_id"]
        return {"final_response": "n", "messages": [{"role": "assistant", "content": "n"}]}

    _delegated_runtime_turn(agent, state, _spec(run_turn_int))
    assert spies.issued[0][1]["turn_id"] == "42"
    assert isinstance(spies.issued[0][1]["turn_id"], str)
    assert int_seen["turn_id"] == 42
    assert isinstance(int_seen["turn_id"], int)
    assert spies.hooks[0][1]["turn_id"] == 42
    assert spies.revoked == ["tok-1"]


def test_messages_fallback_when_result_omits_messages(spies: SimpleNamespace) -> None:
    from agent.conversation_loop import _delegated_runtime_turn

    agent = _agent(platform="cli")
    state = _state()

    def run_turn(agent_arg: Any, **kwargs: Any) -> dict[str, Any]:
        del agent_arg, kwargs
        return {"final_response": "hi"}

    _delegated_runtime_turn(agent, state, _spec(run_turn))
    history = spies.hooks[0][1]["conversation_history"]
    assert history == list(state.messages)
    assert history is not state.messages
    assert spies.hooks[0][1]["platform"] == "cli"
    assert spies.hooks[0][1]["assistant_response"] == "hi"

    spies.hooks.clear()
    state.messages = [{"role": "user", "content": "kept"}]

    def run_turn_empty(agent_arg: Any, **kwargs: Any) -> dict[str, Any]:
        del agent_arg, kwargs
        return {"final_response": "hi", "messages": []}

    _delegated_runtime_turn(agent, state, _spec(run_turn_empty))
    history = spies.hooks[0][1]["conversation_history"]
    assert history == [{"role": "user", "content": "kept"}]
    assert history is not state.messages


def test_fallback_skips_epilogue_revokes(spies: SimpleNamespace, monkeypatch: pytest.MonkeyPatch) -> None:
    from agent import conversation_loop as cl

    agent = _agent()
    state = _state()
    sync_calls: list[tuple[Any, Any, Any]] = []
    slot_during: list[Any] = []

    def sync(agent_arg: Any, api_messages: Any, active: Any) -> str:
        sync_calls.append((agent_arg, api_messages, active))
        return "sys-fallback"

    monkeypatch.setattr(cl, "_sync_failover_system_message", sync)

    def run_turn(agent_arg: Any, **kwargs: Any) -> dict[str, Any]:
        del agent_arg, kwargs
        return {"api_calls": 4, "final_response": "x"}

    def activate(agent_arg: Any, result: dict[str, Any]) -> bool:
        del result
        slot_during.append(agent_arg._delegated_mcp_lease)
        return True

    returned = cl._delegated_runtime_turn(agent, state, _spec(run_turn, activate_fallback=activate))

    assert returned is None
    assert slot_during[0] is not None
    assert slot_during[0].token == "tok-1"
    assert spies.hooks == []
    assert spies.finalize_calls == []
    assert state.api_call_count == 4
    assert sync_calls == [(agent, None, "sys-initial")]
    assert state.active_system_prompt == "sys-fallback"
    assert agent._delegated_mcp_lease is None
    assert spies.revoked == ["tok-1"]

    spies.revoked.clear()
    spies.issued.clear()
    state.api_call_count = 9
    state.active_system_prompt = "sys-initial"

    def run_turn_missing(agent_arg: Any, **kwargs: Any) -> dict[str, Any]:
        del agent_arg, kwargs
        return {"final_response": "x"}

    returned = cl._delegated_runtime_turn(
        agent, state, _spec(run_turn_missing, activate_fallback=lambda _agent, _result: True)
    )
    assert returned is None
    assert state.api_call_count == 0
    assert spies.hooks == []
    assert spies.finalize_calls == []
    assert agent._delegated_mcp_lease is None
    assert spies.revoked == ["tok-1"]


def test_exception_revokes_skips_epilogue(spies: SimpleNamespace) -> None:
    from agent.conversation_loop import _delegated_runtime_turn

    agent = _agent()
    state = _state()
    pending = {"turn_id": state.turn_id, "parent_session_id": agent.session_id, "delivered": False}
    agent._pending_delegate_completions = [pending]

    def run_turn(agent_arg: Any, **kwargs: Any) -> dict[str, Any]:
        del agent_arg, kwargs
        raise RuntimeError("turn failed")

    with pytest.raises(RuntimeError, match="turn failed"):
        _delegated_runtime_turn(agent, state, _spec(run_turn))

    assert pending["delivered"] is False
    assert spies.hooks == []
    assert spies.finalize_calls == []
    assert agent._delegated_mcp_lease is None
    assert spies.revoked == ["tok-1"]


def test_lease_clear_exception_still_revokes(
    spies: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    from agent import conversation_loop as cl

    def boom(agent: Any, lease: Any) -> None:
        del agent, lease
        raise RuntimeError("clear")

    monkeypatch.setattr(cl, "_notify_stdio_lease_clear", boom)
    agent = _agent()
    state = _state()
    result = {"final_response": "kept", "messages": [{"role": "assistant", "content": "kept"}]}

    def run_turn(agent_arg: Any, **kwargs: Any) -> dict[str, Any]:
        del agent_arg, kwargs
        return result

    with caplog.at_level(logging.ERROR, logger="agent.conversation_loop"):
        returned = cl._delegated_runtime_turn(agent, state, _spec(run_turn))

    assert returned is result
    assert any(rec.getMessage() == "delegated mcp lease_clear failed" for rec in caplog.records)
    assert "tok-1" not in caplog.text
    assert spies.revoked == ["tok-1"]
    assert agent._delegated_mcp_lease is None
    assert len(spies.hooks) == 1


def test_lease_set_exception_revokes_without_run_turn(
    spies: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    from agent import conversation_loop as cl

    def boom(agent: Any, lease: Any) -> None:
        del agent, lease
        raise RuntimeError("set failed")

    monkeypatch.setattr(cl, "_notify_stdio_lease_set", boom)
    ran: list[bool] = []

    def run_turn(agent_arg: Any, **kwargs: Any) -> dict[str, Any]:
        del agent_arg, kwargs
        ran.append(True)
        return {"final_response": "x"}

    agent = _agent()
    with pytest.raises(RuntimeError, match="set failed"):
        cl._delegated_runtime_turn(agent, _state(), _spec(run_turn))

    assert ran == []
    assert spies.hooks == []
    assert spies.finalize_calls == []
    assert spies.revoked == ["tok-1"]
    assert agent._delegated_mcp_lease is None


def test_interrupt_dict_runs_epilogue_and_revokes(spies: SimpleNamespace) -> None:
    from agent.conversation_loop import _delegated_runtime_turn

    agent = _agent()
    state = _state(api_call_count=5)
    messages = [{"role": "assistant", "content": "partial"}]
    result = {
        "interrupted": True,
        "final_response": "partial",
        "messages": messages,
        "api_calls": 1,
    }

    def run_turn(agent_arg: Any, **kwargs: Any) -> dict[str, Any]:
        del agent_arg, kwargs
        return result

    def activate(agent_arg: Any, delegated: dict[str, Any]) -> bool:
        del agent_arg, delegated
        return False

    returned = _delegated_runtime_turn(agent, state, _spec(run_turn, activate_fallback=activate))

    assert returned is result
    assert len(spies.hooks) == 1
    assert spies.hooks[0][1]["turn_id"] == state.turn_id
    assert spies.hooks[0][1]["assistant_response"] == "partial"
    assert spies.hooks[0][1]["conversation_history"] == messages
    assert spies.hooks[0][1]["conversation_history"] is not messages
    assert spies.finalize_calls == []
    assert state.api_call_count == 5
    assert state.active_system_prompt == "sys-initial"
    assert spies.revoked == ["tok-1"]
    assert agent._delegated_mcp_lease is None


def test_drain_marks_pending_once(spies: SimpleNamespace) -> None:
    from agent.conversation_loop import _delegated_runtime_turn, _drain_delegate_task_completions

    agent = _agent()
    state = _state()
    same = _Marking(
        {"turn_id": state.turn_id, "parent_session_id": agent.session_id, "delivered": False}
    )
    absorbed = _Marking(
        {"turn_id": state.turn_id, "parent_session_id": agent.session_id, "delivered": True}
    )
    other = _Marking({"turn_id": "other", "parent_session_id": agent.session_id, "delivered": False})
    missing_parent = _Marking({"turn_id": state.turn_id, "delivered": False})
    other_parent = _Marking(
        {"turn_id": state.turn_id, "parent_session_id": "other-sess", "delivered": False}
    )

    def run_turn(agent_arg: Any, **kwargs: Any) -> dict[str, Any]:
        del kwargs
        agent_arg._pending_delegate_completions = [
            same,
            absorbed,
            other,
            missing_parent,
            other_parent,
        ]
        return {"final_response": "done", "messages": [{"role": "assistant", "content": "done"}]}

    returned = _delegated_runtime_turn(agent, state, _spec(run_turn))

    assert returned["final_response"] == "done"
    assert same["delivered"] is True
    assert same.flips == 1
    assert absorbed["delivered"] is True
    assert absorbed.flips == 0
    assert absorbed.writes == 0
    assert other["delivered"] is False
    assert other.writes == 0
    assert missing_parent["delivered"] is True
    assert missing_parent.flips == 1
    assert other_parent["delivered"] is False
    assert other_parent.writes == 0
    assert spies.finalize_calls == []
    assert spies.revoked == ["tok-1"]

    _drain_delegate_task_completions(agent, state.turn_id)
    assert same.flips == 1
    assert absorbed.writes == 0
    assert other["delivered"] is False


def test_drain_empty_and_error(
    spies: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    from agent import conversation_loop as cl

    agent = _agent()
    state = _state()
    result = {"final_response": "ok", "messages": [{"role": "assistant", "content": "ok"}]}

    def run_turn(agent_arg: Any, **kwargs: Any) -> dict[str, Any]:
        del agent_arg, kwargs
        return result

    assert not hasattr(agent, "_pending_delegate_completions")
    with caplog.at_level(logging.WARNING, logger="agent.conversation_loop"):
        returned = cl._delegated_runtime_turn(agent, state, _spec(run_turn))
    assert returned is result
    assert spies.revoked == ["tok-1"]
    assert spies.finalize_calls == []
    assert "delegate completion drain failed" not in caplog.text

    spies.revoked.clear()
    caplog.clear()

    def boom(agent_arg: Any, turn_id: Any) -> None:
        del agent_arg, turn_id
        raise RuntimeError("drain broke")

    monkeypatch.setattr(cl, "_drain_delegate_task_completions", boom)
    with caplog.at_level(logging.WARNING, logger="agent.conversation_loop"):
        returned = cl._delegated_runtime_turn(agent, state, _spec(run_turn))
    assert returned is result
    assert "delegate completion drain failed: drain broke" in caplog.text
    assert spies.revoked == ["tok-1"]
    assert spies.finalize_calls == []
    assert agent._delegated_mcp_lease is None

    spies.revoked.clear()
    spies.hooks.clear()
    caplog.clear()
    monkeypatch.undo()
    monkeypatch.setattr("agent.delegated_mcp_scope.issue_lease", lambda agent, **kwargs: spies.lease)
    monkeypatch.setattr("agent.delegated_mcp_scope.revoke_lease", lambda token: spies.revoked.append(token))
    monkeypatch.setattr("agent.turn_finalizer.finalize_turn", lambda *a, **k: spies.finalize_calls.append((a, k)))
    monkeypatch.setattr("agent.conversation_loop.finalize_turn", lambda *a, **k: spies.finalize_calls.append((a, k)))

    def bad_hook(*args: Any, **kwargs: Any) -> list[Any]:
        del args, kwargs
        raise RuntimeError("hook broke")

    monkeypatch.setattr("agent.turn_finalizer._invoke_hook_safely", bad_hook)
    pending = {"turn_id": state.turn_id, "parent_session_id": agent.session_id, "delivered": False}
    agent._pending_delegate_completions = [pending]
    with caplog.at_level(logging.WARNING, logger="agent.conversation_loop"):
        returned = cl._delegated_runtime_turn(agent, state, _spec(run_turn))
    assert returned is result
    assert "post_llm_call hook failed: hook broke" in caplog.text
    assert pending["delivered"] is True
    assert spies.revoked == ["tok-1"]
    assert spies.finalize_calls == []
    assert agent._delegated_mcp_lease is None


def test_fork_skips_hook_still_drains_and_revokes(spies: SimpleNamespace) -> None:
    from agent.conversation_loop import _delegated_runtime_turn

    agent = _agent(_persist_disabled=True)
    state = _state()
    pending = {"turn_id": state.turn_id, "parent_session_id": agent.session_id, "delivered": False}

    def run_turn(agent_arg: Any, **kwargs: Any) -> dict[str, Any]:
        del kwargs
        agent_arg._pending_delegate_completions = [pending]
        return {"final_response": "fork", "messages": [{"role": "assistant", "content": "fork"}]}

    returned = _delegated_runtime_turn(agent, state, _spec(run_turn))
    assert returned["final_response"] == "fork"
    assert spies.hooks == []
    assert pending["delivered"] is True
    assert spies.finalize_calls == []
    assert spies.revoked == ["tok-1"]
    assert agent._delegated_mcp_lease is None


def test_lease_host_id_callable(spies: SimpleNamespace, monkeypatch: pytest.MonkeyPatch) -> None:
    import socket

    from agent.conversation_loop import _delegated_runtime_turn

    def _refuse_socket(*args: Any, **kwargs: Any) -> Any:
        del args, kwargs
        raise AssertionError("socket opened")

    monkeypatch.setattr(socket, "socket", _refuse_socket)
    monkeypatch.setattr(socket, "create_connection", _refuse_socket)
    seen: list[Any] = []

    def host_of(agent: Any) -> str:
        seen.append(agent)
        return "peer-a"

    agent = _agent()

    def run_turn(agent_arg: Any, **kwargs: Any) -> dict[str, Any]:
        del agent_arg, kwargs
        return {"final_response": "ok", "messages": [{"role": "assistant", "content": "ok"}]}

    _delegated_runtime_turn(agent, _state(), _spec(run_turn, lease_host_id=host_of))
    assert seen == [agent]
    assert spies.issued[0][1]["host_id"] == "peer-a"
    assert spies.revoked == ["tok-1"]


def test_codex_spec_lease_host_id_none() -> None:
    from agent import delegated_runtime as dr

    spec = get_delegated_runtime("codex_app_server")
    assert spec is not None
    assert spec.lease_host_id is None
    signature = inspect.signature(dr._run_codex_app_server_delegated_turn)
    assert list(signature.parameters) == [
        "agent",
        "user_message",
        "original_user_message",
        "messages",
        "effective_task_id",
        "should_review_memory",
        "turn_id",
    ]
    assert signature.parameters["turn_id"].kind is inspect.Parameter.KEYWORD_ONLY


def test_custom_lease_host_id_no_socket(spies: SimpleNamespace, monkeypatch: pytest.MonkeyPatch) -> None:
    """A custom ``lease_host_id`` callback returns the route host without opening a socket."""
    import socket

    from agent.conversation_loop import _delegated_runtime_turn

    def _refuse(*args: Any, **kwargs: Any) -> Any:
        del args, kwargs
        raise AssertionError("socket opened")

    monkeypatch.setattr(socket, "socket", _refuse)
    monkeypatch.setattr(socket, "create_connection", _refuse)

    agent = _agent(model="custom/demo-model", _target_host="primary")

    def lease_host_id(agent_arg: Any) -> str:
        return str(agent_arg._target_host)

    def run_turn(agent_arg: Any, **kwargs: Any) -> dict[str, Any]:
        del agent_arg, kwargs
        return {"final_response": "custom", "messages": [{"role": "assistant", "content": "custom"}]}

    _delegated_runtime_turn(
        agent, _state(), _spec(run_turn, api_mode="custom_delegated", lease_host_id=lease_host_id)
    )
    assert spies.issued[0][1]["host_id"] == "primary"
    assert spies.revoked == ["tok-1"]

    with pytest.raises(TypeError, match="DelegatedRuntimeSpec.lease_host_id must be callable or None"):
        DelegatedRuntimeSpec(api_mode="m1", run_turn=_dummy_turn, lease_host_id="nope")  # type: ignore[arg-type]

    plain = DelegatedRuntimeSpec(api_mode="m1", run_turn=_dummy_turn)
    assert plain.lease_host_id is None

    def _explode(agent_arg: Any) -> str:
        del agent_arg
        raise AssertionError("lease_host_id called during construction")

    constructed = DelegatedRuntimeSpec(api_mode="m2", run_turn=_dummy_turn, lease_host_id=_explode)
    assert constructed.lease_host_id is _explode


def test_turn_cwd_and_project(monkeypatch: pytest.MonkeyPatch) -> None:
    from agent.conversation_loop import _turn_cwd, _turn_project

    def _boom(*args: Any, **kwargs: Any) -> Any:
        del args, kwargs
        raise AssertionError("resolve_agent_cwd")

    monkeypatch.setattr("agent.runtime_cwd.resolve_agent_cwd", _boom)
    monkeypatch.setattr("agent.conversation_loop.resolve_agent_cwd", _boom)

    agent = SimpleNamespace(session_cwd="  /proj/sub  ")
    assert _turn_cwd(agent) == "/proj/sub"
    assert _turn_project(agent) is None

    agent.session_cwd = "   "
    monkeypatch.setattr("agent.runtime_cwd.scoped_session_cwd", lambda: "/scoped")
    assert _turn_cwd(agent) == "/scoped"

    monkeypatch.setattr("agent.runtime_cwd.scoped_session_cwd", lambda: "")
    assert _turn_cwd(agent) is None

    agent.session_cwd = None
    monkeypatch.setattr("agent.runtime_cwd.scoped_session_cwd", lambda: "/from-scope")
    assert _turn_cwd(agent) == "/from-scope"

    agent.session_cwd = 12
    assert _turn_cwd(agent) == "/from-scope"


def test_notify_import_and_full_queue(spies: SimpleNamespace) -> None:
    import agent.conversation_loop as cl

    module_name = "agent.transports.delegated_mcp_uds"
    sys.modules.pop(module_name, None)
    agent = _agent()
    lease = spies.lease
    assert cl._notify_stdio_lease_set(agent, lease) is None
    assert cl._notify_stdio_lease_clear(agent, lease) is None

    result = {"final_response": "ok", "messages": [{"role": "assistant", "content": "ok"}]}

    def run_turn(agent_arg: Any, **kwargs: Any) -> dict[str, Any]:
        del agent_arg, kwargs
        return result

    returned = cl._delegated_runtime_turn(agent, _state(), _spec(run_turn))
    assert returned is result
    assert spies.revoked == ["tok-1"]
    assert agent._delegated_mcp_lease is None

    bare = type(sys)("agent.transports.delegated_mcp_uds")
    sys.modules[module_name] = bare
    spies.revoked.clear()
    try:
        assert cl._notify_stdio_lease_set(agent, lease) is None
        returned = cl._delegated_runtime_turn(agent, _state(), _spec(run_turn))
        assert returned is result
        assert spies.revoked == ["tok-1"]
    finally:
        sys.modules.pop(module_name, None)

    calls: list[tuple[Any, ...]] = []

    def enqueue(agent_arg: Any, lease_arg: Any, *, clear: bool) -> None:
        del agent_arg, lease_arg
        calls.append(("enqueue", clear))
        raise queue.Full()

    def join(*args: Any, **kwargs: Any) -> None:
        calls.append(("join", args, kwargs))

    fake = type(sys)(module_name)
    fake.enqueue_lease_frame = enqueue
    fake.join = join
    fake.Thread = SimpleNamespace(join=join)
    sys.modules[module_name] = fake
    spies.revoked.clear()
    try:
        returned = cl._delegated_runtime_turn(agent, _state(), _spec(run_turn))
        assert returned is result
        assert calls == [("enqueue", False), ("enqueue", True)]
        assert spies.revoked == ["tok-1"]
        assert agent._delegated_mcp_lease is None
        blob = "\n".join(
            inspect.getsource(fn)
            for fn in (cl._stdio_lease_push, cl._notify_stdio_lease_set, cl._notify_stdio_lease_clear)
        )
        assert "join" not in blob
        assert "queue.get" not in blob
    finally:
        sys.modules.pop(module_name, None)


def test_order_and_no_poc(monkeypatch: pytest.MonkeyPatch) -> None:
    from agent import conversation_loop as cl

    events: list[str] = []
    lease = SimpleNamespace(token="tok-1")
    agent = _agent()
    state = _state()
    pending = {"turn_id": state.turn_id, "parent_session_id": agent.session_id, "delivered": False}
    result = {"final_response": "ordered", "messages": [{"role": "assistant", "content": "ordered"}]}

    def issue(agent_arg: Any, **kwargs: Any) -> SimpleNamespace:
        del agent_arg, kwargs
        events.append("issue_lease")
        return lease

    def notify_set(agent_arg: Any, lease_arg: Any) -> None:
        del lease_arg
        events.append("notify_set" if agent_arg._delegated_mcp_lease is lease else "notify_set_bad_slot")

    def run_turn(agent_arg: Any, **kwargs: Any) -> dict[str, Any]:
        del kwargs
        events.append("run_turn" if agent_arg._delegated_mcp_lease is lease else "run_turn_bad_slot")
        agent_arg._pending_delegate_completions = [pending]
        return result

    def hook(name: str, hook_logger: Any, **kwargs: Any) -> list[Any]:
        del name, hook_logger, kwargs
        events.append("hook" if agent._delegated_mcp_lease is lease else "hook_bad_slot")
        return []

    real_drain = cl._drain_delegate_task_completions

    def drain(agent_arg: Any, turn_id: Any) -> None:
        events.append("drain" if agent_arg._delegated_mcp_lease is lease else "drain_bad_slot")
        real_drain(agent_arg, turn_id)

    def notify_clear(agent_arg: Any, lease_arg: Any) -> None:
        del lease_arg
        events.append("notify_clear" if agent_arg._delegated_mcp_lease is None else "notify_clear_bad_slot")

    def revoke(token: Any) -> None:
        events.append(f"revoke:{token}")

    monkeypatch.setattr("agent.delegated_mcp_scope.issue_lease", issue)
    monkeypatch.setattr("agent.delegated_mcp_scope.revoke_lease", revoke)
    monkeypatch.setattr("agent.turn_finalizer._invoke_hook_safely", hook)
    monkeypatch.setattr(cl, "_notify_stdio_lease_set", notify_set)
    monkeypatch.setattr(cl, "_notify_stdio_lease_clear", notify_clear)
    monkeypatch.setattr(cl, "_drain_delegate_task_completions", drain)

    returned = cl._delegated_runtime_turn(agent, state, _spec(run_turn))
    assert returned is result
    assert events == [
        "issue_lease",
        "notify_set",
        "run_turn",
        "hook",
        "drain",
        "notify_clear",
        "revoke:tok-1",
    ]
    assert pending["delivered"] is True
    assert agent._delegated_mcp_lease is None

    for fn in (
        cl._delegated_runtime_turn,
        cl._delegated_epilogue,
        cl._drain_delegate_task_completions,
    ):
        source = inspect.getsource(fn)
        assert "finalize_turn" not in source
        assert "issue_side_question_token" not in source

    root = Path(__file__).resolve().parents[2]
    paths = [
        Path(__file__),
        root / "agent" / "conversation_loop.py",
        root / "agent" / "delegated_runtime.py",
        root / "agent" / "delegated_turn.py",
    ]
    for path in paths:
        for name in _imported_modules(path):
            parts = [part for part in name.split(".") if part]
            assert "poc" not in parts
