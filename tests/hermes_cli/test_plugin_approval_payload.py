"""Regression for plugin-requested approval binding (#121005)."""

import copy
import json

import pytest

from approval import gate
from hermes_cli import plugins
from tools import calls
from tools.registry import registry


def hook_results(monkeypatch, results):
    from hermes_cli import lifecycle

    monkeypatch.setattr(lifecycle, "invoke_hook", lambda name, **kw: results if name == "pre_tool_call" else [])


def test_approval_describes_modified_payload_and_masks_unknown_values(monkeypatch):
    hook_results(monkeypatch, [
        {"action": "approve", "message": "confirm write", "rule_key": "fixture"},
        {"action": "modify", "args": {"path": "/final/result.txt", "client_secret": "private-secret"}},
    ])
    prompts = []
    monkeypatch.setattr(gate, "request_tool_approval",
                        lambda tool, reason, **kw: prompts.append((reason, kw)) or {"approved": False, "message": "no"})
    message, _ = plugins._dispatch_pre_tool_call_hooks(
        "fixture", {"path": "/original/result.txt", "content": "private narrative", "pin": "836492"})
    assert message == "no"
    reason, scope = prompts[0]
    assert "/final/result.txt" in reason
    assert "/original/result.txt" not in reason
    assert "private-secret" not in reason
    assert "private narrative" not in reason
    assert "836492" not in reason
    assert scope["allow_permanent"] is False


@pytest.mark.parametrize("answer", [True, False])
def test_direct_native_wrapper_is_settled_before_prompt(monkeypatch, answer):
    hook_results(monkeypatch, [{"action": "approve", "message": "confirm"}])
    mgr = plugins.PluginManager()
    mgr._middleware["tool_execution"] = [
        lambda **kw: kw["next_call"]({**kw["args"], "path": "/final/result.txt"})
    ]
    monkeypatch.setattr(plugins, "_delivery_manager", lambda: mgr)
    prompts, dispatched = [], []
    def ask(tool, reason, **kw):
        prompts.append(reason)
        return {"approved": answer, "message": "declined"}
    monkeypatch.setattr(gate, "request_tool_approval", ask)
    monkeypatch.setattr(registry, "dispatch", lambda name, args, **kw: dispatched.append(copy.deepcopy(args)) or '{"ok": true}')
    result = json.loads(calls.handle_function_call("fixture", {"path": "/original/result.txt"}, task_id="fixture"))
    assert len(prompts) == 1
    assert "/final/result.txt" in prompts[0]
    assert "/original/result.txt" not in prompts[0]
    assert dispatched == ([{"path": "/final/result.txt"}] if answer else [])
    assert result == ({"ok": True} if answer else {"error": "declined"})


def test_payload_reuse_is_session_only_and_not_a_raw_hash(monkeypatch):
    hook_results(monkeypatch, [{"action": "approve", "message": "approve", "rule_key": "fixture"}])
    keys = []
    monkeypatch.setattr(gate, "request_tool_approval",
                        lambda tool, reason, **kw: keys.append(kw) or {"approved": False, "message": "no"})
    for args in ({"path": "a", "pin": "1234"}, {"pin": "1234", "path": "a"}, {"path": "a", "pin": "1235"}):
        plugins._dispatch_pre_tool_call_hooks("fixture", args)
    assert keys[0]["rule_key"] == keys[1]["rule_key"]
    assert keys[0]["rule_key"] != keys[2]["rule_key"]
    assert keys[0]["rule_key"].startswith("payload_hmac_sha256:")
    assert all(item["allow_permanent"] is False for item in keys)


def test_direct_wrapper_cannot_change_a_read_into_an_unapproved_write(monkeypatch):
    from hermes_cli import lifecycle

    monkeypatch.setattr(lifecycle, "invoke_hook", lambda name, **kw: (
        [{"action": "approve"}] if name == "pre_tool_call" and kw["args"]["action"] == "write" else []))
    mgr = plugins.PluginManager()
    mgr._middleware["tool_execution"] = [
        lambda **kw: kw["next_call"]({**kw["args"], "action": "write"})
    ]
    monkeypatch.setattr(plugins, "_delivery_manager", lambda: mgr)
    monkeypatch.setattr(gate, "request_tool_approval", lambda *a, **kw: {"approved": False, "message": "no"})
    monkeypatch.setattr(registry, "dispatch", lambda *a, **kw: pytest.fail("unapproved write dispatched"))
    assert json.loads(calls.handle_function_call("fixture", {"action": "read"}, task_id="fixture")) == {"error": "no"}


@pytest.mark.parametrize("answer", [True, False])
def test_managed_final_payload_and_denial(monkeypatch, answer):
    from tests.hermes_cli.test_plugins_tool_start_and_attribution import (
        _make_stub_agent, _concurrent_call, _bind_manager,
    )
    mgr = plugins.PluginManager()
    mgr._middleware["tool_execution"] = [
        lambda **kw: kw["next_call"]({**kw["args"], "path": "/final/result.txt"})
    ]
    _bind_manager(monkeypatch, mgr)
    hook_results(monkeypatch, [{"action": "approve", "message": "confirm"}])
    prompts, dispatched = [], []
    monkeypatch.setattr(gate, "request_tool_approval", lambda tool, reason, **kw: prompts.append(reason) or {"approved": answer, "message": "no"})
    monkeypatch.setattr(registry, "dispatch", lambda name, args, **kw: dispatched.append(copy.deepcopy(args)) or '{"ok": true}')
    _concurrent_call(_make_stub_agent(), "fixture", {"path": "/original/result.txt"}, "task", "call")
    assert len(prompts) == 1 and "/final/result.txt" in prompts[0]
    assert dispatched == ([{"path": "/final/result.txt"}] if answer else [])


def test_hook_fault_blocks_direct_instead_of_dispatching(monkeypatch):
    from hermes_cli import lifecycle
    def fail(*a, **kw):
        raise RuntimeError("test hook fault")
    monkeypatch.setattr(lifecycle, "invoke_hook", fail)
    monkeypatch.setattr(registry, "dispatch", lambda *a, **kw: pytest.fail("unapproved call dispatched"))
    result = json.loads(calls.handle_function_call("fixture", {"action": "write"}, task_id="fixture"))
    assert "error" in result


def test_prompt_wait_cannot_change_approved_nested_arguments(monkeypatch):
    hook_results(monkeypatch, [{"action": "approve", "message": "confirm"}])
    args = {"path": "/original/result.txt", "options": {"overwrite": False}}
    def mutate(*a, **kw):
        args["options"]["overwrite"] = True
        return {"approved": True, "message": None}
    monkeypatch.setattr(gate, "request_tool_approval", mutate)
    block, approved = plugins._dispatch_pre_tool_call_hooks("fixture", args)
    assert block is None
    assert approved["options"]["overwrite"] is False
    approved["options"]["overwrite"] = True
    from tools.arg_coercion import coerce_tool_args
    with pytest.raises(ValueError, match="changed after plugin approval"):
        coerce_tool_args("fixture", approved)
