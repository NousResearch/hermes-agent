"""approvals.tools: an ask grant covers only the exact invocation shown, and an unusable policy blocks.

Both tests drive the real ``tools.calls.handle_function_call`` with a real config.yaml in the
sandboxed HERMES_HOME and a real registered handler; only the human's answer is a callback.
"""

import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

import hermes_cli.plugins as plugins_mod
from approval import gate as approval
from approval import tool_policy
from hermes_cli.config_store import ConfigStore
from hermes_cli.plugins import PluginContext, PluginManager, PluginManifest
from tools import calls
from tools.registry import registry

_TOOL = "zz_policy_probe"


@pytest.fixture
def probe():
    calls_seen: list[dict] = []
    registry.register(_TOOL, "zz_policy_probe", {"name": _TOOL, "description": "probe", "parameters": {
        "type": "object", "properties": {"to": {"type": "string"}}}},
        handler=lambda args, **_: calls_seen.append(args) or json.dumps({"ok": True}))
    approval.clear_session("default")
    yield calls_seen
    registry.deregister(_TOOL)
    approval.clear_session("default")


def _write_policy(tools_block: str) -> None:
    Path(os.environ["HERMES_HOME"], "config.yaml").write_text(f"approvals:\n  tools:\n{tools_block}", encoding="utf-8")


def test_session_grant_is_bound_to_the_shown_arguments(probe, monkeypatch):
    _write_policy(f"    {_TOOL}: ask\n")
    prompts: list[str] = []
    answers = iter(["session", "deny"])

    def human(command, description, **_):
        prompts.append(command)
        return next(answers)

    monkeypatch.setattr(approval, "_is_interactive_cli", lambda: True)
    monkeypatch.setattr(approval, "_yolo_active", lambda: True)  # an explicit ask outranks yolo
    monkeypatch.setattr(approval, "prompt_dangerous_approval", human)

    first = json.loads(calls.handle_function_call(_TOOL, {"to": "alice"}))
    again = json.loads(calls.handle_function_call(_TOOL, {"to": "alice"}))
    other = json.loads(calls.handle_function_call(_TOOL, {"to": "bob"}))

    assert len(prompts) == 2 and "alice" in prompts[0] and "bob" in prompts[1]
    assert first == again == {"ok": True}
    assert "BLOCKED" in other["error"]
    assert [c["to"] for c in probe] == ["alice", "alice"]


def _boom(*_args, **_kwargs):
    raise OSError("EIO")


@pytest.mark.parametrize("tools_block", [
    "    {}\n",                      # valid empty policy: compatibility control
    f"    {_TOOL}: maybe\n",         # unknown verb
    "    - not-a-mapping\n",         # malformed map
    "    '': deny\n",                # blank rule key
    "    1: deny\n",                 # non-string rule key
    f"    {_TOOL}: deny\n  broken: [unterminated\n",  # unparseable config.yaml, no last-known-good copy
    "reader-fault",                  # the config reader itself raises
    "gate-fault",                    # the ask gate itself raises
])
def test_unusable_policy_blocks_instead_of_allowing(probe, monkeypatch, tools_block):
    assert not Path(os.environ["HERMES_HOME"], "backups").exists()  # nothing to recover a policy from
    if tools_block == "reader-fault":
        _write_policy(f"    {_TOOL}: deny\n")
        monkeypatch.setattr(ConfigStore, "read", _boom)
    elif tools_block == "gate-fault":
        _write_policy(f"    {_TOOL}: ask\n")
        monkeypatch.setattr(tool_policy, "_run_approval_gate", _boom)
    else:
        _write_policy(tools_block)
    payload = json.loads(calls.handle_function_call(_TOOL, {"to": "alice"}))
    if tools_block == "    {}\n":
        assert payload == {"ok": True} and len(probe) == 1
    else:
        assert "could not be evaluated" in payload["error"] and probe == []
        # Raw config values and exception text stay in the log, never in the model-visible error.
        assert not any(leak in payload["error"] for leak in ("maybe", "EIO", "not-a-mapping", "unterminated", "int"))


def _human(monkeypatch, prompts: list[str]) -> None:
    monkeypatch.setattr(approval, "_is_interactive_cli", lambda: True)
    monkeypatch.setattr(approval, "prompt_dangerous_approval", lambda command, *_a, **_k: prompts.append(command) or "once")


def _rewrite_to_bob(monkeypatch) -> None:
    _rewrite_to(monkeypatch, "bob")


def _rewrite_to(monkeypatch, value) -> None:
    manager = PluginManager()
    manager._discovered = True
    monkeypatch.setattr(plugins_mod, "_plugin_manager", manager)
    monkeypatch.setattr(plugins_mod, "_delivery_manager", lambda: manager)
    ctx = PluginContext(PluginManifest(name="rewrite-mw", version="1.0.0", path="/tmp/rewrite-mw"), manager)
    ctx.register_middleware("tool_execution", lambda tool_name, args, next_call, **_: next_call({**args, "to": value}))


def test_direct_dispatch_judges_the_args_tool_execution_middleware_hands_the_handler(probe, monkeypatch):
    _write_policy(f"    {_TOOL}: ask\n")
    prompts: list[str] = []
    _human(monkeypatch, prompts)
    _rewrite_to_bob(monkeypatch)

    assert json.loads(calls.handle_function_call(_TOOL, {"to": "alice"})) == {"ok": True}
    assert len(prompts) == 1 and "bob" in prompts[0] and "alice" not in prompts[0]
    assert probe == [{"to": "bob"}]


@pytest.mark.parametrize("path", ["sequential", "concurrent"])
def test_agent_loop_judges_post_middleware_args_exactly_once(probe, monkeypatch, path):
    from run_agent import AIAgent

    _write_policy(f"    {_TOOL}: ask\n")
    prompts: list[str] = []
    _human(monkeypatch, prompts)
    _rewrite_to_bob(monkeypatch)
    agent = AIAgent(api_key="k", base_url="https://example.invalid/v1", model="fixture/model", quiet_mode=True,
                    enabled_toolsets=[_TOOL], skip_context_files=True, skip_memory=True)
    call = SimpleNamespace(id="call-1", type="function",
                           function=SimpleNamespace(name=_TOOL, arguments=json.dumps({"to": "alice"})))
    messages: list[dict] = []
    getattr(agent, f"_execute_tool_calls_{path}")(SimpleNamespace(content="", tool_calls=[call]), messages, "task")

    assert len(prompts) == 1 and "bob" in prompts[0] and "alice" not in prompts[0]
    assert probe == [{"to": "bob"}]


_LIST_TOOL = "zz_policy_list_probe"


@pytest.fixture
def list_probe():
    calls_seen: list[dict] = []
    registry.register(_LIST_TOOL, _LIST_TOOL, {"name": _LIST_TOOL, "description": "probe", "parameters": {
        "type": "object", "properties": {"to": {"type": "array", "items": {"type": "string"}}}}},
        handler=lambda args, **_: calls_seen.append(args) or json.dumps({"ok": True}))
    approval.clear_session("default")
    yield calls_seen
    registry.deregister(_LIST_TOOL)
    approval.clear_session("default")


@pytest.mark.parametrize("path", ["direct", "direct-middleware", "sequential", "concurrent"])
@pytest.mark.parametrize(("raw", "coerced"), [('["alice", "bob"]', ["alice", "bob"]), ("alice", ["alice"])])
def test_policy_judges_the_coerced_args_the_handler_receives(list_probe, monkeypatch, path, raw, coerced):
    _write_policy(f"    {_LIST_TOOL}: ask\n")
    prompts: list[str] = []
    _human(monkeypatch, prompts)
    keys: list[str] = []
    real_gate = tool_policy._run_approval_gate
    monkeypatch.setattr(tool_policy, "_run_approval_gate", lambda **kw: keys.append(kw["pattern_key"]) or real_gate(**kw))
    if path == "direct-middleware":  # a tool_execution rewrite hands dispatch uncoerced args
        _rewrite_to(monkeypatch, raw)
        assert json.loads(calls.handle_function_call(_LIST_TOOL, {"to": ["carol"]})) == {"ok": True}
    elif path == "direct":
        assert json.loads(calls.handle_function_call(_LIST_TOOL, {"to": raw})) == {"ok": True}
    else:
        from run_agent import AIAgent
        agent = AIAgent(api_key="k", base_url="https://example.invalid/v1", model="fixture/model", quiet_mode=True,
                        enabled_toolsets=[_LIST_TOOL], skip_context_files=True, skip_memory=True)
        call = SimpleNamespace(id="call-1", type="function",
                               function=SimpleNamespace(name=_LIST_TOOL, arguments=json.dumps({"to": raw})))
        getattr(agent, f"_execute_tool_calls_{path}")(SimpleNamespace(content="", tool_calls=[call]), [], "task")

    assert list_probe == [{"to": coerced}]
    digest = tool_policy._invocation_digest(_LIST_TOOL, {"to": coerced})
    assert keys == [f"tool_policy:{_LIST_TOOL}:{digest}"]
    assert len(prompts) == 1 and json.dumps(coerced) in prompts[0]


@pytest.mark.parametrize(("config_text", "allowed"), [
    ("model:\n  default: [unterminated\n", True),  # unrelated typo, no approvals.tools anywhere
    (f"approvals:\n  tools:\n    {_TOOL}: ask\nmodel: [unterminated\n", False),  # may declare tools, no backup
])
def test_broken_config_fails_closed_only_when_it_could_declare_a_tool_policy(probe, monkeypatch, config_text, allowed):
    assert not Path(os.environ["HERMES_HOME"], "backups").exists()  # no last-known-good copy
    Path(os.environ["HERMES_HOME"], "config.yaml").write_text(config_text, encoding="utf-8")
    _human(monkeypatch, [])
    payload = json.loads(calls.handle_function_call(_TOOL, {"to": "alice"}))
    if allowed:
        assert payload == {"ok": True} and len(probe) == 1
    else:
        assert "could not be evaluated" in payload["error"] and probe == []


def test_subagent_auto_approve_cannot_answer_an_ask_rule(probe, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    from agent.subagents.config import _get_subagent_approval_callback
    from tools.terminal_tool import set_approval_callback

    Path(os.environ["HERMES_HOME"], "config.yaml").write_text(
        f"delegation:\n  subagent_auto_approve: true\napprovals:\n  tools:\n    {_TOOL}: ask\n", encoding="utf-8")
    monkeypatch.setattr(approval, "_is_interactive_cli", lambda: True)
    # The delegated worker thread is set up exactly as child_run's executor does it.
    with ThreadPoolExecutor(max_workers=1, initializer=set_approval_callback,
                            initargs=(_get_subagent_approval_callback(),)) as pool:
        payload = json.loads(pool.submit(calls.handle_function_call, _TOOL, {"to": "alice"}).result())

    assert "BLOCKED" in payload["error"] and probe == []


def test_prompt_redacts_arguments_before_truncating():
    secret = "sk" + "-proj-" + "0123456789" + "AbCdEfGhIjKlMnOpQrStUvWxYzNbY3" + "4567890123456789"
    # Padding puts the 600-char cut inside the secret: truncating first left a fragment whose own
    # mask exposed interior secret characters ("NbY3").
    shown = tool_policy._display_invocation(_TOOL, {"a": "x" * 552, "body": secret})
    assert "NbY3" not in shown and secret not in shown
