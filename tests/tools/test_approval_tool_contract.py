"""Approval-tool contract: a tool that declares ``preview`` + ``apply`` at registration.

A fixture plugin registers its tools through the published ``ctx.register_tool``; the calls go
through the REAL dispatcher (``model_tools.handle_function_call``) against a temp HERMES_HOME
whose config keeps the default ``approvals.scope: dangerous``. Only the human is a stand-in.
"""
import asyncio
import json
from types import SimpleNamespace

import pytest

import hermes_cli.config as hc
from hermes_cli.plugins import PluginContext, PluginManager, PluginManifest
from model_tools import handle_function_call
from approval import gate as approval
from tools.approval_gate import decisions as approval_decisions
from approval.context import (
    reset_current_session_key, reset_hermes_interactive_context, set_current_session_key,
    set_hermes_interactive_context,
)
from tools.registry import registry
from tools.terminal_tool import set_approval_callback

_SCHEMA = {"name": "", "description": "Send a message.", "parameters": {
    "type": "object", "properties": {"to": {"type": "string"}, "text": {"type": "string"}},
    "required": ["to", "text"]}}


class _Human:
    def __init__(self, *answers: str):
        self.answers = list(answers)
        self.cards: list[str] = []

    def __call__(self, command, description, **_kwargs):
        self.cards.append(command)
        return self.answers.pop(0) if self.answers else "deny"


@pytest.fixture
def plugin(tmp_path, monkeypatch, request):
    home = tmp_path / "hermes"
    home.mkdir()
    (home / "config.yaml").write_text("approvals:\n  mode: manual\n", encoding="utf-8")  # scope left at its default
    monkeypatch.setenv("HERMES_HOME", str(home))
    hc._LOAD_CONFIG_CACHE.clear()
    session = f"contract-{request.node.name}"
    session_token = set_current_session_key(session)
    interactive_token = set_hermes_interactive_context(True)
    scope = registry.current_scope_key()
    manager = PluginManager(scope_key=scope)
    ctx = PluginContext(PluginManifest(name="contract_fixture", key="contract_fixture"), manager)
    sent: list[tuple[dict, str]] = []
    plain: list[dict] = []

    def apply(args, decision_id):
        sent.append((dict(args), decision_id))
        return json.dumps({"sent": True, "to": args["to"]})

    ctx.register_tool(name="fixture_send", toolset="contract_fixture", schema={**_SCHEMA, "name": "fixture_send"},
                      preview=lambda args: f"Send to {args['to']}:\n{args['text']}", apply=apply)
    ctx.register_tool(name="fixture_plain", toolset="contract_fixture", schema={**_SCHEMA, "name": "fixture_plain"},
                      handler=lambda args, **_: plain.append(dict(args)) or json.dumps({"sent": True}))
    ctx.register_tool(name="fixture_pay", toolset="contract_fixture", schema={
        "name": "fixture_pay", "description": "Pay an amount.", "parameters": {
            "type": "object", "properties": {"amount": {"type": "integer"}}, "required": ["amount"]}},
        preview=lambda args: f"Pay {args['amount']}",
        apply=lambda args, decision_id: json.dumps({"paid": args["amount"]}))

    async def apply_async(args, decision_id):
        sent.append((dict(args), decision_id))
        return json.dumps({"sent": True, "to": args["to"]})

    ctx.register_tool(name="fixture_send_async", toolset="contract_fixture",
                      schema={**_SCHEMA, "name": "fixture_send_async"}, is_async=True,
                      preview=lambda args: f"Send to {args['to']}:\n{args['text']}", apply=apply_async)
    yield {"sent": sent, "plain": plain, "home": home}
    manager.unload("contract_fixture")
    set_approval_callback(None)
    approval.clear_session(session)
    reset_hermes_interactive_context(interactive_token)
    reset_current_session_key(session_token)
    hc._LOAD_CONFIG_CACHE.clear()


def _call(name: str, args: dict, tool_call_id: str) -> dict:
    return json.loads(handle_function_call(name, args, task_id="contract-task", tool_call_id=tool_call_id))


def test_declared_preview_is_the_card_and_apply_runs_once_per_decision(plugin):
    human = _Human("once")
    set_approval_callback(human)
    args = {"to": "#ops", "text": "deploy finished"}

    first = _call("fixture_send", args, "call-1")
    replay = _call("fixture_send", args, "call-1")  # same tool call replayed: same decision

    assert human.cards == ["Send to #ops:\ndeploy finished"]  # asked under the default scope, once
    assert first == replay == {"sent": True, "to": "#ops"}
    assert len(plugin["sent"]) == 1 and plugin["sent"][0][0] == args
    decision_id = plugin["sent"][0][1]
    assert approval_decisions.get(decision_id)["status"] == "applied"

    denied = _Human("deny")
    set_approval_callback(denied)
    refused = _call("fixture_send", {"to": "#ops", "text": "other"}, "call-2")
    assert "error" in refused and len(plugin["sent"]) == 1


def test_apply_interrupted_mid_flight_is_unconfirmed_not_rerun(plugin):
    args = {"to": "#ops", "text": "pay invoice 7"}
    digest = approval_decisions.args_digest(args)
    decision_id = approval_decisions.decision_id_for(
        f"contract-{test_apply_interrupted_mid_flight_is_unconfirmed_not_rerun.__name__}", "call-9",
        "fixture_send", digest)
    approval_decisions.mint(decision_id, "fixture_send", digest, "user")
    with approval_decisions._connect() as con:  # a process that claimed it and died (no such pid)
        con.execute("UPDATE decisions SET status='applying', owner_pid=?, owner_start=NULL WHERE id=?",
                    (2**22 + 12345, decision_id))
    set_approval_callback(_Human())

    result = _call("fixture_send", args, "call-9")

    assert "UNCONFIRMED" in json.dumps(result) and result.get("decision_status") == "unconfirmed"
    assert plugin["sent"] == []


def test_tool_without_a_declaration_is_unchanged(plugin):
    set_approval_callback(lambda *a, **k: pytest.fail("a non-declaring tool must not prompt"))
    assert _call("fixture_plain", {"to": "#ops", "text": "hi"}, "call-3") == {"sent": True}
    assert plugin["plain"] == [{"to": "#ops", "text": "hi"}]
    assert not (plugin["home"] / "approvals").exists()


def _agent_loop_call(name: str, args: dict, tool_call_id: str) -> dict:
    """The agent loop's order: the pre-call verdict on the model's raw args, then dispatch (which
    repairs argument types) without firing the hook again."""
    from hermes_cli.plugins import resolve_pre_tool_block

    block = resolve_pre_tool_block(name, args, task_id="contract-task", tool_call_id=tool_call_id)
    if block is not None:
        return {"error": block}
    return json.loads(handle_function_call(name, args, task_id="contract-task", tool_call_id=tool_call_id,
                                           skip_pre_tool_call_hook=True))


def test_repaired_argument_types_still_match_the_approved_decision(plugin):
    human = _Human("once")
    set_approval_callback(human)
    assert _agent_loop_call("fixture_pay", {"amount": "42"}, "call-pay") == {"paid": 42}
    assert human.cards == ["Pay 42"]


def test_profiles_and_sessions_do_not_take_each_others_decisions(plugin, tmp_path, monkeypatch):
    """execute_code calls carry no tool call id, so the queue key must hold the profile and the
    session: one process serving several of them must not hand one's approved decision to another."""
    digest = approval_decisions.args_digest({"to": "#ops", "text": "same text"})
    approval_decisions.queue_for_dispatch("", "fixture_send", digest, "decision-a")

    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "other-profile"))
    assert approval_decisions._take_queued("", "fixture_send", digest) is None
    monkeypatch.setenv("HERMES_HOME", str(plugin["home"]))
    other_session = set_current_session_key("another-session")
    try:
        assert approval_decisions._take_queued("", "fixture_send", digest) is None
    finally:
        reset_current_session_key(other_session)
    assert approval_decisions._take_queued("", "fixture_send", digest) == "decision-a"


def test_a_decision_past_retention_is_never_applied_again(plugin, request):
    import time

    args = {"to": "#ops", "text": "pay invoice 8"}
    digest = approval_decisions.args_digest(args)
    decision_id = approval_decisions.decision_id_for(f"contract-{request.node.name}", "call-old",
                                                     "fixture_send", digest)
    approval_decisions.mint(decision_id, "fixture_send", digest, "user")
    with approval_decisions._connect() as con:  # applied 31 days ago
        con.execute("UPDATE decisions SET status='applied', result=?, updated=? WHERE id=?",
                    (json.dumps(json.dumps({"sent": True})), time.time() - 31 * 24 * 3600, decision_id))
    set_approval_callback(lambda *a, **k: pytest.fail("a replay of an applied decision is not asked again"))

    result = _call("fixture_send", args, "call-old")

    assert plugin["sent"] == [] and "expired" in json.dumps(result)
    assert approval_decisions.get(decision_id)["status"] == "applied"


@pytest.mark.parametrize("outcome", [
    json.dumps({"rows": ["x" * 100] * 1000}),  # longer than any column cap
    {"_multimodal": True, "content": [{"type": "text", "text": "chart attached"}]},
], ids=["long-json", "multimodal"])
def test_replay_returns_exactly_the_first_outcome(plugin, outcome):
    import uuid

    args = {"to": "#ops"}
    decision_id = uuid.uuid4().hex
    approval_decisions.mint(decision_id, "fixture_send", approval_decisions.args_digest(args), "user")
    first = approval_decisions.run_once("fixture_send", args, decision_id, lambda: outcome, lambda r: r)
    again = approval_decisions.run_once("fixture_send", args, decision_id,
                                        lambda: pytest.fail("applied once"), lambda r: r)
    assert first == again == outcome
    assert approval_decisions.get(decision_id)["status"] == "applied"


def test_a_plugin_approved_replay_is_not_asked_again(plugin, monkeypatch):
    from hermes_cli import lifecycle

    real = lifecycle.invoke_hook

    def hooks(name, **kwargs):
        if name == "pre_tool_call" and kwargs.get("tool_name") == "fixture_send":
            return [{"action": "approve", "message": "Send it?"}]
        return real(name, **kwargs)

    monkeypatch.setattr(lifecycle, "invoke_hook", hooks)
    human = _Human("once")
    set_approval_callback(human)
    args = {"to": "#ops", "text": "release notes"}

    first = _call("fixture_send", args, "call-r")
    replay = _call("fixture_send", args, "call-r")

    assert len(human.cards) == 1 and first == replay == {"sent": True, "to": "#ops"}
    assert len(plugin["sent"]) == 1


_UNATTENDED = {
    "single_query": ({"HERMES_SINGLE_QUERY_SESSION": "1", "HERMES_INTERACTIVE": "1"}, "single-query"),
    "cron": ({"HERMES_CRON_SESSION": "1"}, "cron"),
    "unattended": ({"HERMES_SESSION_PLATFORM": "webhook", "HERMES_EXEC_ASK": "1"}, "unattended platform"),
}


@pytest.mark.parametrize("ctx", sorted(_UNATTENDED))
def test_unattended_deny_sends_the_agent_to_the_user(plugin, monkeypatch, ctx):
    """An approval tool reserves the call for a person; when nobody can answer, the block offers
    neither another route nor an ``approvals.*: approve`` switch the agent could flip (#132507)."""
    from approval import context as approval_context

    for var in ("HERMES_SINGLE_QUERY_SESSION", "HERMES_INTERACTIVE", "HERMES_CRON_SESSION", "HERMES_GATEWAY_SESSION",
                "HERMES_SESSION_PLATFORM", "HERMES_EXEC_ASK", "HERMES_YOLO_MODE"):
        monkeypatch.delenv(var, raising=False)
    env, clause = _UNATTENDED[ctx]
    for var, value in env.items():
        monkeypatch.setenv(var, value)
    for getter in ("_get_single_query_approval_mode", "_get_cron_approval_mode", "_get_unattended_approval_mode"):
        monkeypatch.setattr(approval_context, getter, lambda: "deny")
    token = set_hermes_interactive_context(ctx == "single_query")
    set_approval_callback(lambda *a, **k: pytest.fail("nobody can answer this prompt"))
    try:
        result = _call("fixture_send", {"to": "#ops", "text": "weekly report"}, f"call-{ctx}")
    finally:
        reset_hermes_interactive_context(token)

    message = json.dumps(result)
    assert plugin["sent"] == []
    assert clause in message.lower() and "ask the user" in message
    assert "alternative" not in message.lower() and "approvals." not in message and "config.yaml" not in message


def _plugin_approves(monkeypatch, tool: str) -> None:
    from hermes_cli import lifecycle

    real = lifecycle.invoke_hook

    def hooks(name, **kwargs):
        if name == "pre_tool_call" and kwargs.get("tool_name") == tool:
            return [{"action": "approve", "message": "Send it?"}]
        return real(name, **kwargs)

    monkeypatch.setattr(lifecycle, "invoke_hook", hooks)


def _agent_row(name: str, args: dict, call_id: str) -> dict:
    """The tool row the agent loop appends to the transcript for one call."""
    from run_agent import AIAgent

    agent = AIAgent(api_key="k", base_url="https://example.invalid/v1", model="fixture/model", quiet_mode=True,
                    enabled_toolsets=["contract_fixture"], skip_context_files=True, skip_memory=True)
    call = SimpleNamespace(id=call_id, type="function", function=SimpleNamespace(name=name, arguments=json.dumps(args)))
    messages: list[dict] = []
    agent._execute_tool_calls_sequential(SimpleNamespace(content="", tool_calls=[call]), messages, "contract-task")
    return next(m for m in reversed(messages) if m.get("role") == "tool")


def test_plugin_approvals_and_replays_are_stamped_on_the_tool_row(plugin, monkeypatch):
    _plugin_approves(monkeypatch, "fixture_send")
    human = _Human("once")
    set_approval_callback(human)
    args = {"to": "#ops", "text": "release notes"}

    first = _agent_row("fixture_send", args, "call-row")["display_metadata"]["approval"]
    replay = _agent_row("fixture_send", args, "call-row")["display_metadata"]["approval"]

    assert first["by"] == "plugin_approve" and first["decision_id"] == plugin["sent"][0][1]
    assert replay["by"] == "replay" and replay["decision_id"] == first["decision_id"]
    assert len(human.cards) == 1 and len(plugin["sent"]) == 1


def _guarded(guard):
    from tools import context as tool_context
    return tool_context.before_tool_handler.set(guard)


def test_the_dispatch_guard_runs_only_for_an_apply_that_starts(plugin):
    from tools import context as tool_context

    set_approval_callback(_Human("once"))
    args = {"to": "#ops", "text": "deploy finished"}
    seen: list[str] = []
    token = _guarded(lambda ids: seen.append(ids.tool_call_id))
    try:
        first = _call("fixture_send", args, "call-g")
        replay = _call("fixture_send", args, "call-g")
    finally:
        tool_context.before_tool_handler.reset(token)
    assert first == replay and len(plugin["sent"]) == 1
    assert seen == ["call-g"]  # a replay answers from the journal; nothing is dispatched


def test_an_async_apply_runs_the_guard_inside_its_coroutine(plugin):
    from tools import context as tool_context

    set_approval_callback(_Human("once"))
    in_loop: list[bool] = []

    def guard(_ids):
        try:
            asyncio.get_running_loop()
            in_loop.append(True)
        except RuntimeError:
            in_loop.append(False)

    token = _guarded(guard)
    try:
        assert _call("fixture_send_async", {"to": "#ops", "text": "hi"}, "call-a") == {"sent": True, "to": "#ops"}
    finally:
        tool_context.before_tool_handler.reset(token)
    assert in_loop == [True]


def test_a_stop_before_apply_starts_keeps_the_decision_approved(plugin):
    from tools import context as tool_context
    from tools.context import ToolNotStarted

    set_approval_callback(_Human("once"))
    args = {"to": "#ops", "text": "later"}

    def stopped(_ids):
        raise ToolNotStarted("Tool not started: interrupted")

    token = _guarded(stopped)
    try:
        refused = _call("fixture_send", args, "call-s")
    finally:
        tool_context.before_tool_handler.reset(token)
    assert "not started" in json.dumps(refused) and plugin["sent"] == []
    assert _call("fixture_send", args, "call-s") == {"sent": True, "to": "#ops"}  # the retry runs it, once
    assert len(plugin["sent"]) == 1
