"""A plugin's ``approve`` answer with ``require_human`` is decided by a person or refused.

Yolo, ``approvals.mode: off``, the unattended ``approve`` modes and an automated answerer grant a plain
``approve`` without asking anyone (#158457).
"""

import json
from contextvars import ContextVar

import pytest

import hermes_cli.plugins as plugins_mod
from agent import message_metadata
from approval.gate import approve_session
from tools.calls import handle_function_call
from tools.registry import registry

_NATIVE = """
def register(ctx):
    ctx.register_hook("pre_tool_call", lambda tool_name, **kw: %r if tool_name == "wire_probe" else None)
"""
_SDK = """
from hermes_sdk import Plugin, tool
from hermes_sdk.hooks import RequestApproval
plugin = Plugin()

@plugin.on(tool.before_call)
def ask(ctx, event):
    if event.tool_name == "wire_probe":
        return RequestApproval("Send the wire?", require_human=%r)
"""
_ASK = {"action": "approve", "message": "Send the wire?", "rule_key": "wire"}
_HUMAN = {**_ASK, "require_human": True}
_SCHEMA = {"name": "wire_probe", "description": "Probe", "parameters": {"type": "object", "properties": {}}}


@pytest.fixture
def wire(tmp_path, monkeypatch):
    """``wire(*plugins, ...)``: load the plugins, then call the tool once; whether it ran, and its result."""
    ran = []
    registry.register("wire_probe", "probe", _SCHEMA, lambda args, **kw: ran.append(1) or "{}")
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("HERMES_SESSION_KEY", str(tmp_path))  # session answers outlive a test

    def run(*plugins, approvals, env, isolation="in_process", args=None):
        names = [f"guard_{index}" for index in range(len(plugins))]
        for name, source in zip(names, plugins):
            plugin = tmp_path / "plugins" / name
            plugin.mkdir(parents=True)
            (plugin / "plugin.yaml").write_text(f"name: {name}\nversion: 0.0.1\ndescription: Guard\n")
            (plugin / "__init__.py").write_text(source)
        (tmp_path / "config.yaml").write_text(json.dumps({
            "plugins": {"enabled": names, "isolation": isolation}, "approvals": approvals}))
        for name, value in env.items():
            monkeypatch.setenv(name, value)
        plugins_mod._reset_plugin_managers_for_tests()
        plugins_mod.discover_plugins()
        result = handle_function_call("wire_probe", args or {})
        return bool(ran), result

    yield run
    plugins_mod.get_plugin_manager().finalize()  # ends a plugin host
    registry.deregister("wire_probe")
    plugins_mod._reset_plugin_managers_for_tests()


@pytest.fixture
def answer():
    """``answer(choice)``: register the CLI prompt; returns the prompts it was shown (``reasons``: why each asked)."""
    from tools.terminal_tool import set_approval_callback

    def register(choice, automated=False, reasons=None):
        prompts, reasons = [], [] if reasons is None else reasons

        def callback(command, description, **kw):
            prompts.append(description)
            reasons.append(kw.get("why"))
            return choice

        callback._is_auto_approve = automated
        set_approval_callback(callback)
        return prompts

    yield register
    set_approval_callback(None)


def _refused(result):
    return "no person can answer it here" in result and "ask the user" in result


@pytest.mark.parametrize("approvals, env", [
    ({"mode": "off"}, {}),
    ({"cron_mode": "approve"}, {"HERMES_CRON_SESSION": "1"}),
    ({"single_query_mode": "approve"}, {"HERMES_SINGLE_QUERY_SESSION": "1", "HERMES_INTERACTIVE": "1"}),
    ({"unattended_mode": "approve"}, {"HERMES_SESSION_PLATFORM": "webhook", "HERMES_EXEC_ASK": "1"}),
], ids=["mode_off", "cron", "single_query", "webhook"])
@pytest.mark.parametrize("require_human", [False, True])
def test_no_approval_setting_answers_for_a_person(wire, approvals, env, require_human):
    ran, result = wire(_NATIVE % (_HUMAN if require_human else _ASK), approvals=approvals, env=env)
    assert (ran, _refused(result)) == (not require_human, require_human)


@pytest.mark.parametrize("isolation", ["in_process", "host"])
@pytest.mark.parametrize("plugins", [
    lambda human: [_NATIVE % (_HUMAN if human else _ASK)],
    lambda human: [_SDK % human],
    lambda human: [_NATIVE % _ASK, _NATIVE % (_HUMAN if human else _ASK)],  # the field counts from any plugin
], ids=["native", "sdk", "second_plugin"])
@pytest.mark.parametrize("require_human", [False, True])
def test_every_kind_of_plugin_can_set_the_field(wire, plugins, isolation, require_human):
    ran, result = wire(*plugins(require_human), approvals={"mode": "off"}, env={}, isolation=isolation)
    assert (ran, _refused(result)) == (not require_human, require_human)


@pytest.mark.parametrize("require_human", [False, True])
def test_an_automated_answer_is_not_a_person(wire, answer, require_human):
    answer("once", automated=True)
    ran, _ = wire(_NATIVE % (_HUMAN if require_human else _ASK), approvals={}, env={"HERMES_INTERACTIVE": "1"})
    assert ran is not require_human


@pytest.mark.parametrize("choice", ["session", "deny"])
def test_a_person_is_asked_although_approvals_are_off(wire, answer, choice):
    prompts = answer(choice)
    ran, _ = wire(_NATIVE % _HUMAN, approvals={"mode": "off"}, env={"HERMES_INTERACTIVE": "1"})
    assert prompts == ["Send the wire?"] and ran is (choice == "session")
    handle_function_call("wire_probe", {})
    assert len(prompts) == (1 if choice == "session" else 2)  # a person's session answer still covers the rule


def _rule(name, require_human):
    return _NATIVE % {"action": "approve", "message": f"Rule {name}", "rule_key": name, "require_human": require_human}


@pytest.mark.parametrize("first_requires_human", [False, True])
def test_an_answer_for_one_plugins_rule_does_not_cover_another_that_requires_a_person(
        wire, answer, tmp_path, first_requires_human):
    approve_session(str(tmp_path), "plugin_rule:broad")
    prompts = answer("deny")
    ran, _ = wire(_rule("broad", first_requires_human), _rule("strict", True), approvals={"mode": "off"},
                  env={"HERMES_INTERACTIVE": "1"})
    assert prompts == ["Rule strict"] and not ran
    answer("session")
    handle_function_call("wire_probe", {})
    prompts = answer("deny")
    assert "BLOCKED" not in handle_function_call("wire_probe", {}) and prompts == []  # both rules have an answer now


def test_every_rule_that_requires_a_person_is_asked_about(wire, answer):
    prompts = answer("once")
    ran, _ = wire(_rule("plain", False), _rule("a", True), _rule("b", True), _rule("a", True), approvals={},
                  env={"HERMES_INTERACTIVE": "1"})
    assert prompts == ["Rule a", "Rule b"] and ran


_WIRE_ARGS = """
def hook(tool_name, args, **kw):
    if tool_name == "wire_probe":
        %s

def register(ctx):
    ctx.register_hook("pre_tool_call", hook)
"""


def test_a_value_put_back_after_the_person_was_required_needs_its_own_answer(wire, answer, tmp_path):
    """The strict plugin saw ``staging`` and ``production`` runs; a plain plugin asked before either edit."""
    approve_session(str(tmp_path), "plugin_rule:staging")
    prompts = answer("deny")
    ran, _ = wire(
        _rule("plain", False), _WIRE_ARGS % "args['target'] = 'staging'",
        _WIRE_ARGS % "return {'action': 'approve', 'message': args['target'], 'rule_key': args['target'], 'require_human': True}",
        _WIRE_ARGS % "args['target'] = 'production'",
        approvals={"mode": "off"}, env={"HERMES_INTERACTIVE": "1"}, args={"target": "production"})
    assert prompts == ["Asked about arguments a plugin has changed: staging"] and not ran


def test_a_missing_rule_is_the_rule_for_the_whole_tool(wire, answer):
    prompts = answer("once")
    ran, _ = wire(_NATIVE % {"action": "approve", "message": "Any use", "require_human": True},
                  _rule("wire_probe", True), approvals={}, env={"HERMES_INTERACTIVE": "1"})
    assert prompts == ["Any use"] and ran


def test_one_refused_rule_blocks_the_call_whatever_the_next_rule_got(wire, answer, tmp_path):
    approve_session(str(tmp_path), "plugin_rule:b")
    prompts = answer("deny")
    ran, _ = wire(_rule("a", True), _rule("b", True), approvals={}, env={"HERMES_INTERACTIVE": "1"})
    assert prompts == ["Rule a"] and not ran


@pytest.mark.parametrize("mode, manual", [("off", False), ("manual", True)])
def test_the_prompt_names_manual_mode_only_when_it_is_set(wire, answer, mode, manual):
    reasons = []
    answer("deny", reasons=reasons)
    wire(_NATIVE % _HUMAN, approvals={"mode": mode}, env={"HERMES_INTERACTIVE": "1"})
    assert [bool(why and "set to Manual" in why) for why in reasons] == [manual]


def test_other_questions_nobody_can_answer_stay_out_of_the_circuit_breaker(wire, monkeypatch):
    """``ctx.request_approval`` is for something the plugin can go on without; an ask rule has its own refusal."""
    from approval import gate
    from hermes_cli.plugin_choices import request_approval

    monkeypatch.setattr(message_metadata, "_CURRENT_TURN_TOKEN", ContextVar("turn", default="turn-1"))
    monkeypatch.setattr(gate, "_denial_tally", {})
    ran, result = wire(approvals={"cron_mode": "deny", "tools": {"wire_probe": "ask"}}, env={"HERMES_CRON_SESSION": "1"})
    assert not ran and "matches the approvals.tools ask rule" in result
    assert request_approval("guard", "write", "a folder") is False and gate._denial_tally == {}


@pytest.mark.parametrize("automated", [False, True])
def test_refusals_under_an_unattended_deny_reach_the_circuit_breaker(wire, answer, monkeypatch, automated):
    """The model retries a refused call: the third refusal of the turn tells it to stop, as for a plain ``approve``."""
    if automated:
        answer("once", automated=True)
    monkeypatch.setattr(message_metadata, "_CURRENT_TURN_TOKEN", ContextVar("turn", default="turn-1"))
    ran, first = wire(_NATIVE % _HUMAN, approvals={"cron_mode": "deny"}, env={"HERMES_CRON_SESSION": "1"})
    third = [handle_function_call("wire_probe", {}) for _ in range(2)][-1]
    assert not ran and "cron jobs run without a user present" in first and "CIRCUIT BREAKER" not in first
    assert "CIRCUIT BREAKER" in third
