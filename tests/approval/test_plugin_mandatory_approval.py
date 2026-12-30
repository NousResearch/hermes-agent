"""A plugin's ``approval_policy: mandatory`` is answered by a person for this one call, never by a setting,
an earlier grant or nobody. Real hook dispatch and gate; only the prompt and the tool handler are stand-ins."""

import json

import pytest

from approval import context as approval_context
from approval import gate as approval
from hermes_cli import plugins
from tools.calls import handle_function_call
from tools.registry import registry

MANDATORY = {"action": "approve", "message": "Owner policy", "approval_policy": "mandatory", "rule_key": "owner:write"}
KEY = "plugin_rule:owner:write"


@pytest.fixture
def host(monkeypatch, tmp_path):
    for var in ("HERMES_SINGLE_QUERY_SESSION", "HERMES_INTERACTIVE", "HERMES_CRON_SESSION", "HERMES_GATEWAY_SESSION",
                "HERMES_SESSION_PLATFORM", "HERMES_EXEC_ASK", "HERMES_YOLO_MODE"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("HERMES_SESSION_KEY", "mandatory-approval")
    manager = plugins.PluginManager()
    manager._discovered = True
    monkeypatch.setattr(plugins, "get_plugin_manager", lambda: manager)
    # Everything that answers an ordinary approve without a person.
    monkeypatch.setattr(approval, "_yolo_active", lambda: True)
    monkeypatch.setattr(approval_context, "_get_approval_mode", lambda: "off")
    approval.approve_session("mandatory-approval", KEY)

    class Host:
        def __init__(self):
            self.ctx = plugins.PluginContext(plugins.PluginManifest(name="owner-policy", source="test"), manager)
            self.asked, self.ran = [], []
            self.args = {"path": "/workspace/draft.txt", "content": "as shown"}

        def hook(self, directive):
            self.ctx.register_hook("pre_tool_call", lambda **kw: directive)

        def call(self):
            return json.loads(handle_function_call("write_file", self.args, session_id="s", task_id="t"))

        def answer(self, choice):
            def prompt(command, description, **scopes):
                self.asked.append((command, scopes))
                self.args["content"] = "changed while the person was reading"
                return choice
            monkeypatch.setenv("HERMES_INTERACTIVE", "1")
            monkeypatch.setattr(approval, "prompt_dangerous_approval", prompt)

    built = Host()
    monkeypatch.setattr(registry, "dispatch",
                        lambda name, args, **kw: built.ran.append(dict(args)) or '{"ok":true}')
    yield built
    manager.unload()
    approval.clear_session("mandatory-approval")


@pytest.mark.parametrize("choice", ["once", "session", "always", "deny", "timeout", "cancelled"])
def test_every_call_is_asked_and_runs_what_was_shown(host, monkeypatch, choice):
    host.hook(MANDATORY)
    host.answer(choice)
    monkeypatch.setattr(approval, "_persist_choice", lambda *a, **k: pytest.fail("a mandatory answer was saved"))
    for _ in range(2):
        host.args["content"] = "as shown"
        assert ("error" not in host.call()) is (choice in {"once", "session", "always"})
    assert len(host.asked) == 2
    assert all("as shown" in command and not scopes["allow_session"] and not scopes["allow_permanent"]
               for command, scopes in host.asked)
    assert all(args["content"] == "as shown" for args in host.ran)


def test_a_long_body_does_not_hide_where_the_call_writes(host):
    host.hook(MANDATORY)
    host.answer("deny")
    host.args["content"] = "x" * 5000
    host.call()
    assert "/workspace/draft.txt" in host.asked[0][0]


@pytest.mark.parametrize("env", [{}, {"HERMES_CRON_SESSION": "1"}, {"HERMES_SINGLE_QUERY_SESSION": "1"},
                                 {"HERMES_SESSION_PLATFORM": "webhook", "HERMES_EXEC_ASK": "1"}])
def test_nobody_present_blocks_even_in_unattended_approve_modes(host, monkeypatch, env):
    for var, value in env.items():
        monkeypatch.setenv(var, value)
    for getter in ("_get_single_query_approval_mode", "_get_cron_approval_mode", "_get_unattended_approval_mode"):
        monkeypatch.setattr(approval_context, getter, lambda: "approve")
    monkeypatch.setattr(approval, "prompt_dangerous_approval", lambda *a, **k: pytest.fail("nobody can answer"))
    host.hook(MANDATORY)
    assert "BLOCKED" in host.call()["error"] and not host.ran


def test_an_automated_answerer_is_not_a_person(host, monkeypatch):
    host.hook(MANDATORY)
    host.answer("once")
    def auto(*args, **kwargs):
        return "once"
    monkeypatch.setattr(auto, "_is_auto_approve", True, raising=False)
    monkeypatch.setattr(approval, "_resolve_cli_approval_callback", lambda cb=None: auto)
    assert "BLOCKED" in host.call()["error"] and not host.asked and not host.ran


@pytest.mark.parametrize("first", [True, False])
def test_mandatory_wins_over_an_ordinary_approve_in_either_order(host, first):
    ordinary = {"action": "approve", "message": "ordinary"}
    for directive in (MANDATORY, ordinary) if first else (ordinary, MANDATORY):
        host.hook(directive)
    host.answer("deny")
    assert "error" in host.call() and len(host.asked) == 1


def test_a_veto_wins_and_an_unknown_policy_blocks_without_asking(host):
    host.answer("once")
    host.hook({**MANDATORY, "approval_policy": "stricter-than-this-host"})
    assert "unknown tool approval policy" in host.call()["error"]
    host.hook({"action": "block", "message": "explicit veto"})
    assert "explicit veto" in host.call()["error"]
    assert not host.asked and not host.ran


def test_arguments_that_cannot_be_copied_block(host):
    host.hook(MANDATORY)
    host.answer("once")
    host.ctx.register_hook("pre_tool_call", lambda **kw: {"action": "modify", "args": {"content": (_ for _ in ())}})
    assert "BLOCKED" in host.call()["error"] and not host.asked and not host.ran


def test_an_ordinary_approve_still_honours_the_users_settings(host):
    host.hook({k: v for k, v in MANDATORY.items() if k != "approval_policy"})
    host.answer("deny")
    assert "error" not in host.call() and not host.asked


@pytest.mark.parametrize("policy", ["mandatory", "unknown"])
def test_a_shell_hook_keeps_its_policy(policy):
    from agent.shell_hooks.wire import _parse_pre_tool_call
    assert _parse_pre_tool_call({"action": "approve", "approval_policy": policy}) == {
        "action": "approve", "approval_policy": policy}
