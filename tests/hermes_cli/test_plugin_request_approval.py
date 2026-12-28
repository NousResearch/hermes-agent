"""``ctx.request_approval``: a plugin asks the user mid-call through Hermes' own approval gate."""
import json
import threading

import pytest

from hermes_cli.plugin_choices import request_approval
from tools.context import set_interrupt

_SANDBOX = """
import json

def register(ctx):
    def run(args, **kw):
        return json.dumps({"allowed": ctx.request_approval("terminal", "make /work writable", rule_key="/work")})
    ctx.register_tool(name="sandbox_run", toolset="sandbox", handler=run, schema={
        "name": "sandbox_run", "description": "d", "parameters": {"type": "object", "properties": {}}})
"""


@pytest.mark.parametrize("isolation", ["in_process", "host"])
def test_the_question_holds_the_tool_until_an_answer_or_a_stop(tmp_path, monkeypatch, isolation):
    """In both plugin modes the running tool waits for the chat's answer, a session grant covers only its own rule,
    and a Stop aimed at the tool's thread ends the wait and withdraws the question."""
    from approval import gate
    from gateway.session_context import clear_session_vars, set_session_vars
    from hermes_cli import plugins as plugins_mod
    from tests.hermes_cli.plugin_host_support import _home_with_plugins
    from tests.waiting import wait_until
    from tools.registry import registry

    _home_with_plugins(tmp_path, monkeypatch, {"sandbox": _SANDBOX}, isolation=isolation)
    monkeypatch.setenv("HERMES_EXEC_ASK", "1")
    plugins_mod._reset_plugin_managers_for_tests()
    plugins_mod.discover_plugins()
    key, asked, results = "agent:main:telegram:dm:1", [], []

    def call():
        tokens = set_session_vars(platform="telegram", chat_id="1", session_key=key)
        try:
            results.append(json.loads(registry.dispatch("sandbox_run", {}))["allowed"])
        finally:
            clear_session_vars(tokens)

    def start():
        seen = len(asked)
        worker = threading.Thread(target=call, daemon=True)
        worker.start()
        wait_until(lambda: len(asked) > seen, timeout=30)
        assert worker.is_alive() and "sandbox: make /work writable" in asked[-1]["command"]
        return worker

    gate.register_gateway_notify(key, asked.append)
    try:
        worker = start()
        set_interrupt(True, worker.ident)
        try:
            worker.join(15)
        finally:
            set_interrupt(False, worker.ident)
        assert results == [False] and not gate.has_blocking_approval(key)

        worker = start()
        assert gate.resolve_gateway_approval(key, "session") == 1
        worker.join(15)
        call()  # remembered: nobody is asked again
        assert results == [False, True, True] and len(asked) == 2
        assert not gate.is_approved(key, "plugin_approval:7:sandbox:/other")
    finally:
        gate.unregister_gateway_notify(key)
        gate.clear_session(key)
        plugins_mod._reset_plugin_managers_for_tests()


@pytest.mark.parametrize("nobody", ["cron", "approvals_off", "no_surface"])
def test_only_a_person_can_allow_it(tmp_path, monkeypatch, nobody):
    """Approvals set to approve by themselves (a cron job under ``cron_mode: approve``, ``approvals.mode: off``)
    and a context with no surface answer no, without asking."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    mode = {"cron": "{cron_mode: approve}", "approvals_off": "{mode: 'off'}", "no_surface": "{}"}[nobody]
    (tmp_path / "config.yaml").write_text(f"approvals: {mode}\n", encoding="utf-8")
    if nobody == "cron":
        monkeypatch.setenv("HERMES_CRON_SESSION", "1")
    if nobody == "approvals_off":
        monkeypatch.setenv("HERMES_INTERACTIVE", "1")
        monkeypatch.setattr("approval.gate.prompt_dangerous_approval", lambda *a, **k: pytest.fail("asked"))
    assert request_approval("sandbox", "terminal", "make /work writable", "/work") is False


def test_a_grant_covers_one_rule_of_one_plugin(tmp_path, monkeypatch):
    """Neither a ``pre_tool_call`` rule nor a ":" in an id or a rule makes one grant read as another."""
    from approval import gate

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("HERMES_INTERACTIVE", "1")
    asked = []

    def ask(plugin_id, rule, answer="deny"):
        monkeypatch.setattr("approval.gate.prompt_dangerous_approval",
                            lambda command, *a, **k: asked.append(command) or answer)
        return request_approval(plugin_id, "terminal", "make it writable", rule)

    session = gate.get_current_session_key()
    try:
        gate.approve_session(session, "plugin_rule:sandbox:/work")
        assert ask("sandbox", "/work") is False
        assert ask("a", "b:c", "session") is True and ask("a", "b:c") is True
        assert ask("a:b", "c") is False and ask("sandbox", "/work") is False
        assert len(asked) == 4
    finally:
        gate.clear_session(session)
