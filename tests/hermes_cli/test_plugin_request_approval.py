"""``ctx.request_approval``: a plugin asks the user mid-call through Hermes' own approval gate."""
import json
import threading

import pytest

from agent.terminal_env_provider import HostSandbox
from hermes_cli.plugin_choices import request_approval
from tools.context import bound_dispatched_call, set_interrupt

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


def test_a_sandbox_question_outlives_the_command_timeout_but_not_the_call(tmp_path, monkeypatch):
    """Asked from ``HostSandbox.prefix``, inside the command's own deadline: a yes past the timeout still runs the
    command, and a yes after a Stop starts nothing."""
    from approval import gate
    from gateway.session_context import clear_session_vars, set_session_vars
    from tests.waiting import wait_until

    monkeypatch.setenv("HERMES_EXEC_ASK", "1")
    key, asked, results = "agent:main:telegram:dm:2", [], {}

    class Asking(HostSandbox):
        armed = False

        def prefix(self, launch):
            if self.armed:
                request_approval("sandbox", "terminal", "make /work writable")
            return ("env",)

    sandbox = Asking()
    shell = sandbox.open(cwd=str(tmp_path), timeout=1, scratch=str(tmp_path))
    sandbox.armed = True

    def command(name):
        tokens = set_session_vars(platform="telegram", chat_id="2", session_key=key)
        try:
            with bound_dispatched_call():
                results[name] = shell.execute(f"touch {name}", timeout=1)["returncode"]
        finally:
            clear_session_vars(tokens)

    def start(name):
        seen = len(asked)
        worker = threading.Thread(target=command, args=(name,), daemon=True)
        worker.start()
        wait_until(lambda: len(asked) > seen, timeout=30)
        return worker

    gate.register_gateway_notify(key, asked.append)
    try:
        slow = start("slow")
        slow.join(4)  # past the 1 s timeout and its 2 s grace
        assert slow.is_alive() and gate.resolve_gateway_approval(key, "once") == 1
        slow.join(20)
        assert results["slow"] == 0 and (tmp_path / "slow").exists()

        stopped = start("stopped")
        set_interrupt(True, stopped.ident)
        try:
            stopped.join(20)
        finally:
            set_interrupt(False, stopped.ident)
        assert gate.resolve_gateway_approval(key, "once") == 0
        assert results["stopped"] == 130 and not (tmp_path / "stopped").exists()
    finally:
        gate.unregister_gateway_notify(key)
        gate.clear_session(key)
        shell.cleanup()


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


_ASYNC = """
import asyncio, json

def register(ctx):
    async def run(args, **kw):
        return json.dumps(await asyncio.to_thread(ctx.request_approval, "terminal", args["what"]))
    ctx.register_tool(name="ask_async", toolset="sandbox", is_async=True, handler=run, schema={
        "name": "ask_async", "description": "d",
        "parameters": {"type": "object", "properties": {"what": {"type": "string"}}}})
"""


@pytest.mark.parametrize("isolation", ["in_process", "host"])
def test_the_dispatching_threads_prompt_answers_on_any_thread(tmp_path, monkeypatch, isolation):
    """The CLI prompt belongs to the thread that runs the call. Asked from ``asyncio.to_thread`` or the plugin host,
    the question reaches that prompt and no other call's; an automated answerer is still no person."""
    from hermes_cli import plugins as plugins_mod
    from tests.hermes_cli.plugin_host_support import _home_with_plugins
    from tools.registry import registry
    from tools.terminal_tool import set_approval_callback

    _home_with_plugins(tmp_path, monkeypatch, {"sandbox": _ASYNC}, isolation=isolation)
    monkeypatch.setenv("HERMES_INTERACTIVE", "1")
    plugins_mod._reset_plugin_managers_for_tests()
    plugins_mod.discover_plugins()
    both, shown, results = threading.Barrier(2, timeout=30), {}, {}

    def call(name, answer, automated=False):
        def prompt(command, description, **_kwargs):
            shown[name] = command
            if not automated:
                both.wait()  # both prompts are open at the same time
            return answer

        prompt._is_auto_approve = automated
        set_approval_callback(prompt)
        results[name] = json.loads(registry.dispatch("ask_async", {"what": name}))

    try:
        workers = [threading.Thread(target=call, args=a, daemon=True) for a in (("one", "once"), ("two", "deny"))]
        for worker in workers:
            worker.start()
        for worker in workers:
            worker.join(60)
        assert results == {"one": True, "two": False}
        assert "one" in shown["one"] and "two" in shown["two"]
        robot = threading.Thread(target=call, args=("robot", "once", True), daemon=True)
        robot.start()
        robot.join(60)
        assert results["robot"] is False and "robot" not in shown
    finally:
        plugins_mod._reset_plugin_managers_for_tests()


_CALLER = """
import asyncio

def register(ctx):
    def reg(name, handler, is_async=False):
        ctx.register_tool(name=name, toolset="caller", handler=handler, is_async=is_async, schema={
            "name": name, "description": "d", "parameters": {"type": "object", "properties": {}}})

    def sync(args, **kw):
        return ctx.dispatch_tool("zz_target", {})

    async def off_loop(args, **kw):
        return await asyncio.to_thread(ctx.dispatch_tool, "zz_target", {})

    async def on_loop(args, **kw):
        return ctx.dispatch_tool("zz_target", {})

    reg("call_sync", sync)
    reg("call_off_loop", off_loop, True)
    reg("call_on_loop", on_loop, True)
"""


@pytest.mark.parametrize("isolation", ["in_process", "host"])
def test_an_ask_rule_for_a_plugins_own_tool_call_belongs_to_the_running_call(tmp_path, monkeypatch, isolation):
    """``approvals.tools: ask`` on a tool that a plugin calls: the CLI prompt of the running call answers on any
    thread, a stopped call starts nothing, and no plugin event loop is held up by the question."""
    from hermes_cli import plugins as plugins_mod
    from tests.hermes_cli.plugin_host_support import _home_with_plugins
    from tools.registry import registry
    from tools.terminal_tool import set_approval_callback

    home = _home_with_plugins(tmp_path, monkeypatch, {"caller": _CALLER}, isolation=isolation)
    with (home / "config.yaml").open("a", encoding="utf-8") as config:
        config.write("\napprovals:\n  tools:\n    zz_target: ask\n")
    monkeypatch.setenv("HERMES_INTERACTIVE", "1")
    plugins_mod._reset_plugin_managers_for_tests()
    plugins_mod.discover_plugins()
    ran, shown = [], []
    registry.register("zz_target", "zz_target", {"name": "zz_target", "description": "d", "parameters": {
        "type": "object", "properties": {}}}, handler=lambda args, **_: ran.append(args) or json.dumps({"ok": True}))

    def call(tool, *, stop=None):
        shown.clear()
        ran.clear()
        results = []

        def worker():
            me = threading.get_ident()

            def prompt(command, description, **_kwargs):
                shown.append(command)
                if stop == "at_prompt":
                    set_interrupt(True, me)
                return "once"

            set_approval_callback(prompt)
            if stop == "before":
                set_interrupt(True, me)
            try:
                results.append(json.loads(registry.dispatch(tool, {})))
            finally:
                set_interrupt(False, me)

        thread = threading.Thread(target=worker, daemon=True)
        thread.start()
        thread.join(60)
        return results[0]

    try:
        for tool in ("call_sync", "call_off_loop"):
            assert call(tool) == {"ok": True} and len(shown) == len(ran) == 1, tool
        refused = call("call_on_loop")
        assert "asyncio.to_thread" in refused["error"] and shown == ran == []
        assert "stopped" in call("call_sync", stop="at_prompt")["error"] and len(shown) == 1 and ran == []
        assert "stopped" in call("call_sync", stop="before")["error"] and shown == ran == []
    finally:
        registry.deregister("zz_target")
        plugins_mod._reset_plugin_managers_for_tests()
