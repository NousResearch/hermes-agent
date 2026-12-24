"""What the person said no to, or left as it was, is not saved: the real sign-in worker and the real plan."""

import json
import threading
import time
from types import SimpleNamespace

import pytest

from tests.connect_card import Person, run
from tests.waiting import wait_until
from tools.cards.connect import SKIP_REST
from tools.connectors import live, mcp, mcp_oauth, mcp_ops
from tools.connectors.operation import ConnectionOperation, Target
from tools.connectors.run import Kind, open_and_drive


@pytest.fixture(autouse=True)
def _clean_live():
    live._open.clear()
    yield
    live._open.clear()


def _drive(runner, target, person):
    operation = ConnectionOperation([target], session_key="s1", deadline_at=time.time() + 10)
    kind = Kind(prepare=runner.prepare, observe=runner.observe, run=runner.start, cancel=runner.cancel, note="")
    try:
        return json.loads(open_and_drive(operation, kind, channel=person, tick_seconds=0.05))["targets"][0]["state"]
    finally:
        runner.close()


@pytest.mark.parametrize("ending", ["not now", "stop"])
def test_a_sign_in_called_off_while_it_checks_saved_tokens_installs_nothing(monkeypatch, ending):
    checking, carry_on, over, stopped = (threading.Event() for _ in range(4))
    saved = []

    def check(*_args, **_kwargs):
        checking.set()
        assert carry_on.wait(5)
        return []

    monkeypatch.setattr("hermes_cli.mcp_config._oauth_tokens_present", lambda _name: True)
    monkeypatch.setattr("hermes_cli.mcp_config._probe_single_server", check)
    monkeypatch.setattr("hermes_cli.mcp_config._save_mcp_server", lambda name, _cfg: saved.append(name) or True)
    monkeypatch.setattr(mcp_oauth, "choose_callback_receiver", lambda *_args: None)
    monkeypatch.setattr("tui_gateway.mcp_oauth_sessions.finish_flow", lambda *_args: over.set())
    monkeypatch.setattr("tools.cards.run.is_interrupted", stopped.is_set)
    plan = mcp_ops.McpInstallPlan("demo", {"url": "https://mcp.test", "auth": "oauth"}, None, (), False, None, True)
    runner = mcp.open_runner("install", plans={"demo": plan})
    person, states = Person(run("demo")), []
    tool = threading.Thread(target=lambda: states.append(_drive(runner, Target("demo", "mcp", "install"), person)), daemon=True)
    tool.start()
    assert checking.wait(5)
    if ending == "stop":
        stopped.set()
    else:
        person.press((SKIP_REST, {}))
    tool.join(5)
    assert states == [{"not now": "skipped", "stop": "not_connected"}[ending]]
    carry_on.set()
    assert over.wait(5)
    assert saved == []


def test_not_now_does_not_claim_to_have_stopped_an_install_that_is_running():
    running, carry_on = threading.Event(), threading.Event()

    class Backend:
        def install(self, _name, _cfg, _env):
            running.set()
            assert carry_on.wait(5)
            return mcp_ops.McpInstallOutcome((), False, "")

    plan = mcp_ops.McpInstallPlan("demo", {"command": "demo"}, None, (), False, None, False)
    runner = mcp.open_runner("install", Backend(), plans={"demo": plan})
    person, states = Person(run("demo")), []
    tool = threading.Thread(target=lambda: states.append(_drive(runner, Target("demo", "mcp", "install"), person)), daemon=True)
    tool.start()
    assert running.wait(5)
    person.press(("skip:demo", {}))
    wait_until(lambda: not person.presses, timeout=5, what="the skip")
    carry_on.set()
    tool.join(5)
    assert states == ["connected"]


@pytest.mark.parametrize("already_saved, second", [(True, {}), (False, {"KEY": "new"})], ids=["keeps the saved one", "keeps what was typed"])
def test_a_field_left_empty_on_try_again(already_saved, second):
    given = []

    class Backend:
        def install(self, _name, _cfg, env):
            given.append(env)
            if len(given) == 1:
                raise RuntimeError("temporary failure")
            return mcp_ops.McpInstallOutcome((), False, "")

    fields = mcp_ops._env_fields(["KEY"], {"KEY": "old"} if already_saved else {})
    plan = mcp_ops.McpInstallPlan("demo", {"command": "demo"}, None, fields, already_saved, None, False)
    runner = mcp.open_runner("install", Backend(), plans={"demo": plan})
    person = Person(run("demo", KEY="new"), run("demo", KEY=""))
    state = _drive(runner, Target("demo", "mcp", "install", required_env=list(fields)), person)
    assert (given, state) == ([{"KEY": "new"}, second], "connected")


def test_a_sign_in_called_off_before_it_began_never_commits():
    runner = mcp.open_runner("authorize")
    flow = SimpleNamespace(cancelled=False, mark_error=lambda *_args, **_kwargs: None)
    assert runner.cancel(Target("demo", "mcp", "authorize"), True) == ""
    runner.signing_in("demo", flow)
    assert flow.cancelled
