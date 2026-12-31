"""An approval can block the session before this terminal's own admission starts."""
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from prompt_toolkit.key_binding import KeyBindings

from cli import HermesCLI
from hermes_cli.gateway_tools_notify import queue_admitted_turn
from tests.hermes_cli.test_cli_footer_split import _Tty, _render_once
from tests.hermes_cli import test_gateway_agent
from tests.hermes_cli.test_gateway_agent import SID, frame
from tools import terminal_tool

make_agent = test_gateway_agent.make_agent


def request():
    return frame("approval.request", {"prompt_id": "p", "execution_generation": 6,
                                      "command": "VISIBLE PROMPT", "choices": ["once", "deny"]},
                 admission="another-viewer", generation=6)


@pytest.mark.parametrize("arrival", ["active", "before_submit", "idle", "attach", "attach_submit"])
def test_render_shared_approval_once(make_agent, monkeypatch, arrival):
    monkeypatch.setenv("HERMES_DEFER_AGENT_STARTUP", "1")
    cli = HermesCLI(model="fixture", provider="openai-compat", api_key="fixture",
                    base_url="http://127.0.0.1:1/v1")
    cli._tui_init_run_state()
    cli.session_id = SID
    cli._agent_running = arrival != "idle"
    cli._ring_bell = Mock()
    cli._persist_prompt_summary = Mock()
    kb = KeyBindings()
    layout, style = cli._tui_build_layout(kb)
    rendered = []

    def paint():
        if cli._approval_state is not None:
            tty = _Tty()
            _render_once(layout, kb, style, tty, rows=40, columns=120)
            rendered.append(tty.text)
            cli._approval_state["response_queue"].put("deny")

    cli._paint_now = paint
    incoming = [request(), request()]  # replay before the settlement event arrives
    complete = frame("message.complete", {"outcome": "completed"})
    agent, client = make_agent(incoming + [complete] if arrival == "active" else [complete])
    original_rpc = client.rpc

    async def rpc(method, **params):
        result = await original_rpc(method, **params)
        return {"status": "resolved"} if method == "approval.respond" else result

    client.rpc = rpc
    if arrival in ("attach", "attach_submit"):
        state = agent.connection.state(SID)
        state.adopt_snapshot({"session_id": SID, "prompts": [dict(request()["params"]["payload"], kind="approval")]})
    elif arrival != "active":
        for event in incoming:
            agent.connection.loop.call_soon_threadsafe(client.events.put_nowait, event)
        events = agent.connection.events
        with events.not_empty:
            assert events.not_empty.wait_for(lambda: len(events.queue) >= len(incoming), timeout=5)
    if arrival in ("idle", "attach"):
        cli.agent = None  # before the first local turn there is no agent thread or TLS callback
        queue_admitted_turn(cli, SimpleNamespace(connection=agent.connection))
    else:
        monkeypatch.setattr(terminal_tool, "_get_approval_callback", lambda: cli._approval_callback)
        agent.run_conversation("queued")
    assert len(rendered) == 1 and "VISIBLE PROMPT" in rendered[0]
    assert cli._approval_state is None
    assert [p for m, p in client.calls if m == "approval.respond"] == [
        {"session_id": SID, "execution_generation": 6, "prompt_id": "p", "choice": "deny"}]


@pytest.mark.parametrize("sid,generation,expected", [(SID, 6, 0), (SID, 5, 1), ("other", 6, 1)])
def test_early_settlement_only_suppresses_the_matching_request(make_agent, monkeypatch, sid, generation, expected):
    callback = Mock(return_value="always")  # not offered: must fail closed
    monkeypatch.setattr(terminal_tool, "_get_approval_callback", lambda: callback)
    foreign = request()
    foreign["params"]["session_id"] = "other"
    agent, client = make_agent([foreign, request(), frame("message.complete", {"outcome": "completed"})])
    agent.connection.state(sid).apply_event("approval.settled", {"prompt_id": "p", "execution_generation": generation})
    agent.run_conversation("queued")
    assert callback.call_count == expected
    assert [p["choice"] for m, p in client.calls if m == "approval.respond"] == ["deny"] * expected


def test_idle_resume_uses_only_current_unsettled_session_approvals(make_agent):
    agent, client = make_agent([])
    state = agent.connection.state(SID)
    prompt = dict(request()["params"]["payload"], kind="approval")
    state.adopt_snapshot({"prompts": [dict(prompt, prompt_id="replaced")]})
    state.adopt_snapshot({"session_id": SID, "prompts": [prompt, dict(prompt, session_id="foreign", prompt_id="x"),
                                                       dict(prompt, kind="clarify", prompt_id="c")]})
    state.apply_event("approval.settled", prompt)
    cli = SimpleNamespace(session_id=SID, _approval_callback=Mock(return_value="deny"))
    queue_admitted_turn(cli, SimpleNamespace(connection=agent.connection))
    cli._approval_callback.assert_not_called()
    assert not [m for m, _ in client.calls if m.endswith(".respond")]


def test_failed_response_does_not_hide_a_replayed_prompt(make_agent, monkeypatch):
    from hermes_cli.gateway_client import GatewayClientError

    callback = Mock(return_value="deny")
    monkeypatch.setattr(terminal_tool, "_get_approval_callback", lambda: callback)
    agent, client = make_agent([request(), request(), frame("message.complete", {"outcome": "completed"})])
    original_rpc = client.rpc

    async def rpc(method, **params):
        if method == "approval.respond" and callback.call_count == 1:
            raise GatewayClientError("not sent")
        return await original_rpc(method, **params)

    client.rpc = rpc
    agent.run_conversation("queued")
    assert callback.call_count == 2
    assert [p["choice"] for m, p in client.calls if m == "approval.respond"] == ["deny"]
