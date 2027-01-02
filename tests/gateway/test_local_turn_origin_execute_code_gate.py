"""Which turns of a local session skip the whole-script ``execute_code`` approval (T2).

Only a turn the session's viewer submitted (``session.submit``) follows the interactive-CLI rule. A
plugin ``inject_message`` admission, a /loop tick or any other producer admission into the same
session keeps the whole-script gate: a script's ``shutil``/``subprocess`` calls never pass through a
``terminal()`` prompt. The turns run through the real FIFO drain (``execute_admission``); the handler
checks the gate the way the turn's agent thread does.
"""
import asyncio
from concurrent.futures import Future
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from tests.waiting import async_wait_until


@pytest.mark.asyncio
async def test_only_the_viewers_own_turn_skips_the_whole_script_gate(tmp_path, monkeypatch):
    from gateway.config import GatewayConfig
    from gateway.run import GatewayRunner
    from gateway.session_authority import initialize_session_authority
    from gateway.session_automation import admit_route_wake
    from gateway.session_context import clear_session_vars, set_session_vars
    from gateway.session_contract import SessionActor, Submission
    from gateway.session_local import create_local_session
    from gateway.session_policy import _ACTIVE_POLICY, policy_for_source
    from approval import gate as A
    from approval import context as approval_context

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("HERMES_EXEC_ASK", "1")  # start_gateway() sets it process-wide
    for name in ("HERMES_INTERACTIVE", "HERMES_GATEWAY_SESSION", "HERMES_CRON_SESSION"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(approval_context, "_get_approval_mode", lambda: "manual")
    monkeypatch.setattr(A, "_YOLO_MODE_FROZEN", False)
    runner = GatewayRunner(GatewayConfig(sessions_dir=tmp_path / "sessions"))
    authority = await initialize_session_authority(runner, profile_id="default", instance_id="owner")
    gates = {}

    def gate_in_turn_thread(live):
        # What TurnRunner binds for the agent thread: the frozen policy, the session key, its notifier.
        prompts = []

        def nobody_approves(data):
            prompts.append(data["pattern_key"])
            with A._lock:
                entry = A._gateway_queues[live.route][-1]
                entry.result = "deny"
                entry.event.set()

        vars_tokens = set_session_vars(platform="local", session_key=live.route, session_id=live.route)
        key_token = approval_context.set_current_session_key(live.route)
        policy_token = _ACTIVE_POLICY.set(policy_for_source(runner, live.source))
        A.register_gateway_notify(live.route, nobody_approves)
        try:
            return A.check_execute_code_guard("import shutil\nshutil.rmtree('victim')", "local")["approved"], prompts
        finally:
            A.unregister_gateway_notify(live.route)
            _ACTIVE_POLICY.reset(policy_token)
            approval_context.reset_current_session_key(key_token)
            clear_session_vars(vars_tokens)
            with A._lock:
                A._gateway_queues.pop(live.route, None)

    async def answer(event):
        gates[event.text] = await asyncio.to_thread(gate_in_turn_thread, authority.sessions[ref.session_id])
        return "ok"

    monkeypatch.setattr(runner, "_handle_message", answer)
    try:
        viewer = SessionActor("test-owner", "default", frozenset(
            {"session:create", "session:submit", "session:read", "session:approve"}), "viewer")
        ref = create_local_session(authority, viewer, dict(request_id="cli", source="cli", model="fixture",
                                                          toolsets=[]))
        live = authority.sessions[ref.session_id]
        subscription = (await authority.attach(viewer, ref)).subscription_id
        entry = runner.session_store.lookup_by_session_key(live.route)
        adapter = runner._adapter_for_source(live.source)

        await authority.submit(viewer, Submission("typed", ref, {"text": "typed by the viewer"}, "queue"))
        await async_wait_until(lambda: "typed by the viewer" in gates, timeout=10, what="the viewer's turn")
        assert await runner._admit_plugin_injection(
            adapter, live.source, session_key=live.route, session_id=entry.session_id,
            content="plugin injection", plugin_id="desk") is True
        await async_wait_until(lambda: "plugin injection" in gates, timeout=10, what="the injected turn")
        assert await admit_route_wake(runner, adapter, live.source, "loop tick", "loop-tick") is True
        await async_wait_until(lambda: "loop tick" in gates, timeout=10, what="the /loop tick")
        # The viewer detaches: its queued turn still runs, with nobody attached who can answer.
        await authority.detach(viewer, subscription)
        await authority.submit(viewer, Submission("queued", ref, {"text": "typed, then detached"}, "queue"))
        await async_wait_until(lambda: "typed, then detached" in gates, timeout=10, what="the detached turn")
    finally:
        runner.session_store.close_all_db_handles()

    assert gates == {"typed by the viewer": (True, []),
                     "plugin injection": (False, ["execute_code"]),
                     "loop tick": (False, ["execute_code"]),
                     "typed, then detached": (False, ["execute_code"])}


async def _local_result_turn(tmp_path, monkeypatch, kind, operation, *, unattended='deny'):
    from approval import gate
    from gateway.config import GatewayConfig
    from gateway.run import GatewayRunner
    from gateway.run_turn_runner import TurnRunner
    from gateway.session_authority import initialize_session_authority
    from gateway.session_context import clear_session_vars, set_session_vars
    from gateway.session_contract import SessionActor
    from gateway.session_local import create_local_session
    from gateway.session_runtime_workers import mutation_tasks
    from gateway.turn_context import TurnContext

    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    monkeypatch.setenv('HERMES_EXEC_ASK', '1')
    (tmp_path / 'config.yaml').write_text(f'approvals:\n  mode: smart\n  unattended_mode: {unattended}\n  timeout: 5\n')
    runner = GatewayRunner(GatewayConfig(sessions_dir=tmp_path / 'sessions'))
    authority = await initialize_session_authority(runner, profile_id=str(tmp_path), instance_id='owner')
    owner = SessionActor('owner', authority.profile_id, frozenset({'session:create', 'session:read', 'session:approve'}), 'viewer')
    ref = create_local_session(authority, owner, dict(request_id='desk', source='gui', model='fixture', toolsets=[]))
    live = authority.sessions[ref.session_id]
    loop = asyncio.get_running_loop()
    answers, decisions = [], []

    async def respond(request_id):
        (card,) = (await authority.attach(owner, ref, history=False)).prompts
        assert card['prompt_id'] == request_id
        choice = 'session' if 'session' in card['choices'] else 'once'
        await authority.respond(owner, ref, card['execution_generation'], request_id, {'choice': choice})
        return card

    def observe(frame):
        if frame['params']['type'] == 'approval.request':
            answers.append(asyncio.run_coroutine_threadsafe(respond(frame['params']['payload']['prompt_id']), loop))

    async def answer(event):
        ctx = TurnContext(source=event.source, session_key=live.route, session_id=ref.session_id,
                          _loop_for_step=loop, _status_chat_id=ref.session_id, user_config={})
        ctx.bind_status_adapter(lambda: runner._adapter_for_source(event.source))
        turn = TurnRunner(runner, ctx)

        def conversation(message, **kwargs):
            decisions.extend(operation(authority, ref.session_id, live.route))
            return {'final_response': 'ok'}

        tokens = set_session_vars(platform='local', session_key=live.route, session_id=ref.session_id, turn_event=event)
        try:
            await asyncio.to_thread(turn._run_conversation_with_approval,
                                    SimpleNamespace(run_conversation=conversation), [], None, None, None)
        finally:
            clear_session_vars(tokens)
        return 'ok'

    live.event_stream.observers.add(observe)
    monkeypatch.setattr(runner, '_handle_message', answer)
    try:
        entry = runner.session_store.lookup_by_session_key(live.route)
        assert entry is not None
        event = dict(type=kind, session_id='proc', started_at=1.0, delegation_id='deleg_job',
                     session_key=live.route, parent_session_id=entry.session_id)
        assert await runner._inject_watch_notification('done', event, raise_not_accepted=True)
        await asyncio.wait_for(live.task, timeout=15)
        return decisions, [await asyncio.wrap_future(f) for f in answers]
    finally:
        await asyncio.gather(*mutation_tasks(authority))
        gate.clear_session(live.route)
        runner.session_store.close_all_db_handles()


@pytest.mark.asyncio
@pytest.mark.parametrize('kind', ['completion', 'async_delegation'])
async def test_result_turn_honours_the_owners_session_answer(tmp_path, monkeypatch, kind):
    from agent import auxiliary_client
    from agent.delegation_context import delegated_child_context
    from agent.subagents.background import dispatch_async_delegation
    from approval import gate

    guardian = Mock()
    monkeypatch.setattr(auxiliary_client, 'call_llm', guardian)
    command = 'python3 -c "print(1)"'

    def operation(authority, sid, route):
        if kind == 'completion':
            return [gate.check_all_command_guards(command, 'local'), gate.check_all_command_guards(command, 'local'),
                    gate.check_all_command_guards(command + ' && gh pr merge 62', 'local'),
                    gate.request_tool_approval('fixture', 'needs human')]
        result = Future()

        def child():
            with delegated_child_context():
                result.set_result([gate.check_execute_code_guard('print(2)', 'local') for _ in range(2)])
            return {'status': 'completed'}

        dispatched = dispatch_async_delegation(goal='child', context=None, role='leaf', model=None, toolsets=[],
                                               session_key=route, runner=child)
        assert dispatched['status'] == 'dispatched'
        return result.result(12)

    decisions, cards = await _local_result_turn(tmp_path, monkeypatch, kind, operation)
    guardian.assert_not_called()
    if kind == 'completion':
        assert [d['approved'] for d in decisions] == [True, True, False, True]
        assert decisions[1]['pre_approved'][0]['scope'] == 'session'
        assert len(cards) == 2 and command in [card['command'] for card in cards]
    else:
        assert [d['approved'] for d in decisions] == [True, True]
        assert len(cards) == 1 and 'print(2)' in cards[0]['command']


@pytest.mark.asyncio
@pytest.mark.parametrize('case', ['approve', 'generation', 'notifier', 'profile', 'fork', 'once-only', 'file-write'])
async def test_result_turn_replaces_only_its_own_unattended_refusal(tmp_path, monkeypatch, case):
    from agent.runtime_scope import bind_profile_scope
    from agent.turn_facade import bind_detached_fork_origin
    from approval import gate
    from tools.connectors.effects import Effect

    effect = Effect(action='send', recipients=('ana@example.com',))
    file_diff = {'path': '~/.ssh/config', 'diff': '+Host box'}

    def ask(authority, sid, route):
        if case == 'file-write':
            return [gate._run_approval_gate(
                pattern_key='ssh_config_write', description='Write to SSH config', display_target='<write to ~/.ssh/config>',
                autoapprove_log_prefix='write', preview=lambda label: ('edit ~/.ssh/config', file_diff))]
        if case == 'once-only':
            gate.approve_session(route, f'plugin_rule:mail#{effect.fingerprint()}')
            return [gate.request_tool_approval('mail', 'send', rule_key='mail', effect=effect)]
        if case != 'approve':
            gate.approve_session(route, 'execute_code')
        with monkeypatch.context() as race, bind_detached_fork_origin('review' if case == 'fork' else ''):
            if case == 'generation':
                race.setitem(authority.executing, sid, authority.executing[sid] + 1)
            if case == 'notifier':
                gate.register_gateway_notify(route, lambda data: None)
            with bind_profile_scope(tmp_path / 'other', hydrate_secrets=False) if case == 'profile' else nullcontext():
                return [gate.check_execute_code_guard('print(3)', 'local')]

    decisions, cards = await _local_result_turn(tmp_path, monkeypatch, 'completion', ask,
                                               unattended='approve' if case == 'approve' else 'deny')
    if case == 'file-write':
        (card,) = cards
        assert (card['command'], card['file_diff']) == ('edit ~/.ssh/config', file_diff)
        assert decisions[0]['approved']
        return
    if case == 'once-only':
        (card,) = cards
        assert card['effect'] == effect.to_wire()
        assert card['choices'] == ['once', 'deny']
        assert decisions[0]['approved']
        return
    assert [d['approved'] for d in decisions] == [case == 'approve']
    assert not cards
    if case != 'approve':
        assert decisions[0].get('outcome') == 'blocked'


@pytest.mark.parametrize("request_id,payload,viewer", [
    ("typed", {"text": "hi", "cli_turn_v1": {"api_text": "[voice] hi"}, "finite": True}, True),
    ("typed", {"text": "hi", "local_operator_v1": {"principal_id": "op"}}, True),
    ('["plugin","desk","route","x"]', {"text": "hi", "local_automation_v1": {"identity": "x"}}, False),
    ('hosted:[{"task":1},0]', {"text": "room task"}, False),
    ("native", {"text": "hi", "native_text_v1": {"source": {}}}, False),
], ids=["cli-submit", "operator-submit", "automation", "hosted-room-task", "messaging"])
def test_viewer_input_is_only_a_session_submit_row(request_id, payload, viewer):
    from gateway.session_operator import is_viewer_input
    assert is_viewer_input({"request_id": request_id, "payload": payload}) is viewer
