"""The authority answers the Desktop's approval replay reads for its own sessions.

The Desktop replays ``approval.pending`` on every ``session.info`` of the routed session and acks
each card with ``approval.received``. Unanswered by the authority, both fell through to the legacy
sidecar, which holds no authority session and answered ``4001 session not found``; the renderer
reads that as a reaped runtime and re-resumes the chat mid-turn, racing a stored-page read against
the live reply (core e2e behind-window-send: the reply painted twice in the sending window).
"""
from types import SimpleNamespace

import pytest

from gateway.session_authority import LiveSession, SessionAuthority
from gateway.session_controls import AuthorityConnection
from tests.fixtures.storage_seed import seed_session
from tests.waiting import async_wait_until
from tests.gateway.fixtures.storage_handles import close_storage_handles, storage_handle


@pytest.mark.asyncio
async def test_approval_replay_reads_are_served_from_the_owner_projection(tmp_path):
    with storage_handle(tmp_path) as db:
        seed_session(db, 's', 'test')
        epoch = db.runtime.begin_epoch(instance_id='current')
        authority = SessionAuthority(SimpleNamespace(_draining=False), profile_id='owned',
                                     instance_id='current', persistence=db, epoch=epoch)
        live = authority.sessions['s'] = LiveSession(None, 'route')
        live.controls.pending['p1'] = ('route', {
            'kind': 'approval', 'prompt_id': 'p1', 'execution_generation': 1,
            'command': 'rm -rf build', 'description': 'recursive delete', 'choices': ['once', 'deny', 'always']})
        live.controls.pending['c1'] = (object(), {'kind': 'clarify', 'prompt_id': 'c1', 'execution_generation': 1,
                                                  'question': 'which?', 'choices': [], 'multi_select': False})
        viewer = AuthorityConnection(authority, object(), {'user_id': 'owner'})
        try:
            pending = await viewer.dispatch({'id': 1, 'method': 'approval.pending', 'params': {'session_id': 's'}})
            assert pending.get('result') == {'approvals': [{
                'request_id': 'p1', 'command': 'rm -rf build', 'description': 'recursive delete',
                'choices': ['once', 'deny', 'always'], 'allow_permanent': True}]}, pending
            received = await viewer.dispatch({'id': 2, 'method': 'approval.received',
                                              'params': {'session_id': 's', 'request_id': 'p1'}})
            assert received.get('result') == {'acknowledged': False}, received
        finally:
            await viewer.close()


@pytest.mark.asyncio
async def test_approval_replay_keeps_a_schedule_cards_kind(tmp_path):
    """A reconnect, or answering the card queued ahead of it, replays ``approval.pending`` and the Desktop
    redraws each card from it: a schedule card registered by the gate must come back as a schedule card."""
    with storage_handle(tmp_path) as db:
        seed_session(db, 's', 'test')
        epoch = db.runtime.begin_epoch(instance_id='current')
        authority = SessionAuthority(SimpleNamespace(_draining=False), profile_id='owned',
                                     instance_id='current', persistence=db, epoch=epoch)
        live = authority.sessions['s'] = LiveSession(None, 'route')
        live.controls.register('s', 'route', 1, {'request_id': 'job', 'kind': 'schedule',
                                                 'command': '<cronjob_manage> (schedule a new job)',
                                                 'description': 'Schedule "water" (every 2h): drink water'})
        live.controls.register('s', 'route', 1, {'request_id': 'cmd', 'command': 'rm -rf build',
                                                 'description': 'recursive delete'})
        viewer = AuthorityConnection(authority, object(), {'user_id': 'owner'})
        try:
            pending = await viewer.dispatch({'id': 1, 'method': 'approval.pending', 'params': {'session_id': 's'}})
            kinds = {row['request_id']: row.get('kind') for row in pending['result']['approvals']}
            assert kinds == {'job': 'schedule', 'cmd': None}, pending
        finally:
            await viewer.close()


@pytest.mark.asyncio
async def test_a_batched_schedule_card_answered_canonically_saves_only_the_kept_job(tmp_path, monkeypatch):
    """The Desktop answers through ``approval.respond``: the card must carry ``jobs`` and the answer's
    ``include`` must reach the gate, or Allow on a batched card would save every job it lists."""
    import asyncio
    import contextvars
    import json
    import threading
    from cron import jobs as cron_jobs
    from approval import context as approval_context, gate
    from tools.cronjob_turn_proposals import turn_job_proposals
    from tools.registry import registry
    import model_tools  # registers cronjob_manage

    for name in ("HERMES_INTERACTIVE", "HERMES_EXEC_ASK", "HERMES_CRON_SESSION", "HERMES_YOLO_MODE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HERMES_GATEWAY_SESSION", "1")
    monkeypatch.setenv("HERMES_SESSION_PLATFORM", "desktop")
    first = {"action": "create", "name": "Check-in", "schedule": "in 3h", "prompt": "Remind the user to check in."}
    second = {"action": "create", "name": "Pack", "schedule": "in 5h", "prompt": "Remind the user to pack."}
    with storage_handle(tmp_path) as db, cron_jobs.use_cron_store(tmp_path / "cron"):
        seed_session(db, 's', 'test')
        epoch = db.runtime.begin_epoch(instance_id='current')
        authority = SessionAuthority(SimpleNamespace(_draining=False), profile_id='owned',
                                     instance_id='current', persistence=db, epoch=epoch)
        live = authority.sessions['s'] = LiveSession(None, 'route')
        authority.executing['s'] = 1  # the turn that raised the card is running generation 1
        gate.register_gateway_notify('route', lambda data: live.controls.register('s', 'route', 1, data))
        results = []

        def turn():
            token = approval_context.set_current_session_key('route')
            try:
                with turn_job_proposals(SimpleNamespace(session_id='s')) as job_turn:  # one card at the turn's end
                    results.extend(json.loads(registry.dispatch("cronjob_manage", args)) for args in (first, second))
                    job_turn.result = {"completed": True}
            finally:
                approval_context.reset_current_session_key(token)

        worker = threading.Thread(target=contextvars.copy_context().run, args=(turn,), daemon=True)
        worker.start()
        viewer = AuthorityConnection(authority, object(), {'user_id': 'owner'})
        live.subscribers['viewer'] = viewer.actor
        try:
            prompts = await async_wait_until(lambda: live.controls.snapshot('s', 1),
                                             what='the batched schedule card registered on the session')
            prompt = prompts[0]
            assert [job['name'] for job in prompt['jobs']] == ['Check-in', 'Pack'], prompt
            replay = await viewer.dispatch({'id': 1, 'method': 'approval.pending', 'params': {'session_id': 's'}})
            assert replay['result']['approvals'][0]['jobs'] == prompt['jobs'], replay
            # An allow that names no jobs is refused, not read as "every job": the card stays open.
            bare = await viewer.dispatch({'id': 3, 'method': 'approval.respond', 'params': {
                'session_id': 's', 'execution_generation': 1, 'prompt_id': prompt['prompt_id'], 'choice': 'once'}})
            assert 'error' in bare and live.controls.snapshot('s', 1), bare
            answer = await viewer.dispatch({'id': 2, 'method': 'approval.respond', 'params': {
                'session_id': 's', 'execution_generation': 1, 'prompt_id': prompt['prompt_id'],
                'choice': 'once', 'include': [2]}})
            assert answer.get('result', {}).get('status') == 'resolved', answer
            await asyncio.to_thread(worker.join, 10)
        finally:
            gate.unregister_gateway_notify('route')
            await viewer.close()
        assert [r.get('proposed', False) for r in results] == [True, True], results
        assert [job['name'] for job in cron_jobs.load_jobs()] == ['Pack']


@pytest.mark.asyncio
async def test_only_a_card_yolo_waives_tells_the_client_so(tmp_path, monkeypatch):
    """The Desktop's "approve everything (YOLO)" answers every waiting card marked ``allow_yolo``. The mark must
    survive the gate, a managed worker's frame, the live event and the replay, and must never sit on an
    ``approvals.tools: ask`` card, which the gate asks about even under YOLO."""
    import contextvars
    import threading
    from agent.managed_worker import APPROVAL_FRAME_FIELDS
    from approval import context as approval_context, gate, tool_policy

    for name in ("HERMES_INTERACTIVE", "HERMES_EXEC_ASK", "HERMES_CRON_SESSION", "HERMES_YOLO_MODE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HERMES_GATEWAY_SESSION", "1")
    monkeypatch.setenv("HERMES_SESSION_PLATFORM", "desktop")
    monkeypatch.setattr(approval_context, "_get_approval_mode", lambda: "manual")
    asks = [
        lambda: gate.check_all_command_guards("rm -rf ./build", "local"),
        lambda: tool_policy._ask("terminal", {"command": "ls"}, None, "terminal: ask"),
    ]
    with storage_handle(tmp_path) as db:
        seed_session(db, 's', 'test')
        epoch = db.runtime.begin_epoch(instance_id='current')
        authority = SessionAuthority(SimpleNamespace(_draining=False), profile_id='owned',
                                     instance_id='current', persistence=db, epoch=epoch)
        live = authority.sessions['s'] = LiveSession(None, 'route')
        gate.register_gateway_notify('route', lambda data: live.controls.register(
            's', 'route', 1, {k: v for k, v in data.items() if k in APPROVAL_FRAME_FIELDS}))

        def turn(ask):
            token = approval_context.set_current_session_key('route')
            try:
                ask()
            finally:
                approval_context.reset_current_session_key(token)

        workers = [threading.Thread(target=contextvars.copy_context().run, args=(turn, ask), daemon=True) for ask in asks]
        viewer = AuthorityConnection(authority, object(), {'user_id': 'owner'})
        try:
            for worker in workers:
                worker.start()
            cards = await async_wait_until(lambda: (found := live.controls.snapshot('s', 1)) and len(found) == 2 and found,
                                           what='both cards registered on the session')
            replay = await viewer.dispatch({'id': 1, 'method': 'approval.pending', 'params': {'session_id': 's'}})
            for rows in (cards, replay['result']['approvals']):
                assert {row['command'].split()[0]: row.get('allow_yolo') for row in rows} == {
                    'rm': True, 'terminal': None}, rows
        finally:
            gate.unregister_gateway_notify('route')
            await viewer.close()
            for worker in workers:
                worker.join(10)
