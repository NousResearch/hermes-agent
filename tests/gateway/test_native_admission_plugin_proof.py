"""Native admission proof follows the owning FIFO and profile."""
import asyncio
from contextvars import copy_context
import json
from types import SimpleNamespace

import pytest

from tests.gateway.fixtures.storage_handles import close_storage_handles


@pytest.mark.asyncio
async def test_native_admission_reauthorizes_and_revokes_plugin_proof(tmp_path, monkeypatch):
    profile = tmp_path
    monkeypatch.setenv("HERMES_HOME", str(profile))
    from gateway import session_envelope, session_native_proof
    from gateway.config import Platform
    from gateway.session_ingress import _admission_scope
    from hermes_cli import plugins
    from hermes_cli.plugins_context import PluginContext
    from persistence.core.errors import AuthorityRefusal
    from pytest import MonkeyPatch
    from tests.gateway.test_session_authority_cancel_settlement import _authority, REF

    hook = 'native_admission_ready'
    assert hook in plugins.VALID_HOOKS
    with MonkeyPatch.context() as change:
        db, authority = _authority(profile, change, platform=Platform.DISCORD)
        manager = plugins.get_plugin_manager()
        change.setattr(plugins, '_delivery_manager', lambda: manager)
        ctx = PluginContext(SimpleNamespace(name='fixture'), manager)
        foreign = PluginContext(SimpleNamespace(name='foreign'), plugins.PluginManager(str(profile / 'foreign')))
        source = {'platform': 'discord', 'user_id': 'sender'}
        event = SimpleNamespace(internal=False, source=SimpleNamespace(platform=Platform.DISCORD))
        payload = {'text': 'durable text', 'native_text_v1': {'source': source, 'route': 'route', 'event': {
            'message_id': 'durable-id', 'reply_to_message_id': 'quote', 'reply_to_author_id': 'bot',
            'reply_to_text': 'quoted', 'reply_to_is_own_message': True,
        }}}
        route_checks, snapshots, released = [], [], []
        state = {'status': 'busy'}

        async def check_route(_runner, queued, target, _source, _adapter):
            route_checks.append((queued, target))
            if state['status'] == 'revoke' and len(route_checks) == 2:
                raise AuthorityRefusal('permission_denied')

        async def readiness(*, session_id):
            assert session_id == REF.session_id
            assert ctx.native_input() is None
            current = ctx.native_input(phase='readiness')['proof']
            assert (current['message_id'], current['session_id']) == ('durable-id', REF.session_id)
            assert json.loads(current['source_json']) == source
            assert ctx.native_readiness_release(lambda: released.append(current['admission_id']))
            snapshots.append(copy_context())
            if state['status'] == 'cancel':
                entered.set()
                await asyncio.Event().wait()
            return {'status': 'busy' if state['status'] == 'busy' else 'ready'}

        change.setattr(session_envelope, 'check_native_route', check_route)
        manager._hooks[hook] = [readiness]
        live = authority.sessions[REF.session_id]
        entered = asyncio.Event()
        with db:
            admission, created = authority.persistence.admissions.admit(
                epoch=authority.epoch, principal_id='messaging:sender', session_id=REF.session_id,
                request_id='native:fixture', payload=payload, gate=None)
            assert created
            admission_id = admission.admission_id

            result, _ = await authority._claim_next(REF, live)
            assert result == 'native_busy' and len(route_checks) == 1
            assert released == [admission_id]

            state['status'] = 'cancel'
            task = asyncio.create_task(authority._claim_next(REF, live))
            await asyncio.wait_for(entered.wait(), 5)
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
            assert released == [admission_id] * 2

            state['status'] = 'revoke'
            route_checks.clear()
            try:
                await authority._claim_next(REF, live)
            except AuthorityRefusal:
                pass
            else:
                raise AssertionError('Route changed while awaiting readiness')
            assert len(route_checks) == 2 and released == [admission_id] * 3
            assert authority.persistence.admissions.get(admission_id=admission_id).status == 'queued'
            assert all(snapshot.run(ctx.native_input, phase='readiness') is None for snapshot in snapshots)

            state['status'] = 'ready'
            claimed, _ = await authority._claim_next(REF, live)
            assert claimed['admission_id'] == admission_id and len(released) == 3
            captured = {}
            async with _admission_scope(authority, REF, None, claimed, event, captured):
                receipt = ctx.native_input()['proof']
                assert receipt['admission_id'] == admission_id and receipt['text'] == 'durable text'
                assert receipt['own_reply_target'] == ('bot', 'quote')
                assert ctx.native_input(phase='readiness') is None
                try:
                    foreign.native_input()
                except PermissionError:
                    pass
                else:
                    raise AssertionError('Another profile read the current proof')
                saved = copy_context()
            session_native_proof.release_native_readiness(claimed.pop('_native_readiness_releases'))
            assert released == [admission_id] * 4 and saved.run(ctx.native_input) is None
            untrusted = dict(claimed, payload={'text': 'viewer supplied', 'metadata': payload['native_text_v1']})
            async with _admission_scope(authority, REF, None, untrusted, event, {}):
                assert ctx.native_input() is None
