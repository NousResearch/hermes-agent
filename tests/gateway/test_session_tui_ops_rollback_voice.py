"""Rollback, voice mode, and CLI-only slash refusals on the shared TUI owner."""
import asyncio

import pytest

from tests.gateway.fixtures.local_recovery_probe import rpc, websocket
from tests.gateway.fixtures.storage_handles import close_storage_handles, storage_handle
from tests.gateway.test_session_busy_controls import owner, settled
from tests.gateway.test_session_tui_ops import _agent_write, _checkpoint, _git_rpc


@pytest.mark.platforms("linux")
def test_rollback_lists_diffs_and_restores_the_session_cwd_and_rewinds_the_last_turn(tmp_path):
    with owner(tmp_path) as (home, peer, desc):
        work = tmp_path / 'work'
        work.mkdir()
        (work / 'a.txt').write_text('original\n')
        (work / 'b.txt').write_text('original b\n')

        async def probe():
            async with websocket(home, desc) as ws:
                plain = (await rpc(ws, 'session.create', request_id='plain', source='tui', toolsets=[],
                                   cwd=str(work)))['result']['session_id']
                assert (await _git_rpc(ws, 'rollback.list', session_id=plain))['result'] == {'enabled': False, 'checkpoints': []}
                sid = (await rpc(ws, 'session.create', request_id='rollback', source='tui', toolsets=[],
                                 cwd=str(work), checkpoints=True))['result']['session_id']
                await rpc(ws, 'prompt.submit', session_id=sid, input_id='first', text='FIRST')
                await settled(home)
                await rpc(ws, 'prompt.submit', session_id=sid, input_id='second', text='SECOND')
                await settled(home)
                await asyncio.to_thread(_checkpoint, home, work, 'before write_file')
                (work / 'a.txt').write_text('edited\n')
                (work / 'b.txt').write_text('edited b\n')
                listed = await _git_rpc(ws, 'rollback.list', session_id=sid)
                assert listed.get('result', {}).get('enabled') is True, listed
                [row] = listed['result']['checkpoints']
                assert row['message'] == 'before write_file' and row['hash'], row
                diff = (await _git_rpc(ws, 'rollback.diff', session_id=sid, hash='1'))['result']
                assert 'a.txt' in diff['stat'] and 'edited' in diff['diff'], diff
                one = (await _git_rpc(ws, 'rollback.restore', session_id=sid, hash=row['hash'], file_path='a.txt'))['result']
                assert one['success'] is True and 'history_removed' not in one, one
                assert (work / 'a.txt').read_text() == 'original\n' and (work / 'b.txt').read_text() == 'edited b\n'
                # A whole-tree restore rewinds the transcript too: refused while a turn runs (main's busy check).
                peer.blocked.clear()
                peer.release.clear()
                await rpc(ws, 'prompt.submit', session_id=sid, input_id='block', text='BLOCK_REDIRECT')
                assert await asyncio.to_thread(peer.blocked.wait, 25)
                busy = await _git_rpc(ws, 'rollback.restore', session_id=sid, hash=row['hash'])
                assert busy['error']['message'] == 'session_busy', busy
                assert (work / 'b.txt').read_text() == 'edited b\n'
                peer.release.set()
                await settled(home)
                before = (await rpc(ws, 'session.resume', session_id=sid))['result']['messages']
                # The file restore took a pre-rollback snapshot, now checkpoint 1: restore the original by hash.
                full = await _git_rpc(ws, 'rollback.restore', session_id=sid, hash=row['hash'])
                assert 'result' in full, full
                full = full['result']
                assert full['success'] is True and full['history_removed'] == 2, full
                assert (work / 'b.txt').read_text() == 'original b\n'
                after = (await rpc(ws, 'session.resume', session_id=sid))['result']['messages']
                assert [m['content'] for m in after] == [m['content'] for m in before[:-2]], (before, after)
                assert after[-1]['content'] == 'CONTROL_ACK' and after[-2]['content'] == 'SECOND', after
                for method, params, reason in [
                    ('rollback.diff', {'session_id': sid}, 'invalid_params'),
                    ('rollback.restore', {'session_id': sid, 'hash': ''}, 'invalid_params'),
                    ('rollback.diff', {'session_id': sid, 'hash': '9'}, 'invalid_checkpoint'),
                    ('rollback.list', {'session_id': sid, 'profile': 'foreign'}, 'profile_mismatch'),
                ]:
                    assert (await rpc(ws, method, **params))['error']['message'] == reason
                bad = (await _git_rpc(ws, 'rollback.restore', session_id=sid, hash='9'))['result']
                assert bad['success'] is False and 'Invalid checkpoint number' in bad['error'], bad
        asyncio.run(probe())


@pytest.mark.platforms("linux")
def test_rollback_restore_keeps_hand_edits_unless_all(tmp_path):
    """The RPC's whole-tree restore is main's safe one (the help text's "restores keep your
    hand-edits"); ``all`` is ``/rollback <N> --all``."""
    with owner(tmp_path) as (home, _peer, desc):
        work = tmp_path / 'work'
        work.mkdir()
        (work / 'agent.txt').write_text('original\n')
        (work / 'mine.txt').write_text('original mine\n')

        async def probe():
            async with websocket(home, desc) as ws:
                sid = (await rpc(ws, 'session.create', request_id='safe', source='tui', toolsets=[],
                                 cwd=str(work), checkpoints=True))['result']['session_id']
                await asyncio.to_thread(_checkpoint, home, work, 'before write_file')
                [row] = (await _git_rpc(ws, 'rollback.list', session_id=sid))['result']['checkpoints']
                await asyncio.to_thread(_agent_write, home, work / 'agent.txt', 'agent\n')
                (work / 'mine.txt').write_text('hand edit\n')
                assert (await rpc(ws, 'rollback.restore', session_id=sid, hash=row['hash'],
                                  all='maybe'))['error']['message'] == 'invalid_params'
                safe = (await _git_rpc(ws, 'rollback.restore', session_id=sid, hash=row['hash']))['result']
                assert safe['success'] is True and safe['skipped_user_edits'] == ['mine.txt'], safe
                assert (work / 'agent.txt').read_text() == 'original\n'
                assert (work / 'mine.txt').read_text() == 'hand edit\n'
                forced = (await _git_rpc(ws, 'rollback.restore', session_id=sid, hash=row['hash'], all=True))['result']
                assert forced['success'] is True and not forced.get('skipped_user_edits'), forced
                assert (work / 'mine.txt').read_text() == 'original mine\n'
        asyncio.run(probe())


@pytest.mark.platforms("linux")
def test_rollback_restore_reads_a_null_all_as_omitted(tmp_path):
    """The published contract declares ``all`` nullable (``RollbackRestoreParams``): a client sending
    its declared default gets the safe restore, like one sending nothing or ``false``."""
    with owner(tmp_path) as (home, _peer, desc):
        work = tmp_path / 'work'
        work.mkdir()
        (work / 'agent.txt').write_text('original\n')
        (work / 'mine.txt').write_text('original mine\n')
        out = {}

        async def probe():
            async with websocket(home, desc) as ws:
                sid = (await rpc(ws, 'session.create', request_id='null-all', source='tui', toolsets=[],
                                 cwd=str(work), checkpoints=True))['result']['session_id']
                await asyncio.to_thread(_checkpoint, home, work, 'before write_file')
                [row] = (await _git_rpc(ws, 'rollback.list', session_id=sid))['result']['checkpoints']
                await asyncio.to_thread(_agent_write, home, work / 'agent.txt', 'agent\n')
                for case, extra in (('omitted', {}), ('null', {'all': None}), ('false', {'all': False}),
                                    ('true', {'all': True})):
                    (work / 'mine.txt').write_text('hand edit\n')
                    reply = await _git_rpc(ws, 'rollback.restore', session_id=sid, hash=row['hash'], **extra)
                    out[case] = (reply.get('result', {}).get('skipped_user_edits')
                                 or reply.get('error', {}).get('message'), (work / 'mine.txt').read_text())
        asyncio.run(probe())
    kept = (['mine.txt'], 'hand edit\n')
    assert out == {'omitted': kept, 'null': kept, 'false': kept, 'true': (None, 'original mine\n')}, out


@pytest.mark.platforms("linux")
def test_config_get_voice_reports_the_sessions_own_voice_mode(tmp_path):
    """T9: Ink's /voice runs the owner's per-session handler (slash.exec) and reads the mode back
    with ``config.get key=voice``; the sidecar's process-global HERMES_VOICE is never consulted."""
    with owner(tmp_path) as (home, _peer, desc):
        async def probe():
            async with websocket(home, desc) as ws:
                sid = (await rpc(ws, 'session.create', request_id='voice', source='tui', toolsets=[]))['result']['session_id']
                other = (await rpc(ws, 'session.create', request_id='voice2', source='tui', toolsets=[]))['result']['session_id']
                assert (await rpc(ws, 'config.get', key='voice', session_id=sid))['result']['value'] == 'off'
                on = await rpc(ws, 'slash.exec', command='voice on', session_id=sid)
                assert on['result']['type'] == 'exec', on
                assert (await rpc(ws, 'config.get', key='voice', session_id=sid))['result']['value'] == 'voice_only'
                assert (await rpc(ws, 'config.get', key='voice', session_id=other))['result']['value'] == 'off'
                await rpc(ws, 'slash.exec', command='voice off', session_id=sid)
                assert (await rpc(ws, 'config.get', key='voice', session_id=sid))['result']['value'] == 'off'
                assert (await rpc(ws, 'config.get', key='voice'))['error']['message'] == 'invalid_params'
        asyncio.run(probe())


@pytest.mark.platforms("linux")
def test_voice_record_follows_the_sessions_gateway_voice_mode(tmp_path):
    """T9: push-to-talk (``voice.record``) gates on the session's gateway voice mode, the state
    Ink's ``/voice on`` sets through slash.exec, not the sidecar's process-global HERMES_VOICE."""
    with owner(tmp_path) as (home, _peer, desc):
        async def probe():
            async with websocket(home, desc) as ws:
                sid = (await rpc(ws, 'session.create', request_id='rec', source='tui', toolsets=[]))['result']['session_id']
                off = await rpc(ws, 'voice.record', action='start', session_id=sid)
                assert off.get('error', {}).get('code') == 4015, off
                await rpc(ws, 'slash.exec', command='voice on', session_id=sid)
                on = await rpc(ws, 'voice.record', action='start', session_id=sid)
                # No microphone in CI: any answer but "voice mode is off" proves the gate passed.
                assert on.get('error', {}).get('code') != 4015, on
                await rpc(ws, 'voice.record', action='stop', session_id=sid)
                await rpc(ws, 'slash.exec', command='voice off', session_id=sid)
                again = await rpc(ws, 'voice.record', action='start', session_id=sid)
                assert again.get('error', {}).get('code') == 4015, again
        asyncio.run(probe())


@pytest.mark.platforms("linux")
def test_cli_only_commands_refuse_with_what_to_use_instead(tmp_path):
    """T10: the commands a local session cannot run on the shared gateway keep the
    ``unsupported_command`` reason, and the refusal now names the alternative in ``data.detail``."""
    with owner(tmp_path) as (home, _peer, desc):
        async def probe():
            async with websocket(home, desc) as ws:
                sid = (await rpc(ws, 'session.create', request_id='refuse', source='tui', toolsets=[]))['result']['session_id']
                for command, hint in [('backup export', 'hermes profile export'),
                                      ('backup import x.tar.gz', 'hermes profile import'),
                                      ('backup snapshot', 'hermes backup'), ('backup snapshot list', 'hermes backup'),
                                      ('handoff telegram', 'hermes --cli'), ('pet hatch a cat', 'hermes --cli'),
                                      ('worktree new', 'hermes -w'), ('palette', 'Type /')]:
                    refused = (await rpc(ws, 'slash.exec', command=command, session_id=sid))['error']
                    assert refused['message'] == 'unsupported_command', (command, refused)
                    assert hint in refused['data'].get('detail', ''), (command, refused)
        asyncio.run(probe())


@pytest.mark.platforms("linux")
def test_retired_names_and_platform_verbs_answer_a_local_session(tmp_path):
    """A retired name answers its rename and runs nothing; ``/platforms pause`` names where it works."""
    from hermes_cli.commands import retired_command_notice
    with owner(tmp_path) as (home, _peer, desc):
        async def probe():
            async with websocket(home, desc) as ws:
                sid = (await rpc(ws, 'session.create', request_id='retired', source='tui', toolsets=[]))['result']['session_id']
                for command in ('snapshot list', 'export', 'platform pause telegram', 'set_home'):
                    answer = (await rpc(ws, 'slash.exec', command=command, session_id=sid))['result']
                    assert answer['output'] == retired_command_notice(command.split()[0]), (command, answer)
                paused = (await rpc(ws, 'slash.exec', command='platforms pause telegram', session_id=sid))['error']
                assert paused['message'] == 'unsupported_command', paused
                assert '/platforms pause' in paused['data'].get('detail', ''), paused
        asyncio.run(probe())


@pytest.mark.asyncio
async def test_rollback_refuses_corrupt_terminal_policy_with_authority_refusal(tmp_path, monkeypatch):
    """A corrupt or non-object ``policy.terminal_json`` must refuse cleanly as
    ``AuthorityRefusal('storage_unavailable', field='terminal_json', ...)`` across rollback RPCs
    instead of leaking ``JSONDecodeError`` (#181734)."""
    from types import SimpleNamespace

    from gateway import session_policy
    from gateway.session_authority import LiveSession, SessionAuthority
    from gateway.session_contract import SessionRef
    from gateway.session_controls import AuthorityConnection
    from gateway.session_tui_ops import rollback
    from persistence.core.errors import AuthorityRefusal
    from persistence_assembly import open_persistence, profile_scope
    from tests.fixtures.storage_seed import seed_session

    work = tmp_path / 'work'
    work.mkdir()
    state = {'terminal_json': '{"TERMINAL_ENV": "local"}'}
    monkeypatch.setattr(session_policy, 'policy_for_source', lambda runner, source: SimpleNamespace(
        cwd=str(work), terminal_json=state['terminal_json'], config=lambda *a, **kw: {}))

    with open_persistence(profile_scope(home=tmp_path)) as db:
        seed_session(db, 's', 'test')
        epoch = db.runtime.begin_epoch(instance_id='current')
        authority = SessionAuthority(SimpleNamespace(_draining=False), profile_id=str(tmp_path / 'home'),
                                     instance_id='current', persistence=storage_handle(db.scope.profile_dir),
                                     epoch=epoch)
        authority.sessions['s'] = LiveSession(None, 'route')
        connection = AuthorityConnection(authority, object(), {'user_id': 'owner'})
        ref = SessionRef(profile_id=authority.profile_id, session_id='s')

        # Control: valid local terminal_json succeeds.
        assert await rollback(connection, ref, {'session_id': 's'}, kind='list') == {
            'enabled': False, 'checkpoints': []}

        # Malformed JSON and non-object JSON both raise structured AuthorityRefusal.
        for bad, expected_detail in (
            ('{bad', 'the stored policy object is not valid JSON'),
            (None, 'the stored policy object is not valid JSON'),
            ('[]', 'the stored policy object is not a JSON object'),
        ):
            state['terminal_json'] = bad
            for kind, extra in (('list', {}), ('session_diff', {}), ('diff', {'hash': '1'}),
                                ('restore', {'hash': '1', 'file_path': 'a.txt'})):
                with pytest.raises(AuthorityRefusal) as caught:
                    await rollback(connection, ref, {'session_id': 's', **extra}, kind=kind)
                assert caught.value.reason == 'storage_unavailable'
                assert caught.value.field == 'terminal_json'
                assert caught.value.detail == expected_detail

        # Wire dispatch also turns the refusal into a structured error frame rather than crashing.
        state['terminal_json'] = '{bad'
        reply = await connection.dispatch({'id': 1, 'method': 'rollback.list', 'params': {'session_id': 's'}})
        assert reply['error']['data'] == {
            'reason': 'storage_unavailable',
            'field': 'terminal_json',
            'detail': 'the stored policy object is not valid JSON',
        }, reply
