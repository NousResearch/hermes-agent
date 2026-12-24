"""A bot DM can ask to run in a NEW session of the receiving bot instead of its Bot Chat.

``message_agent(new_session="<title>")`` hands work to a teammate in a fresh chat of its own, so the
hand-off does not pile into the teammate's single Bot Chat. The door mints that chat under a creation
identity derived from the delivery id: a replay of the same id, the one transient-failure retry and
a restart all reach the same session, never a second one. The reply still returns to the sender
through the same receipt. A plain DM still lands in the Bot Chat.

Real: SessionAuthority over a real store, ``gateway.session_bot.deliver`` on the local owner's
connection (the ``bot_relay.deliver`` door ``message_agent`` dials). Seam: the turn executor.
"""
import pytest

from persistence.core.errors import AuthorityRefusal

from tests.fixtures.storage_read import session_row
from tests.gateway import test_peer_dm_bot_chat_headless as _headless_gateway
from tests.waiting import async_wait_until

pytestmark = pytest.mark.usefixtures('authority_cwd_in_tmp')  # symbolic profile_id: a relative home

headless = _headless_gateway.headless
_local_owner = _headless_gateway._local_owner
AUTHOR = _headless_gateway.AUTHOR


def _home(headless):
    return headless.authority.persistence.scope.profile_dir


async def _send(headless, key, message='please handle the release review', **extra):
    from gateway.session_authorities import served_profile_name
    from gateway.session_bot import deliver
    params = dict(id=key * 32, profile=served_profile_name(_home(headless)), message=message, author=AUTHOR)
    params.update(extra)
    return await deliver(_local_owner(headless.authority), params)


def _receipt(headless, key):
    from bots.live_delivery import read_delivery_result
    return read_delivery_result(_home(headless), key * 32) or {}


@pytest.mark.asyncio
async def test_a_new_session_dm_runs_in_its_own_visible_chat_and_replies(headless):
    db = headless.authority.persistence
    ack = await _send(headless, 'a', new_session='Release review')
    sid = ack['session_id']
    assert ack['session_title'] == 'Release review'
    row = session_row(db, sid)
    assert row['title'] == 'Release review' and not row['hidden'], row
    assert str(row['chat_id']).startswith('local-')
    assert db.sessions.get_by_title('Bot Chat') is None  # no Bot Chat was needed for it
    await async_wait_until(lambda: _receipt(headless, 'a').get('status') == 'settled', timeout=10, interval=.05)
    assert [(s, text) for s, _, text in headless.executed] == [(sid, 'please handle the release review')]
    assert (_receipt(headless, 'a')['reply'], _receipt(headless, 'a')['new_session']) == ('pong', 'Release review')


@pytest.mark.asyncio
async def test_a_replay_of_the_same_delivery_reaches_the_same_session_once(headless):
    db = headless.authority.persistence
    first = await _send(headless, 'b', new_session='Release review')
    await async_wait_until(lambda: headless.executed, timeout=10, interval=.05)
    again = await _send(headless, 'b', new_session='Release review')
    assert again['session_id'] == first['session_id']
    titled = [s for s in (session_row(db, first['session_id']),) if s['title'] == 'Release review']
    assert len(titled) == 1 and len(headless.executed) == 1
    # The same id asking for another destination is another delivery: refused, nothing admitted.
    with pytest.raises(AuthorityRefusal) as exc:
        await _send(headless, 'b', new_session='Something else')
    assert exc.value.reason == 'admission_conflict'
    with pytest.raises(AuthorityRefusal):
        await _send(headless, 'b')
    assert len(headless.executed) == 1


@pytest.mark.asyncio
async def test_two_hand_offs_get_two_sessions_and_a_numbered_title(headless):
    db = headless.authority.persistence
    one = await _send(headless, 'c', new_session='Release review')
    two = await _send(headless, 'd', new_session='Release review')
    assert one['session_id'] != two['session_id']
    assert (session_row(db, one['session_id'])['title'], session_row(db, two['session_id'])['title']) == (
        'Release review', 'Release review (2)')
    assert two['session_title'] == 'Release review (2)'


@pytest.mark.asyncio
async def test_a_title_ending_in_a_real_number_keeps_it(headless):
    # A PR or ticket number is part of the title, not a lineage counter to strip and renumber.
    one = await _send(headless, '3', new_session='Review PR #175125')
    two = await _send(headless, '4', new_session='Review PR #175200')
    again = await _send(headless, '5', new_session='Review PR #175125')
    assert [one['session_title'], two['session_title'], again['session_title']] == [
        'Review PR #175125', 'Review PR #175200', 'Review PR #175125 (2)']


@pytest.mark.asyncio
async def test_a_full_length_duplicate_title_is_cut_to_fit_and_still_runs(headless):
    db = headless.authority.persistence
    title = 'x' * 100
    one = await _send(headless, '6', new_session=title)
    two = await _send(headless, '7', new_session=title)
    await async_wait_until(lambda: len(headless.executed) == 2, timeout=10, interval=.05)
    titles = [session_row(db, a['session_id'])['title'] for a in (one, two)]
    assert titles == [title, 'x' * 96 + ' (2)'] and all(len(t) <= 100 for t in titles)
    assert {s for s, _, _ in headless.executed} == {one['session_id'], two['session_id']}


@pytest.mark.parametrize('lost_races, expected', [(1, 'Release review'), (3, None)])
@pytest.mark.asyncio
async def test_a_lost_title_race_retries_and_never_strands_the_hand_off(headless, monkeypatch, lost_races, expected):
    """A rename elsewhere can take the title between the check and the write: the next free title is
    tried; after three losses the hand-off still runs, untitled, in its new session."""
    import gateway.session_local_title as titles
    real, losses = titles.title_new_session, []

    def racing(authority, ref, title):
        if len(losses) < lost_races:
            losses.append(title)
            raise AuthorityRefusal('admission_conflict')
        return real(authority, ref, title)

    monkeypatch.setattr(titles, 'title_new_session', racing)
    db = headless.authority.persistence
    ack = await _send(headless, '9', new_session='Release review')
    assert session_row(db, ack['session_id'])['title'] == expected
    assert ack.get('session_title') == expected
    await async_wait_until(lambda: headless.executed, timeout=10, interval=.05)
    assert [s for s, _, _ in headless.executed] == [ack['session_id']]
    assert db.sessions.get_by_title('Bot Chat') is None


@pytest.mark.asyncio
async def test_concurrent_sends_of_one_delivery_make_one_session_and_one_turn(headless):
    import asyncio
    db = headless.authority.persistence
    answers = await asyncio.gather(*(_send(headless, '8', new_session='Release review') for _ in range(3)),
                                   return_exceptions=True)
    sids = {a['session_id'] for a in answers if isinstance(a, dict)}
    assert len(sids) == 1, answers
    # Every send returned, so every admission it could make is committed: exactly one turn.
    assert len(db.admissions.match(request_id='bot:' + '8' * 32)) == 1
    await async_wait_until(lambda: _receipt(headless, '8').get('status') == 'settled', timeout=10, interval=.05)
    assert [s for s, _, _ in headless.executed] == list(sids)
    assert db.sessions.get_by_title('Release review (2)') is None


@pytest.mark.asyncio
async def test_a_plain_dm_still_lands_in_the_bot_chat(headless):
    db = headless.authority.persistence
    side = await _send(headless, 'e', new_session='Release review')
    plain = await _send(headless, 'f', message='quick question')
    assert plain['session_id'] != side['session_id']
    assert db.sessions.get_by_title('Bot Chat').session_id == plain['session_id']
    assert 'session_title' not in plain


@pytest.mark.parametrize('extra', [
    dict(new_session='   '),
    dict(new_session='x' * 101),
    dict(new_session='Bot Chat (mine)'),
    dict(new_session='\u200bBot Chat'),   # the stored form (zero-width removed) is the reserved title
    dict(new_session='bot chat'),
    dict(new_session=42),
    dict(new_session='Review', session_id='local-pinned'),   # a new chat pins no existing one
])
@pytest.mark.asyncio
async def test_a_malformed_new_session_request_is_refused_before_anything_is_made(headless, extra):
    db = headless.authority.persistence
    with pytest.raises(AuthorityRefusal) as exc:
        await _send(headless, '0', **extra)
    assert exc.value.reason == 'invalid_params'
    assert headless.executed == [] and _receipt(headless, '0') == {}
    assert db.sessions.get_by_title('Review') is None


@pytest.mark.asyncio
async def test_only_a_bot_dm_may_ask_for_a_new_session(headless):
    from gateway.session_authorities import served_profile_name
    from gateway.session_bot import deliver
    # The cron producer's door names no author: it reports into the Bot Chat only.
    with pytest.raises(AuthorityRefusal) as exc:
        await deliver(_local_owner(headless.authority), dict(
            id='1' * 32, profile=served_profile_name(_home(headless)), message='cron beat', new_session='Beat'))
    assert exc.value.reason == 'invalid_params'


@pytest.mark.asyncio
async def test_the_transient_failure_retry_runs_in_the_same_new_session(headless, monkeypatch):
    texts = []

    async def execute(authority, ref, row):
        texts.append((ref.session_id, row['payload']['text']))
        if len(texts) == 1:
            authority.pending_results[row['admission_id']] = {'result': {
                'final_response': '', 'messages': [], 'failed': True,
                'error': 'Error code: 429 - rate limit exceeded'}, 'usage': {}}
            return ''
        return 'pong'

    monkeypatch.setattr('gateway.session_finite.execute_finite_admission', execute)
    ack = await _send(headless, '2', new_session='Release review')
    await async_wait_until(lambda: _receipt(headless, '2').get('status') == 'settled'
                           or _receipt(headless, '2').get('retry', {}).get('refused'), timeout=10, interval=.05)
    receipt = _receipt(headless, '2')
    assert 'refused' not in receipt.get('retry', {}), receipt
    assert (receipt['status'], receipt['reply']) == ('settled', 'pong'), receipt
    assert texts == [(ack['session_id'], 'please handle the release review')] * 2
