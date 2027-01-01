"""A quote reply is its own FIFO batch boundary (HADESK-838).

The batch compiler joins one turn's text into a single payload, so merging a quoted row would
either drop its ``display_v1.reply_to`` (as a follower) or misattribute it to a later prompt (as
the head). Every shape that puts a quoted row next to a plain or another quoted one must refuse
the batch; two plain prompts still batch.
"""
from types import SimpleNamespace

import pytest

from gateway.config import Platform
from gateway.session_queue_batch import ready_batch

REPLY = {'author': 'assistant', 'excerpt': 'the earlier answer', 'message_id': 'assistant-3'}


def _row(request_id: str, text: str, **display):
    payload = {'text': text}
    if display:
        payload['display_v1'] = display
    return {'request_id': request_id, 'payload': payload, 'principal_id': 'human', 'status': 'queued'}


def test_a_batched_process_exit_is_not_part_of_a_goal_reply():
    from gateway.session_queue_batch import compile_claim

    user = dict(_row('human', 'not yet'), seq=1)
    notice = dict(_row('process', 'approved'), admission_id='process-exit')
    notice['payload']['local_automation_v1'] = {'identity': 'process-exit'}
    claim = compile_claim(user, [user, notice])
    assert 'approved' in claim['payload']['text']
    assert claim['goal_reply'] == ((1, 'not yet'),)


def _live():
    return SimpleNamespace(source=SimpleNamespace(platform=Platform.LOCAL), held_requests=set(),
                           hold_successors={}, subscribers={})


@pytest.fixture(autouse=True)
def _no_followers_to_validate(monkeypatch):
    # The batch key is the subject; a follower would otherwise need a live authority to check
    # the submitter's identity. The boundary under test runs before/at that preflight.
    async def validate(*args, **kwargs):
        return None

    monkeypatch.setattr('gateway.session_queue_batch._validate', validate)


@pytest.mark.asyncio
async def test_a_quoted_follower_never_rides_a_plain_head():
    """``[plain, quoted(R1)]``: the quote must stay queued for its own turn with R1 intact."""
    pending = [_row('plain', 'first'), _row('quoted', 'why?', reply_to=REPLY)]

    assert await ready_batch(None, None, _live(), pending) == []


@pytest.mark.asyncio
async def test_two_quoted_prompts_never_share_a_batch():
    """``[quoted(R1), quoted(R2)]``: joining them would leave one reply_to for both prompts."""
    pending = [_row('q1', 'first?', reply_to=REPLY),
               _row('q2', 'second?', reply_to={**REPLY, 'message_id': 'assistant-9'})]

    assert await ready_batch(None, None, _live(), pending) == []


@pytest.mark.asyncio
async def test_a_plain_follower_never_rides_a_quoted_head():
    """``[quoted(R1), plain]``: the head's reply_to must not be stamped onto the plain prompt."""
    pending = [_row('quoted', 'why?', reply_to=REPLY), _row('plain', 'and then?')]

    assert await ready_batch(None, None, _live(), pending) == []


@pytest.mark.asyncio
@pytest.mark.parametrize("observing", [0, 1])
async def test_an_opening_observation_never_shares_a_batch_as_head_or_follower(observing):
    """The one opening observation belongs to its own admission: joined to another prompt it would
    either open that prompt's turn too or be dropped with the follower's flags."""
    pending = [_row('a', 'first'), _row('b', 'second')]
    pending[observing]['payload']['cli_turn_v1'] = {'observe_computer': True}

    assert await ready_batch(None, None, _live(), pending) == []


@pytest.mark.asyncio
async def test_plain_prompts_still_batch_together():
    """The regression guard: the boundary is the quote, not every local prompt."""
    pending = [_row('a', 'first'), _row('b', 'second')]

    assert [row['request_id'] for row in await ready_batch(None, None, _live(), pending)] == ['a', 'b']


def _with_images(row, *names):
    row['payload']['attachments_v1'] = {'media': [{'path': f'/m/{n}', 'sha256': n, 'size': 1} for n in names],
                                        'media_types': ['image/png'] * len(names)}
    return row


@pytest.mark.parametrize('split', [(1, 2), (2, 1), (0, 3), (3, 0)])
def test_a_joined_turn_says_which_message_each_image_came_with(split):
    """Captions are joined and images pooled, so the text alone must keep each image with its message."""
    from gateway.session_queue_batch import compile_claim

    images = ['a.png', 'b.png', 'c.png']
    rows = [_with_images(_row('p', 'March'), *images[:split[0]]) if split[0] else _row('p', 'March'),
            _with_images(_row('q', 'April'), *images[split[0]:]) if split[1] else _row('q', 'April')]
    rows = [dict(row, admission_id=row['request_id'], seq=i) for i, row in enumerate(rows)]
    claim = compile_claim(rows[0], rows)
    march, april = claim['payload']['text'].split('April')
    assert [[f'image {n}' in part for n in (1, 2, 3)] for part in (march, april)] == [
        [n <= split[0] for n in (1, 2, 3)], [n > split[0] for n in (1, 2, 3)]]
    assert claim['goal_reply'] == ((0, 'March'), (1, 'April'))


@pytest.mark.parametrize('mime', ['audio/wav', 'video/mp4', 'application/pdf'])
def test_non_image_notes_do_not_promise_delivery_order(mime):
    from gateway.session_queue_batch import compile_claim

    rows = [_with_images(_row(n, n), n) for n in ('March', 'April')]
    for i, row in enumerate(rows):
        row.update(admission_id=row['request_id'], seq=i)
        row['payload']['attachments_v1']['media_types'] = [mime]
    # Fallback adapters may prepend file notes in reverse order.
    assert compile_claim(rows[0], rows)['payload']['text'] == 'March\n\nApril'


def test_a_joined_turn_without_images_gains_no_text():
    from gateway.session_queue_batch import compile_claim

    rows = [dict(_row(n, n), admission_id=n, seq=i) for i, n in enumerate(('a', 'b'))]
    assert compile_claim(rows[0], rows)['payload']['text'] == 'a\n\nb'


@pytest.mark.asyncio
async def test_the_owner_ends_every_batched_prompts_wait_with_the_one_completion(tmp_path, monkeypatch):
    """The real drain: two prompts queued behind a running turn run as one, and an editor waiting on
    the second (its frames carry the first's admission) is answered."""
    import asyncio
    from unittest.mock import AsyncMock

    from acp.schema import TextContentBlock

    from acp_adapter.gateway_server import GatewayACPAgent
    from tests.gateway.test_prompt_queued_controls import Turn, interactive
    from tests.gateway.test_session_authority_cancel_settlement import _authority, _submit

    async def whole_queue(authority, ref, live, pending):  # which rows may share a turn is tested above
        queued = [row for row in pending if row['status'] == 'queued']
        return queued if len(queued) > 1 else []

    monkeypatch.setattr('gateway.session_queue_batch.ready_batch', whole_queue)
    db, authority = _authority(tmp_path, monkeypatch)
    with db:
        interactive(authority.persistence)
        turn, frames = Turn(monkeypatch), []
        authority.sessions['s'].event_stream.observers.add(frames.append)
        await _submit(authority, 'running')
        await asyncio.wait_for(turn.claimed.wait(), 30)
        first, second = [(await _submit(authority, text)).admission_id for text in ('first', 'second')]
        turn.release.set()
        await asyncio.wait_for(authority.sessions['s'].task, 30)

    assert turn.ran == ['running', 'first\n\nsecond']
    done = [f['params'] for f in frames if f['params']['type'] == 'message.complete']
    assert [d['payload'].get('batch_admission_ids') for d in done] == [None, [second]]
    assert done[1]['admission_id'] == first

    agent = GatewayACPAgent()
    agent._snapshots['s'] = {}
    agent._gateway, agent._conn = AsyncMock(), AsyncMock()
    agent._gateway.rpc.return_value = {'admission_id': second, 'status': 'queued'}
    prompt = asyncio.create_task(agent.prompt([TextContentBlock(type='text', text='second')], 's'))
    for frame in frames:
        await agent._project(frame['params'])
    assert (await asyncio.wait_for(prompt, 5)).stop_reason == 'end_turn'
