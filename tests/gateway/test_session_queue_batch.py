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


@pytest.mark.asyncio
async def test_queued_prompts_from_the_same_client_origin_batch_together():
    desktop = {'client_id': 'desktop', 'input_kind': 'text'}
    pending = [
        _row('a', 'first', client_origin=desktop),
        _row('b', 'second', client_origin={'client_id': 'Desktop'}),
        _row('c', 'third', client_origin=desktop),
    ]

    assert [row['request_id'] for row in await ready_batch(None, None, _live(), pending)] == ['a', 'b', 'c']


@pytest.mark.asyncio
async def test_a_different_client_origin_splits_the_batch():
    desktop = {'client_id': 'desktop', 'input_kind': 'text'}
    phone = {'client_id': 'kyllene', 'input_kind': 'voice'}
    pending = [
        _row('mac-1', 'first', client_origin=desktop),
        _row('mac-2', 'second', client_origin=desktop),
        _row('phone', 'third', client_origin=phone),
    ]

    batch = await ready_batch(None, None, _live(), pending)
    assert [row['request_id'] for row in batch] == ['mac-1', 'mac-2']


@pytest.mark.asyncio
async def test_an_untagged_prompt_does_not_ride_a_tagged_batch():
    desktop = {'client_id': 'desktop', 'input_kind': 'text'}
    pending = [
        _row('tagged', 'first', client_origin=desktop),
        _row('untagged', 'second'),
    ]

    assert await ready_batch(None, None, _live(), pending) == []


def test_compile_claim_keeps_the_batched_client_origin():
    from gateway.session_queue_batch import compile_claim

    desktop = {'client_id': 'desktop', 'input_kind': 'text'}
    head = dict(_row('mac-1', 'first', client_origin=desktop), seq=1, admission_id='a1')
    follower = dict(_row('mac-2', 'second', client_origin=desktop), seq=2, admission_id='a2')
    claim = compile_claim(head, [head, follower])
    assert claim['payload']['display_v1'] == {'client_origin': desktop}


def _native_row(request_id: str, text: str, **display):
    payload = {
        'text': text,
        'native_text_v1': {'event': {'message_id': f'msg-{request_id}', 'thread_id': 'topic-1'}, 'route': 'chat'},
    }
    if display:
        payload['display_v1'] = display
    return {'request_id': request_id, 'payload': payload, 'principal_id': 'human', 'status': 'queued'}


def _native_live():
    source = SimpleNamespace(platform=Platform.TELEGRAM, chat_type='group', thread_id='topic-1')
    return SimpleNamespace(source=source, held_requests=set(), hold_successors={}, subscribers={})


@pytest.mark.asyncio
async def test_native_batches_split_when_client_origin_differs():
    desktop = {'client_id': 'desktop', 'input_kind': 'text'}
    phone = {'client_id': 'kyllene', 'input_kind': 'voice'}
    live = _native_live()
    same = [
        _native_row('a', 'first', client_origin=desktop),
        _native_row('b', 'second', client_origin={'client_id': 'Desktop'}),
    ]
    assert [row['request_id'] for row in await ready_batch(None, None, live, same)] == ['a', 'b']

    mixed = [
        _native_row('a', 'first', client_origin=desktop),
        _native_row('p', 'second', client_origin=phone),
    ]
    assert await ready_batch(None, None, live, mixed) == []
