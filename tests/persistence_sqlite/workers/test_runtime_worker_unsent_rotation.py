"""A rotation the worker itself refuses, before journaling or sending it, leaves the turn running on its parent.

Several accepted images fit admission but not one ``compression.publish`` receipt once base64 encoded. The refusal
used to latch the worker's store: no later write landed and the turn ended with no answer.
"""
import copy
from unittest.mock import MagicMock

import pytest

from agent import runtime_session_store
from agent.context_compressor import SUMMARY_PREFIX
from agent.runtime_session_store import RuntimeSessionStore, WorkerPersistenceError
from tests.persistence_sqlite.workers._runtime_worker import worker as worker  # noqa: PLC0414 -- the self-alias is load-bearing: it suppresses F811 for the pytest fixture parameter shadowing this import

_CAP = 60_000
_IMAGES = [{'type': 'text', 'text': 'compare these'},
           *({'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,' + 'A' * 40_000}} for _ in range(2))]


def _rotating_agent(store, monkeypatch, tail):
    monkeypatch.setenv('OPENROUTER_API_KEY', 'test-key')
    from run_agent import AIAgent
    agent = AIAgent(api_key='test-key', base_url='https://openrouter.ai/api/v1', model='test/model', quiet_mode=True,
                    session_db=store, session_id='owned', skip_context_files=True, skip_memory=True)
    agent._session_db_created = True  # the owner created the worker's session
    agent.compression_in_place = False
    agent.context_compressor = MagicMock(
        compression_count=1, last_prompt_tokens=0, last_completion_tokens=0, _last_summary_error=None,
        _last_compress_aborted=False, _last_summary_auth_failure=False, _last_aux_model_failure_model=None,
        _last_aux_model_failure_error=None)
    agent.context_compressor.compress.side_effect = lambda messages, *a, **k: [
        {'role': 'user', 'content': SUMMARY_PREFIX + ' earlier turns'}, *copy.deepcopy(messages[-tail:])]
    return agent


def _texts(store):
    return [m['content'] if isinstance(m['content'], str) else m['content'][0]['text']
            for m in store.get_messages_as_conversation('owned')]


def test_unsent_oversized_rotation_keeps_the_parent_and_writes_each_row_once(worker, monkeypatch):
    persistence, store = worker
    messages = [{'role': ('user', 'assistant')[n % 2], 'content': f'{n}:' + 'x' * 300} for n in range(12)]
    agent = _rotating_agent(store, monkeypatch, tail=3)
    assert agent._flush_messages_to_session_db(messages)
    # This turn's rows: none is durable until the rotation's own flush writes them to the parent.
    messages += [{'role': 'user', 'content': copy.deepcopy(_IMAGES)}, {'role': 'assistant', 'content': 'looking'},
                 {'role': 'user', 'content': 'and now?'}]
    agent._persist_user_message_idx = 12
    monkeypatch.setattr(runtime_session_store, 'RECEIPT_PAYLOAD_MAX_BYTES', _CAP)
    kept, _ = agent._compress_context(messages, 'sys', approx_tokens=120_000)

    assert agent.session_id == store.scope['session_id'] == 'owned'
    assert store.failure is None and store.journal['pending'] == []
    assert kept[12]['content'] == _IMAGES
    kept.append({'role': 'assistant', 'content': 'the answer'})
    assert agent._flush_messages_to_session_db(kept)
    texts = _texts(store)
    assert len(texts) == 16, texts[12:]
    assert texts[-3:] == ['looking', 'and now?', 'the answer']
    with persistence.holder()._read_ctx() as conn:
        assert conn.execute("SELECT COUNT(*) FROM sessions WHERE parent_session_id = 'owned'").fetchone()[0] == 0


@pytest.mark.parametrize('answer', ['receipt_result_too_large', 'outbox_full', 'dropped_ack', 'earlier_pending'])
def test_a_sent_or_blocked_rotation_stays_sticky(tmp_path, answer):
    """Only a refusal raised here before the send is released: an owner answer or silence is not one."""
    sent = []

    def owner(method, **params):
        sent.append(params['operation'])
        raise ConnectionError('ack lost') if answer in ('dropped_ack', 'earlier_pending') else RuntimeError(answer)

    store = RuntimeSessionStore(owner, {'session_id': 'owned'}, tmp_path / 'outbox', max_bytes=4096)
    size = 10
    try:
        if answer == 'earlier_pending':
            with pytest.raises(ConnectionError):
                store.append_messages_batch('owned', [{'role': 'user', 'content': 'first'}])
            size = 8000
        before = copy.deepcopy(store.journal)
        with pytest.raises(Exception, match='ack lost|' + answer):
            store.publish_compression_child(parent_session_id='owned', child_session_id='child', source='cli',
                                            messages=[{'role': 'user', 'content': 'x' * size}])
        assert store.failure
        assert sent == (['transcript.append'] if answer == 'earlier_pending' else ['compression.publish'])
        if answer == 'earlier_pending':
            assert store.journal == before
        with pytest.raises(WorkerPersistenceError):
            store.append_messages_batch('owned', [{'role': 'user', 'content': 'later'}])
        assert len(sent) == 1
    finally:
        store.failure = None
        store.journal['pending'] = []
        store.close()
