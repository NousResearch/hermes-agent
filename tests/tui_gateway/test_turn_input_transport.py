"""Persisted input provenance crosses the real prompt.submit transport binding."""
import pytest

from agent.turn_input import publish_turn_input, turn_input_sink
from tests.agent import test_synthetic_turn_display_kind as synthetic
from tests.fixtures.storage_read import conversation
from tests.tui_gateway.test_stream_segment_identity import _submit_turns


@pytest.fixture
def input_agent_db():
    yield from synthetic.agent_db.__wrapped__()


@pytest.mark.parametrize('kind,metadata', [
    ('internal_notification', {}),
    ('internal_notification', {'completion_admission': 'recorded-note'}),
    ('hidden', {}),
    ('process_complete', {}),
    (None, {}),
])
def test_prompt_submit_forwards_persisted_input_before_reply_and_resets_scope(
        monkeypatch, input_agent_db, kind, metadata):
    core, db, sid = input_agent_db
    calls = []

    def run_conversation(agent, prompt, stream_callback=None, **kwargs):
        # Replace model IO, retaining the real context builder and turn-start write.
        current_kind = kind if not calls else None
        current_metadata = metadata if not calls else {}
        synthetic._build(core, user_message=prompt,
                         persist_user_display_kind=current_kind,
                         persist_user_display_metadata=current_metadata)
        row = [r for r in conversation(db, sid) if r['role'] == 'user'][-1]
        calls.append(row)
        stream_callback('reply')
        return {'final_response': 'reply', 'messages': [
            {'role': 'user', 'content': prompt}, {'role': 'assistant', 'content': 'reply'}]}

    outside = []
    with turn_input_sink(outside.append, owner=core):
        frames, _ = _submit_turns(monkeypatch, run_conversation, turns=2, agent=core)
        publish_turn_input({'role': 'user', 'display_kind': 'auto_continue'}, owner=core)
    publish_turn_input({'role': 'user', 'display_kind': 'hidden'}, owner=core)

    deltas = [payload for event, payload in frames if event == 'message.delta']
    assert len(deltas) == 4
    for n, row in enumerate(calls):
        marker, reply = deltas[n * 2:n * 2 + 2]
        assert marker['text'] is None
        assert marker['input_id']
        assert marker['input_row'] == {
            'role': row['role'], 'display_kind': row.get('display_kind'),
            'completion_admission': bool((row.get('display_metadata') or {}).get('completion_admission'))}
        assert 'content' not in marker['input_row']
        assert reply['text'] == 'reply'
        assert 'input_row' not in reply
        # Content-free controls do not consume the reply's UTF-16 cursor.
        assert reply['offset'] == 0
    assert deltas[0]['input_id'] != deltas[2]['input_id']
    assert deltas[2]['input_row']['display_kind'] is None
    assert len(outside) == 1
    assert outside[0]['input_row']['display_kind'] == 'auto_continue'
