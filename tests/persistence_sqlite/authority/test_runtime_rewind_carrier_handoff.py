"""An owner ``rewind`` of a composite compaction carrier keeps its handoff."""
from agent.compaction.context_compressor import HISTORICAL_TASK_HEADING, SUMMARY_PREFIX, _SUMMARY_END_MARKER
from persistence.sqlite.authority._mutation import mutate_runtime_session
from persistence.sqlite.authority._runtime_ends import begin_runtime_epoch
from persistence.sqlite.conversation._store.messages import append_message, get_messages, get_messages_as_conversation
from persistence.sqlite.conversation._store.sessions import create_session, get_session


def _rewind(holder, target, request_id, **extra):
    epoch = begin_runtime_epoch(holder, instance_id='owner')
    session = get_session(holder, 's')
    return mutate_runtime_session(holder, epoch=epoch, principal_id='human', session_id='s', request_id=request_id,
        expected_revision=session.get('runtime_revision') or 0, expected_generation=session['runtime_generation'],
        operation='rewind', payload={'target_message_id': target, **extra})[0]


def test_rewind_of_carrier_keeps_handoff_and_reports_the_live_ask(store):
    carrier = f"{SUMMARY_PREFIX}\n{HISTORICAL_TASK_HEADING}\nold task\n\n{_SUMMARY_END_MARKER}\n\nREAL ASK"
    holder = store.holder()
    create_session(holder, 's', 'test')
    append_message(holder, 's', 'user', 'older ask')
    append_message(holder, 's', 'assistant', 'older reply')
    target = append_message(holder, 's', 'user', carrier)
    append_message(holder, 's', 'assistant', 'reply')
    receipt = _rewind(holder, target, 'rewind')
    assert receipt['rewound_count'] == 2
    assert receipt['target_message']['content'] == 'REAL ASK'
    active = get_messages_as_conversation(holder, 's')
    assert [m['role'] for m in active] == ['user', 'assistant', 'user']
    assert SUMMARY_PREFIX in active[-1]['content'] and 'REAL ASK' not in active[-1]['content']
    assert get_session(holder, 's')['runtime_generation'] == 1
    # A rewind to before the compacted span still drops the summary.
    _rewind(holder, get_messages(holder, 's')[0]['id'], 'rewind-all')
    assert get_messages_as_conversation(holder, 's') == []


def test_a_rewound_message_leaves_the_background_result_it_shared_for_the_model(store):
    """A client resends only the person's words (regenerate, restore, edit), so the rewind keeps the result."""
    from session_rules.mixed_batches import INTERNAL_NOTIFICATION_FOOTER, joined_batch
    result = f"[Internal notification, not user input]\nBuild finished\n\n{INTERNAL_NOTIFICATION_FOOTER}"
    mixed = f"[User message]\nwhy is it slow?\n\n{result}"
    holder = store.holder()
    create_session(holder, 's', 'test')
    append_message(holder, 's', 'user', 'older ask')
    append_message(holder, 's', 'assistant', 'older reply')
    for attempt, record in enumerate((joined_batch(mixed, ['why is it slow?']), None)):  # recorded, then an old row
        target = append_message(holder, 's', 'user', mixed, display_metadata=record and {'mixed_batch': record})
        append_message(holder, 's', 'assistant', 'reply')
        receipt = _rewind(holder, target, f'rewind-{attempt}')
        assert receipt['target_message']['content'] == 'why is it slow?'
        active = get_messages(holder, 's')
        assert [m['content'] for m in active] == ['older ask', 'older reply', result]
        assert active[-1]['display_kind'] == 'hidden'
        # The resent words are an ordinary turn after it: rewinding them again leaves the result where it is.
        again = append_message(holder, 's', 'user', 'why is it slow?')
        assert _rewind(holder, again, f'again-{attempt}')['rewound_count'] == 1
        assert [m['content'] for m in get_messages_as_conversation(holder, 's')][-1] == result
        _rewind(holder, get_messages(holder, 's')[0]['id'], f'all-{attempt}')
        assert get_messages(holder, 's') == []
        append_message(holder, 's', 'user', 'older ask')
        append_message(holder, 's', 'assistant', 'older reply')
