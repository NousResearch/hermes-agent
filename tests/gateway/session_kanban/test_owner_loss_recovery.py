"""In-place Kanban turn recovery after the worker's session store lost its owner (the gateway).

A managed worker's RuntimeSessionStore keeps a failure sticky until ``retry_pending``. The
recovery turn must (a) clear that failure first instead of dying at admission, and (b) resume
from the SAVED transcript, because the stalled turn's later saves were refused by the sticky
failure and never journaled: continuing from the in-memory messages would let the real flush
(``agent.session_persistence._db_flush_collect``) stamp them as saved without writing them.

These tests use the real store and the real flush phases with a fake owner that keeps the
committed transcript. No network, no provider, no Kanban board: the claim-checked recovery loop
is replaced by a plain loop over the same ``turn_fn``/``get_result`` contract.
"""
import pytest

from agent import session_persistence as sp
from agent.runtime_session_store import RuntimeSessionStore, WorkerPersistenceError
from gateway import session_kanban


class Owner:
    """Fake gateway: refuses while down, commits each sequence once, keeps the transcript."""

    def __init__(self):
        self.down, self.committed, self.transcript, self.history_reads = 0, {}, [], 0
        self.down_on_history = 0

    def __call__(self, method, **params):
        operation = params['operation']
        if operation == 'compression.history' and self.down_on_history > 0:
            self.down_on_history -= 1
            raise WorkerPersistenceError('owner_unavailable')
        if self.down > 0:
            self.down -= 1
            raise WorkerPersistenceError('owner_unavailable')
        seq = params['sequence']
        if seq in self.committed:  # exact retry: the stored receipt, never a second write
            return self.committed[seq]
        payload = params['payload']
        if operation == 'transcript.append':
            self.transcript.extend({'role': m['role'], 'content': m['content']} for m in payload['messages'])
            result = {'count': len(payload['messages']), 'annotations': [{} for _ in payload['messages']]}
        elif operation == 'compression.history':
            self.history_reads += 1
            result = {'messages': [dict(m) for m in self.transcript]}
        else:
            result = {'value': True}  # turn lease: admitted at once (the old lease has expired)
        self.committed[seq] = result
        return result


class Agent:
    """The persistence a real turn makes: admission (turn lease), then the real flush phases."""
    session_id = 's1'

    def __init__(self, store, owner, first_turn):
        self._session_db, self.owner, self.first_turn = store, owner, first_turn
        self.turns, self.histories = 0, []
        self._last_flushed_db_idx, self._flushed_db_message_ids = 0, set()
        self._persist_user_message_idx = self._pending_cli_user_message = None
        self._active_session_turn_lease_holder = None

    def flush(self, messages, history):
        """The flush's success/failure contract: a failed save stamps nothing and the turn goes on."""
        try:
            rows, msgs = sp._db_flush_collect(self, messages, history)
            sp._db_flush_write(self, rows, msgs, messages)
            self._db_flush_scan_prefix = messages[:]
        except WorkerPersistenceError:
            self._db_flush_scan_prefix = None

    def run_conversation(self, message, conversation_history=None, turn_author=None):
        self.turns += 1
        self.histories.append(conversation_history)
        self._session_db.try_acquire_session_turn_lease(self.session_id, f'holder-{self.turns}')
        messages = list(conversation_history or [])
        messages.append({'role': 'user', 'content': message})
        if self.turns == 1:
            return self.first_turn(self, messages, conversation_history)
        messages.append({'role': 'assistant', 'content': 'done'})
        self.flush(messages, conversation_history)
        return {'completed': True, 'final_response': 'done', 'messages': messages}


FAILED = {'failed': True, 'failure_retryable': True, 'failure_reason': 'timeout', 'error': 'owner_unavailable'}


def stalled_turn(agent, messages, history):
    """The owner stops answering after the first row: one save is journaled, later ones refused."""
    agent.flush(messages, history)                                     # 'work' lands
    messages.append({'role': 'assistant', 'content': 'A-call'})
    agent.owner.down = 1
    agent.flush(messages, history)                                     # journaled, pending
    messages += [{'role': 'tool', 'content': 'A-result'}, {'role': 'assistant', 'content': 'B'}]
    agent.flush(messages, history)                                     # sticky: never journaled
    return dict(FAILED, messages=messages)


def provider_failed_turn(agent, messages, history):
    """A provider failure with the store healthy: every row saved, nothing pending."""
    messages.append({'role': 'assistant', 'content': 'A-call'})
    agent.flush(messages, history)
    return dict(FAILED, failure_reason='provider', error='provider', messages=messages)


@pytest.fixture
def run(tmp_path, monkeypatch):
    monkeypatch.setenv('HERMES_HOME', str(tmp_path / 'home'))
    monkeypatch.setenv('HERMES_KANBAN_HOME', str(tmp_path / 'home'))  # never the shared board root
    monkeypatch.setattr('agent.skill_commands.build_preloaded_skills_prompt', lambda *a, **k: ('', [], []))

    def go(first_turn, attempts=1, before_recovery=None):
        owner = Owner()

        def loop(turn_fn, get_result, **_):
            made = 0
            while made < attempts and get_result().get('failed'):
                made += 1
                if before_recovery:
                    before_recovery(owner, made)
                turn_fn(f'[System: recovery nudge {made}]')
            return made
        monkeypatch.setattr('agent.kanban_turn_recovery.recover_failed_kanban_turns', loop)
        store = RuntimeSessionStore(owner, {'session_id': 's1', 'execution_id': 'w', 'epoch': 1},
                                    str(tmp_path / 'outbox'))
        agent = Agent(store, owner, first_turn)
        context = {'task_id': 't_test', 'skills': [], 'context': '', 'goal_mode': False}
        result = session_kanban._run_task_turns(agent, {'text': 'work'}, [], context)
        return result, agent, owner, store
    return go


def contents(messages):
    return [m['content'] for m in messages]


def test_recovery_resumes_from_saved_transcript_and_drops_no_message(run):
    result, _agent, owner, store = run(stalled_turn)
    assert result['final_response'] == 'done'
    assert store.failure is None and store.journal['pending'] == []
    # The model's context in the recovery turn is exactly what was saved: no row the model saw
    # is missing from the transcript (resuming from memory would show A-result and B, never saved).
    assert contents(result['messages']) == contents(owner.transcript)
    assert contents(owner.transcript) == ['work', 'A-call', '[System: recovery nudge 1]', 'done']
    assert owner.history_reads == 1


def test_recovery_attempt_counts_failed_while_owner_still_away(run):
    def owner_still_away(owner, _attempt):
        owner.down = 10 ** 6
    result, agent, owner, store = run(stalled_turn, attempts=3, before_recovery=owner_still_away)
    assert result['failed'] is True and result['failure_retryable'] is True
    assert result['failure_reason'] == 'timeout'
    assert agent.turns == 1                      # no recovery turn entered the model
    assert store.failure == 'owner_unavailable'
    assert [e['sequence'] for e in store.journal['pending']] == [3]   # the lost save is kept
    assert contents(owner.transcript) == ['work']


def test_recovery_history_read_losing_owner_counts_failed_without_crash(run):
    def owner_drops_on_read(owner, _attempt):
        owner.down_on_history = 1
    result, agent, owner, store = run(stalled_turn, attempts=1, before_recovery=owner_drops_on_read)
    assert result['failed'] is True and result['failure_retryable'] is True
    assert agent.turns == 1
    assert store.failure == 'owner_unavailable'
    assert contents(owner.transcript) == ['work', 'A-call']    # the replayed save landed once


def test_recovery_without_store_failure_keeps_in_memory_history(run):
    result, agent, owner, _store = run(provider_failed_turn)
    assert result['final_response'] == 'done'
    assert owner.history_reads == 0                          # no reload when nothing was refused
    assert contents(agent.histories[1]) == ['work', 'A-call']
    assert contents(owner.transcript) == contents(result['messages'])
