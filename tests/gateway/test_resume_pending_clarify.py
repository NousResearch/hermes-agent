"""The legacy ``pending_clarify`` projection and its wire contract.

``gateway/session_pending_clarify.py::pending_clarify_payload`` turns the first waiting clarify
prompt of the live controls snapshot into the map older clients restore a card from, and the key
is declared on both resume contracts (``LiveSessionSnapshot`` and the canonical
``CanonicalSnapshot``, which forbids extra keys). Regression for #139189.
"""
import pytest
from pydantic import ValidationError

from gateway.session_pending_clarify import pending_clarify_payload
from tui_gateway.contracts.canonical_sessions import CanonicalSnapshot
from tui_gateway.contracts.registry import CANONICAL_METHODS
from tui_gateway.contracts.sessions import LiveSessionSnapshot, PendingClarify

SID = 'local-session'


def _prompt(prompt_id='p-1', generation=3, **extra):
    return {'kind': 'clarify', 'prompt_id': prompt_id, 'execution_generation': generation,
            'question': 'Which path?', 'choices': ['short', 'safe'], 'multi_select': False,
            'timeout_s': 600.0, **extra}


def _errors(payload, model=CanonicalSnapshot):
    try:
        model.model_validate(payload)
    except ValidationError as exc:
        return exc.errors()
    return []


def _extra_forbidden(errors, key):
    return [e for e in errors if e.get('type') == 'extra_forbidden' and e.get('loc', ('',))[0] == key]


def test_a_pending_clarify_projects_to_the_legacy_shape():
    assert pending_clarify_payload([_prompt()], SID) == {
        'clarify_id': 'p-1', 'request_id': 'p-1', 'session_id': SID, 'question': 'Which path?',
        'choices': ['short', 'safe'], 'multi_select': False, 'execution_generation': 3,
        'timeout_s': 600.0}


def test_the_card_id_is_the_prompt_id_and_keeps_its_generation():
    payload = pending_clarify_payload([_prompt('p-9', 12)], SID)
    assert payload['clarify_id'] == payload['request_id'] == 'p-9'
    assert payload['execution_generation'] == 12


def test_nothing_waiting_projects_nothing():
    assert pending_clarify_payload([], SID) is None
    assert pending_clarify_payload(None, SID) is None


def test_an_approval_is_never_projected():
    approval = {'kind': 'approval', 'prompt_id': 'a-1', 'execution_generation': 2,
                'command': 'rm -rf build'}
    assert pending_clarify_payload([approval], SID) is None


def test_malformed_entries_are_skipped_and_the_first_question_wins():
    prompts = [{'kind': 'clarify', 'execution_generation': 1}, 'not-a-prompt', _prompt('second', 4)]
    payload = pending_clarify_payload(prompts, SID)
    assert payload['clarify_id'] == 'second' and payload['execution_generation'] == 4


def test_a_prompt_without_choices_still_projects_a_question():
    payload = pending_clarify_payload([_prompt(choices=None, multi_select=None, timeout_s=None)], SID)
    assert payload['choices'] == [] and payload['multi_select'] is False
    assert 'timeout_s' not in payload


def test_the_resume_result_model_is_the_canonical_snapshot():
    assert CANONICAL_METHODS['session.resume'].result is CanonicalSnapshot


def test_the_resume_contract_carries_the_legacy_map():
    payload = pending_clarify_payload([_prompt()], SID)
    snapshot = LiveSessionSnapshot.model_validate({'session_id': SID, 'message_count': 0,
                                                   'messages': [], 'info': {}, 'pending_clarify': payload})
    assert snapshot.pending_clarify.clarify_id == 'p-1'
    assert snapshot.pending_clarify.choices == ['short', 'safe']


def test_the_key_is_not_an_extra_on_the_canonical_wire():
    card = pending_clarify_payload([_prompt()], SID)
    assert _extra_forbidden(_errors({'session_id': SID, 'pending_clarify': card}), 'pending_clarify') == []
    assert _extra_forbidden(_errors({'session_id': SID, 'pending_clarify_typo': {}}), 'pending_clarify_typo')


def test_an_idle_resume_stays_clean():
    assert _extra_forbidden(_errors({'session_id': SID}), 'pending_clarify') == []
    snapshot = LiveSessionSnapshot.model_validate({'session_id': SID, 'message_count': 0,
                                                   'messages': [], 'info': {}})
    assert snapshot.pending_clarify is None


@pytest.mark.parametrize('key', ['clarify_id', 'request_id', 'session_id', 'question', 'choices',
                                 'multi_select', 'execution_generation'])
def test_the_card_keeps_every_field_a_client_reads(key):
    card = {'clarify_id': 'p1', 'request_id': 'p1', 'session_id': SID, 'question': 'q?',
            'choices': ['a', 'b'], 'multi_select': False, 'execution_generation': 3, 'timeout_s': 600}
    assert getattr(PendingClarify.model_validate(card), key) is not None
