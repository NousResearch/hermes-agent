"""A turn the gateway's own shutdown interrupted is left unsettled for the next boot to resume; a
user's Stop, a cron run, or a profile with ``desktop.auto_continue.enabled: false`` settles as before."""
from types import SimpleNamespace

import pytest

from gateway.run import _INTERRUPT_REASON_GATEWAY_RESTART, _INTERRUPT_REASON_GATEWAY_SHUTDOWN
from gateway.session_crash_resume import left_for_boot_resume
from persistence.authority.vocabulary import CRON_PRINCIPAL_ID


@pytest.mark.parametrize('cause, principal, config, expected', [
    (_INTERRUPT_REASON_GATEWAY_SHUTDOWN, 'uid:1', '', True),
    (_INTERRUPT_REASON_GATEWAY_RESTART, 'uid:1', '', True),
    (None, 'uid:1', '', False),  # a user's Stop records no gateway cause
    ('Stop requested', 'uid:1', '', False),
    (_INTERRUPT_REASON_GATEWAY_SHUTDOWN, CRON_PRINCIPAL_ID, '', False),
    (_INTERRUPT_REASON_GATEWAY_SHUTDOWN, 'uid:1', 'desktop:\n  auto_continue:\n    enabled: false\n', False),
])
def test_only_a_shutdown_interrupt_is_left_for_the_boot_resume(tmp_path, cause, principal, config, expected):
    (tmp_path / 'config.yaml').write_text(config)
    authority = SimpleNamespace(persistence=SimpleNamespace(scope=SimpleNamespace(profile_dir=tmp_path)))
    row = {'admission_id': 'a1', 'principal_id': principal, 'payload': {'text': 'hi'}}
    captured = {'result': {'interrupted': True, 'interrupt_message': cause}}
    assert left_for_boot_resume(authority, row, captured) is expected


@pytest.mark.parametrize('stored_before', [True, False])
def test_a_resumed_turn_never_stores_its_note_as_a_user_message(stored_before):
    """The model gets the recovery note; the stored row is a resume notice (rendered as a timeline
    line, not a user bubble) or, when the dead turn never stored it, the person's own request."""
    from gateway.session_crash_resume import crash_resume_message
    from gateway.session_crash_resume import crash_resume_scope
    # Identity, not text: the turn's own row is the one stored under its admission id.
    history = [{'role': 'user', 'content': 'fix the build', 'message_id': 'adm-1'}] if stored_before else [
        {'role': 'user', 'content': 'fix the build', 'message_id': 'an-earlier-turn'}]
    with crash_resume_scope({'text': 'fix the build', 'crash_resume_v1': {'attempt': 1}}, 'adm-1'):
        model, stored, kind = crash_resume_message(None, 'fix the build', interactive=True, history=history)
    assert model.startswith('[System note: The previous turn was interrupted')
    assert (stored, kind) == ((model, 'auto_continue') if stored_before else ('fix the build', None))
