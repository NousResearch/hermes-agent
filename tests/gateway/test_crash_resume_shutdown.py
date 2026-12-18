"""A turn the gateway's own shutdown interrupted is left unsettled for the next boot to resume; a
user's Stop, a cron run, or a profile with ``desktop.auto_continue.enabled: false`` settles as before."""
from types import SimpleNamespace

import pytest

from gateway.run import _INTERRUPT_REASON_GATEWAY_RESTART, _INTERRUPT_REASON_GATEWAY_SHUTDOWN
from gateway.session_crash_resume import left_for_boot_resume
from persistence.authority.vocabulary import CRON_PRINCIPAL_ID
from tests.gateway.restart_test_helpers import make_restart_runner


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


def test_a_crash_resumed_turn_names_the_calls_its_replay_drops(tmp_path):
    """Boot resume of a ledger turn reads the same unrepaired evidence as a resume_pending turn."""
    from gateway.config import GatewayConfig, Platform
    from gateway.run_turn_runner import TurnRunner
    from gateway.session import SessionSource, SessionStore
    from gateway.session_crash_resume import crash_resume_scope
    from gateway.turn_context import TurnContext

    source = SessionSource(platform=Platform.TELEGRAM, chat_id='123', user_id='u1')
    store = SessionStore(sessions_dir=tmp_path, config=GatewayConfig())
    entry = store.get_or_create_session(source)
    sid = entry.session_id
    store.append_to_transcript(sid, {'role': 'user', 'content': 'write it', 'message_id': 'adm-1'})
    store.append_to_transcript(sid, {'role': 'assistant', 'content': '', 'tool_calls': [
        {'id': 'call_write', 'type': 'function', 'function': {'name': 'write_file', 'arguments': '{"path":"t.txt"}'}},
    ]})
    runner, _ = make_restart_runner()
    runner.session_store = store
    try:
        ctx = TurnContext(source=source, session_id=sid, session_key=entry.session_key, message='write it',
                          history=store.load_transcript(sid), user_config={})
        turn = TurnRunner(runner, ctx)
        history, _, _ = turn._load_turn_history(None, False)
        with crash_resume_scope({'text': 'write it', 'crash_resume_v1': {'attempt': 1}}, 'adm-1'):
            turn._prepare_turn_message(history)
        assert ctx.message.startswith('[System note: The previous turn was interrupted')
        assert 'call id call_write)' in ctx.message and 't.txt' in ctx.message
    finally:
        store.close_all_db_handles()
