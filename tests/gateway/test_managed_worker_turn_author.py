"""A managed worker's turn carries its author so memory providers attribute it like the owner path."""
import json
import os
from types import SimpleNamespace

import pytest


def _policy(tmp_path):
    from gateway.session_local import _bypass_policy
    return _bypass_policy({'cwd': str(tmp_path), 'model': 'safe-fixture', 'provider': 'custom',
                           'base_url': 'http://127.0.0.1:9/v1', 'ignore_user_config': True}, private_secrets={})


def test_bootstrap_frame_carries_the_admitted_author(tmp_path, monkeypatch):
    from gateway import session_managed_worker as smw
    from agent.managed_worker import validate_bootstrap

    monkeypatch.setattr('gateway.session_policy.launch_key', lambda authority, policy: None)
    live = SimpleNamespace(source=SimpleNamespace(user_id='u', chat_id='c'), route='route')
    authority = SimpleNamespace(sessions={'sid': live}, runner=None, profile_id=str(tmp_path))
    ref = SimpleNamespace(session_id='sid')
    scope = {'profile_id': str(tmp_path), 'session_id': 'sid', 'execution_id': 'x', 'generation': 1,
             'pid': os.getpid(), 'birth': 0, 'secret': 's', 'epoch': 1}
    author = {'id': 'bot-7', 'name': 'Seven', 'is_bot': True}
    row = {'payload': {'text': 'hi', 'local_automation_v1': {'turn_author': author}}}
    frame = smw._bootstrap(authority, ref, row, _policy(tmp_path), scope)
    assert frame['turn_author'] == author
    wire = json.loads(json.dumps(frame))
    assert validate_bootstrap(wire) is wire
    plain = smw._bootstrap(authority, ref, {'payload': {'text': 'hi'}}, _policy(tmp_path), scope)
    assert plain['turn_author'] is None
    assert validate_bootstrap(json.loads(json.dumps(plain)))['turn_author'] is None
    for bad in ('bot-7', {}, {'is_bot': True}):
        with pytest.raises(ValueError):
            validate_bootstrap({**wire, 'turn_author': bad})


def test_worker_turn_frames_the_quote_for_the_model_only():
    from gateway.session_display import display_turn_scope
    from gateway.session_kanban import run_worker_turns

    seen = []
    agent = SimpleNamespace(run_conversation=lambda text, **kw: seen.append((text, kw)) or {'final_response': 'ok'})
    reply = {'author': 'assistant', 'excerpt': 'earlier', 'message_id': 'a1'}
    with display_turn_scope('admission-1', {'reply_to': reply}):
        run_worker_turns(agent, {'policy': {'kanban_json': None}, 'text': 'why?', 'turn_author': None}, [])
    text, kw = seen[0]
    assert text.startswith('[Reply context]') and text.endswith('why?')
    assert kw['persist_user_message'] == 'why?'
    assert kw['persist_user_display_metadata'] == {'reply_to': reply}


def test_worker_turn_passes_the_author_to_run_conversation():
    from gateway.session_kanban import run_worker_turns

    seen = []
    agent = SimpleNamespace(run_conversation=lambda text, **kw: seen.append((text, kw)) or {'final_response': 'ok'})
    author = {'id': 'alice', 'name': 'alice', 'is_bot': True}
    run_worker_turns(agent, {'policy': {'kanban_json': None}, 'text': 'hello', 'turn_author': author}, [])
    run_worker_turns(agent, {'policy': {'kanban_json': None}, 'text': 'again', 'turn_author': None}, [])
    assert seen == [('hello', {'conversation_history': [], 'turn_author': author}),
                    ('again', {'conversation_history': []})]



def test_a_cron_report_is_marked_for_the_worker_turn_and_a_dm_naming_the_scheduler_is_not(tmp_path, monkeypatch):
    """#163712: the child's memory hooks must tell a report from a message whose sender chose the
    scheduler's id, so the owner marks the report's turn in the validated bootstrap."""
    from gateway import session_managed_worker as smw
    from gateway.session_kanban import run_worker_turns
    from agent.memory_author import SCHEDULER_AUTHOR, cron_report_turn, memory_turn_author

    monkeypatch.setattr('gateway.session_policy.launch_key', lambda authority, policy: None)
    live = SimpleNamespace(source=SimpleNamespace(user_id='u', chat_id='c'), route='route')
    authority = SimpleNamespace(sessions={'sid': live}, runner=None, profile_id=str(tmp_path))
    scope = {'profile_id': str(tmp_path), 'session_id': 'sid', 'execution_id': 'x', 'generation': 1,
             'pid': os.getpid(), 'birth': 0, 'secret': 's', 'epoch': 1}
    named = {'id': 'cron:scheduler', 'name': 'Daily', 'is_bot': False}
    seen = []
    agent = SimpleNamespace(valid_tool_names=set(), run_conversation=lambda text, **kw: seen.append(
        (kw.get('turn_author'), memory_turn_author(kw.get('turn_author')))) or {'final_response': 'ok'})

    def frame(automation):
        row = {'payload': {'text': 'hi', 'local_automation_v1': automation}}
        return json.loads(json.dumps(smw._bootstrap(authority, SimpleNamespace(session_id='sid'), row, _policy(tmp_path), scope)))

    report = frame({'presentation': 'notice'})
    run_worker_turns(agent, report, [])
    run_worker_turns(agent, frame({'turn_author': named}), [])
    assert seen == [(SCHEDULER_AUTHOR, {**SCHEDULER_AUTHOR, 'is_bot': True}), (named, named)]
    assert cron_report_turn.get() is False
    request = json.loads(report['policy']['request_json'])
    request['turn_v1']['cron_report'] = False
    with pytest.raises(ValueError, match='invalid_managed_worker_bootstrap'):
        run_worker_turns(agent, {**report, 'policy': {**report['policy'], 'request_json': json.dumps(request)}}, [])
