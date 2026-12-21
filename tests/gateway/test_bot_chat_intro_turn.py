"""The Bot Chat's self-introduction is the server's turn, not the user's: the fact rides its admission
(request id) into the turn, in process and in a managed worker, per turn and never on the agent. Its
display and serialization stay those of a prompt."""
import json
import os
from types import SimpleNamespace

import pytest

from gateway.session_intro import (BOT_CHAT_INTRO_REQUEST, bind_intro_turn, bot_chat_intro_turn, intro_request_id,
                                   intro_turn_scope, is_intro_admission, reset_intro_turn)


def _policy(tmp_path):
    from gateway.session_local import _bypass_policy
    return _bypass_policy({'cwd': str(tmp_path), 'model': 'safe-fixture', 'provider': 'custom',
                           'base_url': 'http://127.0.0.1:9/v1', 'ignore_user_config': True}, private_secrets={})


def test_only_the_servers_intro_admission_is_the_intro():
    assert intro_request_id('sid') == f'{BOT_CHAT_INTRO_REQUEST}sid'
    assert is_intro_admission({'request_id': 'bot-chat-intro:sid', 'payload': {'text': 'Hey, tell me about yourself!'}})
    # The same words a person typed are their own turn.
    assert not is_intro_admission({'request_id': 'req-42', 'payload': {'text': 'Hey, tell me about yourself!'}})
    assert not is_intro_admission({'payload': {'text': 'hi'}})


def test_the_flag_is_per_turn_never_left_behind():
    assert bot_chat_intro_turn() is False
    token = bind_intro_turn(True)
    assert bot_chat_intro_turn() is True
    reset_intro_turn(token)
    assert bot_chat_intro_turn() is False
    with intro_turn_scope(True):
        assert bot_chat_intro_turn() is True
    assert bot_chat_intro_turn() is False


def test_a_managed_worker_turn_carries_it_and_binds_it_for_that_turn_only(tmp_path, monkeypatch):
    from agent.managed_worker import validate_bootstrap
    from gateway import session_managed_worker as smw

    monkeypatch.setattr('gateway.session_policy.launch_key', lambda authority, policy: None)
    live = SimpleNamespace(source=SimpleNamespace(user_id='u', chat_id='c'), route='route')
    authority = SimpleNamespace(sessions={'sid': live}, runner=None, profile_id=str(tmp_path))
    scope = {'profile_id': str(tmp_path), 'session_id': 'sid', 'execution_id': 'admission-worker:x', 'generation': 1,
             'pid': os.getpid(), 'birth': 0, 'secret': 's', 'epoch': 1}
    text = 'Hey, tell me about yourself!'
    intro = smw._bootstrap(authority, SimpleNamespace(session_id='sid'),
                           {'request_id': intro_request_id('sid'), 'payload': {'text': text}}, _policy(tmp_path), scope)
    person = smw._bootstrap(authority, SimpleNamespace(session_id='sid'),
                            {'request_id': 'req-1', 'payload': {'text': text}}, _policy(tmp_path), scope)
    turn = lambda frame: json.loads(frame['policy']['request_json'])['turn_v1']
    assert turn(intro)['bot_chat_intro'] is True and 'bot_chat_intro' not in turn(person)
    assert intro['text'] == person['text'] == text  # stored and shown as the same prompt
    for frame in (intro, person):
        validate_bootstrap(json.loads(json.dumps(frame)))
    with smw.worker_turn_scope(intro):
        assert bot_chat_intro_turn() is True
    assert bot_chat_intro_turn() is False
    with smw.worker_turn_scope(person):
        assert bot_chat_intro_turn() is False
    bad = json.loads(json.dumps(intro))
    request = json.loads(bad['policy']['request_json'])
    request['turn_v1']['bot_chat_intro'] = 'yes'
    bad['policy']['request_json'] = json.dumps(request)
    with pytest.raises(ValueError):
        with smw.worker_turn_scope(bad):
            pass
