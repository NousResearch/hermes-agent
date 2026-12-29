"""Header-less Chat Completions chats that open alike are kept apart by ``X-Hermes-Session-Key``.

Without ``X-Hermes-Session-Id`` the session comes from the conversation's opening. A frontend that
serves several users names each one with the session key, so equal openings under different keys
are different conversations; a chat without a key keeps the id it always had.
"""
import hashlib

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

_API_KEY = 'chat-session-key-fixture'
_OPENING = [{'role': 'system', 'content': 'be brief'}, {'role': 'user', 'content': 'hi'}]


@pytest.mark.asyncio
async def test_equal_openings_under_different_session_keys_get_their_own_sessions(api, owner):
    async def handle(event):
        from gateway.session_results import execution_result
        execution_result.get()['result'] = {'final_response': 'answer', 'messages': []}
        return 'answer'

    api._api_key = _API_KEY
    owner.runner._handle_message = handle
    app = web.Application()
    app.router.add_post('/v1/chat/completions', api._handle_chat_completions)

    async with TestClient(TestServer(app)) as client:
        async def session_of(messages, user=None):
            headers = {'Authorization': 'Bearer ' + _API_KEY}
            if user:
                headers['X-Hermes-Session-Key'] = user
            response = await client.post('/v1/chat/completions', json={'messages': messages}, headers=headers)
            assert response.status == 200, await response.text()
            return response.headers['X-Hermes-Session-Id']

        alice, bob, unkeyed = [await session_of(_OPENING, user) for user in ('alice', 'bob', None)]
        assert len({alice, bob, unkeyed}) == 3
        assert unkeyed == 'api-' + hashlib.sha256(b'be brief\nhi').hexdigest()[:16]
        assert all(owner.persistence.sessions.get(sid) is not None for sid in (alice, bob, unkeyed))

        # Later turns resend the opening and stay on the session of their own key.
        later = [*_OPENING, {'role': 'assistant', 'content': 'answer'}, {'role': 'user', 'content': 'next'}]
        assert [await session_of(later, user) for user in ('alice', 'bob', None)] == [alice, bob, unkeyed]


def test_session_key_and_routed_profile_both_separate_the_id():
    from gateway.platforms.api_server import _derive_chat_session_id
    ids = {_derive_chat_session_id('sys', 'hello', profile, key)
           for profile in (None, 'research') for key in (None, 'alice', 'bob')}
    assert len(ids) == 6
