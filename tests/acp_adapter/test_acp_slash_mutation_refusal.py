"""An editor learns why a typed ``/model`` or a turn failed, not only "Internal error".

A typed ``/model`` the owner refuses is the command's reply, never a failed ACP prompt.

Before, ``/model <name> --provider <unknown>`` failed ``session/prompt`` with JSON-RPC -32603
"Internal error" (``data.details: model_resolution_failed``): the editor showed no reason, and an
editor treating a failed prompt as a provider fault could fail over to a backup model."""
import asyncio

import acp
import pytest

from acp_adapter.gateway_server import GatewayACPAgent
from hermes_cli.gateway_client import GatewayClientError, GatewayRPCError

DETAIL = "Unknown provider 'nosuchprov'."


SNAPSHOT = {'pending': [], 'revision': 3, 'execution_generation': 1, 'last_sequence': 0}


class Owner:
    def __init__(self):
        self.calls = []

    async def rpc(self, method, **params):
        self.calls.append(method)
        if method == 'session.resume':
            return dict(SNAPSHOT)
        if method == 'session.mutate':
            raise GatewayRPCError('model_resolution_failed', code=4001, data={
                'reason': 'model_resolution_failed', 'field': 'model', 'detail': DETAIL})
        raise AssertionError((method, params))


class Editor:
    def __init__(self):
        self.messages = []

    async def session_update(self, *, session_id, update):
        self.messages.append(getattr(getattr(update, 'content', None), 'text', ''))


@pytest.mark.asyncio
async def test_refused_model_pick_is_the_command_reply(tmp_path):
    agent = GatewayACPAgent()
    agent._home = tmp_path
    agent._snapshots['s'] = dict(SNAPSHOT)
    agent._gateway = owner = Owner()
    editor = agent._conn = Editor()
    response = await agent.prompt([acp.text_block('/model nosuch-model --provider nosuchprov')], 's')
    assert response.stop_reason == 'end_turn'
    assert any(DETAIL in text and text.startswith('Model not switched') for text in editor.messages), editor.messages
    assert 'prompt.submit' not in owner.calls
    # The refusal is definitive: a repeat is new work, not a replay of a retained identity.
    assert not agent._mutations.pending


def test_refusal_never_prints_a_key():
    from acp_adapter.gateway_commands import _refused_text
    key = 'sk-live-' + '9f8e7d6c5b4a39281706'
    text = _refused_text('model', 'x', GatewayRPCError('model_resolution_failed', code=4001, data={
        'detail': f"Unknown provider '{key}'. No model detected on x (http://bob:hunter2pass@host/v1)."}))
    assert key not in text and 'hunter2pass' not in text and 'Unknown provider' in text

    # A key typed as the model name reaches the detail lowercased, a form the redactor does not know.
    typed = 'AIza' + 'SyDummyFakeKey1234567890abcdefGHIJ12345'
    text = _refused_text('model', typed, GatewayRPCError('model_resolution_failed', code=4001, data={
        'detail': f"Model `{typed.lower()}` was not found."}))
    assert typed.lower() not in text and text.startswith('Model not switched')


def test_failed_turn_details_never_print_a_key():
    from acp_adapter.gateway_server import _turn_failed
    key = 'sk-live-' + '9f8e7d6c5b4a39281706'
    text = str(_turn_failed({'error_surface': {'layer': 'auth', 'code': 'invalid_provider', 'resets_at': 1.5,
        'provider': key, 'message': f'{key} rejected at http://bob:hunter2pass@host/v1'}}))
    assert key not in text and 'hunter2pass' not in text and '"code": "invalid_provider"' in text and '1.5' in text


@pytest.mark.asyncio
async def test_failed_turn_error_names_the_turns_failure():
    """A failed turn's ACP error carries its ``error_surface`` beside ``details``: an editor can tell
    a plan limit (wait or fail over) from a crash without parsing the reply text."""
    import json
    from acp.schema import TextContentBlock
    from tests.acp_adapter.test_gateway_terminal_projection import agent_with_admission
    agent = agent_with_admission()
    surface = {'layer': 'billing', 'code': 'usage_window', 'retryable': True, 'resets_at': 1765400000.0}
    task = asyncio.create_task(agent.prompt([TextContentBlock(type='text', text='hello')], 's'))
    await asyncio.sleep(0)
    await agent._project({'session_id': 's', 'type': 'message.complete', 'admission_id': 'current', 'payload': {
        'outcome': 'failed', 'text': "You've hit your daily limit", 'error_surface': surface}})
    with pytest.raises(GatewayClientError) as raised:
        await task
    assert json.loads(str(raised.value)) == {'details': 'admitted_turn_failed', 'error_surface': surface}
