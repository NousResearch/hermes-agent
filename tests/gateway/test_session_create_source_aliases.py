"""A wire client's own name for the Desktop surface creates a ``gui`` session (#143653).

Shipped clients speak ``session.create`` directly (the Hermes-Relay mobile app sends ``source: "webui"``),
so no CLI-side sanitizing reaches them: the closed create contract refused every chat they started.
"""
import pytest
from persistence_assembly import close_stores_under

from tests.gateway.test_session_client_env import _home, _owner


@pytest.mark.asyncio
async def test_desktop_surface_aliases_create_gui_sessions_and_other_labels_stay_refused(tmp_path, monkeypatch):
    from gateway.session_policy import restore_policy
    home = _home(tmp_path)
    owner, connection = await _owner(home, monkeypatch)
    try:
        replies = {}
        for source in ('webui', 'desktop', 'gui', 'kanban'):
            replies[source] = await connection.dispatch({'id': source, 'method': 'session.create', 'params': {
                'request_id': source, 'source': source, 'cwd': str(home), 'toolsets': []}})
        for source in ('webui', 'desktop', 'gui'):
            assert 'result' in replies[source], replies[source]
            session_id = replies[source]['result']['session_id']
            policy = restore_policy(owner.persistence.bindings.receipt(session_id).policy)
            assert (policy.source, policy.platform) == ('gui', 'desktop')
        assert replies['kanban']['error']['data'] == {'reason': 'invalid_params', 'fields': ['source']}
        # A SUBSET of the Hermes-Relay app's frame (``GatewayChatClient.kt``): its ``cols``/``source``/``title``
        # keys. ``cols`` is typed like session.resume's. The full frame also sends ``reasoning_effort`` and
        # ``fast``, which the contract does not declare and still refuses (``reasoning_effort`` pinned below).
        relay_subset = await connection.dispatch({'id': 'relay', 'method': 'session.create', 'params': {
            'cols': 80, 'source': 'webui', 'title': 'Relay chat'}})
        assert 'result' in relay_subset, relay_subset
        for extra, problem in (({'cols': 'wide'}, 'cols'), ({'reasoning_effort': 'high'}, 'reasoning_effort')):
            refused = await connection.dispatch({'id': problem, 'method': 'session.create', 'params': {
                'source': 'webui', 'cwd': str(home), 'toolsets': [], **extra}})
            assert refused['error']['data'] == {'reason': 'invalid_params', 'fields': [problem]}, refused
    finally:
        await connection.close()
        close_stores_under(owner.persistence.scope.profile_dir)
