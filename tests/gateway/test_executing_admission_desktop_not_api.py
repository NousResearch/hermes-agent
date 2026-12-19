"""A remounted Desktop viewer turn executes as viewer text, never as an internal API turn.

``session_desktop_recovery`` rebuilds a cold Desktop row as an API-family source, but its
admissions are plain viewer text carrying no ``api_turn_v1`` family marker. Keying the executing
branch on ``Platform.API_SERVER`` alone stamps that turn ``event.internal`` and strips
``allow_gateway_control``: internal turns skip the global emergency-stop notice and the
external-drain refusal, drop the ``_claimed_owner`` fence, and record notice replies as failed API
receipts. Only an admission that actually carries ``api_turn_v1`` is an API turn.
"""
from types import SimpleNamespace

import pytest

from gateway.config import Platform
from gateway.session_authority import admission_row
from gateway.session_contract import SessionActor, Submission
from gateway.session_ingress import execute_admission
from tests.fixtures.storage_seed import seed_session
from tests.gateway.session_claims import claim

SID = '20261030_090000_deskrow'
ACTOR = SessionActor('basic:admin', 'default', frozenset({'session:read', 'session:submit'}), 'socket')


def _capture(owner):
    """A ``_handle_message`` that records the trust flags ``execute_admission`` stamped."""
    seen = {}

    async def handle(event):
        from gateway.session_results import execution_result
        seen.update(internal=event.internal, allow_gateway_control=event.allow_gateway_control,
                    claimed_owner=getattr(event, '_claimed_owner', None))
        captured = execution_result.get()
        if captured is not None:
            captured['result'] = {'final_response': 'ok'}
        return 'ok'

    owner.runner._handle_message = handle
    return seen


@pytest.fixture
def desktop(owner, monkeypatch):
    """The owner's store holds a cold Desktop row, mounted as recovery rebuilds it."""
    from gateway.session_desktop_recovery import restore_desktop_session

    monkeypatch.setattr(owner, '_schedule', lambda ref: None)  # the test claims and executes itself
    # The API-family source has an adapter, as it does in production (the cold route is rebuilt
    # under the API listener); it must not by itself make a markerless row an API turn.
    owner.runner._adapter_for_source = lambda source: SimpleNamespace(gateway_runner=owner.runner)
    seed_session(owner.persistence, SID, 'desktop', user_id=ACTOR.subject, profile_name='default')
    ref = restore_desktop_session(owner, SID)
    assert owner.sessions[SID].source.platform == Platform.API_SERVER
    return ref


@pytest.mark.asyncio
async def test_a_desktop_viewer_turn_is_not_an_api_turn(owner, desktop):
    """Markerless viewer text keeps viewer trust: not internal, control intact, claim fenced."""
    receipt = await owner.submit(ACTOR, Submission('viewer-1', desktop, {'text': 'hello'}, 'queue'))
    admitted = admission_row(owner.persistence.admissions.get(admission_id=receipt.admission_id))
    row = claim(owner, desktop, admitted)
    assert 'api_turn_v1' not in row['payload']

    seen = _capture(owner)
    assert await execute_admission(owner, desktop, row) == 'ok'

    assert seen['internal'] is False
    assert seen['allow_gateway_control'] is True
    assert seen['claimed_owner'] == (desktop.session_id, row['generation'])


@pytest.mark.asyncio
async def test_an_api_admission_still_runs_as_an_internal_api_turn(owner, api):
    """The marker keeps the existing API branch: internal, gateway control stripped."""
    from gateway.session_api_turn import admit_api_turn

    _, ref, row = admit_api_turn(api, session_id='api-turn', user_message='hello', conversation_history=[])
    row = claim(owner, ref, row)
    assert 'api_turn_v1' in row['payload']

    seen = _capture(owner)
    assert await execute_admission(owner, ref, row) == 'ok'

    assert seen['internal'] is True
    assert seen['allow_gateway_control'] is False
    assert seen['claimed_owner'] is None


@pytest.mark.asyncio
async def test_a_markerless_ws_submit_on_a_live_api_session_still_runs_as_api(owner):
    """A viewer's ``prompt.submit`` onto a conversation API traffic bound carries no marker either,
    and keeps the API branch (``test_api_authority_execution``: it runs on the selected agent)."""
    from gateway.session import SessionSource

    owner.runner._schedule = lambda ref: None  # the test claims and executes itself
    owner.runner._adapter_for_source = lambda source: SimpleNamespace(gateway_runner=owner.runner)
    source = SessionSource(platform=Platform.API_SERVER, chat_id='api-shared', user_id=ACTOR.subject)
    ref = owner.register(source)  # the live entry API traffic publishes, not a cold Desktop mount
    receipt = await owner.submit(ACTOR, Submission('ws-shared', ref, {'text': 'WS_SHARED'}, 'queue'))
    row = claim(owner, ref, admission_row(owner.persistence.admissions.get(admission_id=receipt.admission_id)))
    assert 'api_turn_v1' not in row['payload']

    seen = _capture(owner)
    assert await execute_admission(owner, ref, row) == 'ok'

    assert seen['internal'] is True
    assert seen['allow_gateway_control'] is False
