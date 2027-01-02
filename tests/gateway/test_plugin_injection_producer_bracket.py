"""A plugin injection committed through the session authority must carry the producer-delivery seam.

The drain runs an admitted injection — the adapter task never brackets it — so only rows
``mark_producer_admission`` registered (which requires ``_producer_delivery``) get the
executor's processing bracket: the typing indicator and the processing hooks. Without the
stamp an injected turn runs unbracketed: no "typing…" reaches the chat for its whole
duration, and the resume/catch-up turns a plugin injects are exactly those.
"""
import pytest

from tests.waiting import async_wait_until


@pytest.mark.asyncio
async def test_a_plugin_injection_is_marked_for_the_executor_bracket(tmp_path, monkeypatch):
    from gateway.config import GatewayConfig
    from gateway.run import GatewayRunner
    from gateway.session_authority import initialize_session_authority
    from gateway.session_contract import SessionActor, Submission
    from gateway.session_local import create_local_session

    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    runner = GatewayRunner(GatewayConfig(sessions_dir=tmp_path / 'sessions'))
    authority = await initialize_session_authority(runner, profile_id='default', instance_id='owner')
    seen = []

    async def answer(event):
        seen.append(event.text)
        return 'ok'

    monkeypatch.setattr(runner, '_handle_message', answer)
    try:
        viewer = SessionActor('test-owner', 'default', frozenset(
            {'session:create', 'session:submit', 'session:read'}), 'viewer')
        ref = create_local_session(authority, viewer, dict(
            request_id='gui', source='gui', model='fixture', toolsets=[]))
        live = authority.sessions[ref.session_id]
        await authority.attach(viewer, ref)
        entry = runner.session_store.lookup_by_session_key(live.route)
        assert entry is not None
        adapter = runner._adapter_for_source(live.source)
        await authority.submit(viewer, Submission('typed', ref, {'text': 'typed by a person'}, 'queue'))
        await async_wait_until(lambda: 'typed by a person' in seen, timeout=10, what="the person's turn")

        admitted_events = []
        original_admit = authority.admit_automation

        async def spy(adm_adapter, event, identity, *args, **kwargs):
            admitted_events.append(event)
            return await original_admit(adm_adapter, event, identity, *args, **kwargs)

        monkeypatch.setattr(authority, 'admit_automation', spy)
        # Built as a dict: the literal session_key=/session_id= kwargs would be mangled.
        route_kwargs = {"session_key": live.route, "session_id": entry.session_id}
        assert await runner._admit_plugin_injection(
            adapter, live.source, content='plugin injection', plugin_id='desk',
            **route_kwargs) is True

        event = admitted_events[-1]
        # The seam the webhook and busy-followup paths already stamp: it is what makes the
        # drain's ``producer_turn`` open the typing/processing bracket for this row.
        assert event._producer_delivery is True
        # Committed and registered in the same step (``mark_producer_admission``), before the
        # drain task can run: the executor will bracket the row when it starts.
        assert authority.producer_turns, "the admitted row was not registered for executor bracketing"

        await async_wait_until(lambda: 'plugin injection' in seen, timeout=10, what='the injected turn')
    finally:
        runner.session_store.close_all_db_handles()