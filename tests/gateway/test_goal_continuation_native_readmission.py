"""/goal continuations on a Discord thread keep running after the Discord adapter reconnects mid-turn.

Live shape (multiplex_profiles: true, one Discord bot): a goal turn admitted to the session
authority's durable FIFO runs for minutes; the Discord gateway WebSocket goes unhealthy and the
reconnect watcher publishes a NEW adapter instance in ``runner.adapters``. The executing turn's
source still names the retired instance as its receiving transport. When the turn ends, the /goal
judge asks to continue and the synthetic continuation is built from that source:

* it is queued on the replacement's pending slot, which no task drains (the retired adapter's task
  owns the session and only drains its own slot), so the loop stalls; and
* when the next human message on the replacement finally drains it, native admission refuses it:
  ``capture_provenance`` finds the source's receiving adapter is no longer registered
  (``AuthorityRefusal('not_found')``, session_ingress_context.py).

Real GatewayRunner, DiscordAdapter, SessionAuthority and drain over SQLite; the agent turn and the
goal judge's verdicts are stand-ins (no model, no network).
"""
from pathlib import Path

import pytest

from tests.waiting import async_wait_until

CONTINUE = '[Continuing toward your standing goal]\nGoal: finish the release notes'


class _Judge:
    """Two "continue" verdicts, then done: the loop must run exactly two continuations alone."""

    def __init__(self, budget):
        self.budget = budget

    def is_active(self):
        return self.budget > 0

    def evaluate_after_turn(self, final, **_):
        self.budget -= 1
        return {'should_continue': True, 'message': '', 'continuation_prompt': CONTINUE}


def _discord(runner, monkeypatch, sent, token='fixture-token'):
    from gateway.config import PlatformConfig
    from gateway.platforms.base import SendResult
    from plugins.platforms.discord.adapter import DiscordAdapter

    adapter = DiscordAdapter(PlatformConfig(enabled=True, token=token, typing_indicator=False))

    async def send(chat_id, content, reply_to=None, metadata=None):
        sent.append((adapter, content))
        return SendResult(success=True, message_id=f's{len(sent)}')
    monkeypatch.setattr(adapter, 'send', send)
    adapter.gateway_runner = runner
    runner._wire_adapter_handlers(adapter)
    return adapter


def _record_errors(adapter, errors):
    handler = adapter._message_handler

    async def recording(event):
        try:
            return await handler(event)
        except Exception as exc:
            errors.append(repr(exc))
            raise
    adapter._message_handler = recording


@pytest.fixture
def rig(tmp_path, monkeypatch):
    from gateway.config import GatewayConfig
    from gateway.run import GatewayRunner
    from gateway.runtime_ownership import process_ownership
    from persistence_assembly import close_stores_under

    root = tmp_path / '.hermes'
    root.mkdir(mode=0o700)
    monkeypatch.setattr(Path, 'home', lambda: tmp_path)
    monkeypatch.setenv('HERMES_HOME', str(root))
    monkeypatch.setenv('DISCORD_ALLOWED_USERS', '42')
    config = GatewayConfig()
    config.multiplex_profiles = True
    config._runtime_profile_homes = (('default', root),)
    runner = GatewayRunner(config)
    process_ownership.reserve([root])
    yield runner
    for authority in list(getattr(runner, 'session_authorities', []) or []):
        close_stores_under(authority.persistence.scope.profile_dir)
    process_ownership.release(root)


async def _goal_loop(runner, monkeypatch, *, reconnect_during_first_turn, replacement_token='fixture-token',
                     rewrite=False, until_judged=False):
    from gateway.config import Platform
    from gateway.platforms.event import MessageEvent
    from gateway.run_runtime import initialize_gateway_runtime
    from gateway.session_ingress import executing_admission
    from gateway.session_results import execution_result

    await initialize_gateway_runtime(runner)
    monkeypatch.setattr(runner, '_read_user_config', dict)
    if rewrite:
        # A plugin's ``pre_gateway_dispatch`` text rewrite: it keeps the event's source object.
        async def hook(name, **kwargs):
            if name != 'pre_gateway_dispatch':
                return []
            return [{'action': 'rewrite', 'text': '[routed] ' + kwargs['event'].text}]
        monkeypatch.setattr('hermes_cli.lifecycle.ainvoke_hook', hook)
    sent, errors, turns = [], [], []
    first = _discord(runner, monkeypatch, sent)
    runner.adapters = {Platform.DISCORD: first}
    _record_errors(first, errors)
    replacement = None

    async def turn(event, source, quick_key, run_generation):
        nonlocal replacement
        turns.append((event.text, executing_admission.get()))
        if reconnect_during_first_turn and len(turns) == 1:
            # The reconnect watcher's publish (``_install_reconnected_adapter``), mid-turn.
            replacement = _discord(runner, monkeypatch, sent, token=replacement_token)
            _record_errors(replacement, errors)
            runner._publish_primary_adapter(Platform.DISCORD, replacement)
        result = {'final_response': f'progress {len(turns)}', 'messages': []}
        captured = execution_result.get()
        if captured is not None:
            captured['result'] = result
        return result['final_response']
    monkeypatch.setattr(runner, '_handle_message_with_agent', turn)
    judge = _Judge(2)

    async def manager(session_entry, label, module, load):
        return judge if module == 'goals' else None
    monkeypatch.setattr(runner, '_post_turn_manager', manager)
    judged, continue_after_turn = [], runner._post_turn_goal_continuation

    async def continuation(**kwargs):
        await continue_after_turn(**kwargs)  # the judge's verdict, then the continuation's enqueue
        judged.append(True)
    monkeypatch.setattr(runner, '_post_turn_goal_continuation', continuation)

    # An ordinary human message in a Discord thread, built by the adapter as on_message does.
    source = first.build_source(
        chat_id='9001', chat_type='thread', user_id='42', user_name='alice', thread_id='9001',
        guild_id='7001', parent_chat_id='8001', message_id='m1')
    await first.handle_message(MessageEvent(text='keep going on the release notes', source=source,
                                            message_id='m1'))
    if until_judged:
        # Expecting nothing further: the first verdict's enqueue path has finished and the retired
        # adapter's task has ended, so anything that would continue the goal is already queued.
        await async_wait_until(lambda: judged and not first._session_tasks, timeout=20,
                               what='the first goal verdict and the end of its turn')
    else:
        await async_wait_until(lambda: len(turns) >= 3 or errors, timeout=20,
                               what='two automatic goal continuations')
    return turns, errors, replacement


@pytest.mark.asyncio
async def test_two_goal_continuations_run_without_a_human_turn(rig, monkeypatch):
    turns, errors, _ = await _goal_loop(rig, monkeypatch, reconnect_during_first_turn=False)
    assert errors == []
    assert turns == [('keep going on the release notes', True), (CONTINUE, True), (CONTINUE, True)]


@pytest.mark.asyncio
@pytest.mark.parametrize('rewrite', [False, True], ids=['no-hook', 'same-source-rewrite'])
async def test_goal_continuations_survive_a_discord_reconnect_mid_turn(rig, monkeypatch, rewrite):
    turns, errors, replacement = await _goal_loop(rig, monkeypatch, reconnect_during_first_turn=True,
                                                  rewrite=rewrite)
    assert replacement is not None and rig.adapters[replacement.platform] is replacement
    assert errors == [], errors
    # Both continuations were admitted natively (executed by the authority drain), no human turn.
    prefix = '[routed] ' if rewrite else ''
    assert turns == [(prefix + 'keep going on the release notes', True),
                     (prefix + CONTINUE, True), (prefix + CONTINUE, True)]


@pytest.mark.asyncio
async def test_a_reconnect_under_another_bot_credential_does_not_continue_the_goal(rig, monkeypatch):
    # The bot token changed across the reconnect: the admitted provenance names another connector,
    # so the continuation is never re-bound to the new bot (restore_provenance: profile_mismatch).
    turns, errors, replacement = await _goal_loop(rig, monkeypatch, reconnect_during_first_turn=True,
                                                  replacement_token='rotated-token', until_judged=True)
    assert errors == [], errors
    assert turns == [('keep going on the release notes', True)]
    assert replacement._pending_messages == {}
