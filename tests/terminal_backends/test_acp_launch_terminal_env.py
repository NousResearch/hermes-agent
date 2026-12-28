"""Where one ACP turn's launch credentials reach: its own terminal children, and nothing after or beside it."""
from contextvars import copy_context
import threading
from types import SimpleNamespace

import pytest

from gateway.session_acp_launch import ACP_LAUNCH_BINDING, active_launch_env, turn_scope
from gateway.session_context import clear_session_vars, set_session_vars
from terminal_backends.local import _HERMES_PROVIDER_ENV_FORCE_PREFIX, LocalEnvironment
from terminal_backends.process_registry import ProcessRegistry

LAUNCH = {'client': 'buzz-acp', 'env': {'BUZZ_PRIVATE_KEY': 'fixture-launch', 'BUZZ_RELAY_URL': 'wss://a.example.invalid'}}

REF = SimpleNamespace(session_id='s')


@pytest.fixture
def session(monkeypatch):
    """An ACP session bound to its route, in a daemon with another Buzz identity of its own."""
    for name, value in {'BUZZ_PRIVATE_KEY': 'fixture-daemon', 'BUZZ_OTHER': 'fixture-daemon', 'BUZZ_MANAGED_AGENT': '1'}.items():
        monkeypatch.setenv(name, value)
    tokens = set_session_vars(platform='acp', session_key='route')
    yield SimpleNamespace(sessions={REF.session_id: SimpleNamespace(route='route', acp_launch_binding=('binding', LAUNCH))})
    clear_session_vars(tokens)


def _bound(session):
    return turn_scope(session, REF, {ACP_LAUNCH_BINDING: 'binding'})


def _buzz(env):
    return {name: value for name, value in env.items() if name.startswith('BUZZ_')}


def _another_route_gets_nothing():
    set_session_vars(platform='acp', session_key='another-route')
    assert _buzz(ProcessRegistry._spawn_env({})) == {}


def test_background_commands_get_the_turns_values_and_no_other_turn_does(session):
    with _bound(session):
        assert _buzz(ProcessRegistry._spawn_env({})) == LAUNCH['env']
        left_running = copy_context()
        copy_context().run(_another_route_gets_nothing)
    assert _buzz(ProcessRegistry._spawn_env({})) == {}
    assert left_running.run(active_launch_env) is None  # a worker the turn left behind


def test_a_background_delegate_keeps_the_turns_values_until_it_ends(session):
    from agent.subagents import background
    from terminal_backends.process_registry import process_registry
    from tests.waiting import wait_until
    turn_over, seen = threading.Event(), []

    def delegate():
        seen.append(_buzz(ProcessRegistry._spawn_env({})))
        assert turn_over.wait(10)
        seen.append(_buzz(ProcessRegistry._spawn_env({})))
        seen.append(copy_context())
        copy_context().run(_another_route_gets_nothing)
        return {'status': 'completed', 'summary': 'done'}

    background._reset_for_tests()
    try:
        with _bound(session):
            handle = background.dispatch_async_delegation(
                goal='g', context=None, toolsets=None, role='leaf', model='m', session_key='route', runner=delegate)
            assert handle['status'] == 'dispatched'
        assert _buzz(ProcessRegistry._spawn_env({})) == {}
        turn_over.set()
        wait_until(lambda: not process_registry.completion_queue.empty(), timeout=10)
        assert process_registry.completion_queue.get_nowait()['status'] == 'completed'
        assert seen[:2] == [LAUNCH['env'], LAUNCH['env']]
        assert seen[2].run(active_launch_env) is None  # what the delegate left behind
    finally:
        turn_over.set()
        background._reset_for_tests()


@pytest.mark.platforms('posix')
def test_a_shared_terminal_does_not_carry_the_values_into_the_next_turn(session, tmp_path):
    with _bound(session):
        terminal = LocalEnvironment(cwd=str(tmp_path), timeout=30)
        try:
            assert terminal.execute('echo "<$BUZZ_PRIVATE_KEY>"')['output'].strip() == '<fixture-launch>'
        except BaseException:
            terminal.cleanup()
            raise
    try:
        with turn_scope(session, REF, {}):
            assert terminal.execute('echo "<$BUZZ_PRIVATE_KEY$BUZZ_RELAY_URL>"')['output'].strip() == '<>'
        with open(terminal._snapshot_path, encoding='utf-8') as snapshot:
            assert 'fixture-launch' not in snapshot.read()
    finally:
        terminal.cleanup()


@pytest.mark.platforms('posix')
def test_a_shared_terminal_keeps_the_daemons_values_to_native_buzz_sessions(session, tmp_path):
    """One profile, one terminal: what a native session's command had is not in the next session's shell."""
    seen = 'env | grep ^BUZZ_ | sort'
    native = 'BUZZ_MANAGED_AGENT=1\nBUZZ_OTHER=fixture-daemon\nBUZZ_PRIVATE_KEY=fixture-daemon'
    set_session_vars(platform='buzz', session_key='native')
    terminal = LocalEnvironment(cwd=str(tmp_path), timeout=30)
    try:
        assert terminal.execute(seen)['output'].strip() == native
        set_session_vars(platform='acp', session_key='route')
        with _bound(session):
            assert terminal.execute(seen)['output'].split() == [f'{k}={v}' for k, v in LAUNCH['env'].items()]
        set_session_vars(platform='cli', session_key='cli')
        assert terminal.execute(seen)['output'].strip() == ''
        set_session_vars(platform='buzz', session_key='native')
        assert terminal.execute(seen)['output'].strip() == native
    finally:
        terminal.cleanup()


@pytest.mark.platforms('posix')
def test_a_sandbox_plugins_commands_get_none(session, tmp_path):
    from tests.terminal_backends.test_plugin_shell import Box
    with _bound(session):
        terminal = Box().open(cwd=str(tmp_path), timeout=30, scratch=str(tmp_path))
        try:
            assert terminal.execute('echo "<$BUZZ_PRIVATE_KEY>"')['output'].strip() == '<>'
        finally:
            terminal.cleanup()


def test_the_daemons_own_identity_stays_out_of_a_session(session, monkeypatch):
    assert _buzz(ProcessRegistry._spawn_env({})) == {}
    with _bound(session):
        assert _buzz(ProcessRegistry._spawn_env({'BUZZ_CONFIGURED': 'fixture'})) == LAUNCH['env']
    monkeypatch.setattr('terminal_backends.local_env_policy.get_session_env', lambda name, default='': default)
    assert _buzz(ProcessRegistry._spawn_env({})) == {}  # a session whose platform is not known


def test_a_name_the_user_asked_for_still_reaches_a_session(session, monkeypatch):
    """A registered passthrough and a forced name, as before; a turn with its own values gets those only."""
    from terminal_backends.env_passthrough import clear_env_passthrough, register_env_passthrough
    forced = {_HERMES_PROVIDER_ENV_FORCE_PREFIX + 'BUZZ_FORCED': 'fixture-forced'}
    register_env_passthrough(['BUZZ_OTHER'])
    try:
        assert _buzz(ProcessRegistry._spawn_env(forced)) == {'BUZZ_OTHER': 'fixture-daemon', 'BUZZ_FORCED': 'fixture-forced'}
        with _bound(session):
            assert _buzz(ProcessRegistry._spawn_env(forced)) == LAUNCH['env']
    finally:
        clear_env_passthrough()


def test_the_buzz_adapters_own_cli_keeps_its_settings(session):
    from terminal_backends.local import hermes_subprocess_env
    assert _buzz(hermes_subprocess_env()) == {'BUZZ_OTHER': 'fixture-daemon', 'BUZZ_MANAGED_AGENT': '1'}
