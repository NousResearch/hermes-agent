"""Where one ACP turn's launch credentials reach: its own terminal children, and nothing after or beside it."""
from contextvars import copy_context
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


def test_the_daemons_own_identity_stays_out_of_a_session(session, monkeypatch):
    forced = {_HERMES_PROVIDER_ENV_FORCE_PREFIX + 'BUZZ_OTHER': 'fixture-forced'}
    assert _buzz(ProcessRegistry._spawn_env(forced)) == {}
    monkeypatch.setattr('terminal_backends.local_env_policy.get_session_env', lambda name, default='': default)
    assert _buzz(ProcessRegistry._spawn_env({})) == {}  # a session whose platform is not known
