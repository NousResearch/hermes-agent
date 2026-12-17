"""Desktop's composer completes from the same prompt history the classic CLI and the TUI keep."""
import os
import stat
from types import SimpleNamespace

import pytest
from prompt_toolkit.history import FileHistory

from gateway.session_authority import SessionAuthority
from gateway.session_controls import AuthorityConnection
from persistence_assembly import open_persistence, profile_scope


@pytest.fixture
def connect(tmp_path):
    home = tmp_path / 'home'
    home.mkdir()
    with open_persistence(profile_scope(home=tmp_path)) as db:
        epoch = db.runtime.begin_epoch(instance_id='current')
        authority = SessionAuthority(SimpleNamespace(_draining=False), profile_id=str(home),
                                     instance_id='current', persistence=db, epoch=epoch)

        def connect(identity):
            connection = AuthorityConnection(authority, object(), identity)

            async def call(method, params):
                return await connection.dispatch({'id': 1, 'method': method, 'params': params})
            return call

        yield connect, home / '.hermes_history'


@pytest.mark.asyncio
async def test_owner_reads_and_appends_the_cli_history_file(connect):
    connect, path = connect
    cli = FileHistory(str(path))
    for typed in ('fix the tests', 'deploy staging', 'fix the tests'):
        cli.store_string(typed)
    call = connect({'user_id': 'web', 'provider': 'session-token'})  # a Webapp/Desktop sign-in: the owner

    assert (await call('prompt.history.list', {}))['result'] == {'entries': ['fix the tests', 'deploy staging']}
    await call('prompt.history.add', {'text': 'ship the desktop build\n'})
    await call('prompt.history.add', {'text': 'ship the desktop build'})  # repeat of the newest: not stored

    # The CLI's own reader sees Desktop's prompt, once.
    assert list(FileHistory(str(path)).load_history_strings())[:2] == ['ship the desktop build', 'fix the tests']


@pytest.mark.asyncio
async def test_a_principal_other_than_the_owner_is_refused(connect):
    connect, path = connect
    FileHistory(str(path)).store_string('private prompt')
    call = connect({'user_id': 'peer-bot', 'provider': 'a2a'})

    for method, params in (('prompt.history.list', {}), ('prompt.history.add', {'text': 'x'})):
        assert (await call(method, params))['error']['data']['reason'] == 'permission_denied'
    assert list(FileHistory(str(path)).load_history_strings()) == ['private prompt']


# Made-up values in credential shapes, joined at run time so no scanner reads this file as a leak.
_KEY = 'sk-proj-' + 'A1b2C3d4' * 5
_WITH_CREDENTIAL = (
    'use ' + _KEY + ' for the staging run',
    'check the env file\nDB_PASSWORD=' + 'hunter2-not-real-9931' + '\nthen restart the worker',
    'psql postgres://app:' + 's3cretPass99' + '@db.example.com:5432/app',
    'set REGISTRY_LOGIN=deploy:' + 'Zx9qLmN4pT7v' + ' on the runner',  # a user:password pair under a plain name
    'open https://app.example.com/launch?token=' + 'Zx9qLmN4pT7vK2w8' + ' and check the page',
)
# Prompts that only talk about credentials, or hold a phone number or an ordinary link, are ordinary prompts.
_PLAIN = ('why does the password field lose focus?', 'rename the token counter',
          'set MAX_TOKENS=100 in the config', 'call the vendor at +15555550123 about the invoice',
          'open https://example.com/search?q=sidebar+order&page=2')


@pytest.mark.asyncio
async def test_a_prompt_that_carries_a_credential_is_never_served(connect):
    connect, path = connect
    cli = FileHistory(str(path))
    for prompt in (*_WITH_CREDENTIAL, *_PLAIN, *_WITH_CREDENTIAL):  # the CLI stores whatever was typed
        cli.store_string(prompt)
    call = connect({'user_id': 'web', 'provider': 'session-token'})

    entries = (await call('prompt.history.list', {}))['result']['entries']

    assert entries == list(reversed(_PLAIN))


@pytest.mark.asyncio
async def test_desktop_adds_no_credential_to_the_shared_file(connect):
    connect, path = connect
    call = connect({'user_id': 'web', 'provider': 'session-token'})

    # A left-out prompt says so (the sender drops its cached copy) and creates no file.
    assert (await call('prompt.history.add', {'text': _WITH_CREDENTIAL[0]}))['result'] == {'ok': True, 'remembered': False}
    assert not path.exists()
    for sent in (*_PLAIN[:2], *_WITH_CREDENTIAL, *_PLAIN[2:]):
        expected = sent in _PLAIN
        assert (await call('prompt.history.add', {'text': sent}))['result'] == {'ok': True, 'remembered': expected}

    # What the CLI and the TUI would now complete from.
    assert list(FileHistory(str(path)).load_history_strings()) == list(reversed(_PLAIN))
    if os.name == 'posix':  # plaintext, so owner-only; an older 0644 file is tightened on the next add
        assert stat.S_IMODE(path.stat().st_mode) == 0o600
        for repeated in (False, True):  # a repeat of the newest prompt stores nothing but still tightens
            path.chmod(0o644)
            await call('prompt.history.add', {'text': 'one more plain prompt'})
            assert stat.S_IMODE(path.stat().st_mode) == 0o600, repeated


@pytest.mark.asyncio
async def test_the_tui_attaches_with_an_identity_that_can_use_the_history(connect):
    """The TUI reads and adds history through the owner, so the grant it is minted must reach these methods,
    and the owner must advertise the filter that the TUI waits for."""
    from gateway.runtime_bootstrap import TicketStore
    from gateway.session_worker_reservation import owner_worker_subject

    connect, path = connect
    store = TicketStore('current', frozenset({str(path.parent)}))

    def attach(subject):
        # The grant `ui-tui/scripts/gateway_bootstrap.py` is minted ('interactive', the owner's OS user), as
        # `gateway/run_api.py` turns a redeemed grant into the socket's identity.
        grant = store.redeem(store.mint(profile_id=str(path.parent), subject=subject, purpose='interactive'),
                             profile_id=None, purpose='interactive')
        return connect({'user_id': grant['subject'], 'provider': 'local', 'profile_id': grant['profile_id'],
                        'instance_id': grant['instance_id'], 'capabilities': grant['capabilities'],
                        'native_bootstrap': True, 'profile_scope': grant['scope']})

    FileHistory(str(path)).store_string('typed in the classic cli')
    call = attach(owner_worker_subject())

    # The TUI asks only an owner that says it filters: an older one has these methods and no filter.
    assert 'prompt-history-filter-v1' in (await call('runtime.describe', {}))['result']['capabilities']
    assert (await call('prompt.history.list', {}))['result'] == {'entries': ['typed in the classic cli']}
    assert (await call('prompt.history.add', {'text': 'fix the flaky test'}))['result'] == {'ok': True, 'remembered': True}
    assert (await call('prompt.history.add', {'text': _WITH_CREDENTIAL[0]}))['result'] == {'ok': True, 'remembered': False}
    # A local grant for another OS user is not the owner.
    other = attach('uid:' + str(os.getuid() + 1))
    assert (await other('prompt.history.list', {}))['error']['data']['reason'] == 'permission_denied'


@pytest.mark.asyncio
@pytest.mark.platforms('posix')
@pytest.mark.parametrize('method, params', [
    ('prompt.history.list', {}),
    ('prompt.history.add', {'text': 'a plain prompt'}),
    ('prompt.history.add', {'text': _WITH_CREDENTIAL[0]}),
    ('prompt.history.add', {'text': '  '}),
], ids=['list', 'kept add', 'refused add', 'empty add'])
async def test_the_owner_narrows_an_older_wide_file_on_every_call(connect, method, params):
    """The file is plaintext and an older TUI or CLI may have left it world-readable with keys inside. Every
    entry of the owner narrows it on first contact, whatever the call then does."""
    connect, path = connect
    call = connect({'user_id': 'web', 'provider': 'session-token'})
    FileHistory(str(path)).store_string('typed by an older tui')
    path.chmod(0o644)

    await call(method, params)

    assert stat.S_IMODE(path.stat().st_mode) == 0o600


@pytest.mark.asyncio
@pytest.mark.platforms('posix')
async def test_narrowing_neither_creates_a_file_nor_serves_a_peer(connect):
    connect, path = connect
    call = connect({'user_id': 'web', 'provider': 'session-token'})

    # A read and a refused add of an owner who has no history file yet create none.
    await call('prompt.history.list', {})
    await call('prompt.history.add', {'text': _WITH_CREDENTIAL[0]})
    assert not path.exists()

    # A principal that is not the owner is refused before anything touches the file, so it cannot narrow it either.
    FileHistory(str(path)).store_string('private prompt')
    path.chmod(0o644)
    peer = connect({'user_id': 'peer-bot', 'provider': 'a2a'})
    for method, params in (('prompt.history.list', {}), ('prompt.history.add', {'text': 'x'})):
        assert (await peer(method, params))['error']['data']['reason'] == 'permission_denied'
    assert stat.S_IMODE(path.stat().st_mode) == 0o644


@pytest.mark.asyncio
async def test_desktop_and_tui_read_one_fact_about_the_filter(tmp_path, monkeypatch):
    """Desktop reads the filter from `client.capabilities` and the TUI from `runtime.describe`. They are two
    clients of one owner, so the two answers must agree: a client that recalls prompts asks only on a yes."""
    from tests.tui_gateway.test_client_identity_hello import _hello_connection, _request

    conn, connection, peer = await _hello_connection(tmp_path, monkeypatch)
    try:
        desktop = (await _request(connection, peer, 1, {'server_requests': True}))['result']
        tui = 'prompt-history-filter-v1' in (await connection.describe(None, {}))['capabilities']
        assert desktop['canonical_prompt_history_filter'] is tui is True
    finally:
        await connection.close()
        await conn.connection.close()
