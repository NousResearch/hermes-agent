"""Desktop's composer completes from the same prompt history the classic CLI and the TUI keep."""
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

    for sent in (*_PLAIN[:2], *_WITH_CREDENTIAL, *_PLAIN[2:]):
        assert (await call('prompt.history.add', {'text': sent}))['result'] == {'ok': True}

    # What the CLI and the TUI would now complete from.
    assert list(FileHistory(str(path)).load_history_strings()) == list(reversed(_PLAIN))


@pytest.mark.platforms('posix')
@pytest.mark.asyncio
async def test_desktop_keeps_the_history_file_owner_only(connect):
    connect, path = connect
    call = connect({'user_id': 'web', 'provider': 'session-token'})

    # A rejected credential prompt must not create the file; a plain prompt creates it 0600.
    assert (await call('prompt.history.add', {'text': _WITH_CREDENTIAL[0]}))['result'] == {'ok': True}
    assert not path.exists()
    assert (await call('prompt.history.add', {'text': 'first plain prompt'}))['result'] == {'ok': True}
    assert stat.S_IMODE(path.stat().st_mode) == 0o600

    # An existing group/world-readable file (e.g. written by an older CLI) is tightened to 0600.
    path.chmod(0o644)
    assert (await call('prompt.history.add', {'text': 'second plain prompt'}))['result'] == {'ok': True}
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert list(FileHistory(str(path)).load_history_strings()) == ['second plain prompt', 'first plain prompt']
