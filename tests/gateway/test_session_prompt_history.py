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


# A field name alone is no credential: code, questions, references, empty and sample values.
_NAMED_BUT_PLAIN = (
    'password: string', 'def login(user):\n    password: str\n    token: str | None = None',
    'Password: how do I change it?', 'Secret: the party is a surprise',
    'client = OpenAI(api_key=settings.api_key) fails, why?', 'clone ssh://git@example.org/project',
    'DB_PASSWORD=""', 'DB_PASSWORD=\nDB_HOST=localhost', 'run it with DB_PASSWORD=$DB_PASSWORD',
    'is OPENAI_API_KEY=your-key-here right?', '{"api_key": "your-key-here"}', 'password: changeme',
    'is postgres://user:' + 'password' + '@localhost/app the right format?')
_FAKE = 'q8Zr' * 6
# The same shapes with a value in them.
_NAMED_WITH_VALUE = (
    'password: correct horse battery staple', 'password: any horse battery staple', 'Secret: the word is swordfish',
    'Password: how do I use ' + _KEY + '?', 'password: str\nDB_PASSWORD=' + 'hunter2-not-real',
    'password: str = "' + 'hunter2x' + '"', 'password=xxx,' + 'hunter2x', 'DB_PASSWORD=\n' + 'hunter2-not-real',
    'api_key=settings.api_key\nSECRET_KEY=' + _FAKE, '{"password": "xxx", "api_key": "' + _FAKE + '"}',
    'ssh://git:' + 'hunter2-not-real' + '@example.org/project', 'https://' + _FAKE + '@example.org/project',
    'postgres://user:' + 'hunter2x' + '@localhost/app')


@pytest.mark.parametrize('text', [
    pytest.param('https://' + _FAKE + ':password@example.org/repo', id='url-account'),
    pytest.param('https://ghp_' + 'Ab12' * 9 + ':xxx@example.org/repo', id='url-token'),
    pytest.param('DB_PASSWORD=\u00a0' + _FAKE, id='nbsp'),
    pytest.param('Server=db;Uid=sa;Password=' + '{ExampleOnly};', id='odbc-letters'),
    pytest.param('API_KEY=\n' + _FAKE + 'ab==', id='padded'),
    pytest.param('API_KEY=\nabc12:' + _FAKE, id='pair'),
    pytest.param('DB_PASSWORD=\n' + _FAKE + '#end', id='hash'),
    pytest.param('token=' + 'hunter2x9' + '&password=xxx', id='form'),
    pytest.param('Server=db;Uid=sa;Password={' + _FAKE + '};', id='odbc'),
])
@pytest.mark.asyncio
async def test_plain_field_exceptions_keep_values_out_of_history(connect, text):
    connect, path = connect
    call = connect({'user_id': 'web', 'provider': 'session-token'})
    result = await call('prompt.history.add', {'text': text})
    assert result['result']['remembered'] is False
    assert not path.exists()
    FileHistory(str(path)).store_string(text)  # older versions could have saved it
    assert (await call('prompt.history.list', {}))['result']['entries'] == []


@pytest.mark.asyncio
async def test_a_field_name_without_a_credential_stays_in_every_surface_history(connect):
    """Desktop asks the owner, the CLI asks its own history: both keep and leave out the same prompts."""
    from hermes_cli.prompt_history import CredentialSafeFileHistory
    connect, path = connect
    call = connect({'user_id': 'web', 'provider': 'session-token'})
    cli_path = path.with_name('cli_history')
    cli = CredentialSafeFileHistory(str(cli_path))

    remembered = []
    for prompt in (*_NAMED_BUT_PLAIN, *_NAMED_WITH_VALUE):
        if (await call('prompt.history.add', {'text': prompt}))['result']['remembered']:
            remembered.append(prompt)
        cli.store_string(prompt)

    assert remembered == list(_NAMED_BUT_PLAIN)
    assert (await call('prompt.history.list', {}))['result']['entries'] == remembered[::-1]
    assert list(FileHistory(str(cli_path)).load_history_strings()) == remembered[::-1]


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
