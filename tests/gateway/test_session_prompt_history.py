"""Desktop's composer completes from the same prompt history the classic CLI and the TUI keep."""
import builtins
import io
import os
import tempfile
from pathlib import Path
import stat
from types import SimpleNamespace

import pytest
from hypothesis import given, strategies as st
from prompt_toolkit.history import FileHistory

from gateway.session_authority import SessionAuthority
from gateway.session_controls import AuthorityConnection
from gateway.session_prompt_history import _append, _newest_first, _read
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


def test_history_reads_only_the_needed_tail(tmp_path, monkeypatch):
    """A full page and the duplicate check need no bytes from the older archive."""
    path = tmp_path / '.hermes_history'
    path.write_bytes(b'+older\n' * 20000 + b''.join(
        f'\n# date\n+release {i}\n+check the build\n'.encode() for i in range(1000)
    ))
    original_open = builtins.open

    class TailReader(io.BufferedReader):
        def read(self, size=-1):
            assert self.tell() >= 64000
            return super().read(size)

        def __iter__(self):
            assert self.tell() >= 64000
            return super().__iter__()

    def guarded_open(file, mode='r', *args, **kwargs):
        if str(file) == str(path) and mode == 'rb':
            return TailReader(io.FileIO(file, mode))
        return original_open(file, mode, *args, **kwargs)

    monkeypatch.setattr(builtins, 'open', guarded_open)
    assert _append(path, 'release 999\ncheck the build')
    assert _read(path) == [f'release {i}\ncheck the build' for i in reversed(range(1000))]


@given(st.lists(st.text(), max_size=12), st.integers(0, 4))
def test_reverse_history_matches_cli_across_block_boundaries(entries, truncate):
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / 'history'
        cli = FileHistory(str(path))
        for entry in [*entries, 'first line\n\n+' + 'あ' * 6000 + '\nlast']:
            cli.store_string(entry)
        if truncate:
            # A partial write can also end in the middle of a codepoint.
            path.write_bytes(path.read_bytes()[:-(truncate + 6)])
        assert list(_newest_first(path)) == list(cli.load_history_strings())
