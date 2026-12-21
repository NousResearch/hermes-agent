"""A chat control refused on a messaging-lane session names the platform the action belongs to.

The Webapp can show a Telegram chat, but its control card runs slash commands that need a LOCAL
route. The refusal used to be a bare ``permission_denied``; it now carries ``field='source'`` and
the platform token as ``detail``, so the client can say "This action must be done from Telegram".
"""
import json
import types

import pytest

from gateway.config import Platform
from persistence.core.errors import AuthorityRefusal


class _Authority:
    """Enough authority for a command that is refused at the local-source check."""

    def __init__(self, home, source):
        self.profile_id = str(home)
        self.runner = types.SimpleNamespace()
        self.sessions = {'s': types.SimpleNamespace(source=source, route='telegram:1')}

    def authorize(self, *_args):
        return None


@pytest.mark.asyncio
async def test_non_local_source_refusal_names_the_platform(tmp_path, monkeypatch):
    from gateway.session_commands import execute_command
    from gateway.session_controls import _refusal_data

    (tmp_path / 'config.yaml').write_text(json.dumps({}), encoding='utf-8')
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    source = types.SimpleNamespace(platform=Platform.TELEGRAM)
    connection = types.SimpleNamespace(authority=_Authority(tmp_path, source), actor=None, subscriptions=set())
    ref = types.SimpleNamespace(session_id='s', profile_id=str(tmp_path))

    with pytest.raises(AuthorityRefusal) as caught:
        await execute_command(connection, ref, {'command': '/platforms'})

    refusal = caught.value
    assert refusal.reason == 'permission_denied'
    assert refusal.field == 'source'
    assert refusal.detail == 'telegram'
    # What the client's error frame carries: the reason plus the platform, nothing else.
    assert _refusal_data(refusal) == {'reason': 'permission_denied', 'field': 'source', 'detail': 'telegram'}


def test_local_source_failing_identity_names_no_platform():
    """A LOCAL route that failed its identity check has no other platform to point at."""
    from gateway.session_local import local_source_refusal

    refusal = local_source_refusal(types.SimpleNamespace(platform=Platform.LOCAL))

    assert refusal.reason == 'permission_denied'
    assert refusal.field == 'source'
    assert refusal.detail is None
