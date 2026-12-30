"""``display.busy_input_mode`` edited in config.yaml reaches chats that already exist.

A session's launch policy freezes the profile config at creation and nothing refreshes ``display``, so
``config.get busy`` kept reporting the value the chat started with after the user changed the key and
restarted. The composer's Send / Steer / Redirect action follows that answer, so an old chat stayed on
the old action. The profile's current value now wins over the frozen snapshot; a per-chat ``/busy``
choice still wins over both.
"""
import json
from types import SimpleNamespace

import pytest

from gateway.session_contract import SessionRef

# Imported at collection time: the busy reader loads gateway.run, whose first import runs the update-recovery
# check, and that must not happen inside a test body (the real-home I/O guard is active there).
import gateway.run


def _connection(frozen_display, per_chat=None):
    live = SimpleNamespace(source=SimpleNamespace(platform='local'), busy_input_mode=per_chat)
    authority = SimpleNamespace(sessions={'s': live}, authorize=lambda actor, ref, capability: None,
                                runner=SimpleNamespace(), profile_id='/nonexistent')
    policy = SimpleNamespace(source='gui', config=lambda *a, **k: {'display': frozen_display})
    return SimpleNamespace(authority=authority, actor=None), policy, live


@pytest.mark.asyncio
@pytest.mark.parametrize(('frozen', 'profile', 'per_chat', 'expected'), [
    ({'busy_input_mode': 'interrupt'}, {'display': {'busy_input_mode': 'steer'}}, None, 'steer'),
    ({'busy_input_mode': 'steer'}, {'display': {'busy_input_mode': 'queue'}}, None, 'queue'),
    # No readable profile config (missing file): the frozen value stands.
    ({'busy_input_mode': 'steer'}, None, None, 'steer'),
    # The readable profile no longer sets the key: like every other followed key it means "no value", so the
    # surface default applies (the frozen value must not pin an old chat forever).
    ({'busy_input_mode': 'steer'}, {'display': {}}, None, 'interrupt'),
    ({}, {'display': {}}, None, 'interrupt'),
    # An unrecognized live value never reaches the client: same as no value.
    ({'busy_input_mode': 'queue'}, {'display': {'busy_input_mode': 'bogus'}}, None, 'interrupt'),
    # A per-chat choice (/busy, the UI) beats the profile.
    ({'busy_input_mode': 'interrupt'}, {'display': {'busy_input_mode': 'steer'}}, 'queue', 'queue'),
])
async def test_config_get_busy_prefers_the_profiles_current_value(monkeypatch, frozen, profile, per_chat, expected):
    from gateway import session_policy
    from gateway.session_busy_controls import busy_config
    connection, policy, _live = _connection(frozen, per_chat)
    monkeypatch.setattr(session_policy, 'policy_for_source', lambda runner, src: policy)
    monkeypatch.setattr(session_policy, '_read_profile_config', lambda authority: profile)
    result = await busy_config(connection, SessionRef('p', 's'), {'session_id': 's', 'key': 'busy'})
    assert result == {'key': 'busy', 'value': expected, 'scope': 'session'}, json.dumps(result)


@pytest.mark.parametrize(('frozen', 'profile', 'expected'), [
    ({'busy_input_mode': 'interrupt'}, {'display': {'busy_input_mode': 'steer'}}, 'steer'),
    ({'busy_input_mode': 'steer'}, None, 'steer'),
])
def test_slash_busy_reads_the_same_answer_as_config_get(monkeypatch, frozen, profile, expected):
    """``/busy`` (no argument) must report what the composer is told, not a second source."""
    from gateway import session_policy, session_setting_commands
    _unused_connection, policy, live = _connection(frozen)
    runner = SimpleNamespace()
    authority = SimpleNamespace(sessions={'s': live})
    monkeypatch.setattr(session_policy, 'policy_for_source', lambda runner, src: policy)
    monkeypatch.setattr(session_policy, '_read_profile_config', lambda authority: profile)
    monkeypatch.setattr(session_setting_commands, 'local_authority_live', lambda runner, source: (authority, live))
    assert session_setting_commands.session_busy_mode(runner, live) == expected


def _real_profile_connection(tmp_path, frozen_display, *, ignore_user_config=False, source='gui'):
    """A connection whose authority points at a real profile directory (no stubbed profile read)."""
    live = SimpleNamespace(source=SimpleNamespace(platform='local'), busy_input_mode=None)
    persistence = SimpleNamespace(scope=SimpleNamespace(profile_dir=tmp_path))
    authority = SimpleNamespace(sessions={'s': live}, authorize=lambda actor, ref, capability: None,
                                runner=SimpleNamespace(), profile_id=str(tmp_path), persistence=persistence)
    policy = SimpleNamespace(source=source, ignore_user_config=ignore_user_config,
                             config=lambda *a, **k: {'display': frozen_display})
    return SimpleNamespace(authority=authority, actor=None), policy


@pytest.mark.asyncio
@pytest.mark.parametrize(('source', 'frozen', 'yaml_text', 'bypass', 'expected'), [
    # The real file changed after the chat started: it wins.
    ('gui', {'busy_input_mode': 'interrupt'}, 'display:\n  busy_input_mode: steer\n', False, 'steer'),
    # A bypass launch (safe mode / ignore user config) never reads the profile.
    ('gui', {'busy_input_mode': 'interrupt'}, 'display:\n  busy_input_mode: steer\n', True, 'interrupt'),
    # The file no longer sets the key: no value (the surface default), so an old chat is not pinned forever.
    ('tui', {}, 'display: {}\n', False, 'queue'),
    ('gui', {'busy_input_mode': 'steer'}, 'display: {}\n', False, 'interrupt'),
    # A chat the resume refresh never follows (cron, kanban, rooms) keeps its frozen value.
    ('cron', {'busy_input_mode': 'steer'}, 'display:\n  busy_input_mode: queue\n', False, 'steer'),
])
async def test_busy_reads_a_real_profile_config_file(monkeypatch, tmp_path, source, frozen, yaml_text, bypass, expected):
    from gateway import session_policy
    from gateway.session_busy_controls import busy_config
    (tmp_path / 'config.yaml').write_text(yaml_text)
    connection, policy = _real_profile_connection(tmp_path, frozen, ignore_user_config=bypass, source=source)
    monkeypatch.setattr(session_policy, 'policy_for_source', lambda runner, src: policy)
    result = await busy_config(connection, SessionRef('p', 's'), {'session_id': 's', 'key': 'busy'})
    assert result == {'key': 'busy', 'value': expected, 'scope': 'session'}, json.dumps(result)


@pytest.mark.parametrize(('frozen', 'yaml_text', 'expected'), [
    ({'busy_input_mode': 'interrupt'}, 'display:\n  busy_input_mode: steer\n', 'steer'),
    ({'busy_input_mode': 'steer'}, 'display: {}\n', 'interrupt'),
])
def test_slash_busy_reads_a_real_profile_config_file(monkeypatch, tmp_path, frozen, yaml_text, expected):
    """``/busy`` with no argument finds its authority itself and reads a real config.yaml (nothing stubbed
    but the policy lookup and the authority discovery)."""
    from gateway import session_policy, session_setting_commands
    (tmp_path / 'config.yaml').write_text(yaml_text)
    connection, policy = _real_profile_connection(tmp_path, frozen)
    live = connection.authority.sessions['s']
    monkeypatch.setattr(session_policy, 'policy_for_source', lambda runner, src: policy)
    monkeypatch.setattr(session_setting_commands, 'local_authority_live',
                        lambda runner, source: (connection.authority, live))
    assert session_setting_commands.session_busy_mode(SimpleNamespace(), live) == expected
