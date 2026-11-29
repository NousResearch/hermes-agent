"""`hermes sessions adopt --from-owner` re-owns a previous host's ownership stamps as this host's.

Moving a Hermes home between machines keeps the old host's ``uid:<n>`` owner stamps durable: a
history-control binding naming the old subject refuses the new host owner's own sidebar mutation
(``authorize_history`` → ``permission_denied``), and so does a routeless row stamped with the old
``user_id``. The re-own is the owner's explicit fix; it must never take a stamp that names an
account that exists on this host, because there it belongs to another person.
"""
import argparse
import json
import os
import sqlite3
from contextlib import closing

import pytest

from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_seed import seed_messages, seed_session


def _foreign_uid() -> str:
    """A ``uid:<n>`` no local account on this host answers to (above every provisioned uid)."""
    import pwd
    n = 60001
    while True:
        try:
            pwd.getpwuid(n)
        except KeyError:
            return f'uid:{n}'
        n += 1


def _seed(home, foreign):
    """Two routeless pre-gateway chats owned by the previous host: one stamped only by its
    history-control binding, one stamped by its ``user_id`` (and bound as well)."""
    with open_persistence(profile_scope(home=home)) as db:
        for sid, user_id in (('old-desktop', None), ('old-cli', foreign)):
            seed_session(db, sid, 'desktop' if sid == 'old-desktop' else 'cli',
                         model='old-model', cwd=str(home), user_id=user_id)
            seed_messages(db, sid, {'role': 'user', 'content': sid.upper()})
            db.sessions.end(sid, 'session_switch')
    with closing(sqlite3.connect(home / 'state.db')) as conn:
        binding = json.dumps([str(home), foreign], separators=(',', ':'))
        for sid in ('old-desktop', 'old-cli'):
            conn.execute('INSERT INTO state_meta(key, value) VALUES(?, ?)',
                         (f'gateway.history_control.v1.{sid}', binding))
        conn.commit()


def _run_adopt(capsys, monkeypatch, home, *argv):
    from hermes_cli import sessions_cmd
    from hermes_cli.subcommands.sessions import build_sessions_parser
    monkeypatch.setenv('HERMES_HOME', str(home))
    parser = argparse.ArgumentParser()
    build_sessions_parser(parser.add_subparsers(dest='command'), cmd_sessions=sessions_cmd.cmd_sessions)
    args = parser.parse_args(['sessions', 'adopt', *argv])
    status = args.func(args)
    captured = capsys.readouterr()
    return status, captured.out, captured.err


def _host_authorizes(home, session_id) -> bool:
    """The real authorization the gateway's control path runs for this host's owner subject."""
    from gateway.owner_identity import host_owner_subject
    from gateway.session_persistence import owner_rule
    from persistence_assembly import open_persistence_reader

    with open_persistence_reader(home / 'state.db') as store:
        return store.bindings.authorize_history(
            session_id=session_id, profile_id=str(home), subject=host_owner_subject(),
            may_create=True, owner=owner_rule())


def test_from_owner_reowns_stamps_so_the_host_owner_authorizes(tmp_path, monkeypatch, capsys):
    from gateway.owner_identity import host_owner_subject
    from persistence.core.errors import AuthorityRefusal

    foreign = _foreign_uid()
    home = tmp_path / 'home'
    _seed(home, foreign)

    # Before: the old host's stamp refuses this host owner's control authorization on both rows.
    with pytest.raises(AuthorityRefusal):
        _host_authorizes(home, 'old-desktop')
    with pytest.raises(AuthorityRefusal):
        _host_authorizes(home, 'old-cli')

    status, out, err = _run_adopt(capsys, monkeypatch, home, '--from-owner', foreign)
    assert status == 0 and err == '', (out, err)
    assert '1 session row(s)' in out and '2 history binding(s)' in out, out

    # After: the same authorization succeeds, and the binding kept its home element.
    assert _host_authorizes(home, 'old-desktop') is True
    assert _host_authorizes(home, 'old-cli') is True
    with closing(sqlite3.connect(home / 'state.db')) as conn:
        binding = json.loads(conn.execute(
            "SELECT value FROM state_meta WHERE key='gateway.history_control.v1.old-desktop'"
        ).fetchone()[0])
        assert binding == [str(home), host_owner_subject()]
        stamped = conn.execute("SELECT user_id FROM sessions WHERE id='old-cli'").fetchone()[0]
        assert stamped == host_owner_subject()


def _stored_state(path):
    """The ownership-relevant logical content of *path*'s store: every history binding and every
    stamped ``user_id``. Sidecar files are not state, so a write-nothing check compares this."""
    with closing(sqlite3.connect(path)) as conn:
        bindings = conn.execute(
            "SELECT key, value FROM state_meta WHERE key LIKE 'gateway.history_control.v1.%'"
        ).fetchall()
        stamped = conn.execute(
            "SELECT id, user_id FROM sessions WHERE user_id IS NOT NULL ORDER BY id").fetchall()
    return bindings, stamped


def test_from_owner_dry_run_prints_counts_and_writes_nothing(tmp_path, monkeypatch, capsys):
    foreign = _foreign_uid()
    home = tmp_path / 'home'
    _seed(home, foreign)
    before = _stored_state(home / 'state.db')

    status, out, err = _run_adopt(capsys, monkeypatch, home, '--from-owner', foreign, '--dry-run')
    assert status == 0 and err == '', (out, err)
    assert '1 session row(s)' in out and '2 history binding(s)' in out, out
    assert 'Dry run: nothing was written.' in out, out
    assert _stored_state(home / 'state.db') == before
    from persistence.core.errors import AuthorityRefusal
    with pytest.raises(AuthorityRefusal):
        _host_authorizes(home, 'old-desktop')


@pytest.mark.parametrize('subject', ['uid:0', 'login:someone', 'nous:account'])
def test_from_owner_refuses_a_non_reownable_subject_and_writes_nothing(tmp_path, monkeypatch, capsys,
                                                                       subject):
    """An existing local account's stamps belong to that person, and a login or automation stamp is
    not a previous host's owner: both are refused before anything is read for a rewrite."""
    if subject == 'uid:0' and os.getuid() == 0:
        pytest.skip('this host owner is the refused account')
    home = tmp_path / 'home'
    _seed(home, 'uid:424242')
    before = _stored_state(home / 'state.db')

    status, out, err = _run_adopt(capsys, monkeypatch, home, '--from-owner', subject)

    assert status == 1 and out == '', (out, err)
    assert len(err.splitlines()) == 1 and 'Error:' in err, err
    assert _stored_state(home / 'state.db') == before
