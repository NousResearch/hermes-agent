"""A Windows board pin containing an internal `..` still names a database."""

import os
import sqlite3
from pathlib import Path

import pytest
from test_wal_transition import KEY, execute, local_wal_home, sibling, tables  # noqa: F401
from test_windows_linked_followup import measure, store, with_wal


@pytest.mark.skipif(os.name != 'nt', reason='requires the native SQLite Windows VFS')
@pytest.mark.parametrize('dotdot', [False, True], ids=['plain-pin-control', 'pin-with-dotdot'])
def test_configured_board_alias_preserves_committed_rows(tmp_path, monkeypatch, dotdot):
    root = tmp_path / 'home'
    root.mkdir()
    (root / 'existing-dir').mkdir()
    # Use the same physical family as the stock-name witness, except this is an in-home board pin.
    main, _ = store(root, link_name='fixture-initial.db')
    (root / 'fixture-initial.db').unlink()
    main.rename(root / KEY)
    main = root / KEY
    _, alias = store(root, link_name='pinned-board.db', real=main)
    pin = root / 'existing-dir' / '..' / alias.name if dotdot else alias
    assert pin.is_absolute() and pin.samefile(main)
    monkeypatch.setenv('HERMES_KANBAN_DB', str(pin))
    rows = [(i,) for i in range(50)]
    wal, before = with_wal(main, pin, rows, tmp_path / 'oracle.db')
    assert wal.samefile(Path(f'{alias}-wal'))
    healthy = sibling(root)
    owed = execute(root, '0.22.0')
    assert alias.is_symlink() and 'responses' in tables(healthy)
    untouched = wal.is_file() and (main.read_bytes(), wal.read_bytes()) == before
    try:
        integrity, recovered = measure(pin)
    except sqlite3.DatabaseError as exc:
        pytest.fail(f'original family recovered 50 committed rows; after upgrade: {exc}; '
                    f'owed={owed!r}, unchanged={untouched}, SQLite {sqlite3.sqlite_version}')
    assert (integrity, recovered) == ([('ok',)], rows), (owed, untouched)
    assert len(owed) == 1 and untouched, (owed, untouched)
