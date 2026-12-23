import os
import sqlite3
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import pytest
from harness import stage

from hermes_upgrade.detect import detect
from hermes_upgrade.engine import home as engine_home
from hermes_upgrade.engine.home import discover


@pytest.mark.parametrize(
    ('path', 'seed', 'level'),
    [
        ('state.db', 'sessions', '0.20.0'),
        ('kanban.db', 'tasks', '0.20.0'),
        ('cron/executions.db', 'executions', '0.20.0'),
    ],
)
def test_extra_objects_do_not_date_store(tmp_path, path, seed, level):
    root = stage('0.20.0', '0.20.0', tmp_path)
    with closing(sqlite3.connect(root / path, autocommit=True)) as db:
        db.executescript(f'''
            create table foreign_table(x);
            create index foreign_index on foreign_table(x);
            create view foreign_view as select * from foreign_table;
            create trigger foreign_trigger after insert on {seed} begin select 1; end;
        ''')
    result = detect(discover(root))
    assert result.allowed and not result.too_new
    assert result.level('root', path) == level
    prefix = f'unrecognised objects in {root / path}:'
    assert any(msg.startswith(prefix) and msg.endswith('; left as they are') for msg in result.information)
    datum = next(d for d in result.data if d.key == ('root', path))
    assert set(datum.unrecognised_objects) >= {
        'foreign_index', 'foreign_table', 'foreign_view', 'foreign_trigger',
    }


@pytest.mark.parametrize('second', [25, 33, 36])
def test_state_version_rows(tmp_path, second):
    root = stage('0.20.0', '0.20.0', tmp_path)
    with closing(sqlite3.connect(root / 'state.db', autocommit=True)) as db:
        db.execute('insert into schema_version values (?)', (second,))
    result = detect(discover(root), force_older_data=True)
    assert not result.too_new
    if second == 25:
        assert result.allowed and result.level('root', 'state.db') == '0.20.0'
    else:
        assert not result.allowed
        assert result.ambiguous_stamps == (('root', 'state.db'),)
        assert result.status('root', 'state.db') == 'ambiguous-stamp'
        assert result.level('root', 'state.db') is None


@pytest.mark.parametrize(
    ('path', 'table', 'key'),
    [
        ('state.db', 'state_meta', 'fts_storage_version'),
        ('state.db', 'state_meta', 'telegram_dm_topic_schema_version'),
        ('verification_evidence.db', 'meta', 'schema_version'),
        ('telemetry/shared_metrics/metrics.sqlite3', 'telemetry_state', 'schema_version'),
    ],
)
def test_disagreeing_keyed_stamp_rows(tmp_path, path, table, key):
    (tmp_path / 'config.yaml').write_text('_config_version: 33', encoding='utf-8')
    store = tmp_path / path
    store.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(store, autocommit=True)) as db:
        db.execute(f'create table {table}(key, value)')
        db.executemany(f'insert into {table} values (?, ?)', [(key, '1'), (key, '2')])
    result = detect(discover(tmp_path))
    assert result.status('root', path) == 'ambiguous-stamp'
    assert result.ambiguous_stamps == (('root', path),)


def test_state_without_stamp_dates_from_known_objects(tmp_path):
    root = stage('0.20.0', '0.20.0', tmp_path)
    with closing(sqlite3.connect(root / 'state.db', autocommit=True)) as db:
        db.execute('delete from schema_version')
        db.execute('create table local_data (v)')
    result = detect(discover(root))
    assert result.allowed and result.level('root', 'state.db') == '0.20.0'


def test_room_duplicates_hold_physical_store(tmp_path):
    (tmp_path / 'config.yaml').write_text('_config_version: 33', encoding='utf-8')
    with closing(sqlite3.connect(tmp_path / 'shared-state.db', autocommit=True)) as db:
        db.execute('create table hosted_room_policy_transcript_state(room_id, schema_version)')
        db.executemany('insert into hosted_room_policy_transcript_state values (?, ?)', [('a', 1), ('a', 5)])
    result = detect(discover(tmp_path))
    assert result.status('root', 'shared-state.db#a') == 'ambiguous-stamp'
    assert result.ambiguous_stamps == (('root', 'shared-state.db'), ('root', 'shared-state.db#a'))
    assert not result.allowed and not result.too_new


@pytest.mark.parametrize('size', [0, 7])
def test_sidecar_link_out_of_home_is_unreadable_evidence(tmp_path, size):
    # The engine refuses SQLite family members outside the home; detection records an
    # unknown store instead of failing or reading the outside bytes.
    root = tmp_path / 'home'
    root.mkdir()
    board = root / 'kanban.db'
    with closing(sqlite3.connect(board, autocommit=True)) as db:
        db.execute('create table source(x)')
    outside = tmp_path / 'outside-wal'
    outside.write_bytes(b'outside'[:size])
    _link(root / 'kanban.db-wal', outside)
    result = detect(discover(root))
    datum = next(d for d in result.data if d.key == ('root', 'kanban.db'))
    assert datum.status == 'unknown' and datum.level is None
    assert outside.read_bytes() == b'outside'[:size]


def _link(link, target):
    """Honor the suite's explicit symlink override as well as an unavailable capability."""
    if 'symlinks' in os.environ.get('HERMES_UPGRADE_TEST_DISABLE', '').split(','):
        pytest.skip('symlinks disabled by test override')
    try:
        link.symlink_to(target)
    except (OSError, NotImplementedError):
        pytest.skip('requires symlinks')


_FLOOR_BOARD = '''
    create table tasks(id text primary key);
    create table task_events(id integer primary key);
    create table kanban_notify_subs(last_event_id integer);
'''


def _board(main, *, hot):
    """A floor-shaped board; a hot one keeps its whole schema in committed WAL frames."""
    with closing(sqlite3.connect(main, autocommit=True)) as db:
        if hot:
            db.execute('pragma journal_mode=wal')
            db.execute('pragma wal_autocheckpoint=0')
        db.executescript(_FLOOR_BOARD)
        images = {p.name: p.read_bytes() for p in main.parent.glob(main.name + '*')}
    # Closing folds the WAL away; reinstate the family as a stopped writer leaves it.
    for name, data in images.items():
        (main.parent / name).write_bytes(data)
    if hot:
        assert (main.parent / (main.name + '-wal')).stat().st_size
    return images


def _observed_detect(root, watched):
    """Run detection and record byte copies and target-following stats of watched entries."""
    copies, follows = [], []
    real_copy, real_stat = engine_home.copy_file, Path.stat

    def copy(src, *args, **kwargs):
        copies.append(Path(src))
        return real_copy(src, *args, **kwargs)

    def stat(path, *args, **kwargs):
        if path in watched and kwargs.get('follow_symlinks', True):
            follows.append(path)
        return real_stat(path, *args, **kwargs)

    with patch.object(engine_home, 'copy_file', copy), patch.object(Path, 'stat', stat):
        result = detect(discover(root))
    return next(d for d in result.data if d.key == ('root', 'kanban.db')), copies, follows


@pytest.mark.parametrize('hot', [False, True], ids=['cold', 'hot'])
def test_board_family_is_fenced_before_any_probe(tmp_path, hot):
    """EG1: an exterior main is unknown, and neither its bytes nor its sidecars are read."""
    root = tmp_path / 'home'
    root.mkdir()
    outside = tmp_path / 'other.db'
    images = _board(outside, hot=hot)
    _link(root / 'kanban.db', outside)
    sidecars = {tmp_path / ('other.db' + s) for s in ('-wal', '-shm', '-journal')}
    datum, copies, follows = _observed_detect(root, sidecars)
    assert (datum.status, datum.level) == ('unknown', None)
    assert [p for p in copies if not p.is_relative_to(root)] == []
    assert follows == []
    assert {p.name: p.read_bytes() for p in tmp_path.glob('other.db*')} == images
    assert not (root / '.upgrade').exists()


@pytest.mark.parametrize('hot', [False, True], ids=['cold', 'hot'])
@pytest.mark.parametrize('where', ['outside', 'inside'])
def test_board_wal_leaf_link_is_not_evidence(tmp_path, hot, where):
    """EG1: a WAL leaf link supplies no board evidence, even when it stays in the home."""
    root = tmp_path / 'home'
    root.mkdir()
    main = root / 'kanban.db'
    images = _board(main, hot=hot)
    wal = root / 'kanban.db-wal'
    target = (tmp_path if where == 'outside' else root) / 'linked-wal'
    target.write_bytes(images.get('kanban.db-wal', b''))
    wal.unlink(missing_ok=True)
    _link(wal, target)
    datum, copies, follows = _observed_detect(root, {wal})
    assert (datum.status, datum.level) == ('unknown', None)
    assert copies == [] and follows == []
    assert target.read_bytes() == images.get('kanban.db-wal', b'') and wal.is_symlink()


def test_board_main_leaf_link_inside_home_is_not_evidence(tmp_path):
    root = tmp_path / 'home'
    (root / 'data').mkdir(parents=True)
    _board(root / 'data' / 'board.db', hot=True)
    _link(root / 'kanban.db', root / 'data' / 'board.db')
    datum, copies, _ = _observed_detect(root, set())
    assert (datum.status, datum.level) == ('unknown', None)
    assert copies == []


@pytest.mark.parametrize('hot', [False, True], ids=['cold', 'hot'])
def test_regular_board_family_still_dates_installation(tmp_path, hot):
    """Control: the fence keeps the private probe of a real hot family."""
    root = tmp_path / 'home'
    root.mkdir()
    images = _board(root / 'kanban.db', hot=hot)
    datum, copies, _ = _observed_detect(root, set())
    assert (datum.status, datum.level) == ('known', '0.20.0')
    assert all(p.is_relative_to(root) for p in copies)
    assert bool(copies) == hot
    assert {p.name: p.read_bytes() for p in root.glob('kanban.db*')} == images
