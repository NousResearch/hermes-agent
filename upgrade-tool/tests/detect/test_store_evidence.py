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
    assert any(msg.startswith(prefix) and msg.endswith('; not used as version evidence')
               for msg in result.information)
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
    components = (('root', f'{path}#{table}.{key}'),) if path == 'state.db' else ()
    assert result.ambiguous_stamps == (('root', path), *components)


def test_state_without_stamp_dates_from_known_objects(tmp_path):
    root = stage('0.20.0', '0.20.0', tmp_path)
    with closing(sqlite3.connect(root / 'state.db', autocommit=True)) as db:
        db.execute('delete from schema_version')
    result = detect(discover(root))
    assert result.allowed and result.level('root', 'state.db') == '0.20.0'
    assert not result.unrecognised and not result.information


def test_malformed_stamp_is_not_a_missing_stamp(tmp_path):
    root = stage('0.20.0', '0.20.0', tmp_path)
    with closing(sqlite3.connect(root / 'state.db', autocommit=True)) as db:
        db.executescript("UPDATE schema_version SET version='--1'; CREATE TABLE local_data(v);")
    result = detect(discover(root))
    assert result.status('root', 'state.db') == 'unknown'
    assert not result.unrecognised
    assert any("'local_data'; not used as version evidence" in msg for msg in result.information)


@pytest.mark.parametrize('stamp', [None, 1])
def test_room_transcript_with_unknown_objects(tmp_path, stamp):
    (tmp_path / 'config.yaml').write_text('_config_version: 33', encoding='utf-8')
    store = tmp_path / 'shared-state.db'
    # v2026.8.31 gateway/hosted_room_policy_checkpoint.py:120-134,461-482.
    with closing(sqlite3.connect(store, autocommit=True)) as db:
        db.executescript('CREATE TABLE hosted_room_policy_transcript'
                         '(room_id, thread_id, seq, kind, settled_seq);'
                         'CREATE TABLE hosted_room_policy_transcript_state(room_id, schema_version);'
                         "INSERT INTO hosted_room_policy_transcript VALUES ('room', 'thread', 1, 'event', 1);"
                         'CREATE TABLE local_notes(body);')
        if stamp is not None:
            db.execute("INSERT INTO hosted_room_policy_transcript_state VALUES ('room', ?)", (stamp,))
    result = detect(discover(tmp_path), force_older_data=True)
    member = 'shared-state.db#room'
    if stamp is None:
        assert result.unrecognised == (('root', member),)
        assert result.level('root', member) is None and not result.allowed
        assert not result.information
    else:
        assert result.level('root', member) == '0.21.0' and result.allowed
        assert result.information == (f"unrecognised objects in {store}: 'local_notes'; "
                                      "not used as version evidence",)


@pytest.mark.parametrize('relative', ['shared-state.db', 'profiles/work/shared-state.db'])
@pytest.mark.parametrize('extra', [False, True])
@pytest.mark.parametrize('stamp_table', ['', 'empty', 'other', 'foreign'])
def test_materialized_room_stamp_structure(tmp_path, relative, extra, stamp_table):
    store = tmp_path / relative
    store.parent.mkdir(parents=True, exist_ok=True)
    (tmp_path / 'config.yaml').write_text('_config_version: 33', encoding='utf-8')
    with closing(sqlite3.connect(store, autocommit=True)) as db:
        db.executescript('CREATE TABLE hosted_room_policy_transcript(room_id, thread_id, seq, kind);'
                         "INSERT INTO hosted_room_policy_transcript VALUES "
                         "('room-one', 'thread', 1, 'event');")
        if stamp_table in ('empty', 'other'):
            db.execute('CREATE TABLE hosted_room_policy_transcript_state(room_id, schema_version)')
        if stamp_table == 'other':
            db.execute("INSERT INTO hosted_room_policy_transcript_state VALUES ('room-two', 1)")
        if stamp_table == 'foreign':
            db.execute('CREATE TABLE hosted_room_policy_transcript_state(foreign_column)')
        if extra:
            db.execute('CREATE TABLE local_only(body)')
    result = detect(discover(tmp_path), force_older_data=True)
    home = 'profile:work' if relative.startswith('profiles/') else 'root'
    key = home, 'shared-state.db#room-one'
    if stamp_table == 'foreign':
        assert key in result.unusable_stamp_structures and not result.allowed
    elif extra:
        assert key in result.unrecognised and not result.allowed
    else:
        assert result.allowed and key not in result.unrecognised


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


@pytest.mark.parametrize('bad_meta', [
    'CREATE TABLE state_meta(x integer);',
    "CREATE TABLE state_meta(key,value); INSERT INTO state_meta VALUES ('fts_storage_version','--1');",
    ("CREATE TABLE state_meta(key,value); INSERT INTO state_meta VALUES ('fts_storage_version', '"
     + '9' * 5000 + "');"),
])
@pytest.mark.parametrize('main, status', [(36, 'newer'), (24, 'older')])
def test_ancillary_damage_cannot_hide_main_stamp(tmp_path, bad_meta, main, status):
    (tmp_path / 'config.yaml').write_text('_config_version: 33', encoding='utf-8')
    with closing(sqlite3.connect(tmp_path / 'state.db', autocommit=True)) as db:
        db.executescript('CREATE TABLE schema_version(version integer);' + bad_meta)
        db.execute('INSERT INTO schema_version VALUES (?)', (main,))
    result = detect(discover(tmp_path))
    assert result.status('root', 'state.db') == status
    assert ('root', 'state.db#state_meta.fts_storage_version') in result.unknown
    assert not result.allowed


def test_core_future_and_ambiguous_room_are_independent(tmp_path):
    with closing(sqlite3.connect(tmp_path / 'state.db', autocommit=True)) as db:
        db.executescript('CREATE TABLE schema_version(version integer);'
                         'INSERT INTO schema_version VALUES (36);'
                         'CREATE TABLE hosted_room_policy_transcript_state(room_id, schema_version);'
                         "INSERT INTO hosted_room_policy_transcript_state VALUES ('room', 1), ('room', 3);")
    result = detect(discover(tmp_path))
    assert result.too_new == (('root', 'state.db'),)
    assert ('root', 'state.db#room') in result.ambiguous_stamps
    assert not result.allowed


def test_detection_does_not_copy_exterior_wal(tmp_path, monkeypatch):
    from hermes_upgrade.engine import home as sqlite_home

    root = tmp_path / 'home'
    root.mkdir()
    store = root / 'state.db'
    sidecar = root / 'state.db-wal'
    exterior = tmp_path / 'outside.wal'
    with closing(sqlite3.connect(store, autocommit=True)) as db:
        db.execute('PRAGMA journal_mode=WAL')
        db.execute('CREATE TABLE schema_version(version integer)')
        db.execute('INSERT INTO schema_version VALUES (35)')
        payload = sidecar.read_bytes()
    exterior.write_bytes(payload)
    try:
        sidecar.symlink_to(exterior)
    except (OSError, NotImplementedError) as error:
        pytest.skip(f'symlinks unavailable: {error}')
    copied = []
    copy_file = sqlite_home.copy_file

    def record(src, dst, **kwargs):
        copied.append(src.resolve())
        return copy_file(src, dst, **kwargs)

    monkeypatch.setattr(sqlite_home, 'copy_file', record)
    detect(discover(root))
    assert exterior not in copied


def test_future_telegram_survives_old_main_and_bad_fts(tmp_path):
    with closing(sqlite3.connect(tmp_path / 'state.db', autocommit=True)) as db:
        db.executescript('CREATE TABLE schema_version(version integer);'
                         'INSERT INTO schema_version VALUES (24);'
                         'CREATE TABLE state_meta(key,value);'
                         "INSERT INTO state_meta VALUES ('fts_storage_version','bad'),"
                         "('telegram_dm_topic_schema_version','4');")
    result = detect(discover(tmp_path), force_older_data=True)
    assert result.too_new == result.below_floor == (('root', 'state.db'),)
    assert result.status('root', 'state.db#state_meta.telegram_dm_topic_schema_version') == 'newer'
    assert not result.allowed
