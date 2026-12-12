import sqlite3
from contextlib import closing

import pytest
from harness import stage

from hermes_upgrade.detect import detect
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
