"""Read-only admission and final-overlay guards, exercised through the real engine."""

import json
import sqlite3
from contextlib import closing, contextmanager, nullcontext, suppress
from dataclasses import dataclass
from unittest.mock import Mock

import pytest

from hermes_upgrade.detect import detect
from hermes_upgrade.engine.api import External, Migration, Step, UpgradeError
from hermes_upgrade.engine.home import View, discover
from hermes_upgrade.engine.runner import MigrationRolledBackError, run
from hermes_upgrade.passes import api


@pytest.mark.parametrize('case', [
    'admit', 'peer', 'pragma', 'blocked-stop', 'swallowed', 'plain-catch', 'cross-member',
    'h-opener', 'h-probe', 'admit-write', 'save-hold',
    'bad-notice', 'held-notice', 'boundary-violation', 'unknown-slot', 'opener-write', 'overlap',
    'post-yield-stop', 'skip-sibling', 'plain-prefix',
    'sql-attach-staged', 'sql-staged', 'raw-stage', 'hardlink', 'stop-read-exit', 'ctx-external', 'next-slot',
])
def test_member_admission(tmp_path, case):
    text = case in {'skip-sibling', 'save-hold', 'bad-notice', 'held-notice', 'raw-stage'}
    suffix = '.json' if text else '.db'
    keys = [name + suffix for name in ('a', 'b')]
    for key in keys:
        path = tmp_path / key
        if text:
            path.write_text('{"allow": 0, "blocked": 0}\n')
        else:
            with closing(sqlite3.connect(path, autocommit=True)) as db:
                db.execute('CREATE TABLE events(name TEXT)')
    if case == 'hardlink':
        second = tmp_path / keys[1]
        second.unlink()
        try:
            second.hardlink_to(tmp_path / keys[0])
        except OSError as exc:
            pytest.skip(f'hard links unavailable: {exc}')
    install = discover(tmp_path)
    before = [(tmp_path / key).read_bytes() for key in keys]
    admitted = set()
    target = '0.20.1'

    external = tmp_path.parent / f'{tmp_path.name}-external'
    external.write_bytes(b'original')
    ran = []
    peers = []
    writable = []

    @contextmanager
    def opener(ctx, member, write, machine):
        if write:
            writable.append(member.key)
        if write and case in {'admit', 'peer'}:
            assert admitted == set(keys)
        if member.key == keys[0] and ((write and case == 'h-opener') or (not write and case == 'h-probe')):
            raise api.StopBeforeOpen('H01', 'before yield')
        assert not (write and case == 'skip-sibling' and member.key == keys[0])
        if text:
            yield json.loads(member.home.read_text(member.key)), None
        else:
            if write and member.key == keys[0] and case == 'opener-write':
                with suppress(UpgradeError):
                    ctx.home.store(keys[1])
            db = member.home.store(member.key) if write else member.home.store_reader(member.key)
            if write and case == 'boundary-violation' and member.key == keys[0]:
                db.set_authorizer(lambda event, arg, *_: (
                    sqlite3.SQLITE_DENY if (event, arg) == (sqlite3.SQLITE_TRANSACTION, 'BEGIN')
                    else sqlite3.SQLITE_OK
                ))
            try:
                yield db, None
                if not write and case == 'stop-read-exit' and member.key == keys[0]:
                    raise api.StopBeforeOpen('H01', 'after yield')
            finally:
                if write:
                    db.set_authorizer(None)

    def admit(work, state):
        admitted.add(state.key)
        if state.key == keys[0]:
            if case == 'ctx-external':
                with suppress(UpgradeError):
                    state.ctx.external('fixture').write_bytes(b'changed')
            if case == 'sql-attach-staged':
                with pytest.raises(sqlite3.DatabaseError, match='not authorized'):
                    work.execute('ATTACH DATABASE ? AS other', (str(tmp_path / 'created.db'),))
                assert not (tmp_path / 'created.db').exists()
            if case == 'sql-staged':
                assert work.execute('SELECT name FROM events').fetchall() == [('seed',)]
                assert work.execute('PRAGMA database_list').fetchone()[2] == ''
                for sql in ('PRAGMA query_only=OFF', 'INSERT INTO events VALUES (\'bad\')',
                            'CREATE TEMP TABLE bad(x)', 'PRAGMA application_id=5'):
                    with pytest.raises(sqlite3.DatabaseError, match='not authorized'):
                        work.execute(sql)
            if case == 'raw-stage':
                assert not hasattr(state.home, 'overlay')
                assert not hasattr(state.home, '_view')
                assert state.home.location(state.key) == str(tmp_path / state.key)
                assert json.loads(state.home.read_text(state.key))['blocked'] == 7
            if case in {'admit', 'peer', 'cross-member', 'held-notice', 'overlap', 'skip-sibling'}:
                state.hold('D01', 'admission withheld output', blocks={'write'})
            if case in {'overlap', 'skip-sibling'}:
                return False
            if case == 'admit-write':
                with suppress(UpgradeError):
                    state.ctx.home.store(state.key)
            if case == 'unknown-slot':
                state.hold('D01', 'unknown slot', blocks={'typo'})
        return True

    def guard(work, state):
        if state.key != keys[0]:
            return
        if case in {'blocked-stop', 'next-slot'}:
            with suppress(UpgradeError):
                state.hold('D01', 'too late', blocks={'guard'})
            if case == 'blocked-stop':
                work.execute("INSERT INTO events VALUES ('leak')")
                state.stop('H01', 'cannot absorb violation')
        if case == 'post-yield-stop':
            raise api.StopBeforeOpen('H01', 'too late')
        if case == 'held-notice':
            state.hold('D01', 'legacy held')
        if case == 'plain-prefix':
            state.hold('D01', 'remaining publishing slots withheld')

    def first(work, state):
        if case == 'plain-prefix' and state.key == keys[0]:
            work.execute("INSERT INTO events VALUES ('first')")

    def write(work, state):
        if text:
            work['blocked'] = 1
        elif case == 'pragma' and state.key == keys[0]:
            work.execute('PRAGMA application_id=1234')
        else:
            work.execute("INSERT INTO events VALUES ('write')")

    def allow(work, state):
        ran.append(state.key)
        if text:
            work['allow'] = 1
            if case == 'skip-sibling':
                state.home.write_text(keys[0], '{"allow": 0, "blocked": 9}')
        elif case == 'overlap' and state.key == keys[1]:
            state.home.write_bytes(keys[0], state.home.read_bytes(keys[1]))
            work.execute("INSERT INTO events VALUES ('allow')")
        elif case == 'cross-member' and state.key == keys[1]:
            with suppress(UpgradeError):
                state.home.store(keys[0]).execute("INSERT INTO events VALUES ('leak')")
        else:
            work.execute("INSERT INTO events VALUES ('allow')")

    def peer(work, state):
        peers.append(state.key)
        if not text:
            work.execute("INSERT INTO events VALUES ('peer')")

    def tail(work, state):
        if state.key == keys[0] and case in {'pragma', 'plain-catch', 'swallowed'}:
            catch = state.suppressed(Exception, source='tagged fixture') if case == 'swallowed' else suppress(
                UpgradeError) if case == 'plain-catch' else nullcontext()
            with catch:
                state.hold('D01', 'too late', blocks={'write'})

    def save(work, state, stopped):
        if state.key == keys[0]:
            if case == 'save-hold':
                with suppress(UpgradeError):
                    state.hold('D01', 'too late', blocks={'write'})
            if case == 'bad-notice':
                with suppress(UpgradeError):
                    state.notice('unknown')
            if case == 'held-notice':
                state.notice('result')
        state.home.write_text(state.key, json.dumps(work))

    def boundary(state, error):
        with suppress(UpgradeError):
            state.hold('D01', 'too late', blocks={'write'})
        with state.suppressed(sqlite3.DatabaseError, source='tagged fixture'):
            raise error

    def pending(work, state):
        return work['allow'] == 0 if text else not work.execute(
            "SELECT 1 FROM events WHERE name='allow'"
        ).fetchone()

    variants = tuple(api.Variant(name, target, pending if name == 'allow' else lambda w, s: False,
                                 run=fn, publishes=name in {'first', 'write'})
                     for name, fn in [('first', first), ('guard', guard), ('write', write), ('peer', peer),
                                      ('allow', allow), ('tail', tail)])
    groups = {} if text else {target: (
        api.Group('first', 'guard', 'autocommit', 'fixture'),
        api.Group('write', 'peer', 'atomic', 'fixture',
                  on_transaction_error=boundary if case == 'boundary-violation' else None),
        api.Group('allow', 'tail', 'autocommit', 'fixture'),
    )}
    binding = api.Binding(
        opener, members=lambda ctx: (api.Member(ctx.home, key) for key in keys),
        admit=admit, groups=groups, save=save if text else None,
        writes=(lambda ctx, m: (api.Member(m.home, keys[0]),) if m.key == keys[1] else ())
        if case == 'overlap' else None,
        result_notice_ids=('result',) if case == 'held-notice' else (),
    )
    shape = 'tree' if case == 'skip-sibling' else 'family'
    spec = {'toy': api.Pass('toy', 'each-home', 'text' if text else 'sqlite connection', shape, '*')}
    registry = api.Registry({target: {'toy': tuple(api.Slot(v.routine, None, target) for v in variants)}},
                            spec, {'toy': binding}, variants,
                            notice_rows={'result': ('X1', 'toy', target, target, '(a)', 'success notice')},
                            notice_triggers={'result': 'save-result'} if case == 'held-notice' else {})
    prefix = ()
    if case in {'sql-attach-staged', 'sql-staged', 'raw-stage'}:
        def seed(ctx):
            if text:
                ctx.home.write_text(keys[0], '{"allow": 0, "blocked": 7}')
            else:
                ctx.home.store(keys[0]).execute("INSERT INTO events VALUES ('seed')")

        prefix = (Step('seed', 'seed', 'each-home', lambda ctx: True, seed),)
    externals = (External('fixture', 'fixture', lambda: (external,)),) if case == 'ctx-external' else ()
    migration = Migration('0.20.0', target, prefix + registry.steps(target), externals=externals)

    def upgrade():
        return run(install, [migration], reporter=Mock(), evidence=detect(install))

    if prefix:
        upgrade()
        return
    good = {'admit', 'peer', 'h-opener', 'h-probe', 'held-notice', 'skip-sibling', 'plain-prefix'}
    if case not in good:
        failures = {
            'cross-member': 'Writable store outside member', 'opener-write': 'Writable store outside member',
            'overlap': 'overlapping writable destinations',
            # On Windows the engine refuses a database with a second name before admission gets there.
            'hardlink': 'overlapping writable destinations|the database has 2 hard links',
            'unknown-slot': 'Unknown hold slots: typo',
            'admit-write': 'read-only', 'ctx-external': 'read-only',
            'post-yield-stop': 'after the opener yielded', 'stop-read-exit': 'after the opener yielded',
            'bad-notice': 'undeclared result notice',
        }
        with pytest.raises(MigrationRolledBackError, match=failures.get(case, 'outside read-only admission')):
            upgrade()
        assert [(tmp_path / key).read_bytes() for key in keys] == before
        if case in {'overlap', 'hardlink', 'stop-read-exit', 'ctx-external'}:
            assert not writable
        if case in {'stop-read-exit', 'ctx-external'}:
            assert admitted == {keys[0]}
            assert external.read_bytes() == b'original'
        if case in {'plain-catch', 'blocked-stop', 'boundary-violation'}:
            assert keys[1] not in writable
        if case in {'boundary-violation', 'blocked-stop', 'next-slot'}:
            assert not peers and not ran
    else:
        result = upgrade()
        assert [o.kind for o in result.owed] == ['damaged']
        if not text:
            for i, key in enumerate(keys):
                with closing(sqlite3.connect(tmp_path / key)) as db:
                    rows = db.execute('SELECT name FROM events ORDER BY rowid').fetchall()
                    primary = {
                        'admit': [('allow',)], 'peer': [('allow',)],
                        'plain-prefix': [('first',), ('peer',), ('allow',)],
                    }.get(case, [])
                    assert rows == (primary if i == 0 else [('write',), ('peer',), ('allow',)])
        elif case == 'held-notice':
            assert json.loads((tmp_path / keys[0]).read_text()) == {'blocked': 0, 'allow': 1}
        elif case == 'skip-sibling':
            assert json.loads((tmp_path / keys[1]).read_text()) == {'blocked': 1, 'allow': 1}
        if case in {'h-opener', 'h-probe', 'skip-sibling'}:
            assert (tmp_path / keys[0]).read_bytes() == before[0]


def test_unsearchable_member_is_stopped_before_destination_probe(tmp_path, monkeypatch):
    keys = ('blocked/item.json', 'sibling.json')
    (tmp_path / 'blocked').mkdir()
    for key in keys:
        (tmp_path / key).write_text('before')
    install = discover(tmp_path)
    evidence = detect(install)
    original = View.info

    def info(view, rel='', **kwargs):
        if rel == keys[0]:
            raise PermissionError('descendant not searchable')
        return original(view, rel, **kwargs)

    @contextmanager
    def opener(ctx, member, write, machine):
        if member.key == keys[0]:
            assert not write
            raise api.StopBeforeOpen('H01', 'ancestor not searchable')
        yield member.home.read_text(member.key), None

    target = '0.20.1'
    variant = api.Variant('write', target, lambda data, _: data == 'before',
                          run=lambda _, state: state.home.write_text(state.key, 'after'))
    binding = api.Binding(opener, members=lambda ctx: (api.Member(ctx.home, key) for key in keys))
    registry = api.Registry({target: {'toy': (api.Slot('write', None, target),)}},
                            {'toy': api.Pass('toy', 'each-home', 'text', 'family', '*')},
                            {'toy': binding}, (variant,))
    monkeypatch.setattr(View, 'info', info)
    migration = Migration('0.20.0', target, registry.steps(target))
    result = run(install, [migration], reporter=Mock(), evidence=evidence)
    assert [item.message for item in result.owed] == ['H01: ancestor not searchable']
    assert [(tmp_path / key).read_text() for key in keys] == ['before', 'after']


def test_member_metadata_survives_guarded_views(tmp_path):
    @dataclass(frozen=True, slots=True)
    class LabelledMember(api.Member):
        label: str = 'fixture'

    @contextmanager
    def opener(ctx, member, write, machine):
        assert isinstance(member, LabelledMember)
        assert member.label == 'fixture'
        yield member.home.read_text(member.key), None

    key = 'labelled.json'
    (tmp_path / key).write_text('before')
    install = discover(tmp_path)
    target = '0.20.1'
    variant = api.Variant('write', target, lambda data, _: data == 'before',
                          run=lambda _, state: state.home.write_text(state.key, 'after'))
    binding = api.Binding(opener, members=lambda ctx: (LabelledMember(ctx.home, key),))
    registry = api.Registry({target: {'toy': (api.Slot('write', None, target),)}},
                            {'toy': api.Pass('toy', 'each-home', 'text', 'family', '*')},
                            {'toy': binding}, (variant,))
    migration = Migration('0.20.0', target, registry.steps(target))
    run(install, [migration], reporter=Mock(), evidence=detect(install))
    assert (tmp_path / key).read_text() == 'after'


@pytest.mark.parametrize('case', ['late-before', 'next-admission-state', 'late-predicate'])
def test_retained_state_fault_reaches_pair_latch(tmp_path, monkeypatch, case):
    from hermes_upgrade.engine.txn import Context

    latch = []
    retained = []
    reporter = Mock()

    def fail_pair(self, cause):
        if not latch:
            latch.append(cause)

    def check_before_intent(*args):
        if latch:
            raise latch[0]

    monkeypatch.setattr(Context, 'fail_pair', fail_pair, raising=False)
    reporter.committing.side_effect = check_before_intent
    keys = ('a.json', 'b.json')
    for key in keys:
        (tmp_path / key).write_bytes(b'{"done": false}')

    def violate():
        with suppress(UpgradeError):
            retained[0].hold('D01', 'expired', blocks={'write'})

    @contextmanager
    def opener(ctx, m, write, machine):
        if write and case == 'late-before':
            violate()
        yield json.loads(m.home.read_text(m.key)), None

    def admit(work, state):
        if state.key == keys[0] and case != 'late-predicate':
            retained.append(state)
        elif state.key == keys[1] and case == 'next-admission-state':
            violate()
        return True

    def write(work, state):
        retained.append(state)
        state.home.write_text(state.key, '{"done": true}')

    def notice(home):
        violate()
        return False

    target = '0.20.1'
    variant = api.Variant('write', target, lambda w, s: not w['done'], run=write)
    binding = api.Binding(
        opener, admit=admit, members=lambda ctx: (api.Member(ctx.home, key) for key in keys),
    )
    registry = api.Registry({target: {'toy': (api.Slot('write', None, target),)}},
                            {'toy': api.Pass('toy', 'each-home', 'text', 'family', '*')},
                            {'toy': binding}, (variant,))
    notices = (api.NoticePredicate(applies=notice).bind('n', 'each-home', '(a)', 'fixture'),) \
        if case == 'late-predicate' else ()
    migration = Migration('0.20.0', target, registry.steps(target), notices=notices)
    install = discover(tmp_path)
    with pytest.raises(MigrationRolledBackError, match='outside read-only admission'):
        run(install, [migration], reporter=reporter, evidence=detect(install))
    assert len(latch) == 1 and isinstance(latch[0], api.PassViolation)
    assert [(tmp_path / key).read_bytes() for key in keys] == [b'{"done": false}'] * 2
