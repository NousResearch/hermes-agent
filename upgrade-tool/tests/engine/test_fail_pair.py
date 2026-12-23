import os
import subprocess
import sys
from pathlib import Path

import pytest
from driver import Reporter

from hermes_upgrade.engine.api import Migration, Step, UpgradeError
from hermes_upgrade.engine.home import discover
from hermes_upgrade.engine.journal import Journal
from hermes_upgrade.engine.runner import MigrationRolledBackError, recover, run


def migrate(root, steps):
    run(discover(root), (Migration('a', 'b', tuple(steps)),), reporter=Reporter(), evidence=None)


@pytest.mark.parametrize('point', ['first', 'last', 'stale', 'needed', 'verify'])
def test_failed_pair_never_publishes(tmp_path, point):
    seen = []
    first = ValueError('first cause')

    def mark(ctx):
        ctx.fail_pair(first)
        ctx.fail_pair('second cause')

    def stage(ctx):
        ctx.home.write_bytes('never', b'new')
        seen.append(ctx)
        if point == 'first':
            mark(ctx)

    def decide(ctx):
        if point == 'needed':
            mark(ctx)
        return True

    def later(ctx):
        assert point not in ('first', 'needed')
        if point in ('last', 'stale'):
            mark(seen[0] if point == 'stale' else ctx)

    def verify(ctx):
        if point == 'verify':
            mark(seen[0])

    steps = [Step('one', 'one', 'root', decide, stage),
             Step('two', 'two', 'root', lambda c: True, later, verify=verify)]
    with pytest.raises(MigrationRolledBackError, match='a__b rolled back: first cause') as caught:
        migrate(tmp_path, steps)
    assert caught.value.cause is first
    assert first.__notes__ == ['second cause']
    assert not (tmp_path / 'never').exists()
    rows = Journal(tmp_path / '.upgrade/journal.jsonl').records
    assert 'COMMIT_INTENT' not in {r['type'] for r in rows}
    assert rows[-1]['type'] == 'TXN_ROLLED_BACK'


def test_fail_pair_immediately_before_intent(tmp_path):
    seen = []

    class CancelAtCommit(Reporter):
        def committing(self, operations):
            seen[0].fail_pair('cancel after verification')

    def edit(ctx):
        seen.append(ctx)
        ctx.home.write_bytes('never', b'new')

    migration = Migration('a', 'b', (Step('edit', 'edit', 'root', lambda c: True, edit),))
    with pytest.raises(MigrationRolledBackError, match='cancel after verification'):
        run(discover(tmp_path), (migration,), reporter=CancelAtCommit(), evidence=None)
    assert not (tmp_path / 'never').exists()
    assert not any(r['type'] == 'COMMIT_INTENT' for r in Journal(tmp_path / '.upgrade/journal.jsonl').records)


def test_fail_pair_refuses_after_intent(tmp_path):
    saved = []
    migrate(tmp_path, [Step('save', 'save', 'root', lambda c: True, saved.append)])
    with pytest.raises(UpgradeError, match='already committed to publication'):
        saved[0].fail_pair('too late')


def interrupted(root):
    def apply(ctx):
        ctx.home.write_bytes('never', b'new')
        ctx.fail_pair('stop')
        os._exit(70)

    migrate(root, [Step('edit', 'edit', 'root', lambda c: True, apply)])


@pytest.mark.parametrize('undo', [False, True])
def test_recovery_after_exit_with_failure_latched(tmp_path, undo):
    res = subprocess.run([sys.executable, __file__, tmp_path], capture_output=True, check=False)
    assert res.returncode == 70, res.stderr
    recover(discover(tmp_path), rollback=undo, reporter=Reporter())
    assert not (tmp_path / 'never').exists()
    rows = Journal(tmp_path / '.upgrade/journal.jsonl').records
    assert 'COMMIT_INTENT' not in {r['type'] for r in rows}


if __name__ == '__main__':
    interrupted(Path(sys.argv[1]))
