import os
import subprocess
import sys
from pathlib import Path

import pytest
from driver import Reporter

from hermes_upgrade.engine.api import Migration, Notice, Owed, Step
from hermes_upgrade.engine.home import discover
from hermes_upgrade.engine.journal import Journal
from hermes_upgrade.engine.runner import recover, rollback, run


def migrate(root, *, legacy=False):
    if legacy:
        append = Journal.append

        def old_append(self, txn, kind, data):
            if kind == 'COMMIT_INTENT':
                for entry in data['owed']:
                    entry.pop('id', None)
            return append(self, txn, kind, data)

        Journal.append = old_append

    def apply(c):
        c.home.write_bytes('datum', b'new')
        c.owe('runtime', 'step', id='step-id')
        c.owe('runtime', 'step', id='ignored-by-equality')

    notice = Notice('notice-id', 'root', 'runtime', 'notice', lambda h: True)
    migration = Migration('a', 'b', (Step('s', 's', 'root', lambda c: True, apply),), notices=(notice,))
    return run(discover(root), (migration,), reporter=Reporter(), evidence=None)


def test_owed_id_is_metadata_not_equality():
    fields = ('a__b', 'root', 'runtime', 'notice')
    assert Owed(*fields, id='a') == Owed(*fields, id='b') == Owed(*fields)
    assert len({Owed(*fields, id='a'), Owed(*fields, id='b')}) == 1


@pytest.mark.parametrize('undo', [False, True])
@pytest.mark.parametrize('legacy', [False, True])
def test_owed_id_survives_interrupted_intent(tmp_path, legacy, undo):
    gold = tmp_path / 'gold'
    gold.mkdir()
    result = migrate(gold)
    expected = [('step', 'step-id'), ('notice', 'notice-id')]
    assert [(entry.message, entry.id) for entry in result.owed] == expected
    log = Journal(gold / '.upgrade/journal.jsonl')
    intent = next(row for row in log.records if row['type'] == 'COMMIT_INTENT')
    root = tmp_path / 'interrupted'
    root.mkdir()
    proc = subprocess.run([sys.executable, __file__, root, str(legacy)], capture_output=True, check=False,
                          env=os.environ | {'HERMES_UPGRADE_CRASH_AFTER': str(intent['seq'])})
    assert proc.returncode == 70, proc.stderr
    stored = next(row['data']['owed'] for row in Journal(root / '.upgrade/journal.jsonl').records
                  if row['type'] == 'COMMIT_INTENT')
    assert [entry.get('id') for entry in stored] == ([None, None] if legacy else ['step-id', 'notice-id'])
    inst = discover(root)
    recovered = recover(inst, rollback=undo, reporter=Reporter())
    assert recovered is not None
    if undo:
        assert recovered.owed == ()
    else:
        assert recovered.owed is not None
        assert [entry.id for entry in recovered.owed] == [entry.get('id') for entry in stored]
        rollback(inst, reporter=Reporter())
    assert not (root / 'datum').exists()


if __name__ == '__main__':
    migrate(Path(sys.argv[1]), legacy=sys.argv[2] == 'True')
