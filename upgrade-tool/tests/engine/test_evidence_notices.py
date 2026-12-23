import copy
import pickle

from driver import Reporter

from hermes_upgrade.cli import _sections
from hermes_upgrade.detect.report import Datum, Detection
from hermes_upgrade.engine.api import Migration, Notice, Owed
from hermes_upgrade.engine.home import discover
from hermes_upgrade.engine.journal import Journal
from hermes_upgrade.engine.recovery import History
from hermes_upgrade.engine.runner import run


def test_path_admissibility_does_not_use_component_levels():
    row = Datum('root', 'state.db#component', 'known', 'v1.0.2', None, ())
    evidence = Detection((row,), None, 'v1.0.2', 'v0.23.1', 'v0.23.1', (('root', 'old.db'),),
                         (('root', 'new.db'),), (), (), False, False)
    assert not evidence.path_admissible('root', 'old.db')
    assert not evidence.path_admissible('root', 'new.db')
    assert evidence.path_admissible('root', 'state.db')
    assert evidence.path_admissible('profile:other', 'new.db')


def test_notices_keep_equal_messages_for_distinct_members(tmp_path):
    notice = Notice('members', 'root', entries=lambda _: [
        ('later', 'same', 'first'), ('later', 'same', 'first'), ('later', 'same', 'second'),
    ])
    migration = Migration('a', 'b', notices=(notice,))
    result = run(discover(tmp_path), (migration,), reporter=Reporter(), evidence=None)
    assert len(result.owed) == 2
    row = {'migration': 'a__b', 'home': 'root', 'kind': 'later', 'message': 'same', 'id': 'members'}
    assert _sections(result.owed)['notices'] == [row, row]
    for original in (*result.owed, Owed('a__b', 'root', 'later', 'same')):
        # Round-trip only the trusted instance constructed in this test.
        assert copy.deepcopy(original) == pickle.loads(pickle.dumps(original)) == original
    history = History(Journal(tmp_path / '.upgrade/journal.jsonl'))
    assert history.owed[history.active[0]] == result.owed
