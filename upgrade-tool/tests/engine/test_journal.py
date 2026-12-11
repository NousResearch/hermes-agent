import pytest

from hermes_upgrade.engine.journal import Journal, JournalCorruptError


def test_journal(tmp_path):
    p = tmp_path / 'journal'
    j = Journal(p)
    j.append('id', 'TXN_BEGIN', {'key': 'value'})
    with p.open('ab') as f:
        f.write(b'{')
    j = Journal(p)
    assert j.records[0]['data'] == {'key': 'value'}
    j.append('id', 'VERIFIED', {})
    assert [r['seq'] for r in Journal(p).records] == [1, 2]
    valid = p.read_bytes()
    p.write_bytes(valid.replace(b'VERIFIED', b'verified'))
    assert len(Journal(p).records) == 1
    p.write_bytes(valid.replace(b'value', b'Value'))
    with pytest.raises(JournalCorruptError):
        Journal(p)
