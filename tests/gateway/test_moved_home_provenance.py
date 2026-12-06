"""A home moved on the same host (old path left as a symlink to the new one) still owns the provenance
its chats committed before the move: restore_provenance compares the home fields by directory, not by
spelling. Anything else (another directory, connector, profile, a relay seal) keeps refusing."""
from gateway.session_ingress_context import _same_provenance


def _homes(tmp_path):
    real = tmp_path / 'new-user' / '.hermes' / 'profiles' / 'p'
    real.mkdir(parents=True)
    (tmp_path / 'old-user').symlink_to(tmp_path / 'new-user')
    old = tmp_path / 'old-user' / '.hermes' / 'profiles' / 'p'
    return old, real


def _prov(home, **extra):
    return {'transport_home': str(home), 'runtime_home': str(home), 'platform': 'slack',
            'connector': 'c1', 'transport_profile': 'p', **extra}


def test_old_spelling_of_same_home_matches(tmp_path):
    old, real = _homes(tmp_path)
    assert _same_provenance(_prov(old), _prov(real.resolve()))


def test_other_directory_still_refused(tmp_path):
    _, real = _homes(tmp_path)
    other = tmp_path / 'other' / 'p'
    other.mkdir(parents=True)
    assert not _same_provenance(_prov(other), _prov(real.resolve()))


def test_non_home_fields_must_match_exactly(tmp_path):
    old, real = _homes(tmp_path)
    assert not _same_provenance(_prov(old, connector='c2'), _prov(real.resolve()))
    assert not _same_provenance(_prov(old, transport_profile='q'), _prov(real.resolve()))
    stored = _prov(old)
    stored.pop('transport_profile')
    assert not _same_provenance(stored, _prov(real.resolve()))


def test_relay_sealed_provenance_keeps_exact_compare(tmp_path):
    old, real = _homes(tmp_path)
    assert not _same_provenance(_prov(old, relay='seal'), _prov(real.resolve(), relay='seal'))


def test_relative_home_never_matches(tmp_path):
    _, real = _homes(tmp_path)
    assert not _same_provenance(_prov('profiles/p'), _prov(real.resolve()))
