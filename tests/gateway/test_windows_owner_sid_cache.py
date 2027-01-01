"""Windows owner lookups reuse only a successful SID for the current process."""
import os
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest

from gateway import runtime_bootstrap_windows, session_worker_reservation as reservation
from gateway.owner_identity import host_owner_subject


@pytest.fixture
def lookup(monkeypatch):
    monkeypatch.setattr(reservation, '_owner_sid_cache', None, raising=False)
    lookup = Mock(return_value='owner')
    monkeypatch.setattr(runtime_bootstrap_windows, '_process_sid', lookup)
    return lookup


@pytest.mark.platforms('windows')
def test_host_and_worker_share_one_current_process_lookup(lookup):
    for _ in range(20):
        assert host_owner_subject() == 'sid:owner'
        assert reservation.owner_worker_subject() == 'sid:owner'
    lookup.assert_called_once_with(os.getpid())


@pytest.mark.platforms('windows')
def test_pid_change_replaces_the_cached_subject(monkeypatch, lookup):
    pid = Mock(return_value=101)
    monkeypatch.setattr(reservation, 'os', SimpleNamespace(name=os.name, getpid=pid))
    lookup.side_effect = ['first', 'second', 'third']
    assert reservation.owner_worker_subject() == 'sid:first'
    pid.return_value = 202
    assert reservation.owner_worker_subject() == 'sid:second'
    assert reservation.owner_worker_subject() == 'sid:second'
    pid.return_value = 101
    assert reservation.owner_worker_subject() == 'sid:third'
    assert lookup.call_args_list == [call(101), call(202), call(101)]


@pytest.mark.platforms('windows')
def test_failed_token_lookup_propagates_then_retries(lookup):
    failure = PermissionError('token query failed')
    lookup.side_effect = [failure, 'owner', 'unexpected']
    with pytest.raises(PermissionError) as exc:
        reservation.owner_worker_subject()
    assert exc.value is failure
    assert reservation.owner_worker_subject() == 'sid:owner'
    assert reservation.owner_worker_subject() == 'sid:owner'
    assert lookup.call_args_list == [call(os.getpid()), call(os.getpid())]
