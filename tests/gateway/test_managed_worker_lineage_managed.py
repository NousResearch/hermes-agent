"""Real managed-worker owner parity: stable admission IDs, physical history and terminal publication."""
import pytest

from tests.gateway.test_managed_worker_lineage import run_worker_lineage_case


@pytest.mark.parametrize('invariant', ['finish', 'reset', 'rewind', 'initialization'])
def test_worker_lineage_and_settlement_managed(tmp_path, invariant):
    run_worker_lineage_case(tmp_path, 'managed', invariant)
