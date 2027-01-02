"""Local automation completion survives owner kill without duplicate execution."""
from tests.gateway.test_local_automation import _probe


def test_local_completion_survives_owner_kill_without_duplicate(tmp_path):
    _probe(tmp_path, 'restart')
