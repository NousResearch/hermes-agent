"""A client that attaches after children started can steer one and stop another; old handles stay inert."""
import json
from pathlib import Path
import subprocess
import sys

from tests.gateway.fixtures.local_recovery_probe import child_env


def test_cold_client_controls_preexisting_children_and_stale_handles_reach_no_successor(tmp_path):
    root = Path(__file__).resolve().parents[2]
    home, user = tmp_path / 'state', tmp_path / 'user'
    home.mkdir()
    user.mkdir()
    env = child_env()
    env.update(HOME=str(user), USERPROFILE=str(user), HERMES_HOME=str(home),
               PYTHONPATH=str(root), PYTHONUNBUFFERED='1')
    result = subprocess.run([sys.executable, str(root / 'tests/gateway/fixtures/subagent_remote_control_peer.py')],
                            cwd=tmp_path, env=env, capture_output=True, text=True, timeout=150, check=False)
    assert result.returncode == 0, result.stdout + result.stderr
    receipt = json.loads((home / 'receipt.json').read_text())
    assert receipt['cold_frames_before'] == [], receipt
    assert sorted(r['goal'] for r in receipt['cold_list']) == ['ALPHA_GOAL', 'BRAVO_GOAL'], receipt
    assert all(r['accepting_steer'] for r in receipt['cold_list']), receipt
    assert receipt['steer_alpha']['status'] == 'queued', receipt
    assert receipt['stop_bravo']['found'] is True, receipt
    assert receipt['first_summaries']['ALPHA'] == 'ALPHA_FINAL steered=True', receipt
    assert receipt['first_terminal']['ALPHA'] == ['subagent.complete:completed'], receipt
    assert receipt['first_terminal']['BRAVO'] == ['subagent.complete:interrupted'], receipt
    assert receipt['cold_terminal'] == receipt['first_terminal'], receipt
    assert receipt['handles_distinct'] is True, receipt
    assert receipt['stale_steer']['status'] == 'rejected', receipt
    assert receipt['stale_stop']['found'] is False, receipt
    assert receipt['charlie_terminal'] == ['subagent.complete:completed'], receipt
    assert receipt['charlie_summary'] == 'CHARLIE_FINAL steered=False', receipt
