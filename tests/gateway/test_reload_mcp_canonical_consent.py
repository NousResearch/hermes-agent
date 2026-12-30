"""The shared owner's ``reload.mcp`` honours the typed answer and the ``always`` opt-out in the authority's own
profile, the same way the TUI gateway does."""
import json
from pathlib import Path
import subprocess
import sys

from tests.gateway.fixtures.local_recovery_probe import child_env


def test_canonical_reload_mcp_asks_cancels_and_saves_always_before_refusing(tmp_path):
    """No consent asks; a typed cancel cancels; ``always`` saves the opt-out once the reload has run, and the
    refusal for a server that did not connect says so first in its one-line detail."""
    root = Path(__file__).resolve().parents[2]
    home, user = tmp_path / 'state', tmp_path / 'user'
    home.mkdir()
    user.mkdir()
    env = child_env()
    env.update(HOME=str(user), USERPROFILE=str(user), HERMES_HOME=str(home),
               PYTHONPATH=str(root), PYTHONUNBUFFERED='1')
    result = subprocess.run([sys.executable, str(root / 'tests/gateway/fixtures/reload_mcp_consent_peer.py')],
                            cwd=root, env=env, capture_output=True, text=True, timeout=120, check=False)
    assert result.returncode == 0, result.stdout + result.stderr
    receipt = json.loads((home / 'receipt.json').read_text())
    assert receipt['bare'] == {'status': 'confirm_required', 'opted_out': None}, receipt
    assert receipt['cancel'] == {'status': 'cancelled', 'opted_out': None}, receipt
    assert receipt['cancel_gate'] is True, receipt
    assert receipt['always'] == {'reason': 'mcp_servers_unavailable',
                                 'detail': 'confirm prompt now off; did not connect: dead'}, receipt
    assert receipt['always_gate'] is False, receipt
    assert receipt['after']['reason'] == 'mcp_servers_unavailable', receipt
