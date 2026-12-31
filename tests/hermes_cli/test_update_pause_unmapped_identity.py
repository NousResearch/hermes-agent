"""An unmapped gateway's replay runs on the home its runtime ran on (#132338 review C).

The pause records an unmapped gateway (no profile PID file, e.g. a Scheduled Task) by the argv it
replays, and its environment picks the home: the respawn's ``HERMES_HOME`` is the paused runtime's,
not the updater's. The readiness half is in ``test_update_pause_unmapped_home_proof.py``.
"""

from __future__ import annotations

import sys

import pytest


@pytest.mark.platforms("windows")  # the spec overlays the environment only on Windows
def test_an_unmapped_replay_runs_on_the_home_its_runtime_ran_on(tmp_path):
    from hermes_cli.gateway_windows import windowless_gateway_restart_spec

    paused_home = tmp_path / "profiles" / "a"
    paused_home.mkdir(parents=True)
    _argv, _cwd, env = windowless_gateway_restart_spec(
        [sys.executable, "-m", "hermes_cli.main", "gateway", "run"], home=str(paused_home))
    assert env["HERMES_HOME"] == str(paused_home.resolve()), "the replay ran on the updater's home"
