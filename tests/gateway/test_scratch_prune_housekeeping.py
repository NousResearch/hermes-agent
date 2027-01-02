"""Scratch pruning rides the gateway housekeeping tick, for every home the gateway serves.

A process asks for a scratch root's prune once, when it first resolves that root. A gateway stays
up for days and serves every profile from one process, so "once per process" was "once ever" for
the launch home and "never" for most served profiles: one deployment's profile scratch reached
1.4 GB with its ``.last_prune`` stamp nine days old. The chore re-asks the stamped hour on every
tick, by path, for the launch home and each served profile home.
"""

import os
import time
from types import SimpleNamespace

import gateway.run as gateway_run
from hermes_constants import get_scratch_dir


class _OneTickStopEvent:
    def __init__(self):
        self.waited = False

    def is_set(self):
        return self.waited

    def wait(self, timeout=None):
        self.waited = True
        return True


def test_housekeeping_prunes_every_served_home_again_once_its_hour_is_up(scratch_prune_spawns, tmp_path, monkeypatch):
    import hermes_constants as constants
    from agent.checkpoints import maintenance as checkpoint_maintenance

    launch = tmp_path / "launch"
    served, unused = launch / "profiles" / "b", launch / "profiles" / "c"
    for home in (launch, served, unused):
        home.mkdir(parents=True)
        (home / "config.yaml").write_text("model:\n  provider: nous\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(launch))
    # Its ``git gc`` is not what this test is about, and it can block for tens of seconds.
    monkeypatch.setattr(checkpoint_maintenance, "auto_prune_from_config", lambda: None)
    runner = SimpleNamespace(config=SimpleNamespace(
        multiplex_profiles=True,
        _runtime_profile_homes=(("default", launch), ("b", served), ("c", unused))))

    # Boot: this process resolves both roots, which spends its one pass per root.
    monkeypatch.setattr(constants, "_scratch_pruned_roots", set(), raising=False)
    scratches = [get_scratch_dir(home) for home in (launch, served)]
    for scratch in scratches:
        (scratch / ".last_prune").touch()
    scratch_prune_spawns.clear()

    gateway_run._start_gateway_housekeeping(_OneTickStopEvent(), interval=0, runner=runner)
    assert scratch_prune_spawns == []  # inside the stamped hour: a tick starts nothing

    two_hours_ago = time.time() - 2 * 3600
    for scratch in scratches:
        os.utime(scratch / ".last_prune", (two_hours_ago, two_hours_ago))
    gateway_run._start_gateway_housekeeping(_OneTickStopEvent(), interval=0, runner=runner)
    assert scratch_prune_spawns == scratches  # the launch home and the served profile, by path

    gateway_run._start_gateway_housekeeping(_OneTickStopEvent(), interval=0, runner=runner)
    assert scratch_prune_spawns == scratches  # stamped again: the next tick starts nothing
    # A served profile that never wrote a scratch folder is given none (no folder, stamp or child).
    assert not (unused / "cache" / "scratch").exists()
