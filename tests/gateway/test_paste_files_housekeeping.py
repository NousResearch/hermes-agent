"""The gateway's hourly paste sweep removes week-old collapsed pastes from every home it serves.

The Ink TUI, Desktop and the Webapp write a large paste under the profile home of their connection, and
one gateway serves every profile, so the sweep goes by path over the launch home and each served profile
home (the housekeeping thread carries no profile scope).
"""

import os
import time
from types import SimpleNamespace

import gateway.run as gateway_run

EIGHT_DAYS, SIX_DAYS = 8 * 24 * 3600, 6 * 24 * 3600


class _StopAfterTicks:
    def __init__(self, ticks):
        self.left = ticks

    def is_set(self):
        return self.left <= 0

    def wait(self, timeout=None):
        self.left -= 1
        return True


def _aged_paste(home, name, age_seconds):
    path = home / "pastes" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("pasted", encoding="utf-8")
    then = time.time() - age_seconds
    os.utime(path, (then, then))
    return path


def test_hourly_sweep_removes_week_old_pastes_from_every_served_home(tmp_path, monkeypatch):
    from agent import curator
    from agent.checkpoints import maintenance as checkpoint_maintenance

    launch = tmp_path / "launch"
    served, unused = launch / "profiles" / "b", launch / "profiles" / "c"
    for home in (launch, served, unused):
        home.mkdir(parents=True)
        (home / "config.yaml").write_text("model:\n  provider: nous\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(launch))
    # Neither is what this test is about, and both can run for tens of seconds.
    monkeypatch.setattr(checkpoint_maintenance, "auto_prune_from_config", lambda: None)
    monkeypatch.setattr(curator, "maybe_run_curator", lambda **_kw: None)
    runner = SimpleNamespace(config=SimpleNamespace(
        multiplex_profiles=True,
        _runtime_profile_homes=(("default", launch), ("b", served), ("c", unused))))
    old = [_aged_paste(home, "paste_1_101010.txt", EIGHT_DAYS) for home in (launch, served)]
    recent = [_aged_paste(home, "paste_2_111111.txt", SIX_DAYS) for home in (launch, served)]

    gateway_run._start_gateway_housekeeping(_StopAfterTicks(59), interval=0, runner=runner)
    assert all(path.exists() for path in old)  # the sweep is hourly: tick 60

    gateway_run._start_gateway_housekeeping(_StopAfterTicks(60), interval=0, runner=runner)
    assert not any(path.exists() for path in old)
    assert all(path.exists() for path in recent)
    assert not (unused / "pastes").exists()  # a home that never collapsed a paste is given no folder
