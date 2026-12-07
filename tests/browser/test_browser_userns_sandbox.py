"""Chromium's sandbox decision on a host whose kernel refuses its namespaces but carries no container marker.

Regression: the hosted desktop image runs under a runtime with no ``/.dockerenv`` and no ``docker`` cgroup, its
seccomp profile refuses ``unshare(CLONE_NEWUSER)``, and both the agent's browser and the dock's Browser icon
died with 'No usable sandbox!'.
"""

from __future__ import annotations

import os

import pytest

from browser import desktop_profile, launcher


def _seated_non_root(monkeypatch, probe: str) -> None:
    monkeypatch.setattr(os, "geteuid", lambda: 10000)
    monkeypatch.setattr(launcher, "running_in_docker", lambda: False)
    monkeypatch.setattr(launcher, "apparmor_restricts_unprivileged_userns", lambda: False)
    monkeypatch.setattr(launcher, "_USERNS_PROBE", probe)
    monkeypatch.setattr(launcher, "_userns_blocked", None)
    monkeypatch.setattr("browser.session_cloud.chromium_args", list)


@pytest.mark.platforms("linux")
@pytest.mark.parametrize(("probe", "bypass"), [
    ("import sys; sys.exit(3)", True),   # the kernel refused the sandbox's namespaces
    ("import sys; sys.exit(1)", False),  # the probe itself broke: no verdict, keep the sandbox
])
def test_kernel_verdict_reaches_agent_and_dock_argv(monkeypatch, probe, bypass):
    _seated_non_root(monkeypatch, probe)
    agent = launcher.build_chromium_argv("/opt/chrome", "/p/dir", packaged=True, headed=False, sandbox_bypass=True)
    dock = desktop_profile.dock_argv("/opt/chrome", "/p/dir")
    for argv in (agent, dock):
        assert set(launcher.CHROMIUM_SANDBOX_BYPASS_ARGS) <= set(argv) if bypass else "--no-sandbox" not in argv
