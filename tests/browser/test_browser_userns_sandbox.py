"""Chromium's sandbox decision on a host whose kernel refuses its namespaces but carries no container marker.

Regression: the hosted desktop image runs under a runtime with no ``/.dockerenv`` and no ``docker`` cgroup, its
seccomp profile refuses ``unshare(CLONE_NEWUSER)``, and both the agent's browser and the dock's Browser icon
died with 'No usable sandbox!'.
"""

from __future__ import annotations

import os
import shutil
import subprocess

import pytest

from browser import desktop_profile, launcher


def _seated_non_root(monkeypatch, probe: str) -> None:
    monkeypatch.setattr(os, "geteuid", lambda: 10000)
    monkeypatch.setattr(launcher, "running_in_docker", lambda: False)
    monkeypatch.setattr(launcher, "apparmor_restricts_unprivileged_userns", lambda: False)
    monkeypatch.setattr(launcher, "_max_user_namespaces", lambda: "63000")
    monkeypatch.setattr(launcher, "_USERNS_PROBE", probe)
    monkeypatch.setattr(launcher, "_userns_blocked", None)
    monkeypatch.setattr("browser.session_cloud.chromium_args", list)


@pytest.mark.platforms("linux")
@pytest.mark.parametrize(("probe", "bypass"), [
    ("import sys; sys.exit(101)", True),   # EPERM: seccomp or a policy sysctl refuses the namespaces
    ("import sys; sys.exit(128)", False),  # ENOSPC under a nonzero limit: quota momentarily used up
    ("import sys; sys.exit(1)", False),    # the probe itself broke: no verdict, keep the sandbox
])
def test_kernel_verdict_reaches_agent_and_dock_argv(monkeypatch, probe, bypass):
    _seated_non_root(monkeypatch, probe)
    agent = launcher.build_chromium_argv("/opt/chrome", "/p/dir", packaged=True, headed=False, sandbox_bypass=True)
    dock = desktop_profile.dock_argv("/opt/chrome", "/p/dir")
    for argv in (agent, dock):
        assert set(launcher.CHROMIUM_SANDBOX_BYPASS_ARGS) <= set(argv) if bypass else "--no-sandbox" not in argv
    # Only a standing refusal is remembered; a transient or broken probe is asked again at the next launch.
    assert launcher._userns_blocked is (True if bypass else None)


@pytest.mark.platforms("linux")
@pytest.mark.skipif(shutil.which("unshare") is None, reason="util-linux unshare not installed")
def test_real_probe_agrees_with_util_linux(monkeypatch):
    """The shipped probe, run for real, answers what util-linux's unshare(1) says about the same namespaces."""
    monkeypatch.setattr(launcher, "_userns_blocked", None)
    util = subprocess.run(["unshare", "--user", "--pid", "--net", "--fork", "true"],
                          stdin=subprocess.DEVNULL, capture_output=True, timeout=30, check=False)
    err = util.stderr.decode("utf-8", "replace")
    if util.returncode == 0:
        expected = False
    elif "Operation not permitted" in err or ("No space left" in err and launcher._max_user_namespaces() == "0"):
        expected = True
    else:
        pytest.skip(f"util-linux saw a transient refusal, no standing verdict to compare: {err.strip()}")
    assert launcher.userns_sandbox_blocked() is expected
