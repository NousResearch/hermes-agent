"""A `launchctl disable`d label answers ``bootstrap`` with EIO (5) — the same exit code an
unmanageable domain gives. ``_launchctl_bootstrap`` must clear the override instead of degrading
the host to an unsupervised detached gateway."""

import subprocess
from types import SimpleNamespace

import pytest

import hermes_cli.gateway as gateway_cli

PLIST = "/tmp/ai.hermes.gateway.plist"
DOMAIN = "gui/501"
LABEL = "ai.hermes.gateway"


def test_disabled_label_is_enabled_then_retried(monkeypatch):
    calls = []
    state = {"disabled": True}

    def fake_run(cmd, check=True, **kwargs):
        calls.append(cmd)
        if cmd[1] == "print-disabled":
            line = f'\t"{LABEL}" => {"disabled" if state["disabled"] else "enabled"}\n'
            return SimpleNamespace(returncode=0, stdout=line, stderr="")
        if cmd[1] == "enable":
            state["disabled"] = False
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        if cmd[1] == "bootstrap" and state["disabled"]:
            raise subprocess.CalledProcessError(5, cmd)
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(gateway_cli.subprocess, "run", fake_run)

    gateway_cli._launchctl_bootstrap(DOMAIN, PLIST, LABEL)

    assert calls[-2:] == [
        ["launchctl", "enable", f"{DOMAIN}/{LABEL}"],
        ["launchctl", "bootstrap", DOMAIN, PLIST],
    ]
    assert state["disabled"] is False


def test_unmanageable_domain_still_reraises(monkeypatch):
    """No disabled override → the error must reach the detached-fallback policy unchanged."""

    def fake_run(cmd, check=True, **kwargs):
        if cmd[1] == "bootstrap":
            raise subprocess.CalledProcessError(5, cmd)
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(gateway_cli.subprocess, "run", fake_run)

    with pytest.raises(subprocess.CalledProcessError) as excinfo:
        gateway_cli._launchctl_bootstrap(DOMAIN, PLIST, LABEL)
    assert excinfo.value.returncode == 5
