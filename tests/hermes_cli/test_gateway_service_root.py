"""A service definition points at the stable install tree, never at a managed environment workspace.

``hermes gateway install`` embeds the checkout the command ran from. Under the PM-managed layout that
checkout is ``<home>/installs/<pkg>/environments/<generation>/workspace`` (#130116), a generation the
next update replaces, so the launchd and systemd units must name the install's own ``hermes-agent``
tree instead -- and refuse to be written when that tree has no launcher.
"""
from __future__ import annotations

from pathlib import Path

import pytest

import hermes_cli.gateway as gateway_cli
from hermes_cli.gateway_launchd import _gateway_run_command
from hermes_cli.gateway_service_root import _service_project_root


def _managed_install(home: Path, *, with_launcher: bool = True) -> tuple[Path, Path]:
    """Lay out ``<home>/hermes-agent`` and a generation workspace; return (canonical, workspace)."""
    canonical = home / "hermes-agent"
    launcher = canonical / ".hermes" / "bin" / "hermes"
    if with_launcher:
        launcher.parent.mkdir(parents=True)
        launcher.write_text("#!/bin/sh\n", encoding="utf-8")
    workspace = home / "installs" / "pkg" / "environments" / "generation" / "workspace"
    workspace.mkdir(parents=True)
    return canonical, workspace


def test_managed_environment_workspace_uses_stable_install_root(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    canonical, workspace = _managed_install(home)
    monkeypatch.setenv("HERMES_HOME", str(home))

    assert _service_project_root(workspace) == canonical


def test_named_profile_workspace_uses_shared_install_root(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    (home / "config.yaml").write_text("profiles: {}\n", encoding="utf-8")
    canonical, workspace = _managed_install(home)
    monkeypatch.setenv("HERMES_HOME", str(home / "profiles" / "coder"))

    assert _service_project_root(workspace) == canonical


def test_managed_workspace_refuses_missing_canonical_launcher(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    _, workspace = _managed_install(home, with_launcher=False)
    monkeypatch.setenv("HERMES_HOME", str(home))

    with pytest.raises(RuntimeError, match="canonical launcher is missing"):
        _service_project_root(workspace)


def test_checkout_outside_a_managed_install_is_kept_as_is(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    checkout = tmp_path / "src" / "hermes-agent"
    checkout.mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(home))

    assert _service_project_root(checkout) == checkout


def test_systemd_unit_names_the_stable_install_not_the_workspace(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    canonical, workspace = _managed_install(home)
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(gateway_cli, "PROJECT_ROOT", workspace)

    unit = gateway_cli.generate_systemd_unit(system=False)

    assert str(workspace) not in unit
    assert str(canonical) in unit


def test_launchd_run_command_names_the_stable_install_not_the_workspace(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    canonical, workspace = _managed_install(home)
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(gateway_cli, "PROJECT_ROOT", workspace)

    command = " ".join(_gateway_run_command())

    assert str(workspace) not in command
    assert str(canonical) in command
