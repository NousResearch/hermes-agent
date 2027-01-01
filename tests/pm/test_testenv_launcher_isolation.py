"""Disposable PM test activation must not refresh the installation's launchers."""

from contextlib import nullcontext
import importlib

import pytest

import pm
from hermes_cli import venv_sync
from pm import cli, environments, runtime, testenv


@pytest.mark.parametrize(
    "flags, expected_extras",
    [
        pytest.param([], [], id="ordinary-install"),
        pytest.param(["--test-environment"], [None], id="default-test-environment"),
        pytest.param(["--test-environment=anthropic"], [["anthropic"]], id="selected-test-extras"),
        pytest.param(["--trust-recorded", "--test-environment"], [None], id="shell-activation"),
    ],
)
def test_install_only_refreshes_launchers_outside_test_activation(
    tmp_path, monkeypatch, flags, expected_extras,
):
    # Exercise the actual install command and package loop, not the installer
    # subprocesses, binary downloads, persistent stamps, or launcher writers.
    install = importlib.import_module("pm.install")
    monkeypatch.setattr(runtime, "is_runtime", lambda: True)
    monkeypatch.setattr(environments, "refuse_dependency_change", lambda: None)
    monkeypatch.setattr(environments, "activation_inputs_dir", lambda root: tmp_path)
    monkeypatch.setattr(environments, "record_activation_inputs", lambda *a, **kw: None)
    monkeypatch.setattr(cli, "repo_root", lambda: tmp_path)
    monkeypatch.setattr(install, "_install_operation", lambda: nullcontext(object()))
    monkeypatch.setattr(install, "activate", lambda **kw: [])
    monkeypatch.setattr(pm, "check_project_lock", lambda *a, **kw: None)

    ensured, synced, built = [], [], []
    monkeypatch.setattr(cli, "ensure", lambda name, **kw: ensured.append(name))
    monkeypatch.setattr(install, "sync_venv", lambda extras, **kw: synced.append(extras))
    monkeypatch.setattr(testenv, "ensure_testenv", lambda root, extras: built.append(extras))

    # Model the write at its boundary; never call the real publisher or
    # materialize a command that could be picked up from PATH.
    launcher = tmp_path / "launcher-sentinel"
    launcher.write_text("original", encoding="utf-8")

    def publish_launchers(root, *, create):
        assert root == tmp_path
        assert create is False
        launcher.write_text("refreshed", encoding="utf-8")

    monkeypatch.setattr(venv_sync, "publish_launchers", publish_launchers)

    assert cli.main(["install", *flags]) == 0
    assert "python" in ensured
    assert synced == [["all"]]
    assert built == expected_extras
    assert launcher.read_text(encoding="utf-8") == ("original" if flags else "refreshed")
