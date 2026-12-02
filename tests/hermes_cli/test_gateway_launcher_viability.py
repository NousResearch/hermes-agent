"""A gateway service definition is never replaced by one whose launcher cannot start (#146481, #125375).

A store-Python install's service runs ``<root>/.hermes/bin/hermes``; with no dependency environment
committed for that root the launcher exits 1 ("no dependency environment is committed for this
install") and the supervisor restart-loops it. Every boot, start and restart regenerates the
definition from the invoking tree, so a checkout or staged workspace with nothing committed used to
overwrite a working (or hand-fixed) definition with that loop.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from hermes_cli import gateway as gw
from hermes_cli._launchers import ENTRY_POINTS
from hermes_cli import gateway_service_owner
from pm.environments import site_packages

# Literal launcher text: the refresh's own pytest belt refuses any unit naming a pytest tmp path.
NEW_UNIT = '[Service]\nExecStart="/srv/hermes-agent/.hermes/bin/hermes" "gateway" "run"\n'


@pytest.fixture
def uncommitted_store_tree(tmp_path, monkeypatch):
    """A tree whose services run the store launcher, with nothing committed for it (real PM read)."""
    tree = tmp_path / "checkout"
    (tree / "hermes_cli").mkdir(parents=True)
    store_python = tmp_path / "store" / "python" / "bin" / "python3"
    monkeypatch.setattr(gw, "PROJECT_ROOT", tree)
    monkeypatch.setattr("hermes_cli._launchers.resolve_store_python", lambda root, **_kw: store_python)
    monkeypatch.setattr(gateway_service_owner, "refuse_temp_home_service_write", lambda *a: False)
    published = []

    def publish(root, local):
        published.append(root)
        return [str(local / name) for name in ENTRY_POINTS]

    monkeypatch.setattr("hermes_cli._launchers.ensure_install_launchers", publish)
    return tree, published


def test_boot_refresh_keeps_the_installed_unit_when_the_new_launcher_cannot_start(
        uncommitted_store_tree, tmp_path, monkeypatch, capsys):
    tree, published = uncommitted_store_tree
    unit = tmp_path / "hermes-gateway.service"
    hand_fixed = "[Service]\nExecStart=/opt/venv/bin/python -m hermes_cli.main gateway run\n"
    unit.write_text(hand_fixed, encoding="utf-8")
    systemctl = []
    monkeypatch.setattr(gw, "get_systemd_unit_path", lambda system=False: unit)
    monkeypatch.setattr(gw, "systemd_unit_is_current", lambda system=False: False)
    monkeypatch.setattr(gateway_service_owner, "unit_belongs_to_caller", lambda *a, **k: True)
    monkeypatch.setattr(gw, "generate_systemd_unit", lambda **kw: NEW_UNIT)
    monkeypatch.setattr(gw, "_run_systemctl", lambda args, **kw: systemctl.append(args))

    assert gw.refresh_systemd_unit_if_needed(system=False) is False
    assert unit.read_text(encoding="utf-8-sig") == hand_fixed
    assert (published, systemctl) == ([], [])
    assert "no dependency environment is committed" in capsys.readouterr().out

    # Control: once an environment is committed for the tree, the same refresh rewrites the unit.
    monkeypatch.setattr("pm.environments.committed_venv", lambda root: tmp_path / "generation")
    assert gw.refresh_systemd_unit_if_needed(system=False) is True
    assert unit.read_text(encoding="utf-8-sig") == NEW_UNIT
    assert (published, systemctl) == ([tree], [["daemon-reload"]])


def test_a_named_state_caller_checks_the_install_state_the_service_will_start_with(
        uncommitted_store_tree, tmp_path, monkeypatch, capsys):
    """The unit never carries the caller's HERMES_INSTALL_STATE_DIR: its launcher reads installs/<key>."""
    tree, published = uncommitted_store_tree
    monkeypatch.setenv("HERMES_INSTALL_STATE_DIR", str(tmp_path / "launcher-named-state"))
    unit = tmp_path / "hermes-gateway.service"
    unit.write_text("[Service]\nExecStart=/opt/venv/bin/python -m hermes_cli.main gateway run\n", encoding="utf-8")
    monkeypatch.setattr(gw, "get_systemd_unit_path", lambda system=False: unit)
    monkeypatch.setattr(gw, "systemd_unit_is_current", lambda system=False: False)
    monkeypatch.setattr(gateway_service_owner, "unit_belongs_to_caller", lambda *a, **k: True)
    monkeypatch.setattr(gw, "generate_systemd_unit", lambda **kw: NEW_UNIT)
    monkeypatch.setattr(gw, "_run_systemctl", lambda args, **kw: None)

    assert gw.refresh_systemd_unit_if_needed(system=False) is False
    assert published == [] and "no dependency environment is committed" in capsys.readouterr().out

    # Control: an environment committed in the install's own state (real PM record) is what the
    # service selects, so the same named-state caller now publishes it.
    state = _install_state(tree)
    generation = _commit_generation(state)
    assert gw.refresh_systemd_unit_if_needed(system=False) is True
    assert published == [tree] and unit.read_text(encoding="utf-8-sig") == NEW_UNIT
    # The launcher's own activation step accepts that state in a process the unit would start.
    env = {k: v for k, v in os.environ.items() if k != "HERMES_INSTALL_STATE_DIR"}
    env["HERMES_HOME"] = str(gw.get_hermes_home())
    boot = subprocess.run(
        [sys.executable, "-c", "import sys; from pathlib import Path; from pm.environments import "
         "activate_dependencies; activate_dependencies(Path(sys.argv[1])); print(sys.path[1])", str(tree)],
        check=False, env=env, capture_output=True, text=True, timeout=60, cwd=Path(__file__).resolve().parents[2])
    assert boot.returncode == 0, boot.stderr
    assert Path(boot.stdout.strip()) == site_packages(generation).resolve()


def _install_state(tree: Path) -> Path:
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override
    from pm.environments import install_key, installs_root

    token = set_hermes_home_override(gw.get_hermes_home())
    try:
        return installs_root() / install_key(tree)
    finally:
        reset_hermes_home_override(token)


def _commit_generation(state: Path, *, with_site_packages: bool = True) -> Path:
    generation = state / "environments" / "g1"
    generation.mkdir(parents=True)
    (generation / "pyvenv.cfg").write_text(f"version = {sys.version_info[0]}.{sys.version_info[1]}.0\n",
                                           encoding="utf-8")
    if with_site_packages:
        site_packages(generation).mkdir(parents=True)
    (state / "facts.json").write_text(json.dumps({"packages": {"venv": {"environment": str(generation)}}}),
                                      encoding="utf-8")
    return generation


@pytest.mark.parametrize("broken", ["generation without site-packages", "facts.json is a directory"])
def test_a_named_state_caller_keeps_the_unit_when_the_install_state_fails_activation(
        broken, uncommitted_store_tree, tmp_path, monkeypatch, capsys):
    """The launcher refuses both states at boot, so the check must too, even from a named-state caller."""
    tree, published = uncommitted_store_tree
    monkeypatch.setenv("HERMES_INSTALL_STATE_DIR", str(tmp_path / "launcher-named-state"))
    working = "[Service]\nExecStart=/opt/venv/bin/python -m hermes_cli.main gateway run\n"
    unit = tmp_path / "hermes-gateway.service"
    unit.write_text(working, encoding="utf-8")
    monkeypatch.setattr(gw, "get_systemd_unit_path", lambda system=False: unit)
    monkeypatch.setattr(gw, "systemd_unit_is_current", lambda system=False: False)
    monkeypatch.setattr(gateway_service_owner, "unit_belongs_to_caller", lambda *a, **k: True)
    monkeypatch.setattr(gw, "generate_systemd_unit", lambda **kw: NEW_UNIT)
    monkeypatch.setattr(gw, "_run_systemctl", lambda args, **kw: None)
    state = _install_state(tree)
    if broken == "facts.json is a directory":
        (state / "facts.json").mkdir(parents=True)
    else:
        _commit_generation(state, with_site_packages=False)

    assert gw.refresh_systemd_unit_if_needed(system=False) is False
    assert published == [] and unit.read_text(encoding="utf-8-sig") == working
    assert "would exit at start" in capsys.readouterr().out


def test_launchd_start_keeps_the_working_plist_instead_of_reporting_a_broken_one_started(
        uncommitted_store_tree, tmp_path, monkeypatch, capsys):
    _tree, published = uncommitted_store_tree
    plist = tmp_path / "ai.hermes.gateway.plist"
    plist.write_text("<working/>", encoding="utf-8")
    launchctl = []
    monkeypatch.setattr(gw, "get_launchd_plist_path", lambda: plist)
    monkeypatch.setattr(gw, "get_launchd_label", lambda: "ai.hermes.gateway")
    monkeypatch.setattr(gw, "_launchd_domain", lambda: "gui/501")
    monkeypatch.setattr(gw, "launchd_plist_is_current", lambda: False)
    monkeypatch.setattr(gw, "generate_launchd_plist", lambda: "<string>/srv/hermes-agent/.hermes/bin/hermes</string>")
    monkeypatch.setattr(gateway_service_owner, "refuse_foreign_launchd_plist", lambda action: None)
    monkeypatch.setattr(gateway_service_owner, "definition_belongs_to_home", lambda *a, **k: True)
    monkeypatch.setattr("gateway.status.get_running_pid", lambda: None)
    monkeypatch.setattr(gw, "_retry_launchctl_bootstrap_until_registered", lambda *a, **k: True)
    monkeypatch.setattr(gw, "_append_launchd_reload_log", lambda msg: None)
    monkeypatch.setattr(subprocess, "run", lambda argv, **kw: launchctl.append(argv) or subprocess.CompletedProcess(argv, 0))

    gw.launchd_start()

    assert plist.read_text(encoding="utf-8-sig") == "<working/>"
    assert published == []
    verbs = [argv[1] for argv in launchctl]
    assert "kickstart" in verbs and not {"bootout", "bootstrap"} & set(verbs), launchctl  # the kept job runs
    out = capsys.readouterr().out
    assert "Not writing the gateway launchd plist" in out and "would exit at start" in out


def test_launchd_restart_after_a_refused_rewrite_restarts_the_kept_job(
        uncommitted_store_tree, tmp_path, monkeypatch):
    """A refused rewrite is not a failed reload: bootstrapping the still-registered job would EIO."""
    plist = tmp_path / "ai.hermes.gateway.plist"
    plist.write_text("<working/>", encoding="utf-8")
    launchctl = []
    monkeypatch.setattr(gw, "get_launchd_plist_path", lambda: plist)
    monkeypatch.setattr(gw, "get_launchd_label", lambda: "ai.hermes.gateway")
    monkeypatch.setattr(gw, "_launchd_domain", lambda: "gui/501")
    monkeypatch.setattr(gw, "launchd_plist_is_current", lambda: False)
    monkeypatch.setattr(gw, "generate_launchd_plist", lambda: "<string>/srv/hermes-agent/.hermes/bin/hermes</string>")
    monkeypatch.setattr(gateway_service_owner, "refuse_foreign_launchd_plist", lambda action: None)
    monkeypatch.setattr(gateway_service_owner, "definition_belongs_to_home", lambda *a, **k: True)
    monkeypatch.setattr("gateway.status.get_running_pid", lambda *a, **k: None)
    monkeypatch.setattr(gw, "_wait_for_api_server_port_free", lambda *a, **k: None)
    monkeypatch.setattr(subprocess, "run", lambda argv, **kw: launchctl.append(argv) or subprocess.CompletedProcess(argv, 0))

    gw.launchd_restart()

    assert plist.read_text(encoding="utf-8-sig") == "<working/>"
    assert ["launchctl", "kickstart", "-k", "gui/501/ai.hermes.gateway"] in launchctl
    assert not [argv for argv in launchctl if argv[1] in ("bootstrap", "bootout")], launchctl
