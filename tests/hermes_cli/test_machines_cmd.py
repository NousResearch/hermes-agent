"""Tests for ``hermes machines`` CLI (add, list, allow, deny, remove, test)."""
from __future__ import annotations

import argparse
import json
import sys

import pytest

from hermes_cli import gateway_connections as store
from hermes_cli.gateway_connections_normalize import ConnectionStoreError
from hermes_cli.gateway_connections_ssh_transport import SshResult
from hermes_cli.machines_cmd import machines_command, parse_ssh_target, probe_ssh_machine, register_cli


def _run_cli(argv: list[str], capsys) -> tuple[int, str, str]:
    parser = argparse.ArgumentParser()
    register_cli(parser)
    args = parser.parse_args(argv)
    rc = 0
    try:
        machines_command(args)
    except SystemExit as exc:
        rc = int(exc.code) if isinstance(exc.code, int) else 1
    cap = capsys.readouterr()
    return rc, cap.out, cap.err


def test_parse_ssh_target_handles_url_alias_and_rejects_bad_inputs():
    assert parse_ssh_target("ssh://alice@devbox.lan:2222") == {"host": "devbox.lan", "user": "alice", "port": 2222}
    assert parse_ssh_target("ssh://devbox") == {"host": "devbox"}
    assert parse_ssh_target("alice@devbox", explicit_port=2200) == {"host": "devbox", "user": "alice", "port": 2200}

    with pytest.raises(ConnectionStoreError):
        parse_ssh_target("https://devbox.lan")
    with pytest.raises(ConnectionStoreError):
        parse_ssh_target("ssh://alice:secret@devbox.lan")
    with pytest.raises(ConnectionStoreError):
        parse_ssh_target("ssh://devbox.lan/some/path")
    with pytest.raises(ConnectionStoreError):
        parse_ssh_target("alice@box:70000")
    with pytest.raises(ConnectionStoreError):
        parse_ssh_target("alice@box", explicit_port=70000)
    with pytest.raises(ConnectionStoreError):
        parse_ssh_target("alice@box", explicit_port=-1)
    with pytest.raises(ConnectionStoreError):
        parse_ssh_target("ssh://[::1")


def test_machines_add_list_allow_deny_remove_roundtrip(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))

    rc, out, _ = _run_cli(["add", "Devbox", "ssh://alice@devbox.lan:2222", "--no-test", "--json"], capsys)
    assert rc == 0
    added = json.loads(out)["saved"]
    assert added["id"] == "devbox"
    assert added["agentExec"] is True
    assert added["host"] == "devbox.lan"
    assert added["user"] == "alice"
    assert added["port"] == 2222

    rc, out, _ = _run_cli(["list", "--json"], capsys)
    assert rc == 0
    listed = json.loads(out)["machines"]
    row = next(m for m in listed if m["id"] == "devbox")
    assert row["agent_exec"] is True
    assert row["target"] == "ssh://alice@devbox.lan:2222"

    rc, out, _ = _run_cli(["deny", "Devbox", "--json"], capsys)
    assert rc == 0
    assert json.loads(out)["agent_exec"] is False
    conn = store.find_connection("devbox")
    assert conn is not None and conn.get("agentExec") is None

    rc, out, _ = _run_cli(["allow", "devbox", "--json"], capsys)
    assert rc == 0
    assert json.loads(out)["agent_exec"] is True
    conn = store.find_connection("devbox")
    assert conn is not None and conn.get("agentExec") is True

    rc, out, _ = _run_cli(["remove", "Devbox", "--json"], capsys)
    assert rc == 0
    assert json.loads(out)["removed"] == "devbox"
    assert store.find_connection("devbox") is None


def test_machines_rejects_reserved_device_id_and_local_removal(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))

    rc, out, _ = _run_cli(["add", "user", "ssh://devbox.lan", "--no-test", "--json"], capsys)
    assert rc == 1
    assert "reserved" in json.loads(out)["error"]
    assert store.find_connection("user") is None

    rc, out, _ = _run_cli(["remove", "local", "--json"], capsys)
    assert rc == 1
    assert "cannot be removed" in json.loads(out)["error"]


def test_probe_ssh_machine_classifies_success_and_auth_failure(monkeypatch):
    entry = {"id": "devbox", "label": "Devbox", "kind": "ssh", "host": "devbox.lan", "user": "alice"}
    monkeypatch.setattr("hermes_cli.machines_cmd.resolve_ssh_binary", lambda **_kw: "/usr/bin/ssh")

    monkeypatch.setattr(
        "hermes_cli.machines_cmd.run_ssh",
        lambda *_a, **_kw: SshResult(0, "Linux\nx86_64\ndevbox\n/usr/local/bin/hermes\n", ""),
    )
    ok = probe_ssh_machine(entry)
    assert ok["ok"] is True
    assert ok["os"] == "Linux"
    assert ok["arch"] == "x86_64"
    assert ok["hostname"] == "devbox"
    assert ok["hermes_installed"] is True

    monkeypatch.setattr(
        "hermes_cli.machines_cmd.run_ssh",
        lambda *_a, **_kw: SshResult(255, "", "alice@devbox.lan: Permission denied (publickey)."),
    )
    fail = probe_ssh_machine(entry)
    assert fail["ok"] is False
    assert fail["error_kind"] == "auth-failed"
    assert "BatchMode" in fail["error"]


def test_probe_ssh_machine_ignores_a_non_path_hermes_output(monkeypatch):
    entry = {"id": "devbox", "label": "Devbox", "kind": "ssh", "host": "devbox.lan", "user": "alice"}
    monkeypatch.setattr("hermes_cli.machines_cmd.resolve_ssh_binary", lambda **_kw: "/usr/bin/ssh")
    monkeypatch.setattr(
        "hermes_cli.machines_cmd.run_ssh",
        lambda *_a, **_kw: SshResult(0, "Linux\nx86_64\ndevbox\nhermes\n", ""),
    )
    probe = probe_ssh_machine(entry)
    assert probe["ok"] is True
    assert probe["hermes_installed"] is False
    assert probe["hermes_path"] is None
    assert probe["hermes_status"] == "indeterminate"


def _probe(entry: dict, *, installed: bool, ok: bool = True, remote_os: str = "Linux",
           status: str | None = None) -> dict:
    if not ok:
        return {"id": entry["id"], "label": entry["label"], "target": "", "ok": False,
                "error_kind": "unreachable", "error": "SSH unreachable"}
    return {
        "id": entry["id"], "label": entry["label"], "target": "", "ok": True,
        "os": remote_os, "arch": "x86_64", "hostname": "box",
        "hermes_installed": installed, "hermes_path": "/usr/bin/hermes" if installed else None,
        "hermes_status": status or ("found" if installed else "absent"),
    }


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX shell and executable permissions required")
def test_probe_script_finds_local_bin_hermes_when_login_shell_is_empty(tmp_path):
    import os
    import subprocess

    from hermes_cli.machines_cmd import _PROBE_SCRIPT

    home = tmp_path / "home"
    bin_dir = home / ".local" / "bin"
    bin_dir.mkdir(parents=True)
    hermes = bin_dir / "hermes"
    hermes.write_text("#!/bin/sh\nexit 0\n")
    hermes.chmod(0o755)
    # Simulate a login shell that finds no `hermes` (e.g. ~/.local/bin absent from its PATH):
    # the probe must still fall back to the installer's documented command locations.
    fake_bin = tmp_path / "fake-bin"
    fake_bin.mkdir()
    fake_bash = fake_bin / "bash"
    fake_bash.write_text("#!/bin/sh\nexit 0\n")
    fake_bash.chmod(0o755)
    env = {"HOME": str(home), "PATH": f"{fake_bin}:{os.environ.get('PATH', '/usr/bin:/bin')}"}
    out = subprocess.run(["/bin/sh", "-c", _PROBE_SCRIPT], env=env, text=True, capture_output=True, check=True)
    assert out.stdout.strip().splitlines()[-1] == f"HERMES_PROBE:FOUND:{hermes}"


def test_machines_add_and_probe_annotate_a_tool_only_host(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    state = {"installed": False, "ok": True}
    monkeypatch.setattr("hermes_cli.machines_cmd.probe_ssh_machine",
                        lambda entry: _probe(entry, installed=state["installed"], ok=state["ok"]))

    rc, out, _ = _run_cli(["add", "hass", "ssh://mike@hass.lan", "--json"], capsys)
    assert rc == 0
    saved = json.loads(out)["saved"]
    assert saved["agentToolsOnly"] is True
    assert saved["agentExec"] is True

    rc, out, _ = _run_cli(["list", "--json"], capsys)
    row = next(m for m in json.loads(out)["machines"] if m["id"] == "hass")
    assert row["agent_tools_only"] is True

    # allow/deny edits must carry the annotation forward
    _run_cli(["deny", "hass", "--json"], capsys)
    assert store.find_connection("hass").get("agentToolsOnly") is True
    _run_cli(["allow", "hass", "--json"], capsys)
    assert store.find_connection("hass").get("agentExec") is True
    assert store.find_connection("hass").get("agentToolsOnly") is True

    # a successful probe that finds Hermes clears the stale annotation
    state["installed"] = True
    rc, out, _ = _run_cli(["test", "hass", "--json"], capsys)
    assert rc == 0
    assert json.loads(out)["results"][0]["agent_tools_only"] is False
    assert store.find_connection("hass").get("agentToolsOnly") is None

    # and an unannotated row gets it from a probe that finds no Hermes
    state["installed"] = False
    rc, out, _ = _run_cli(["test", "hass", "--json"], capsys)
    assert rc == 0
    assert store.find_connection("hass").get("agentToolsOnly") is True


def test_machines_probe_does_not_annotate_without_a_verdict(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    state = {"installed": False, "ok": True, "os": "Linux", "status": None}
    monkeypatch.setattr("hermes_cli.machines_cmd.probe_ssh_machine",
                        lambda entry: _probe(entry, installed=state["installed"], ok=state["ok"],
                                             remote_os=state["os"], status=state["status"]))

    # --no-test saves with no annotation; a failed probe leaves it that way.
    rc, out, _ = _run_cli(["add", "hass", "ssh://mike@hass.lan", "--no-test", "--json"], capsys)
    assert rc == 0
    assert "agentToolsOnly" not in json.loads(out)["saved"]
    state["ok"] = False
    rc, out, _ = _run_cli(["test", "hass", "--json"], capsys)
    assert rc == 1
    assert store.find_connection("hass").get("agentToolsOnly") is None

    # An indeterminate discovery (login probe unavailable/invalid output) is not proof of absence.
    state.update(installed=False, ok=True, os="Linux", status="indeterminate")
    rc, out, _ = _run_cli(["add", "unknown", "ssh://mike@unknown.lan", "--json"], capsys)
    assert rc == 0
    assert "agentToolsOnly" not in json.loads(out)["saved"]
    assert store.find_connection("unknown").get("agentToolsOnly") is None

    # An explicit remoteHermesPath is a configuration choice, not evidence Hermes is absent.
    state.update(installed=False, ok=True, os="Linux", status="absent")
    rc, out, _ = _run_cli([
        "add", "build", "ssh://mike@build.lan", "--hermes-path", "/opt/hermes/bin/hermes", "--json",
    ], capsys)
    assert rc == 0
    assert "agentToolsOnly" not in json.loads(out)["saved"]

    # A non-POSIX host that happens to answer the probe is not annotated.
    state.update(installed=False, ok=True, os="Windows")
    rc, out, _ = _run_cli(["add", "winbox", "ssh://mike@winbox.lan", "--json"], capsys)
    assert rc == 0
    assert "agentToolsOnly" not in json.loads(out)["saved"]


def test_cli_entrypoint_saves_remote_profile_without_global_profile_collision(monkeypatch, tmp_path, capsys):
    from hermes_cli import main as cli_main

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr("sys.argv", [
        "hermes", "machines", "add", "Devbox", "ssh://alice@devbox.lan",
        "--remote-profile", "work", "--no-test", "--json",
    ])
    cli_main.main()
    out = json.loads(capsys.readouterr().out)
    assert out["saved"]["id"] == "devbox"
    assert out["saved"]["remoteProfile"] == "work"
