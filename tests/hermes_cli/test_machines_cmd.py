"""Tests for ``hermes machines`` CLI (add, list, allow, deny, remove, test)."""
from __future__ import annotations

import argparse
import json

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


_CMD_NOT_RECOGNIZED = (
    "'uname' is not recognized as an internal or external command,\n"
    "operable program or batch file.\n"
    "'true' is not recognized as an internal or external command,\n"
    "operable program or batch file.\n"
)


@pytest.mark.parametrize(
    "posix_stderr",
    [
        _CMD_NOT_RECOGNIZED,
        # Windows PowerShell 5.1 cannot parse ``||`` at all.
        "The token '||' is not a valid statement separator in this version.",
        # PowerShell 7.1 and later.
        "uname: The term 'uname' is not recognized as a name of a cmdlet, function, script file, or executable program.",
    ],
)
def test_probe_ssh_machine_falls_back_to_windows_shell(monkeypatch, posix_stderr):
    entry = {"id": "winbox", "label": "Winbox", "kind": "ssh", "host": "winbox.lan", "user": "lesta"}
    monkeypatch.setattr("hermes_cli.machines_cmd.resolve_ssh_binary", lambda **_kw: "/usr/bin/ssh")
    remote_commands: list[str] = []

    def fake_run_ssh(_binary, args, **_kw):
        remote_commands.append(args[-1])
        if args[-1].startswith("cmd /c"):
            return SshResult(0, "Windows_NT\nAMD64\nWINBOX\nC:\\Python\\Scripts\\hermes.exe\n", "")
        return SshResult(1, "", posix_stderr)

    monkeypatch.setattr("hermes_cli.machines_cmd.run_ssh", fake_run_ssh)
    res = probe_ssh_machine(entry)

    assert res["ok"] is True
    assert res["os"] == "Windows"
    assert res["arch"] == "AMD64"
    assert res["hostname"] == "WINBOX"
    assert res["hermes_installed"] is True
    assert len(remote_commands) == 2


def test_probe_ssh_machine_does_not_retry_when_error_is_not_a_windows_shell(monkeypatch):
    entry = {"id": "devbox", "label": "Devbox", "kind": "ssh", "host": "devbox.lan", "user": "alice"}
    monkeypatch.setattr("hermes_cli.machines_cmd.resolve_ssh_binary", lambda **_kw: "/usr/bin/ssh")
    calls: list[str] = []

    def fake_run_ssh(_binary, args, **_kw):
        calls.append(args[-1])
        return SshResult(255, "", "alice@devbox.lan: Permission denied (publickey).")

    monkeypatch.setattr("hermes_cli.machines_cmd.run_ssh", fake_run_ssh)
    res = probe_ssh_machine(entry)

    assert res["ok"] is False
    assert res["error_kind"] == "auth-failed"
    assert len(calls) == 1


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
