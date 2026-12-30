"""The install advisory adds a live human prompt, never an unattended denial."""
from unittest.mock import MagicMock

import pytest

from approval import context, gate
from approval.detection.interactive_installs import INSTALL_DESCRIPTION, detect_interactive_install
from approval.detection.patterns import detect_dangerous_command
from hermes_cli.approvals_test import evaluate_command


@pytest.fixture(autouse=True)
def clean_approval_context(monkeypatch):
    for key in ("HERMES_INTERACTIVE", "HERMES_GATEWAY_SESSION", "HERMES_EXEC_ASK",
                "HERMES_YOLO_MODE", "HERMES_SINGLE_QUERY_SESSION", "HERMES_CRON_SESSION",
                "HERMES_SESSION_PLATFORM"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(context, "_get_approval_mode", lambda: "manual")
    monkeypatch.setattr(context, "_get_cron_approval_mode", lambda: "deny")
    monkeypatch.setattr(context, "_get_single_query_approval_mode", lambda: "deny")
    monkeypatch.setattr(context, "_get_unattended_approval_mode", lambda: "deny")
    monkeypatch.setattr(gate, "_session_approved", {})
    monkeypatch.setattr(gate, "_permanent_approved", set())
    monkeypatch.setattr(gate, "_YOLO_MODE_FROZEN", False)


INSTALLS = [
    "pip install example", "pip3.14 -q install example", "python -m pip install example",
    ".venv/bin/python3 -m pip install example", "uv pip install example", "uv tool install example",
    "pipx install example", "npm install -g example", "npm --global install example",
    "pnpm add -g example", "npm.cmd i --global example", "sudo -u user pip install example",
    "PIP_INDEX_URL=https://example.invalid pip install example", "cd project && pip install example",
    "(pip install example)", '"pip" install example', "pip 'install' example",
    "npm --prefix /tmp/example install --global example",
]


@pytest.mark.parametrize("command", INSTALLS)
def test_install_advisory_is_not_an_unattended_dangerous_pattern(command):
    assert detect_interactive_install(command)
    assert not detect_dangerous_command(command)[0]
    assert gate.check_all_command_guards(command, "local")["approved"]


@pytest.mark.parametrize("command", [
    "pip show example", "pip install -r requirements.txt", "pip install --requirement=requirements.txt",
    "pip install -e .", "pip install --target=/tmp/venv example", "pip install --prefix /tmp/venv example",
    "pip install --dry-run example", "python -m pip install --help", "npm install example",
    "npm --global=false install example", "npm install --global=false example", "npm ci",
    "pipx list", "uv tool list", "uv sync", "python script.py -m pip install example",
    "python -c 'print(1)' -m pip install example", "python --version -m pip install example",
    "echo 'pip install example'", 'git commit -m "npm -g install example"',
    "grep -r 'pip install example' docs", "echo hi # pip install example",
    "cat <<'EOF'\npip install example\nEOF", "bash local-script.sh", "command -v pip",
])
def test_no_prompt_for_read_only_local_restore_or_prose(command):
    assert not detect_interactive_install(command), command


@pytest.mark.parametrize("entrypoint", [gate.check_all_command_guards, gate.check_dangerous_command])
@pytest.mark.parametrize("mode", ["manual", "smart"])
def test_attended_cli_asks_once_even_in_smart_mode(monkeypatch, entrypoint, mode):
    monkeypatch.setenv("HERMES_INTERACTIVE", "1")
    monkeypatch.setattr(context, "_get_approval_mode", lambda: mode)
    smart = MagicMock(side_effect=AssertionError("installer consent is human-only"))
    monkeypatch.setattr(gate, "_smart_verdict", smart)
    callback = MagicMock(return_value="deny")
    result = entrypoint("pip install example", "local", approval_callback=callback)
    assert not result["approved"]
    callback.assert_called_once()
    assert INSTALL_DESCRIPTION in callback.call_args.args[1]
    assert callback.call_args.kwargs["allow_permanent"] is False
    smart.assert_not_called()
    callback.reset_mock(return_value=True)
    callback.return_value = "once"
    assert entrypoint("pip install example", "local", approval_callback=callback)["approved"]
    assert entrypoint("pip install another", "local", approval_callback=callback)["approved"]
    assert callback.call_count == 2


@pytest.mark.parametrize("env", [
    {"HERMES_SINGLE_QUERY_SESSION": "1", "HERMES_INTERACTIVE": "1"},
    {"HERMES_CRON_SESSION": "1", "HERMES_INTERACTIVE": "1", "HERMES_EXEC_ASK": "1"},
    {"HERMES_SESSION_PLATFORM": "webhook", "HERMES_EXEC_ASK": "1"},
    {"HERMES_SESSION_PLATFORM": "msgraph_webhook", "HERMES_EXEC_ASK": "1"},
    {"HERMES_SESSION_PLATFORM": "api_server", "HERMES_EXEC_ASK": "1"},
])
def test_unattended_deny_modes_do_not_gain_an_install_denial(monkeypatch, env):
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    callback = MagicMock(side_effect=AssertionError("no human here"))
    assert gate.check_all_command_guards("pip install example", "local", approval_callback=callback)["approved"]
    callback.assert_not_called()
    assert not gate.check_all_command_guards("rm -rf /tmp/example", "local", approval_callback=callback)["approved"]
    callback.assert_not_called()


def test_background_turn_and_unwatched_local_session_do_not_gain_prompt(monkeypatch):
    monkeypatch.setenv("HERMES_EXEC_ASK", "1")
    monkeypatch.setenv("HERMES_SESSION_PLATFORM", "local")
    monkeypatch.setattr(gate, "_is_unattended_turn_approval_context", lambda: True)
    callback = MagicMock(side_effect=AssertionError("no human here"))
    assert gate.check_all_command_guards("pip install example", "local", approval_callback=callback)["approved"]
    monkeypatch.setattr(gate, "_is_unattended_turn_approval_context", lambda: False)
    monkeypatch.setattr(gate, "_is_local_viewer_turn", lambda: False)
    monkeypatch.setattr(gate, "_gateway_notify_cb", lambda _: callback)
    assert gate.check_all_command_guards("pip install example", "local")["approved"]
    callback.assert_not_called()


def test_local_viewer_and_gateway_choose_existing_human_gate(monkeypatch):
    monkeypatch.setenv("HERMES_EXEC_ASK", "1")
    monkeypatch.setenv("HERMES_SESSION_PLATFORM", "local")
    monkeypatch.setattr(gate, "_is_local_viewer_turn", lambda: True)
    session = "install-viewer"
    cards = []

    def notify(data):
        cards.append(data)
        gate.resolve_gateway_approval(session, "deny")

    token = context.set_current_session_key(session)
    gate.register_gateway_notify(session, notify)
    try:
        assert not gate.check_all_command_guards("uv tool install example", "local")["approved"]
        assert len(cards) == 1
        assert INSTALL_DESCRIPTION in cards[0]["description"]
        assert cards[0]["allow_permanent"] is False
        assert cards[0]["allow_session"] is False
    finally:
        gate.unregister_gateway_notify(session)
        context.reset_current_session_key(token)


def test_existing_floor_bypass_and_preview(monkeypatch):
    monkeypatch.setenv("HERMES_INTERACTIVE", "1")
    callback = MagicMock(return_value="deny")
    assert evaluate_command("pip install example")["rule"] == INSTALL_DESCRIPTION
    assert gate.check_all_command_guards("pip install example", "docker", approval_callback=callback)["approved"]
    monkeypatch.setattr(context, "_get_approval_mode", lambda: "off")
    assert gate.check_all_command_guards("pip install example", "local", approval_callback=callback)["approved"]
    callback.assert_not_called()
    assert not gate.check_all_command_guards("reboot; pip install example", "local", approval_callback=callback)["approved"]
    callback.assert_not_called()


def test_detached_and_preapproved_turns_keep_existing_install_admission(monkeypatch):
    from agent.turn_facade import bind_detached_fork_origin
    from approval import preapproved
    monkeypatch.setenv("HERMES_INTERACTIVE", "1")
    callback = MagicMock(side_effect=AssertionError("no answering human"))
    with bind_detached_fork_origin("test"):
        assert gate.check_all_command_guards("pip install example", "local", approval_callback=callback)["approved"]
        assert not gate.check_all_command_guards("rm -rf /tmp/example", "local", approval_callback=callback)["approved"]
    session = "install-preapproved"
    token = context.set_current_session_key(session)
    preapproved.enable(session)
    try:
        assert gate.check_all_command_guards("pip install example", "local", approval_callback=callback)["approved"]
        assert not gate.check_all_command_guards("rm -rf /tmp/example", "local", approval_callback=callback)["approved"]
    finally:
        preapproved.disable(session)
        context.reset_current_session_key(token)
    callback.assert_not_called()


def test_user_deny_and_command_allowlist_keep_their_precedence(monkeypatch):
    monkeypatch.setenv("HERMES_INTERACTIVE", "1")
    callback = MagicMock(return_value="deny")
    monkeypatch.setattr(gate, "_command_matches_permanent_allowlist", lambda command: command == "pip install example")
    assert gate.check_all_command_guards("pip install example", "local", approval_callback=callback)["approved"]
    monkeypatch.setattr(gate, "_match_user_deny_rule", lambda command: "pip install *")
    assert not gate.check_all_command_guards("pip install example", "local", approval_callback=callback)["approved"]
    callback.assert_not_called()


@pytest.mark.platforms("posix")
def test_real_terminal_never_runs_denied_install_but_unattended_still_runs(tmp_path, monkeypatch):
    """An inert executable named pip stands in for a package installer; no network or packages."""
    import json
    import shlex
    from tools import terminal_tool as terminal

    fake = tmp_path / "pip"
    marker = tmp_path / "ran"
    fake.write_text(f"#!/bin/sh\nprintf 'executed\\n' >> {shlex.quote(str(marker))}\n")
    fake.chmod(0o700)
    command = f"{shlex.quote(str(fake))} install example"
    monkeypatch.setenv("HERMES_INTERACTIVE", "1")
    monkeypatch.setattr(terminal, "_get_env_config", lambda: {
        "env_type": "local", "timeout": 30, "cwd": str(tmp_path), "host_cwd": None,
        "modal_mode": "auto", "docker_image": "", "modal_image": "", "daytona_image": "",
    })
    monkeypatch.setattr(terminal, "_start_cleanup_thread", lambda: None)
    callback = MagicMock(return_value="deny")
    monkeypatch.setattr(terminal, "_get_approval_callback", lambda: callback)
    denied = json.loads(terminal.terminal_tool(command, task_id="install-advisory-test"))
    assert denied["status"] == "blocked", denied
    assert not marker.exists()
    callback.assert_called_once()
    callback.reset_mock()
    callback.return_value = "once"
    approved = json.loads(terminal.terminal_tool(command, task_id="install-advisory-test"))
    assert approved["exit_code"] == 0, approved
    assert marker.read_text().splitlines() == ["executed"]
    callback.assert_called_once()
    callback.reset_mock()
    monkeypatch.setenv("HERMES_CRON_SESSION", "1")
    ran = json.loads(terminal.terminal_tool(command, task_id="install-advisory-test"))
    assert ran["exit_code"] == 0, ran
    assert marker.read_text().splitlines() == ["executed", "executed"]
    callback.assert_not_called()
