"""Killing the Hermes process a session runs in asks a person, whatever was approved before."""

import os

import pytest

from approval import context as approval_context
from approval import gate
from approval.detection.patterns import detect_dangerous_command
from approval.detection.self_kill import OWN_PROCESS_KILL_DESCRIPTION, kills_own_process
from approval.gate import check_all_command_guards

PID = os.getpid()
SESSION = "own-process-kill"


@pytest.fixture
def cli(monkeypatch):
    """An attended local CLI in smart mode whose reviewer approves everything; returns the prompts shown."""
    for name in ("HERMES_CRON_SESSION", "HERMES_GATEWAY_SESSION", "HERMES_EXEC_ASK"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HERMES_INTERACTIVE", "1")
    monkeypatch.setattr(gate, "_YOLO_MODE_FROZEN", False)
    monkeypatch.setattr(gate, "get_current_session_key", lambda *_, **__: SESSION)
    monkeypatch.setattr(approval_context, "_get_approval_mode", lambda: "smart")
    monkeypatch.setattr("approval.smart._smart_approve", lambda *_: "approve")
    gate.clear_session(SESSION)
    prompts = []

    def answer(command, description, **_):
        prompts.append(description)
        return "deny"

    yield lambda command, env_type="local": (check_all_command_guards(command, env_type, approval_callback=answer), prompts)
    gate.clear_session(SESSION)


@pytest.mark.parametrize("command", [
    f"kill {PID}", f"kill -9 {PID}", f"sudo kill -TERM {PID}", f"kill -- -{PID}", f"cd /tmp && kill {PID + 1} {PID}",
    f"bash -c 'kill {PID}'", f"bash -lc 'kill {PID}'", f"sh -c \"bash -c 'kill {PID}'\"", f"eval \"sh -c 'kill {PID}'\"",
])
def test_a_person_is_asked_even_when_the_reviewer_would_approve(cli, command):
    result, prompts = cli(command)
    assert not result["approved"]
    assert len(prompts) == 1 and OWN_PROCESS_KILL_DESCRIPTION in prompts[0]


@pytest.mark.parametrize("command", [
    f"kill -0 {PID}", f"kill -l {PID}", f"kill {PID + 1}", f"echo kill {PID}", f"git commit -m 'kill {PID}'", f"ps -p {PID}",
])
def test_probes_and_other_processes_run_without_a_prompt(cli, command):
    result, prompts = cli(command)
    assert result["approved"] and not prompts


def test_the_same_number_on_another_backend_is_another_process(cli):
    assert cli(f"kill {PID}", "ssh")[0]["approved"]


def test_a_grant_for_another_rule_does_not_cover_it(cli):
    command = f"pkill -9 worker; kill {PID}"
    gate.approve_session(SESSION, detect_dangerous_command(command)[1])
    result, prompts = cli("pkill -9 worker")
    assert result["approved"] and not prompts
    result, prompts = cli(command)
    assert not result["approved"] and prompts == [OWN_PROCESS_KILL_DESCRIPTION]


def test_cron_refuses_it(monkeypatch):
    for name in ("HERMES_INTERACTIVE", "HERMES_GATEWAY_SESSION", "HERMES_EXEC_ASK"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HERMES_CRON_SESSION", "1")
    monkeypatch.setattr(approval_context, "_get_cron_approval_mode", lambda: "deny")
    assert not check_all_command_guards(f"kill {PID}", "local")["approved"]
    assert check_all_command_guards(f"kill {PID + 1}", "local")["approved"]


def test_malformed_or_oversized_text_gives_no_error():
    assert not kills_own_process(f"kill '{PID}", "ssh")
    kills_own_process(f"kill '{PID}", "local")
    kills_own_process(f"echo {PID}\n" * 50_000, "local")


@pytest.mark.parametrize(("command", "asks"), [
    ("pgrep -f hermes | xargs kill", True),
    ("pgrep -f 'hermes gateway' | xargs -r kill -9", True),
    ("pidof hermes | sudo xargs kill", True),
    ("pgrep -f hermes 2>&1 | grep -v $$ | sudo -n xargs kill", True),
    ("pgrep -f hermes", False),
    ("pgrep -f hermes >/dev/null || pgrep -f chrome | xargs kill", False),
    ("pgrep -f hermes | xargs kill -s 0", False),
    ("pgrep -f hermes | xargs echo would kill", False),
    ("pgrep -f api-gateway | xargs -r kill", False),
    ("pgrep -u hermes node | xargs kill", False),
    ("pgrep -f hermes | xargs kill -0", False),
    ("pgrep -f chrome | xargs kill", False),
    ("pgrep -f hermes | xargs ps -p", False),
])
def test_listed_hermes_processes_piped_to_kill(command, asks):
    assert detect_dangerous_command(command)[0] is asks
