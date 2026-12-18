"""A command the hardline scan could not read to the end is human-only.

Benign padding (a few hundred `v=$(grep -o "[^\\"]*" f)` lines) runs the hardline scan out of
budget before it reaches a later command position. The verb there must still hard-refuse (a
linear fallback over every possible command start), and what is left (the "too complex to scan"
finding) only a person may approve: not the smart-approval guardian, not YOLO / mode=off, not
cron / unattended approve-mode. Command strings are only passed to the detectors, never run.
"""
from unittest.mock import MagicMock

import pytest

from hermes_cli import approvals_test
from approval import gate as approval
from approval import context as approval_context
from approval import smart as approval_smart
from approval.detection import parser_budget
from approval.gate import check_all_command_guards, check_dangerous_command
from approval.detection.patterns import (
    _SCAN_INCOMPLETE_DESCRIPTION, detect_hardline_command, hardline_scan_incomplete)

SESSION = "scan-incomplete-human-only"
GREP = 'v=$(grep -o "[^\\"]*" f)'
BEAR_PAD = "\n".join(rf'v=$(grep -o "\"f{i}\":\"[^\"]*\"" out.json)' if i % 2 == 0 else f'echo "step {i}"'
                     for i in range(80))
TEKNIUM_PAD = "\n".join(['if [ -f "$f" ]; then v=$(grep -o "name=\\"[^\\"]*\\"" "$f" | head -1); '
                         'echo "$(date) $v" >> log.txt; fi'] * 40)
GREP_PAD = "\n".join([GREP] * 60)
GREP_500 = "\n".join([GREP] * 500)
FORK_BOMB = ":()" + "{ :|:& };:"

PADDED_HARDLINE = [
    pytest.param(60, "true; reboot", id="semicolon-reboot"),
    pytest.param(60, "(reboot)", id="subshell-reboot"),
    pytest.param(60, "{ reboot; }", id="brace-reboot"),
    pytest.param(60, "if true; then reboot; fi", id="then-reboot"),
    pytest.param(70, "sudo reboot", id="sudo-reboot"),
    pytest.param(70, FORK_BOMB, id="fork-bomb"),
    pytest.param(70, 'sh -c "mkfs.ext4 /dev/sda"', id="sh-c-mkfs"),
    pytest.param(70, "bash -c 'rm -rf /'", id="bash-c-rm-root"),
]


def _padded(lines: int, tail: str) -> str:
    return "\n".join([GREP] * lines + [tail])


@pytest.fixture
def gate(monkeypatch):
    """Manual mode, interactive CLI, isolated session/allowlist state; returns a mode setter."""
    mode = {"value": "manual"}
    monkeypatch.setattr(parser_budget, "MAX_SCAN_UNITS", 15_000)
    monkeypatch.setattr(parser_budget, "SCAN_UNITS_PER_CHAR", 4)
    with parser_budget._scans_lock:
        parser_budget._scans.clear()
    monkeypatch.setattr(approval_context, "_get_approval_mode", lambda: mode["value"])
    monkeypatch.setattr(approval, "_YOLO_MODE_FROZEN", False)
    monkeypatch.setenv("HERMES_INTERACTIVE", "1")
    monkeypatch.setenv("HERMES_SESSION_KEY", SESSION)
    for name in ("HERMES_GATEWAY_SESSION", "HERMES_EXEC_ASK", "HERMES_YOLO_MODE", "HERMES_CRON_SESSION"):
        monkeypatch.delenv(name, raising=False)
    token = approval_context.set_current_session_key(SESSION)
    saved = set(approval._permanent_approved)
    approval._permanent_approved.clear()
    approval.clear_session(SESSION)
    monkeypatch.setattr(approval, "save_permanent_allowlist", lambda *_a, **_k: None)
    yield lambda value: mode.__setitem__("value", value)
    approval.clear_session(SESSION)
    approval._permanent_approved.clear()
    approval._permanent_approved.update(saved)
    approval_context.reset_current_session_key(token)
    with parser_budget._scans_lock:
        parser_budget._scans.clear()


@pytest.mark.parametrize("lines,tail", PADDED_HARDLINE)
def test_a_hardline_verb_after_budget_tripping_padding_still_hard_refuses(lines, tail, gate):
    command = _padded(lines, tail)
    assert hardline_scan_incomplete(command)
    callback = MagicMock(return_value="once")
    result = check_all_command_guards(command, "local", approval_callback=callback)
    assert result["hardline"] is True and result["approved"] is False
    callback.assert_not_called()


def _smart_approves(monkeypatch, gate):
    gate("smart")
    guardian = MagicMock(return_value=("approve", ""))
    monkeypatch.setattr(approval_smart, "_smart_approve", guardian)
    return guardian


@pytest.mark.parametrize("command", [GREP_PAD, BEAR_PAD + "\nrm -rf build/"], ids=["grep-pad", "bear-pad-rm"])
def test_smart_approval_never_decides_an_unread_command(command, gate, monkeypatch):
    guardian = _smart_approves(monkeypatch, gate)
    callback = MagicMock(return_value="deny")
    result = check_all_command_guards(command, "local", approval_callback=callback)
    assert result["approved"] is False and not result.get("smart_approved")
    guardian.assert_not_called()
    callback.assert_called_once()  # the human prompt, once/deny only
    assert callback.call_args.kwargs.get("allow_session") is False


def test_smart_approval_still_decides_an_ordinary_dangerous_command(gate, monkeypatch):
    guardian = _smart_approves(monkeypatch, gate)
    result = check_all_command_guards("rm -rf build/", "local", approval_callback=MagicMock())
    assert result["approved"] is True and result.get("smart_approved") is True
    guardian.assert_called_once()


@pytest.mark.parametrize("guard", [check_all_command_guards, check_dangerous_command])
@pytest.mark.parametrize("bypass", ["yolo", "off"])
def test_yolo_and_off_refuse_an_unread_command(bypass, guard, gate, monkeypatch):
    if bypass == "yolo":
        monkeypatch.setattr(approval, "_YOLO_MODE_FROZEN", True)
    else:
        gate("off")
    result = guard(GREP_PAD, "local", approval_callback=MagicMock())
    assert result["approved"] is False
    assert "too long or complex" in result["message"] and "Split it" in result["message"]
    assert guard("rm -rf build/", "local", approval_callback=MagicMock())["approved"] is True


@pytest.mark.parametrize("guard", [check_all_command_guards, check_dangerous_command])
def test_cron_approve_mode_refuses_an_unread_command(guard, gate, monkeypatch, tmp_path):
    (tmp_path / "config.yaml").write_text("approvals:\n  cron_mode: approve\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("HERMES_CRON_SESSION", "1")
    result = guard(BEAR_PAD + "\nrm -rf build/", "local")
    assert result["approved"] is False and "no human is present" in result["message"]
    assert guard("rm -rf build/", "local")["approved"] is True


def test_ask_mode_without_a_notifier_refuses_instead_of_parking(gate, monkeypatch):
    monkeypatch.delenv("HERMES_INTERACTIVE", raising=False)
    monkeypatch.setenv("HERMES_EXEC_ASK", "1")
    result = check_all_command_guards(GREP_PAD, "local")
    assert result["approved"] is False and result.get("status") != "pending_approval"
    assert "no human is present" in result["message"]


def test_bear_script_still_asks_a_human_in_manual_mode(gate):
    callback = MagicMock(return_value="once")
    result = check_all_command_guards(BEAR_PAD + "\nrm -rf build/", "local", approval_callback=callback)
    assert result["approved"] is True and not result.get("hardline")
    callback.assert_called_once()
    assert _SCAN_INCOMPLETE_DESCRIPTION in callback.call_args.args[1]


@pytest.mark.parametrize("command", [TEKNIUM_PAD, GREP_PAD], ids=["teknium-pad", "grep-pad"])
def test_ordinary_long_scripts_are_not_hard_blocked(command, gate):
    assert detect_hardline_command(command) == (False, None)
    callback = MagicMock(return_value="once")
    assert check_all_command_guards(command, "local", approval_callback=callback)["approved"] is True
    callback.assert_called_once()


def test_approvals_test_matches_the_runtime(gate, monkeypatch):
    assert approvals_test.evaluate_command(_padded(60, "true; reboot"))["verdict"] == "hardline-deny"
    assert approvals_test.evaluate_command(GREP_PAD)["verdict"] == "ask-approval"
    monkeypatch.setattr(approval, "_YOLO_MODE_FROZEN", True)
    verdict = approvals_test.evaluate_command(GREP_PAD)
    assert verdict["verdict"] == "scan-incomplete-deny" and verdict["exit_code"] == approvals_test.EXIT_DENY
    assert approvals_test.evaluate_command("rm -rf build/")["verdict"] == "allow"
