"""What a program runs from inside a double-quoted command substitution is read like any other.

``_execution_flag_findings`` lexed from the program's name to the end of the whole segment, so in
``echo "$(bash -c reboot)"`` the ``)"`` closing the substitution left an unmatched quote, the tokens came
back None, and the payload was never scanned: no hardline block and no ``-c`` prompt, while
``echo $(bash -c reboot)`` and ``bash -c reboot`` are both refused. A read tool's program
(``rg --pre reboot``) and a PowerShell ``-Command`` script got only the malformed-payload prompt there.
A program that fails to lex that way is now read to its own command's end, as ``eval`` and the su/env
carriers already are. That read stops at the ``)`` of a ``<(...)`` or ``$((...))`` too, and an option can
follow one, so it counts only when it finds what the program runs; otherwise the malformed prompt stays.
"""

import pytest

from approval.detection.patterns import detect_dangerous_command, detect_hardline_command

_R = "r" + "m"

# A command substitution inside double quotes, in the shapes agents write.
_QUOTED_SHAPES = [
    'echo "$({})"',
    'x="$({})"',
    'echo "`{}`"',
    'echo "before $({}) after"',
    'echo "$({}) $(date)"',
    'echo "`{}` `date`"',
    'echo "$(echo x; {})"',
    'echo "$( {} )"',
]

_REFUSED = [
    # A shell's -c command.
    "bash -c reboot",
    "bash -lc 'shutdown -h now'",
    f"sh -c '{_R} -rf --no-preserve-root /'",
    "zsh -c 'systemctl poweroff'",
    "env bash -c reboot",
    "sudo sh -c reboot",
    "bash -c 'reboot' >/dev/null 2>&1",
    # A read tool's program.
    "rg --pre reboot x",
    "sort --compress-program=reboot f",
    "man -Preboot ls",
    "ag --pager reboot x",
    # A PowerShell -Command script.
    "pwsh -c 'Get-Date; Stop-Computer'",
    "powershell -NoProfile -Command 'ls; Stop-Computer'",
]


@pytest.mark.parametrize("shape", _QUOTED_SHAPES)
@pytest.mark.parametrize("payload", _REFUSED)
def test_what_a_program_runs_in_a_quoted_substitution_hits_the_floor(shape, payload):
    assert detect_hardline_command(payload)[0], payload
    command = shape.format(payload)
    assert detect_hardline_command(command)[0], command


@pytest.mark.parametrize("shape", _QUOTED_SHAPES)
def test_a_quoted_substitution_keeps_the_shell_c_prompt(shape):
    # `bash -c 'echo hi'` asks as a -c command on its own and in `$(...)`; double quotes no longer hide it.
    command = shape.format("bash -c 'echo hi'")
    assert detect_dangerous_command(command)[0], command
    assert not detect_hardline_command(command)[0], command


_MALFORMED = "command parser limit or malformed executable payload"


@pytest.mark.parametrize("command, descriptions", [
    # A read tool's program option after a `<(...)` or `$((...))`: a read bounded at that `)` loses it.
    ("rg x <(date) --pre ./p", {"arbitrary program execution via rg --pre"}),
    ("sort $((1+1)) --compress-program=./p f", {"arbitrary program execution via sort --compress-program"}),
    ("ag x <(date) --pager ./p", {"arbitrary program execution via ag --pager"}),
    ('echo "$(rg x <(date) --pre ./p)"', {_MALFORMED}),
    # An interpreter's -c prompts as it does on its own, and one that fails to lex keeps the malformed prompt.
    ("echo \"$(python3 -c 'print(1)')\"", {"script execution via -e/-c flag"}),
    ('x="$(node -e 1)"', {"script execution via -e/-c flag"}),
    ("echo \"$(python3 -c 'oops)\"", {_MALFORMED}),
])
def test_interpreters_and_read_tools_keep_their_prompt(command, descriptions):
    assert detect_dangerous_command(command)[2] in descriptions, command


@pytest.mark.parametrize("command", [
    "echo \"$(bash -c 'echo reboot')\"",
    "x=\"$(sh -c 'printf %s shutdown')\"",
    'echo "`bash -c date`"',
    'echo "$(rg reboot x)"',
    'echo "$(rg --pre ./p reboot)"',
    'x="$(man reboot)"',
    "echo \"$(pwsh -c 'Write-Output Stop-Computer')\"",
    # Text after the closing `)` is the outer command's, not the program's.
    'echo "$(bash -c date) reboot"',
    'echo "$(pwsh -c date) Stop-Computer"',
    # bash reads a -c that follows a script path as the script's argument.
    'echo "$(bash <(echo) -c reboot)"',
])
def test_named_but_not_run_verbs_stay_off_the_floor(command):
    assert not detect_hardline_command(command)[0], command


def test_blocked_end_to_end_under_yolo(monkeypatch):
    from approval.gate import check_all_command_guards, disable_session_yolo
    from approval.context import reset_current_session_key, set_current_session_key

    for name in ("HERMES_INTERACTIVE", "HERMES_GATEWAY_SESSION", "HERMES_CRON_SESSION", "HERMES_EXEC_ASK"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HERMES_YOLO_MODE", "1")
    token = set_current_session_key("shell_c_in_substitution_test")
    try:
        result = check_all_command_guards('echo "$(bash -c reboot)"', "local")
    finally:
        disable_session_yolo("shell_c_in_substitution_test")
        reset_current_session_key(token)
    assert result["approved"] is False
    assert result.get("hardline") is True
