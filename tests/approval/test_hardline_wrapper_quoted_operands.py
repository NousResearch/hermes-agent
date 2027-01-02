"""Hardline floor: a wrapper's options and operands are read as the wrapper receives them.

The wrapper walker checked each word as typed, so quoting or an expansion in front of the verb hid it:
`timeout "$T" reboot` and `nice "-n" 5 reboot` ran with no refusal and no prompt. The shell removes the
quotes before the wrapper runs, and a value only an expansion knows (`$T`, `$(cat f)`) may be a valid
one. Command strings are only passed to the detectors, never run.
"""

import pytest

from approval.detection.patterns import detect_hardline_command

_R = "r" + "m"

_RUNS_THE_VERB = [
    # Quoted durations and numbers.
    'timeout "5" reboot',
    "timeout '5' reboot",
    'timeout 5"s" reboot',
    'timeout --signal=KILL "5" reboot',
    'timeout -- "5" reboot',
    'nice -n "5" reboot',
    "nice -n '-5' reboot",
    'ionice -n "3" reboot',
    'sudo -C "3" reboot',
    # Values only an expansion knows.
    "timeout $T reboot",
    'timeout "$T" reboot',
    'timeout "${T}s" reboot',
    'timeout -- "$T" reboot',
    'timeout "${T:-soon}" reboot',
    "timeout $(cat /tmp/t) reboot",
    "timeout `cat /tmp/t` reboot",
    'timeout --kill-after "$K" "$T" reboot',
    "nice -n $N reboot",
    'nice -n "$N" reboot',
    'nice -n "${N:-five}" reboot',
    'ionice -c "2" -n "$N" reboot',
    "sudo -C $FD reboot",
    # Quoted option words.
    'nice "-n" 5 reboot',
    "nice '-n5' reboot",
    "nice '--adjustment=5' reboot",
    'nice -"n" 5 reboot',
    'timeout "-s" KILL 5 reboot',
    'sudo "-u" root reboot',
    'sudo "--us" root reboot',
    'flock "-w" 5 /tmp/l reboot',
    'xargs "-n" 1 reboot',
    'stdbuf "-oL" reboot',
    'env "-i" reboot',
    'env "A=1" reboot',
    "nice '--' reboot",
    "timeout '--' 5 reboot",
    # Other floor verbs.
    'timeout "$T" shutdown -h now',
    f'timeout "5" {_R} -rf /',
    f'nice -n "$N" {_R} -rf --no-preserve-root /',
]

_DOES_NOT_RUN_THE_VERB = [
    'timeout "5" echo reboot',
    'timeout "$T" printf %s shutdown',
    'nice -n "$N" echo reboot',
    'nice "-n" 5 echo reboot',
    # Only timeout's first word is its duration: a computed word after it is the program.
    'timeout 30 "$GREP" reboot /var/log/syslog',
    "timeout 5 $(command -v grep) reboot f",
    "timeout 10 $PY poweroff",
    # A quoted lookup or list mode still only looks the name up.
    'command "-v" reboot',
    "sudo '-l' reboot",
    # A value that is not a number makes the wrapper refuse to start anything; a single-quoted or
    # escaped `$` is a literal one.
    'nice -n "five" reboot',
    "nice -n '$N' reboot",
    "timeout \\$5 reboot",
    # Not a duration: timeout errors out, and the word is not the verb.
    'timeout "soon" reboot',
]


@pytest.mark.parametrize("command", _RUNS_THE_VERB)
def test_quoted_or_computed_wrapper_words_do_not_hide_the_verb(command):
    assert detect_hardline_command(command)[0], command


@pytest.mark.parametrize("command", _DOES_NOT_RUN_THE_VERB)
def test_verb_that_does_not_run_stays_off_the_floor(command):
    assert not detect_hardline_command(command)[0], command


def test_blocked_end_to_end_under_yolo(monkeypatch):
    from approval.context import reset_current_session_key, set_current_session_key
    from approval.gate import check_all_command_guards, disable_session_yolo

    for name in ("HERMES_INTERACTIVE", "HERMES_GATEWAY_SESSION", "HERMES_CRON_SESSION", "HERMES_EXEC_ASK"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HERMES_YOLO_MODE", "1")
    token = set_current_session_key("hardline_wrapper_quoted_operands")
    try:
        result = check_all_command_guards('timeout "$T" reboot', "local")
    finally:
        disable_session_yolo("hardline_wrapper_quoted_operands")
        reset_current_session_key(token)
    assert result["approved"] is False
    assert result.get("hardline") is True
