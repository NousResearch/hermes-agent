"""Hardline floor: the program a find action runs (#58736).

`find ... -exec CMD ARGS ;` (also `{} +`, -execdir, -ok and -okdir) runs CMD itself, so a verb there
runs just as at the start of a command. The floor never read it: `find . -exec reboot \\;` ran with no
refusal and no prompt. Command strings are only passed to the detectors, never run.
"""

import pytest

from approval.detection.patterns import detect_hardline_command

_R = "r" + "m"

_RUNS_THE_VERB = [
    "find . -exec reboot \\;",
    "find . -maxdepth 0 -exec shutdown -h now \\;",
    "find . -exec reboot ';'",
    'find . -exec reboot ";"',
    "find . -exec reboot {} +",
    "find . -exec reboot '{}' \\+",
    "find . -execdir reboot \\;",
    "find . -ok reboot \\;",
    "find . -okdir reboot \\;",
    "find -exec reboot \\;",  # GNU find searches `.` when no starting point is given
    "find . -name '*.log' -type f -exec systemctl poweroff \\;",
    "find . -exec echo hi \\; -exec reboot \\;",
    "find . -print -o -exec reboot \\;",
    "find . \\( -name a -o -exec reboot \\; \\)",
    "find . ! -exec reboot \\;",
    "find -L . -exec reboot \\;",
    # The verb behind a wrapper, a path, quotes or a redirection.
    "find . -exec sudo reboot \\;",
    "find . -exec nice -n 5 reboot \\;",
    "find . -exec /sbin/reboot \\;",
    "find . -exec 're'boot \\;",
    "find . -ex''ec reboot \\;",
    'find . "-exec" reboot \\;',
    "find . -exec 2>/dev/null reboot \\;",
    # Shell syntax in find's own words: a substitution, line continuations, ANSI-C quoting, and a
    # redirection, which the shell takes out of find's argv.
    "find . -exec echo $(date +%s) \\; -exec reboot \\;",
    "find . -ex\\\nec reboot \\;",
    "find . -exec reboot \\\n\\;",
    "find . $'-exec' reboot \\;",
    "find . -exec reboot {} 2>/dev/null +",
    # A carrier inside the action is read as it is at the top level.
    "find . -exec sh -c reboot \\;",
    "find . -exec bash -c 'shutdown -h now' \\;",
    "find . -execdir sh -c 'reboot' {} +",
    "find . -exec su -c reboot \\;",
    "find . -exec env -S reboot \\;",
    "find . -exec sh -c 'find . -exec reboot \\;' \\;",
    # find itself behind a wrapper or a path, or inside a substitution.
    "sudo find / -exec reboot \\;",
    "/usr/bin/find . -exec reboot \\;",
    "gfind . -exec reboot \\;",
    "busybox find . -exec reboot \\;",
    'echo "$(find . -exec reboot \\;)"',
    "find . -exec reboot \\; 2>/dev/null; echo done",
    # Other floor verbs.
    f"find . -maxdepth 0 -exec {_R} -rf / \\;",
    "find . -exec mkfs.ext4 /dev/sda \\;",
    "find . -exec dd if=/dev/zero of=/dev/sda \\;",
    # An action word that is another primary's operand does not hide the real action after it.
    "find . -name -exec -o -exec reboot \\;",
    "find . -name -exec \\( -exec reboot \\; \\)",
    "find . -exec reboot \\;>/dev/null",
    "find . -exec reboot {}>/dev/null +",
    "find . -exec reboot {} 2>&1 +",
    "find . -exec reboot &>/dev/null \\;",
    "find . -exec reboot \\;&>/dev/null",
    "find . -exec reboot {}&>/dev/null +",
    "A=`find . -exec reboot \\;`; B=`date`",
    "find . -exec reboot {} +>/dev/null 2>&1",
    "find . -fprintf -exec %p -exec reboot \\;",
    # The words -fprintf and --help as another primary's operand.
    "find . -name -fprintf -exec reboot \\;",
    "find . -newermt -fprintf -exec reboot \\;",
    "find . -fprintf out -name -exec reboot \\;",
    "find . -mnewer -name -exec reboot \\;",
    "find . -name --help -o -exec reboot \\;",
    "find . -fprintf $OUT -exec reboot \\;",  # $OUT may expand to the file and the format
]

_DOES_NOT_RUN_THE_VERB = [
    "find . -exec echo reboot \\;",
    "find . -name '*.log' -exec grep -l reboot {} +",
    "find . -exec printf '%s\\n' shutdown \\;",
    "find . -exec sh -c 'echo reboot' \\;",
    "find . -name reboot -print",
    "find . -name -exec -print",
    "find . -type f -exec chmod 644 {} +",
    # An argument of the action that happens to be an action word is data.
    "find . -exec echo -exec reboot \\;",
    # In double quotes `\;` keeps its backslash, so it is no terminator: echo gets `-exec reboot` too.
    'find . -exec echo "\\;" -exec reboot \\;',
    # A quoted `>x` is an argument, not a redirection, so the `+` after it ends nothing.
    "find . -exec echo {} '>x' + -exec reboot \\;",
    # `-fprintf FILE FORMAT` writes FORMAT to a file named -exec.
    "find . -fprintf -exec reboot -print",
    "find . -fprintf -exec reboot -exec true \\;",
    # find rejects an action without a terminator and runs nothing.
    "find . -exec reboot",
    "find . -exec reboot ;",  # the shell's `;` ends find's argv first
    "find . -exec reboot +",  # `+` ends an action only right after `{}`
    "find . -exec reboot x{} +",
    "find . -ok reboot {} +",  # -ok has no `{} +` form
    "find . -exec \\; -exec reboot \\;",
    # find prints and exits.
    "find --help -exec reboot \\;",
    "find -version -exec reboot \\;",
    # Text that names a find command is not one.
    'echo "find . -exec reboot \\;"',
]


@pytest.mark.parametrize("command", _RUNS_THE_VERB)
def test_verb_run_by_a_find_action_hits_the_floor(command):
    assert detect_hardline_command(command)[0], command


@pytest.mark.parametrize("command", _DOES_NOT_RUN_THE_VERB)
def test_verb_find_does_not_run_stays_off_the_floor(command):
    assert not detect_hardline_command(command)[0], command


def test_find_exec_rm_keeps_its_prompt_and_stays_off_the_floor():
    from approval.detection.patterns import detect_dangerous_command

    command = f"find . -name '*.tmp' -exec {_R} {{}} \\;"
    assert detect_dangerous_command(command)[0]
    assert not detect_hardline_command(command)[0]


def test_blocked_end_to_end_under_yolo(monkeypatch):
    from approval.context import reset_current_session_key, set_current_session_key
    from approval.gate import check_all_command_guards, disable_session_yolo

    for name in ("HERMES_INTERACTIVE", "HERMES_GATEWAY_SESSION", "HERMES_CRON_SESSION", "HERMES_EXEC_ASK"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HERMES_YOLO_MODE", "1")
    token = set_current_session_key("hardline_find_exec")
    try:
        result = check_all_command_guards("find . -maxdepth 0 -exec reboot \\;", "local")
    finally:
        disable_session_yolo("hardline_find_exec")
        reset_current_session_key(token)
    assert result["approved"] is False
    assert result.get("hardline") is True
