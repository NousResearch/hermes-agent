"""`${name@P}` runs code the approval scan cannot read.

Bash expands `${name@P}` as a prompt string: prompt escapes are decoded (`\\140` is a backtick) and
(with bash's default `promptvars`) command substitution then runs, so
`a='\\140touch marker\\140'; echo ${a@P}` creates `marker` although the scanners only see data. PS4
is expanded the same way for each `set -x` trace line. Such a command is treated like one the
hardline scan could not read to the end: only a person may approve it, once. Quoted or commented
mentions are flagged too. The other @-transforms do not prompt-expand (their word is never re-parsed)
and stay unaffected. Command strings are only passed to the detectors, never run.
"""
from unittest.mock import MagicMock

import pytest

from approval import context as approval_context
from approval import gate as approval
from approval.detection import parser_budget
from approval.detection.patterns import (
    _SCAN_INCOMPLETE_DESCRIPTION, detect_dangerous_command, hardline_scan_incomplete)
from approval.gate import check_all_command_guards, check_preconfirmed_command_guards

SESSION = "prompt-expansion-human-only"

PROMPT_EXPANSIONS = [
    pytest.param("${a=\\140touch marker\\140}${a@P}", id="default-assign"),
    pytest.param("a='\\140touch marker\\140'; echo ${a@P}", id="single-quoted-value"),
    pytest.param("a='$(touch marker)'; echo \"${a@P}\"", id="double-quoted-expansion"),
    pytest.param("a='\\140touch marker\\140'; ${a[0]@P}", id="array-element"),
    pytest.param("echo ${a[ 0 ]@P}", id="subscript-with-spaces"),
    pytest.param("i=0; echo ${a[${i}]@P}", id="subscript-with-braces"),
    pytest.param("echo ${a[$(echo 0 )]@P}", id="subscript-with-substitution"),
    pytest.param("a='\\140touch marker\\140'; echo $(echo ${a@P})", id="in-substitution"),
    pytest.param("a='\\140touch marker\\140'; echo ${a@\\\nP}", id="line-continuation"),
    pytest.param("bash -c 'a=\"\\140touch marker\\140\"; echo ${a@P}'", id="shell-carrier-argument"),
    pytest.param("cat <<EOF\n'${a@P}'\nEOF", id="quotes-in-heredoc-body"),
    pytest.param("echo $'\\'' ${a@P} \\'", id="after-ansi-c-quote"),
    pytest.param("echo \"$(echo \"'\")${a@P}'\"", id="quote-in-substitution"),
    pytest.param("echo x | xargs -I{} bash -c 'echo ${a@P}'", id="xargs-carrier"),
    pytest.param("find . -exec bash -c 'echo ${a@P}' \\;", id="find-exec-carrier"),
    pytest.param("trap 'echo ${a@P}' EXIT", id="trap-carrier"),
    # A mention bash does not expand is flagged too: telling it apart needs bash's own lexer.
    pytest.param("echo '${a@P}'", id="single-quoted-mention"),
    pytest.param("echo \\${a@P}", id="escaped-mention"),
    pytest.param("echo ok  # ${a@P}", id="commented-mention"),
    pytest.param("echo ${a//@P}", id="pattern-text"),
    pytest.param("PS4='\\140touch marker\\140'; set -x; :", id="ps4-xtrace"),
    pytest.param("export PS4='\\140touch marker\\140'; set -x; :", id="ps4-export"),
    pytest.param("export P\"S4\"='\\140touch marker\\140'; set -x; :", id="ps4-quoted-name"),
    pytest.param("printf -v PS4 %s x; set -x; :", id="ps4-printf-v"),
    pytest.param("printf -vPS4 %s '\\140touch marker\\140'; set -x; :", id="ps4-option-cluster"),
    pytest.param("declare -n r=PS4; r=x; set -x; :", id="ps4-nameref"),
    pytest.param("env PS4='\\140touch marker\\140' bash -xc :", id="ps4-env"),
    # PS4 is matched without a name boundary, so a longer name containing it prompts too.
    pytest.param("MYPS4=x; echo $PS40", id="ps4-inside-other-names"),
    # A shell started with ANSI-C quoted text reads the decoded escapes.
    pytest.param("bash -c $'a=\"\\\\140touch marker\\\\140\"; echo ${a@\\x50}'", id="ansi-c-escaped-operator"),
    pytest.param("bash -c $'a=\"\\\\140touch marker\\\\140\"; echo ${a@P\\x7d'", id="ansi-c-escaped-brace"),
    pytest.param("bash -c $'\\x50S4=\"\\\\140touch marker\\\\140\"; set -x; :'", id="ansi-c-escaped-ps4"),
]

NOT_RUN = [
    pytest.param(f"a=x; echo ${{a@{op}}}", id=f"transform-{op}") for op in "QEAKakuUL"
] + [
    pytest.param("echo ${a}", id="plain"),
    pytest.param("echo ${a@p}", id="lowercase-p"),
    pytest.param("PS=x; echo $PS3 $ps4", id="other-names"),
]


@pytest.fixture
def gate(monkeypatch):
    """Manual mode, interactive CLI, isolated session/allowlist state; returns a mode setter."""
    mode = {"value": "manual"}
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


@pytest.mark.parametrize("command", PROMPT_EXPANSIONS)
def test_prompt_expansion_is_a_finding_only_a_human_may_approve_once(command, gate):
    assert hardline_scan_incomplete(command)
    assert detect_dangerous_command(command)[0] is True
    callback = MagicMock(return_value="deny")
    result = check_all_command_guards(command, "local", approval_callback=callback)
    assert result["approved"] is False
    callback.assert_called_once()
    assert _SCAN_INCOMPLETE_DESCRIPTION in callback.call_args.args[1]
    assert callback.call_args.kwargs.get("allow_session") is False


@pytest.mark.parametrize("bypass", ["yolo", "off"])
@pytest.mark.parametrize("command", [
    pytest.param("${a=\\140touch marker\\140}${a@P}", id="default-assign"),
    pytest.param("echo ${a[ 0 ]@P}", id="subscript-with-spaces"),
    pytest.param("cat <<EOF\n'${a@P}'\nEOF", id="quotes-in-heredoc-body"),
    pytest.param("PS4='\\140touch marker\\140'; set -x; :", id="ps4-xtrace"),
    pytest.param("env PS4='\\140touch marker\\140' bash -xc :", id="ps4-env"),
    pytest.param("printf -vPS4 %s '\\140touch marker\\140'; set -x; :", id="ps4-option-cluster"),
    pytest.param("bash -c $'a=\"\\\\140touch marker\\\\140\"; echo ${a@\\x50}'", id="ansi-c-escaped-operator"),
    pytest.param("bash -c $'\\x50S4=\"\\\\140touch marker\\\\140\"; set -x; :'", id="ansi-c-escaped-ps4")])
def test_yolo_and_off_refuse_a_prompt_expansion(bypass, command, gate, monkeypatch):
    if bypass == "yolo":
        monkeypatch.setattr(approval, "_YOLO_MODE_FROZEN", True)
    else:
        gate("off")
    assert check_all_command_guards(command, "local", approval_callback=MagicMock())["approved"] is False
    assert check_preconfirmed_command_guards(command, "local")["approved"] is False
    assert check_all_command_guards("echo ${a@Q}", "local", approval_callback=MagicMock())["approved"] is True


@pytest.mark.parametrize("command", [
    pytest.param("a='\\140touch marker\\140'; echo ${a@P}", id="at-p"),
    pytest.param("PS4='\\140touch marker\\140'; set -x; :", id="ps4-xtrace")])
def test_cron_approve_mode_refuses_a_prompt_expansion(command, gate, monkeypatch, tmp_path):
    (tmp_path / "config.yaml").write_text("approvals:\n  cron_mode: approve\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("HERMES_CRON_SESSION", "1")
    result = check_all_command_guards(command, "local")
    assert result["approved"] is False and "no human is present" in result["message"]


@pytest.mark.parametrize("command", NOT_RUN)
def test_transforms_that_run_nothing_stay_unflagged(command, gate):
    assert not hardline_scan_incomplete(command)
    assert detect_dangerous_command(command) == (False, None, None)
    callback = MagicMock()
    assert check_all_command_guards(command, "local", approval_callback=callback)["approved"] is True
    callback.assert_not_called()
