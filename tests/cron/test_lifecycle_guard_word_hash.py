"""A ``#`` inside a shell word is part of the word, so the commands after it are still scanned.

Only a ``#`` that starts a word begins a comment (``notes#1.txt``, ``${#items}`` and ``$#`` do
not), and the shell runs whatever follows on the same line.
"""
import json

import pytest

from cron.lifecycle_guard import GatewayLifecycleBlocked, check_gateway_lifecycle


class _FakeEnv:
    env: dict = {}

    def execute(self, command, **kwargs):  # pragma: no cover
        raise AssertionError("execute must not be reached")


def _terminal_inside_gateway(monkeypatch, command, cwd):
    import tools.terminal_tool as tt
    from gateway import systemd_scope

    monkeypatch.setattr(tt, "_active_environments", {"default": _FakeEnv()})
    monkeypatch.setattr(tt, "_last_activity", {"default": 0.0})
    monkeypatch.setattr(tt, "_task_env_overrides", {})
    monkeypatch.setattr(tt, "_get_env_config", lambda: {
        "env_type": "local", "cwd": str(cwd), "timeout": 60, "lifetime_seconds": 3600})
    monkeypatch.setattr(systemd_scope, "_is_supervised_gateway_process", lambda: True)
    return json.loads(tt.terminal_tool(command=command))


@pytest.mark.parametrize("command", [
    # A data-sink command (its arguments are masked as data) followed by a real command.
    "grep -c restart notes#1.txt && hermes gateway stop",
    "grep restart log#2; systemctl --user restart hermes-gateway",
])
def test_terminal_blocks_lifecycle_command_after_word_internal_hash(monkeypatch, tmp_path, command):
    result = _terminal_inside_gateway(monkeypatch, command, tmp_path)

    assert result["exit_code"] == 1
    assert "Blocked" in result["error"]


@pytest.mark.parametrize("prefix", ["echo build#42", "echo ${#items}", "echo $#"])
def test_terminal_blocks_restart_script_after_word_internal_hash(monkeypatch, tmp_path, prefix):
    script = tmp_path / "restart.sh"
    script.write_text("#!/bin/sh\nhermes gateway restart\n", encoding="utf-8")

    result = _terminal_inside_gateway(monkeypatch, f"{prefix}; sh {script}", tmp_path)

    assert result["exit_code"] == 1
    assert "Blocked" in result["error"]


def test_cron_job_blocks_lifecycle_command_after_word_internal_hash():
    with pytest.raises(GatewayLifecycleBlocked):
        check_gateway_lifecycle("grep -c restart notes#1.txt && hermes gateway stop")


@pytest.mark.parametrize("before, line", [
    # ANSI-C quote: the POSIX quote model reads it as left open.
    ("echo $'it\\'s'", "echo 'x #y'; sh {script}"),
    ("echo $'it\\'s'", 'sh {script} # 5" disk'),
    # An apostrophe in a heredoc body.
    ("cat <<EOF\nit's\nEOF", 'sh {script} # 5" disk'),
])
def test_misread_quote_on_an_earlier_line_does_not_hide_a_later_command(tmp_path, before, line):
    from cron.lifecycle_guard import scan_gateway_lifecycle

    script = tmp_path / "restart.sh"
    script.write_text("#!/bin/sh\nhermes gateway restart\n", encoding="utf-8")

    command = f"{before}\n{line.format(script=script)}"

    assert scan_gateway_lifecycle(command, cwd=str(tmp_path))[0] is True


def test_hash_after_a_non_blank_space_character_is_not_a_comment(tmp_path):
    from cron.lifecycle_guard import scan_gateway_lifecycle

    script = tmp_path / "restart.sh"
    script.write_text("#!/bin/sh\nhermes gateway restart\n", encoding="utf-8")

    assert scan_gateway_lifecycle(f"echo a\u00a0#b; sh {script}", cwd=str(tmp_path))[0] is True


@pytest.mark.parametrize("command", [
    # The ANSI-C quote after the "#" does not balance in the POSIX quote model.
    "sh {script} $# $'can\\'t'",
    "sh {script}; echo ${{#x}} $'it\\'s'",
    "echo 'a\nb'; sh {script}; echo x#y $'it\\'s'",
    # An apostrophe in a heredoc body also misreads the text as a whole.
    "cat <<EOF\nit's\nEOF\nsh {script} $# $'can\\'t'",
])
def test_misread_quote_after_a_word_internal_hash_does_not_hide_earlier_commands(tmp_path, command):
    from cron.lifecycle_guard import scan_gateway_lifecycle

    script = tmp_path / "restart.sh"
    script.write_text("#!/bin/sh\nhermes gateway restart\n", encoding="utf-8")

    assert scan_gateway_lifecycle(command.format(script=script), cwd=str(tmp_path))[0] is True


def test_misread_quote_after_a_word_internal_hash_keeps_the_heredoc_target():
    from cron.lifecycle_guard import _heredoc_write_targets

    assert list(_heredoc_write_targets("cat > r.sh <<'EOF' tag#1 `echo $'it\\'s'`")) == ["r.sh"]


@pytest.mark.parametrize("argument", ['"it\'s done"', '"# it\'s done"', "'# a\\'", 'done#1 "it\'s"'])
def test_quote_left_in_a_joined_token_does_not_hide_the_other_commands(argument):
    from cron.lifecycle_guard import scan_gateway_lifecycle

    # The grep makes the data-argument rewriter join the tokens of this line again.
    assert scan_gateway_lifecycle(f"pkill python; grep -c x app.log; echo {argument}")[0] is True


@pytest.mark.parametrize("command", [
    "eval \"hermes 'gateway' stop\"",
    "ssh host \"hermes 'gateway' stop\"",
    "watch \"launchctl kick\\\\start gui/501/ai.hermes.gateway\"",
    "python3 -c \"import subprocess; subprocess.run(['hermes', 'gateway', 'stop'])\"",
])
@pytest.mark.parametrize("separator", ["; ", "\n"])
def test_nested_quotes_next_to_a_data_argument_still_resolve(command, separator):
    from cron.lifecycle_guard import scan_gateway_lifecycle

    search = 'grep "hermes gateway stop" notes.txt'
    assert scan_gateway_lifecycle(search)[0] is False
    assert scan_gateway_lifecycle(f"{search}{separator}{command}")[0] is True


def test_quoted_current_profile_next_to_a_data_argument_is_recognised(monkeypatch):
    import cron.lifecycle_guard as guard

    monkeypatch.setattr(guard, "_current_profile_name", lambda: "zeus")

    command = "grep x notes.txt; eval \"hermes -p '{}' gateway stop\""
    assert guard.scan_gateway_lifecycle(command.format("zeus"))[0] is True
    assert guard.scan_gateway_lifecycle(command.format("venus"))[0] is False


@pytest.mark.parametrize("command, blocked", [
    # The ")" closes a "(" inside the word, so the "#" is part of that word.
    ("echo $(date)#x; sh {script}", True),
    ("echo $((1+1))#; sh {script}", True),
    ("cat <(true)#; sh {script}", True),
    ("a=(1 2)#x; sh {script}", True),
    # The data-argument rewriter joins tokens with spaces; the "#" must stay literal there too.
    ("grep x $(true)#x; pkill python", True),
    ("echo $(date)#x # it's\nsh {script}", True),
    # The ")" closes a subshell, which ends the word: a real comment.
    ("(echo ok)#; sh {script}", False),
    ("(true)#don't\nsh {script} # don't", True),
    # So does the ")" of a function definition, also when an escaped character ends its name.
    ("f()#; sh {script}\n{{ :; }}", False),
    ("f()# ; launchctl submit -l com.example.worker -- /usr/bin/true\n{{ :; }}", False),
    ("f()#don't\n(:)\nsh {script} # don't", True),
    ("f( )#don't\n(:)\nsh {script} # don't", True),
    ("f\\=()#don't\n(:)\nsh {script} # don't", True),
    ("f\\$()#don't\n(:)\nsh {script} # don't", True),
    # Empty parentheses inside a word.
    ("a=()#x; sh {script}", True),
    ("cat <()#x; sh {script}", True),
    # An extended glob pattern is part of the word, also an empty one.
    ("ls @(a)#x; sh {script}", True),
    ("printf x@()#tag; sh {script}", True),
    ("ls x!(a)#x; sh {script}", True),
    # So is a group in a regular expression.
    ("[[ $x =~ ^(a|b)#1 ]] && sh {script}", True),
    ("[[ $x =~  (a|b)#1 ]] && sh {script}", True),
    ("echo =~ ;f()#; sh {script}\n{{ :; }}", False),
    # A subshell glued to a keyword, name or option: a real comment.
    ("coproc(true)#don't\nsh {script} # don't", True),
    ("coproc P(true)#don't\nsh {script} # don't", True),
    ("time -p(true)#don't\nsh {script} # don't", True),
    ("if true; then(true)#don't\nfi\nsh {script} # don't", True),
    ("!(true)#don't\nsh {script} # don't", True),
    ("true;!(true)#don't\nsh {script} # don't", True),
    ("time -p(true)#; sh {script}", False),
])
def test_hash_after_a_closing_parenthesis(tmp_path, command, blocked):
    from cron.lifecycle_guard import scan_gateway_lifecycle

    script = tmp_path / "restart.sh"
    script.write_text("#!/bin/sh\nhermes gateway restart\n", encoding="utf-8")

    assert scan_gateway_lifecycle(command.format(script=script), cwd=str(tmp_path))[0] is blocked


@pytest.mark.parametrize("command, blocked", [
    # An opening backtick starts a word, so the "#" starts a comment ...
    ("echo `#don't`\nsh {script} # don't", True),
    ("echo `(true)#don't`\nsh {script} # don't", True),
    ("echo `# ; sh {script} `", False),
    ("echo `# note \\`; sh {script} ; `", False),
    # ... which ends at the closing backtick.
    ("echo `# note`; sh {script}", True),
    # A closing backtick does not end the word.
    ("echo `date` `date`#x; sh {script}", True),
])
def test_hash_next_to_a_backtick(tmp_path, command, blocked):
    from cron.lifecycle_guard import scan_gateway_lifecycle

    script = tmp_path / "restart.sh"
    script.write_text("#!/bin/sh\nhermes gateway restart\n", encoding="utf-8")

    assert scan_gateway_lifecycle(command.format(script=script), cwd=str(tmp_path))[0] is blocked


def test_word_internal_hash_alone_is_not_blocked(monkeypatch, tmp_path):
    import tools.terminal_tool as tt

    check_gateway_lifecycle("grep -c restart notes#1.txt")

    calls = []
    monkeypatch.setattr(_FakeEnv, "execute",
                        lambda self, cmd, **kwargs: calls.append(cmd) or {"output": "", "returncode": 0})
    monkeypatch.setattr(tt, "_check_all_guards", lambda cmd, env, **kwargs: {"approved": True})

    result = _terminal_inside_gateway(monkeypatch, "grep -c restart notes#1.txt", tmp_path)

    assert result["exit_code"] == 0
    assert calls == ["grep -c restart notes#1.txt"]
