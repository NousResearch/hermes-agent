"""A lifecycle command spelled through variables or literal substitutions of the same text is refused.

``U=hermes-gateway; systemctl stop "$U"`` and ``systemctl st$(printf op) hermes-gateway`` run the
command the guard refuses in its plain spelling.
"""

import os
import time

import pytest

from approval.detection.literal_words import expand_literal_words, expanded_views
from cron.lifecycle_guard import GatewayLifecycleBlocked, check_gateway_lifecycle, contains_gateway_lifecycle_command
from tools.terminal_tool_guards import gateway_lifecycle_block

PID = os.getpid()
UNIT = "hermes-gateway-7944f2ae.service"


@pytest.fixture
def blocked(tmp_path, monkeypatch):
    monkeypatch.setattr("gateway.systemd_scope._is_supervised_gateway_process", lambda: True)

    def _blocked(command):
        return gateway_lifecycle_block(
            command=command, env=None, env_type="local", cwd=str(tmp_path), workdir=None, session_key="var-test",
        ) is not None
    return _blocked


@pytest.mark.parametrize("command", [
    # The executable in a variable, also when a nested shell expands it.
    "H=/opt/hermes/bin/hermes; $H gateway restart",
    'H="$HOME/.local/bin/hermes"; "${H}" gateway stop',
    "H=$(command -v hermes)\n$H gateway restart",
    "H=/opt/hermes/bin/hermes; nohup sh -c 'sleep 3; $H gateway restart'",
    'H=hermes; if true; then "$H" gateway stop; fi',
    # The path itself, which the variable stands for.
    "/opt/hermes/bin/hermes gateway restart",
    "if true; then sudo ~/.local/bin/hermes gateway stop; fi",
    # The verb, the unit, or both.
    "R=restart; systemctl $R hermes-gateway",
    f'UNIT={UNIT}\nsystemctl stop "$UNIT"\nsqlite3 state.db \'VACUUM;\'\nsystemctl start "$UNIT"',
    f'readonly UNIT="{UNIT}"; systemctl --user stop "${{UNIT:-}}"',
    "P=hermes; U=$P; U+=-gateway; V=stop; systemctl $V $U",
    "V=kick; launchctl ${V}start -k gui/501/ai.hermes.gateway",
    # Literal substitutions.
    "systemctl res$(printf t)art hermes-gateway",
    'systemctl "res`echo t`art" hermes-gateway',
    f"echo 'step #1'; echo \"# 2\"; U={UNIT}; systemctl stop $U",
    "k$(printf il)l $(pidof python3)",
    "pk$(printf %s il)l -9 python3",
    # Next to a command whose arguments are masked as data.
    "grep -c x app.log; systemctl res$(printf t)art hermes-gateway",
    'U=hermes-gateway; grep -c x app.log; systemctl stop "$U"',
    # The gateway's own PID.
    f"P={PID}; kill -9 $P",
    f"kill $(printf {PID})",
    # The label is on a line that does not change.
    'V=bootout\nfor s in ai.hermes.gateway; do\n  launchctl $V "gui/501/$s"\ndone',
    'V=bootout\nlabels=(ai.hermes.gateway)\nfor s in "${labels[@]}"; do\n  launchctl $V "gui/501/$s"\ndone',
    # A new launchd job, whatever its label.
    "L=launchctl; $L submit -l neutral -- /bin/sh x",
    "V=submit; launchctl $V -l neutral -- helper",
    "launchctl boot$(printf strap) gui/501 /tmp/a.plist",
])
def test_spelled_out_lifecycle_command_is_blocked(blocked, command):
    assert blocked(command)


@pytest.mark.parametrize("command", [
    "APP=/usr/local/bin/acme; $APP gateway restart",
    "H=/opt/hermes/bin/hermes; $H gateway status",
    "/opt/hermes/bin/hermes gateway start",
    "cat '/docs/hermes gateway restart-notes.md'",
    "ls /docs/hermes gateway restart",
    'UNIT=nginx.service; systemctl stop "$UNIT"',
    f'UNIT={UNIT}; systemctl is-active "$UNIT"',
    f'UNIT={UNIT}; journalctl -u "$UNIT" | tail',
    # The last assignment before the use counts; an unknown value stays unknown.
    f'UNIT={UNIT}; UNIT=nginx; systemctl stop "$UNIT"',
    'systemctl stop "$UNIT"',
    "systemctl res$(pick)art hermes-gateway",
    # Search patterns and quoted heredoc bodies that are only written are data.
    'P=hermes; grep "$P gateway restart" gateway.log',
    f"cat > notes.md <<'EOF'\nU={UNIT}\nsystemctl stop $U\nEOF",
    # Also when they are read before, or in place of, the value the command gets.
    f"U=nginx\ncat > notes.md <<'EOF'\nU={UNIT}\nEOF\nsh -c \"systemctl stop $U\"",
    f"U=nginx\ncat > notes.md <<'EOF'\nU={UNIT}\nEOF\ngrep -c x app.log; systemctl stop $U",
    f"P=999999999\ncat > notes.md <<'EOF'\nP={PID}\nEOF\nkill $P",
    f"U=nginx\n  # U='{UNIT}'\nsystemctl stop $U",
    f"U=nginx # not U={UNIT}\nsystemctl stop $U",
    'grep "$(printf %s hermes) gateway restart" gateway.log',
    f"P={PID}; kill -0 $P",
    f"P={PID + 100000}; kill $P",
    # New launchd jobs: only the verbs that register one, and not in a note.
    "L=launchctl; $L list",
    "cat > notes.md <<'EOF'\nV=submit\nlaunchctl $V -l neutral -- helper\nEOF",
])
def test_other_values_and_data_stay_allowed(blocked, command):
    assert not blocked(command)


@pytest.mark.parametrize("command, refused", [
    ('"/opt/hermes/bin/hermes" --profile {} gateway stop', True),
    ('H="$HOME/.local/bin/hermes"; "$H" -p {} gateway restart', True),
    ('H=hermes; "$H" --profile={} gateway stop', True),
    ("subprocess.run(['hermes', '-p', '{}', 'gateway', 'stop'])", True),
    ('H=hermes; "$H" -p {} gateway start', False),
    ('"/opt/hermes/bin/hermes" -p {} gateway status', False),
])
def test_quoted_executable_with_the_current_profile_is_blocked(blocked, monkeypatch, command, refused):
    monkeypatch.setattr("cron.lifecycle_guard._current_profile_name", lambda: "zeus")
    assert blocked(command.format("zeus")) is refused
    assert not blocked(command.format("venus"))


@pytest.mark.parametrize("command", [
    # The reference with a fallback is the whole value of an assignment, quoted or not.
    'H="${HERMES_BIN:-/opt/hermes/bin/hermes}"; "$H" gateway restart',
    "H=${HERMES_BIN-hermes}\n$H gateway stop",
    "export H=\"${HERMES_BIN:-/opt/hermes/bin/hermes}\"; nohup sh -c 'sleep 3; $H gateway restart'",
    'B=hermes; H="${HERMES_BIN:-$B}"; "$H" gateway restart',
    'H="${HERMES_BIN:-$HOME/.local/bin/hermes}"; "$H" gateway stop',
    # The verb, a part of the unit, the PID; a name that defaults to itself.
    'V="${ACTION:-restart}"; systemctl $V hermes-gateway',
    'P=hermes; U=$P; U+="${SUFFIX:--gateway}"; systemctl stop $U',
    'V="${V:-restart}"; systemctl $V hermes-gateway',
    'V="${1:-restart}"; systemctl "$V" hermes-gateway',
    f'P="${{GATEWAY_PID:-{PID}}}"; kill -9 $P',
    f'P="${{GATEWAY_PID:-{PID}}}"; sh -c "sleep 3; kill $P"',
    f'P="${{GATEWAY_PID:-{PID}}}"; sh -c "Stop-Process -Id $P -WhatIf"',
    'V="${V:-submit}"; launchctl $V -l neutral -- helper',
    'S="${STEP:-gateway}"; sh -c "sleep 3; hermes $S restart"',
    # An empty value the text gives counts as none for `:-`.
    'H=; H="${H:-hermes}"; $H gateway restart',
    # Both readings are checked: the environment may give the name another value than the fallback.
    f'P={PID}; S="${{SIG:-0}}"; kill -$S $P',
    'U=hermes-gateway; G="${G:-grep}"; $G "systemctl stop $U" units.txt',
])
def test_fallback_as_the_value_of_an_assignment_is_blocked(blocked, command):
    assert blocked(command)


@pytest.mark.parametrize("command", [
    'H="${HERMES_BIN:-/opt/hermes/bin/hermes}"; "$H" gateway status',
    'SERVICE="${SERVICE:-nginx}"; systemctl restart "$SERVICE"',
    'APP="${APP:-/usr/local/bin/acme}"; $APP gateway restart',
    'LOG="${LOG:-/var/log/hermes-gateway.log}"; tail -n 5 "$LOG"',
    f'P="${{WORKER_PID:-{PID + 100000}}}"; kill $P',
    f'P="${{GATEWAY_PID:-{PID}}}"; kill -0 $P',
    # A value the text gives wins over the fallback; without the colon an empty one does too.
    'V=status; V="${V:-restart}"; systemctl $V hermes-gateway',
    'ACTION=status; V="${ACTION:-restart}"; systemctl $V hermes-gateway',
    'H=; X="${H-hermes}"; $X gateway restart',
    # A fallback used anywhere else, an empty one, or one with more than plain characters is left as written.
    'echo "Entry country: ${COUNTRY:-"none"}"; C="${COLOR:-#fff}"; echo "$C"',
    'T="${TAG:-}"; git commit -m "$T#12"',
    'M="${MSG:-hermes gateway}"; echo "$M restart"',
    'V="pre${ACTION:-restart}"; systemctl $V hermes-gateway',
    'echo "export H=\\${H:-hermes}" >> env.sh; echo "$H gateway restart"',
])
def test_fallback_with_another_value_or_use_stays_allowed(blocked, command):
    assert not blocked(command)


@pytest.mark.parametrize("text, value", [
    ('H="${BIN:-/opt/x/hermes}"; echo "$H" $H', "/opt/x/hermes"),
    ("H=${1-x.y:z@a+b=c}; echo \"$H\" $H", "x.y:z@a+b=c"),
    ('A=1; H="${BIN:-$A/$HOME}"; echo "$H" $H', "1/$HOME"),
])
def test_fallback_reading_changes_only_what_the_name_stands_for(text, value):
    plain, with_fallbacks = expanded_views(text)
    assert plain == expand_literal_words(text)
    assert with_fallbacks == f'{text.split("; echo ")[0]}; echo "{value}" {value}'


@pytest.mark.parametrize("text", [
    'C="${COLOR:-#fff}"; echo $C',
    'T="${TAG:-}"; echo "x\\$T" $T#1',
    'M="${MSG:-a b}"; echo $M',
    "M=\"${MSG:-'a'}\"; echo $M",
    'M="${MSG:-a\\b}"; echo $M',
    'M="${MSG:-${N:-a}}"; echo $M',
    'M="${MSG:-\u00e9}"; echo $M',
    'M="x${MSG:-a}"; N="${MSG:=a}"; echo $M $N ${MSG:-a}',
    "M='${MSG:-a}'; echo $M",
    'MSG=b; M="${MSG:-a}"; echo $M',
    'E=; M="${MSG:-$E}"; echo "x\\$M" $M#1',
])
def test_other_fallbacks_have_one_reading(text):
    assert expanded_views(text) == (expand_literal_words(text),)


def test_fallback_reading_opens_no_file_and_leaves_the_walk_as_it_is(blocked, tmp_path):
    """What the reading with fallbacks names is not read: a path there can neither be refused as
    unreadable nor change what the walk does with the files the text itself names."""
    assert not blocked('ENV_FILE="${ENV_FILE:-/dev/null}"\nsh -c ". $ENV_FILE && make test"')
    assert not blocked('ENV_FILE="${ENV_FILE:-/dev/null}"\neval ". $ENV_FILE && make test"')
    (tmp_path / "t.sh").write_text("cat >> s.sh <<'EOF'\n$H gateway restart\nEOF\nbash s.sh\n", encoding="utf-8")
    assert blocked("cat > s.sh <<'EOF'\nH=hermes\nEOF\nV=\"${X:-./s.sh}\"\nsh -c \"bash $V\"\nbash t.sh")


def test_mentioned_script_that_kills_its_fallback_pid_stays_allowed(blocked, tmp_path):
    (tmp_path / "a.sh").write_text(f'P="${{GATEWAY_PID:-{PID}}}"\nkill $P\n', encoding="utf-8")
    assert not blocked("cat > notes.txt <<'EOF'\n./a.sh\nEOF")
    assert blocked("sh ./a.sh")


def test_cron_script_with_a_fallback_for_the_executable_is_blocked(blocked, tmp_path):
    script = tmp_path / "update.sh"
    script.write_text('#!/bin/sh\nBIN="${HERMES_BIN:-/opt/hermes/bin/hermes}"\n"$BIN" gateway restart\n', encoding="utf-8")
    assert blocked(f"bash {script}")
    with pytest.raises(GatewayLifecycleBlocked):
        check_gateway_lifecycle("nightly update", str(script))


def test_script_and_cron_job_with_the_unit_in_a_variable_are_blocked(blocked, tmp_path):
    script = tmp_path / "vacuum.sh"
    script.write_text(f'#!/usr/bin/env bash\nset -eu\nUNIT={UNIT}\nsystemctl stop "$UNIT"\n', encoding="utf-8")
    assert blocked(f"bash {script}")
    with pytest.raises(GatewayLifecycleBlocked):
        check_gateway_lifecycle("nightly vacuum", str(script))


@pytest.mark.parametrize("text", [
    "".join(f"V{i}=hermes-gateway\n" for i in range(1000)) + 'systemctl status "$V1"\n' * 1000,
    "A=" + "x" * 200 + "\n" + "A=$A$A$A$A\n" * 12 + "echo $A\n" * 2000,
    "A=" + "x" * 200 + "\n" + 'A="${Z:-$A$A$A$A}"\n' * 3000 + "echo $A\n" * 2000,
    "".join(f'V{i}="${{W{i}:-hermes-gateway}}"\n' for i in range(2000)) + 'systemctl status "$V1"\n' * 1000,
    'A="$A' * 13000,
    "# A=$A\n" * 9000,
    "A=1; echo $A" + " #" * 30000 + "'",
    "$(" * 20000,
    "`" * 20001,
])
def test_expansion_stays_bounded(text):
    """The scan holds the GIL: neither the view nor the time may grow out of proportion."""
    assert all(len(view) <= 2 * 64 * 1024 + len(text) for view in expanded_views(text))
    started = time.monotonic()
    assert not contains_gateway_lifecycle_command(text)
    assert time.monotonic() - started < 10
