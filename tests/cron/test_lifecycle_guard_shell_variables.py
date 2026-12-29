"""A lifecycle command spelled through variables or literal substitutions of the same text is refused.

``U=hermes-gateway; systemctl stop "$U"`` and ``systemctl st$(printf op) hermes-gateway`` run the
command the guard refuses in its plain spelling.
"""

import os
import time

import pytest

from approval.detection.literal_words import expand_literal_words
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


def test_script_and_cron_job_with_the_unit_in_a_variable_are_blocked(blocked, tmp_path):
    script = tmp_path / "vacuum.sh"
    script.write_text(f'#!/usr/bin/env bash\nset -eu\nUNIT={UNIT}\nsystemctl stop "$UNIT"\n', encoding="utf-8")
    assert blocked(f"bash {script}")
    with pytest.raises(GatewayLifecycleBlocked):
        check_gateway_lifecycle("nightly vacuum", str(script))


@pytest.mark.parametrize("text", [
    "".join(f"V{i}=hermes-gateway\n" for i in range(1000)) + 'systemctl status "$V1"\n' * 1000,
    "A=" + "x" * 200 + "\n" + "A=$A$A$A$A\n" * 12 + "echo $A\n" * 2000,
    'A="$A' * 13000,
    "# A=$A\n" * 9000,
    "A=1; echo $A" + " #" * 30000 + "'",
    "$(" * 20000,
    "`" * 20001,
])
def test_expansion_stays_bounded(text):
    """The scan holds the GIL: neither the view nor the time may grow out of proportion."""
    assert len(expand_literal_words(text)) <= 2 * 64 * 1024 + len(text)
    started = time.monotonic()
    assert not contains_gateway_lifecycle_command(text)
    assert time.monotonic() - started < 10
