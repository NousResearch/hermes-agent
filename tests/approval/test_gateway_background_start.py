"""A gateway started in the background outlives its session with nothing to restart it, so it needs approval
however the `&` or `setsid` is written. Command strings are only classified, never run."""

import re
import time

import pytest

from approval.detection.patterns import DANGEROUS_PATTERNS
from approval.gate import detect_dangerous_command

_BACKGROUND = "start gateway in the background (use 'systemctl --user restart hermes-gateway')"


@pytest.mark.parametrize("command", [
    'hermes gateway run >/dev/null 2>&1 & echo "gateway relaunched pid $!"',
    "hermes gateway run & sleep 2 && curl localhost:8644/health",
    "python -m hermes_cli.main gateway run --replace & sleep 1; echo ok",
    "(hermes gateway run & sleep 1)",
    "hermes gateway run &>/tmp/gateway.log & sleep 1",
    "hermes gateway run >& /tmp/gateway.log & sleep 1",
])
def test_background_start_before_another_command_is_flagged(command):
    assert detect_dangerous_command(command)[1] == _BACKGROUND, command


@pytest.mark.parametrize("command", [
    "setsid hermes gateway run", "setsid -f hermes gateway run", "cd /srv && sudo setsid hermes gateway run",
    "env A=1 setsid hermes gateway run", "exec /usr/bin/setsid hermes gateway run", "x=$(setsid hermes gateway run)",
])
def test_detached_start_is_flagged(command):
    assert detect_dangerous_command(command)[1] == _BACKGROUND, command


@pytest.mark.parametrize("command", [
    "hermes gateway run 2>&1 | tail -5",
    "hermes gateway run &> /tmp/gateway.log",
    "hermes gateway run &>> /tmp/gateway.log",
    "hermes gateway run >& /tmp/gateway.log",
    "hermes gateway run |& tee /tmp/gateway.log",
    "hermes gateway run --help && echo ok",
    "hermes gateway run --help; sleep 1 & wait",
    'hermes gateway run "a & b"',
    'git commit -m "docs: hermes gateway run & friends"',
    "grep -rn 'gateway run' docs & wait",
    'git commit -m "docs: setsid hermes gateway run"',
    "git commit -m 'docs: explain `setsid hermes gateway run`'",
    "setsid npm start; grep -rn 'gateway run' docs",
    "setsid npm start; man hermes gateway run",
    "echo setsid hermes gateway run",
    "printf '%s ' setsid hermes gateway run",
])
def test_foreground_start_and_quoted_text_are_not_flagged(command):
    assert detect_dangerous_command(command) == (False, None, None), command


@pytest.mark.parametrize("unit", ["gateway run ", "2>&1 ", "&>x ", "x ", ">&", "setsid ", "; setsid x ", "`setsid x ", "$(setsid x "])
def test_a_long_command_is_scanned_linearly(unit):
    rules = [re.compile(p, re.IGNORECASE | re.DOTALL) for p, d in DANGEROUS_PATTERNS if d == _BACKGROUND]
    assert len(rules) == 2
    start = time.monotonic()
    assert not rules[0].search("setsid " + unit.replace("gateway run", "gateway") * 20000 + ";")
    assert not rules[1].search("gateway run " + unit * 20000 + ";")
    assert time.monotonic() - start < 2
