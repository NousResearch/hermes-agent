"""Stopping a service through the s6 supervisor, or signalling PID 1, asks like ``systemctl stop`` does."""

import pytest

from approval.detection.patterns import detect_dangerous_command

_SVC = "stop/signal supervised service (s6-svc)"
_TREE = "stop/prune the s6 supervision tree (s6-svscanctl)"
_PID1 = "kill PID 1 (init or container supervisor)"


@pytest.mark.parametrize(("command", "description"), [
    ("s6-svc -d /run/service/main-hermes", _SVC),
    ("/command/s6-svc -t /run/hermes-service/gateway-x", _SVC),
    ("s6-svc -o /run/service/main-hermes", _SVC),
    ("s6-svc -s TERM /run/service/main-hermes", _SVC),
    ("s6-svc -wD -T 5000 -d /run/service/main-hermes", _SVC),
    ('s6-svc -wD -T "$MS" -d /run/service/main-hermes', _SVC),
    ("s6-svc -uwU -r /run/service/main-hermes", _SVC),
    ("s6-svc -twR /run/service/main-hermes", _SVC),
    ("docker exec hermes /command/s6-svc -d /run/service/main-hermes", _SVC),
    ("s6-svscanctl -t /run/service", _TREE),
    ("s6-svscanctl -an /run/service", _TREE),
    ("kill 1", _PID1),
    ("sudo kill -9 1", _PID1),
    ("/bin/kill -s TERM 1", _PID1),
    ("kill -TERM 4321 1", _PID1),
    ("true && kill -HUP 1; echo done", _PID1),
    ("sh -c 'kill 1'", _PID1),
])
def test_supervisor_stop_asks(command, description):
    assert detect_dangerous_command(command) == (True, description, description)


def test_kill_of_every_process_keeps_its_own_rule():
    assert detect_dangerous_command("kill -9 -1 1")[2] == "kill all processes"


@pytest.mark.parametrize("command", [
    "s6-svc -u /run/service/x", "s6-svc -wU -T 5000 -u /run/service/x", "s6-svc -w u -u /run/service/x",
    "s6-svc -a /run/service/x/log", "s6-svc -u /run/service/x; ls -t", "s6-svstat /run/service/x", "s6-svwait -d /run/service/x",
    "s6-svscanctl -a /run/service", "s6-svscanctl -za /run/service",
    "kill 1234", "kill -9 12", "kill -0 1", "kill -s 0 1", "kill -l 1", "kill -L 1", "kill -p 1", "kill --pid 1", "kill --table 1", "kill -s 1 4321", "kill -n 1 4321", "kill %1",
    "kill 4321 || exit 1", "kill $PID; sleep 1", "kill -9 4321 && head -n 1 log", "echo kill 1", "git commit -m 'kill 1 flaky test'",
])
def test_starts_reads_and_other_targets_stay_quiet(command):
    assert detect_dangerous_command(command) == (False, None, None)
