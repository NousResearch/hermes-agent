"""Global-flag and command-position rules must terminate on long flag and whitespace runs without
dropping long commands (#129281).

Subprocess timeout bounds regressions without hanging pytest on the GIL.
"""
import os
import subprocess
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _run(code):
    # Pin the checkout under test: a bare `python -c` resolves `tools` through the venv's editable
    # install (the primary clone), not through the worktree pytest is running in.
    env = {**os.environ, "PYTHONPATH": REPO_ROOT}
    subprocess.run([sys.executable, '-c', code], check=True, timeout=10, cwd=REPO_ROOT, env=env)


def test_long_flag_runs_still_reach_the_target():
    _run('''
from approval.detection.patterns import detect_dangerous_command
run = "--opt val --flag=x -q - " * 58
cases = {
    f"hermes {run}gateway restart": "stop/restart hermes gateway (kills running agents)",
    f"docker {run}-H ssh://prod ps": "docker with remote daemon redirect (-H/--host)",
    f"docker {run}--context=prod ps": "docker with daemon redirect (--context: alternate daemon)",
    f"podman {run}--url tcp://prod ps": "podman with remote daemon redirect (--url/--connection/--identity)",
    f"podman {run}--remote ps": "podman remote mode (-r/--remote: remote daemon)",
    f"docker compose {run}down": "docker compose restart/stop/kill/down (container lifecycle)",
    f"docker {run}kill app": "docker restart/stop/kill (container lifecycle)",
}
for command, description in cases.items():
    assert detect_dangerous_command(command) == (True, description, description), command[:40]
''')


def test_nonmatching_flag_runs_finish():
    _run('''
from approval.detection.patterns import detect_dangerous_command
for prefix in ("rclone lsf $HOME/.hermes --recursive --files-only", "hermes", "docker",
               "docker compose", "podman"):
    for run in ("--exclude " * 58, "--opt val " * 58, "--opt=val " * 58, "--opt" + " " * 100 + "val "):
        assert detect_dangerous_command(f"{prefix} {run}ps 2>/dev/null")[0] is False, prefix
''')


def test_value_whitespace_runs_reach_the_container_verb():
    # docker/podman values may follow a whitespace run, like hermes values always could: the shell
    # collapses the run before docker sees the command, so a value behind two spaces used to end the
    # flag group and hide the verb (#130511). Single-space commands keep their exact decisions.
    _run('''
from approval.detection.patterns import detect_dangerous_command
cases = {
    "docker --log-level debug stop app": True,
    "docker --log-level\\tdebug stop app": True,
    "docker --log-level  debug stop app": True,
    "docker --log-level  debug -H ssh://prod ps": True,
    "docker --log-level  debug --context prod ps": True,
    "podman --log-level  debug --remote ps": True,
    "podman --log-level  debug --url tcp://prod ps": True,
    "docker compose --project-name  demo down": True,
    "docker compose --project-name demo  down": True,
    "hermes --config  x.yaml gateway restart": True,
}
for command, dangerous in cases.items():
    assert detect_dangerous_command(command)[0] is dangerous, command
''')


def test_whitespace_run_before_a_value_cannot_hide_the_verb():
    # The measured #130511 spellings: two spaces (or tabs) between a container flag and its value
    # used to leave the lifecycle verb past the flag group's reach. Harmless verbs stay benign.
    _run('''
from approval.detection.patterns import detect_dangerous_command
dangerous = {
    "docker --log-level  warn stop web": True,
    "docker --log-level  warn restart web": True,
    "docker --log-level  warn kill web": True,
    "docker --log-level\\t\\twarn stop web": True,
    "docker compose --profile  prod down": True,
}
benign = {
    "docker --log-level  warn ps": False,
    "docker --log-level  warn logs web": False,
    "docker compose --profile  prod config": False,
}
for command, expected in {**dangerous, **benign}.items():
    assert detect_dangerous_command(command)[0] is expected, command
# Known gaps, not pinned as safe: a flag before `compose`, and podman stop/kill/restart, have no
# lifecycle rule yet. The spacing fix must not make them any MORE reachable than one space is.
for one, two in (("docker --log-level warn compose down", "docker --log-level  warn compose down"),
                 ("podman --log-level warn stop web", "podman --log-level  warn stop web")):
    assert detect_dangerous_command(one)[0] == detect_dangerous_command(two)[0], two
''')


def test_whitespace_runs_at_a_command_position_finish():
    # Every _CMDPOS rule re-split a blank-line run between its leading and trailing whitespace from
    # each newline of the run: cubic in the run length, inside one GIL-holding re.search.
    _run('''
from approval.detection.patterns import DANGEROUS_PATTERNS_COMPILED, HARDLINE_PATTERNS_COMPILED, _CMDPOS
rules = [entry[0] for entry in HARDLINE_PATTERNS_COMPILED + DANGEROUS_PATTERNS_COMPILED
         if getattr(entry[0], "pattern", "").startswith(_CMDPOS)]
mkfs = [rx for rx in rules if "mkfs" in rx.pattern]
assert len(rules) > 10 and mkfs
for run in ("\\n" * 24000, " \\n" * 12000, "\\t\\n" * 12000, "sudo" + " " * 24000, "env" + " " * 24000,
            "exec" + " " * 24000):
    assert not any(rx.search(run + "x") for rx in rules), run[:6]
    assert all(rx.search(run + "\\nmkfs.ext4 /dev/sda1") for rx in mkfs), run[:6]
''')


def test_blank_line_runs_are_skipped_once():
    # Each newline of a blank-line run is a command start; skipping the rest of the run again from
    # every one of them was quadratic Python work before any rule ran.
    _run('''
from approval.detection.patterns import _iter_shell_command_starts
command = "echo a" + "\\n" * 40000 + "rm -rf /tmp/x"
assert list(_iter_shell_command_starts(command)) == [0, command.index("rm")]
''')


def test_repeated_command_words_scan_once():
    # re.search starts a new attempt at every occurrence of the command word, and each attempt used
    # to scan the rest of the flag run: `docker -f docker -f …` was quadratic (60 kB = 43 s across the
    # eleven global-flag rules). Each shape below names the command word inside the run once per unit.
    _run('''
import re
from approval.detection import patterns as P
rules = [re.compile(p, P._RE_FLAGS) for p, d in P.DANGEROUS_PATTERNS
         if d.startswith(("stop/restart hermes gateway (kills", "docker with", "podman with", "podman remote",
                          "docker compose re", "docker restart", "docker/podman rm", "docker compose rm",
                          "docker/podman volume", "docker/podman container"))]
assert len(rules) == 11, len(rules)
for unit in ("hermes -f ", "docker -f ", "podman -f ", "--hermes ", "--docker ", "--podman ",
             "-f /bin/docker ", "docker-compose -f ", "--docker-compose ", "--docker compose ",
             "-f --docker  compose "):
    run = unit * (60000 // len(unit))
    assert not any(rx.search(run) for rx in rules), unit
''')


def test_a_flag_value_naming_the_command_still_reaches_the_target():
    # A value or lone flag that ends in the command word no longer carries the scan on; the attempt
    # that starts at that word must reach the same target.
    _run('''
from approval.detection.patterns import detect_dangerous_command
dangerous = (
    "hermes --profile hermes gateway restart",
    "hermes -f /usr/bin/hermes --verbose gateway stop",
    "hermes --hermes gateway restart",
    "hermes --hermes x gateway restart",
    "docker --config /etc/docker -H ssh://prod ps",
    "docker --config docker-compose stop web",
    "docker --docker stop web",
    "podman --root podman --remote ps",
    "podman --log-level podman rm web",
    "docker compose -f docker down",
    "docker compose --docker compose down",
    "docker compose --profile docker-compose down",
    "docker-compose -f docker-compose rm",
)
for command in dangerous:
    assert detect_dangerous_command(command)[0] is True, command
for command in ("hermes --profile hermes gateway status", "docker --config docker ps",
                "docker compose --docker compose config"):
    assert detect_dangerous_command(command)[0] is False, command
''')
