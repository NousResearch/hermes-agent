"""Starting a privileged container, or a privileged exec into one, needs approval."""

import os
import subprocess
import sys

import pytest

import approval.gate as approval_module
from approval import context as approval_context
from approval.gate import check_all_command_guards, detect_dangerous_command
from gateway.session_context import clear_session_vars, reset_session_vars, set_session_vars

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DESCRIPTION = "docker/podman run/create/exec --privileged (container with host-level access)"


@pytest.mark.parametrize("command", [
    "docker run --privileged alpine id",
    "docker run --rm -it --privileged --pid=host alpine sh",
    "docker run -d --name web --privileged=true nginx",
    "docker create --privileged alpine",
    "docker exec --privileged web sh",
    "docker exec -it --privileged web sh",
    "podman run --privileged alpine id",
    "podman create --privileged alpine",
    "podman exec --privileged web sh",
    "docker container run --privileged alpine id",
    "podman container exec --privileged web sh",
    "docker compose exec --privileged web sh",
    "docker compose -f stack.yml exec --privileged web sh",
    "docker-compose exec --privileged web sh",
    "docker --debug run --privileged alpine id",
    "docker --log-level  warn run --privileged alpine id",
    "sudo docker run --privileged alpine id",
    # The usual multi-line spelling, and a value with a separator before the flag.
    "docker run -d \\\n  --name web \\\n  --privileged \\\n  nginx",
    "docker run -e 'GREETING=a;b' --privileged alpine id",
    'docker run -e "FILTER=a|b" --privileged alpine id',
    'docker run "--privileged" alpine id',
    "cd /srv/app && docker run --privileged alpine id",
    "docker pull alpine; docker run --privileged alpine id",
    # A start named in an earlier value does not hide the real one.
    "docker run --label note='docker run' --privileged alpine id",
    "docker run docker run --privileged",
    "docker run --name mydocker run --privileged alpine id",
    # An earlier value that ends in a program name, with a verb word after the image.
    "docker run -v dind:/var/lib/docker --privileged myimage run",
    "docker run -v /usr/bin/docker:/usr/bin/docker -it --privileged ubuntu exec bash",
    "docker exec -w /srv/docker --privileged web run tests",
    "docker run -u podman --privileged=true img create x",
    "docker run --name docker -e CMD='npm run build' --privileged alpine id",
    "docker run -v dind:/var/lib/docker --rm img run --privileged",
    "docker compose -p compose exec --privileged web sh",
    "docker --log-level warn compose --ansi never exec --privileged web sh",
    "bash -c 'docker run --privileged alpine id'",
    'ssh build-host "docker run --privileged alpine id"',
    # Values other than a plain false keep the option on.
    "docker run --privileged=true alpine id",
    "docker run --privileged=falsetto alpine id",
])
def test_privileged_container_requires_approval(command):
    assert detect_dangerous_command(command) == (True, DESCRIPTION, DESCRIPTION), command


@pytest.mark.parametrize("command", [
    "docker run --rm alpine true",
    "docker run --privileged=false alpine id",
    "docker run --privileged=0 alpine id",
    "docker run --privileged=False alpine id",
    'docker run --privileged="false" alpine id',
    "docker run --privileged='0' alpine id",
    "docker run --name web --privileged=false; ls",
    "docker run --privileged=f alpine id",
    "(docker run alpine --privileged=false)",
    "docker run --name web --privileged=false&& ls",
    "docker run --name web --privileged=false|cat",
    "docker create alpine --privileged=false>id.txt",
    "docker create alpine --privileged=false<in.txt",
    'ssh build-host "docker run alpine --privileged=false"',
    "ssh build-host 'docker run alpine --privileged=0'",
    "ssh build-host 'docker run alpine --privileged=\"false\"'",
    "echo `docker run alpine --privileged=false`",
    # The option of a later, unrelated command.
    "docker run --help | grep -- --privileged",
    "podman run --help | grep -- --privileged",
    "docker compose exec --help | grep -- --privileged",
    "docker run --rm alpine true && grep -rn -- --privileged deploy/",
    "docker exec web ls /app\ngrep -rn -- --privileged .",
    "docker run alpine true & grep -rn -- --privileged deploy/",
    "docker run alpine true; grep -rn -- --privileged deploy/",
    "docker run --cap-add=NET_ADMIN alpine id",
    "docker run --security-opt no-new-privileges alpine id",
    "docker exec -it web sh",
    "docker exec -u root web sh",
    "docker create alpine",
    "docker ps --filter label=privileged",
    "docker inspect --format '{{.HostConfig.Privileged}}' web",
    "docker run --help | grep -- --privileged-something",
    "docker run alpine echo no--privileged",
    "podman run --rm alpine true",
    "docker compose up -d",
    "grep -rn -- --privileged deploy/",
    "systemctl enable app",
    "git push origin main",
])
def test_ordinary_container_commands_stay_ungated(command):
    assert detect_dangerous_command(command) == (False, None, None), command


def test_unattended_job_is_refused_and_plain_run_is_not(monkeypatch):
    monkeypatch.setenv("HERMES_CRON_SESSION", "1")
    for name in ("HERMES_INTERACTIVE", "HERMES_GATEWAY_SESSION", "HERMES_YOLO_MODE", "HERMES_EXEC_ASK"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(approval_module, "_YOLO_MODE_FROZEN", False)
    monkeypatch.setattr(approval_context, "_get_approval_mode", lambda: "manual")
    monkeypatch.setattr(approval_context, "_get_cron_approval_mode", lambda: "deny")
    approval_module._permanent_approved.clear()
    approval_module.clear_session("default")
    reset_session_vars()

    tokens = set_session_vars(cron_session="1")
    try:
        privileged = check_all_command_guards("docker run --privileged alpine id", "local")
        plain = check_all_command_guards("docker run --rm alpine id", "local")
    finally:
        clear_session_vars(tokens)
        reset_session_vars()

    assert privileged["approved"] is False
    assert plain["approved"] is True


def test_long_commands_finish_and_still_reach_the_flag():
    # Subprocess timeout: a regressed pattern holds the GIL in `re`, which would hang pytest.
    code = '''
from approval.detection.patterns import detect_dangerous_command
flags = "--opt val --flag=x -q - " * 58
assert detect_dangerous_command(f"docker {flags}run {flags}--privileged alpine id")[0] is True
assert detect_dangerous_command(f"docker {flags}run {flags}alpine id")[0] is False
many = "docker run --rm alpine true; " * 400
assert detect_dangerous_command(many)[0] is False
assert detect_dangerous_command(many + "docker run --privileged alpine id")[0] is True
# A quoted text that names thousands of starts, or option runs that look like one: no start may re-read
# the rest of the text. CPU time of a four times longer text stays near four times (re-reading makes it
# sixteen times or more).
import time
def spent(text):
    started = time.process_time()
    assert detect_dangerous_command(text)[0] is False
    return time.process_time() - started
for before, line, reps, factor, after, limit in (
        ('echo "', "docker run\\n", 2000, 4, '"', 10), ('echo "', "docker compose run web\\n", 1250, 4, '"', 10),
        ('echo "', "podman container create x\\n", 1000, 4, '"', 10),
        ('echo "', "docker-compose exec web true\\n", 1000, 4, '"', 10),
        # Group words without end: one start may read three of them, not the whole run (which costs 25 times).
        ("echo x\\ndocker run ", "-a docker compose ", 800, 8, "x", 16),
        # The older container rows re-read an option run once (about nine times here); twice is 40+.
        ('echo "', "-a docker -b compose\\n", 285, 4, '"', 25)):
    assert spent(before + line * factor * reps + after) < limit * spent(before + line * reps + after), line
'''
    env = {**os.environ, "PYTHONPATH": REPO_ROOT}
    subprocess.run([sys.executable, "-c", code], check=True, timeout=120, cwd=REPO_ROOT, env=env)
