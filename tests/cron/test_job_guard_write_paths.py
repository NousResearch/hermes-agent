"""Creating and editing a cron job both judge everything it runs, monitor script included."""

import time

import pytest

from cron.jobs import create_job, get_job, update_job
from cron.lifecycle_guard import GatewayLifecycleBlocked, check_gateway_lifecycle

RESTART = "hermes gateway restart\n"


@pytest.fixture
def scripts(tmp_path, monkeypatch, cron_owner):
    home = tmp_path / ".hermes"
    (home / "scripts").mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(home))
    (home / "scripts" / "ok.sh").write_text("echo ok\n", encoding="utf-8")
    (home / "scripts" / "bounce.sh").write_text(RESTART, encoding="utf-8")
    return home / "scripts"


def test_create_refuses_a_monitor_script(scripts):
    with pytest.raises(GatewayLifecycleBlocked):
        create_job(prompt="p", schedule="every 5m", monitor_script="bounce.sh")
    assert create_job(prompt="p", schedule="every 5m", monitor_script="ok.sh")["monitor_script"] == "ok.sh"


@pytest.mark.parametrize("updates", [
    {"prompt": "run `hermes gateway restart`"}, {"script": "bounce.sh"}, {"monitor_script": "bounce.sh"},
])
def test_update_refuses_what_create_refuses(scripts, updates):
    job = create_job(prompt="p", schedule="every 5m")
    with pytest.raises(GatewayLifecycleBlocked):
        update_job(job["id"], updates)
    stored = get_job(job["id"])
    assert (stored["prompt"], stored.get("script"), stored.get("monitor_script")) == ("p", None, None)


def test_an_unrelated_edit_does_not_judge_the_stored_script_again(scripts):
    job = create_job(prompt="p", schedule="every 5m", script="ok.sh")
    (scripts / "ok.sh").write_text(RESTART, encoding="utf-8")
    assert update_job(job["id"], {"name": "renamed"})["name"] == "renamed"
    with pytest.raises(GatewayLifecycleBlocked):  # an edit of what it runs is judged as a whole
        update_job(job["id"], {"prompt": "other"})
    assert update_job(job["id"], {"script": ""})["prompt"] == "p"


def test_an_edit_that_resends_unchanged_values_does_not_judge_them_again(scripts):
    """Desktop, the dashboard and ``cron edit`` send fields the user did not change, trimmed."""
    job = create_job(prompt="p", schedule="every 5m", script="ok.sh", monitor_script="ok.sh")
    update_job(job["id"], {"prompt": "report\n"})
    assert get_job(job["id"])["prompt"] == "report\n"
    (scripts / "ok.sh").write_text(RESTART, encoding="utf-8")
    same = {"prompt": "report", "script": "ok.sh", "monitor_script": "ok.sh"}
    assert update_job(job["id"], {**same, "name": "renamed"})["name"] == "renamed"
    assert update_job(job["id"], {**same, "schedule": "every 10m"})["schedule"]["minutes"] == 10
    assert update_job(job["id"], {**same, "enabled": False})["enabled"] is False
    for change in ({"prompt": "other"}, {"script": ""}, {"monitor_script": ""}):
        with pytest.raises(GatewayLifecycleBlocked):
            update_job(job["id"], {**same, **change})


GREP = 'grep "systemctl --user restart hermes-gateway" steps.txt '


@pytest.mark.parametrize("command", [
    *(GREP + pipe for pipe in (
        "| sh", "| /bin/sh", "| ./sh", "| /usr/bin/env sh", "| timeout 5 bash", "| sudo -u root /bin/bash -s",
        "| busybox sh", "| nohup sh", "|& env A=1 nice -n 5 zsh",
        "| (/bin/sh)", "| { /bin/sh; }", "|(timeout 5 bash)", "|& (/bin/sh)", "| ! /bin/sh",
        "| { echo hi; /bin/sh; }", "| (true && /bin/sh)", "| (cd /tmp; (true; /bin/sh))",
        "| { (true); /bin/sh; }", "| 2>/dev/null /bin/sh", "| 2> /dev/null /bin/sh", "| 1>&2 /bin/sh",
        "| &>/dev/null /bin/sh", "| env A=1 2>/dev/null /bin/sh", "'>' | /bin/sh",
        "| /bin/sh>/tmp/log", "| /bin/sh</dev/stdin", "| timeout 5 bash>out", "| env sh>>log", "| (/bin/sh>x)",
        "| /bin/sh>&2", "| /bin/sh 2>&1", "| /bin/sh&>x", "| 2>|x /bin/sh", "| head >|x | /bin/sh",
        "| timeout 5 >x bash", "| timeout 5&>x bash", "|&>&2 /bin/sh", "| (true &&>&2 /bin/sh)", "| <&0 /bin/sh", "| <<- E /bin/sh",
        "| env FOO=\"a>\" /bin/sh", "| FOO='a>' /bin/sh", "| env FOO=a\\> /bin/sh",
        "| sudo -p \"pw>\" /bin/sh", "| timeout -s \"TERM>\" 5 /bin/sh", "'\\' | /bin/sh", "\"\\\"\" | /bin/sh \"x\"",
        "| (tee >(cat); /bin/sh)")),
    f"({GREP})|/bin/sh",
    "psql -c \"COPY t TO PROGRAM 'systemctl --user restart hermes-gateway'\"",
    "psql -c \"copy t from program 'systemctl --user restart hermes-gateway'\"",
    "psql -c \"COPY t TO /* export */ PROGRAM 'systemctl --user restart hermes-gateway'\"",
    "psql -c \"COPY t TO/* a /* b */ c */PROGRAM 'systemctl --user restart hermes-gateway'\"",
    "psql -c \"COPY t TO -- x\nPROGRAM 'systemctl --user restart hermes-gateway'\"",
    *(f"psql -c \"{sql} PROGRAM 'systemctl --user restart hermes-gateway'\"" for sql in (
        "select 1 where a like 'x'; COPY t TO", "COPY (select 1 where a like 'it''s') TO", "COPY t /* like ' */ TO",
        "COPY (select 1 as \\\"like '\\\") TO", "select E'\\\\' like '; COPY t TO", "select 1 where a like '$Q; COPY t TO")),
    "psql -c \"DO 'begin copy t to program ''systemctl --user restart hermes-gateway''; end'\"",
    "psql -c \"update cron.job set command = 'copy t to program ''systemctl --user restart hermes-gateway'''\"",
])
def test_data_that_reaches_a_shell_is_judged(command):
    with pytest.raises(GatewayLifecycleBlocked):
        check_gateway_lifecycle(command)


@pytest.mark.parametrize("command", [
    GREP, GREP + "| head", GREP + "| tee /tmp/steps.sh", GREP + "| grep -v bash", GREP + "| timeout 5 wc -l",
    GREP + "| timeout 5 grep -v bash", GREP + "| env LC_ALL=C grep -v bash", GREP + "| sudo tee /tmp/bash.log",
    GREP + "|| /bin/sh other.sh", GREP + "-e 'from program'",
    GREP + "| (grep -v bash)", GREP + "| (head); /bin/sh other.sh", GREP + "| { head; } && /bin/sh other.sh",
    GREP + "|| (/bin/sh other.sh)", GREP + "2>&1 | head", GREP + "| tee $(/bin/sh name.sh)", GREP + "$(ls | head -1) ./sh",
    f"({GREP}| head); /bin/sh other.sh", GREP + "| head 2>&1; /bin/sh other.sh",
    GREP + "| grep -F '|' sh", GREP + '| grep -F "|" sh', GREP + "| (grep -F \\; sh)", GREP + "| (grep -F ';' sh)",
    GREP + "| (grep -F ')' sh)", GREP + "| sudo -p '>' grep -F sh", GREP + "| head >| /tmp/sh", GREP + "| head >|/tmp/sh",
    GREP + '| grep -F "\\"" "|" ./sh', GREP + "| /bin/sh2>&1",
    "psql -c \"select 'systemctl restart hermes-gateway' as program\"",
    "psql -c \"select * from log where program = 'x' and msg like '%systemctl restart hermes-gateway%'\"",
    "psql -c \"select 1 from /* c */ logs where program_name = 'x' or program = 'systemctl restart hermes-gateway'\"",
    "psql -c \"select 1 /* program */ from log -- systemctl restart hermes-gateway\"",
    *(f"psql -c \"select * from log where {match} and msg like '%systemctl restart hermes-gateway%'\"" for match in (
        "msg LIKE '%from program%'", "msg like '%to /* note */ program%'", "msg ilike 'it''s from program'",
        "msg ~* 'to program'", "msg ~ 'to program'")),
])
def test_data_that_stays_data_is_allowed(command):
    check_gateway_lifecycle(command)


@pytest.mark.parametrize("tail", ["| env ", "env ", "| ", "/", "| a/", "| env a/", "|(", "{ ", "2> ", "; ("])
def test_a_long_pipeline_is_judged_quickly(tail):
    started = time.monotonic()
    line = GREP + "| env " + tail * (50_000 // len(tail))
    try:
        check_gateway_lifecycle(line)
    except GatewayLifecycleBlocked:
        pass
    assert time.monotonic() - started < 15
