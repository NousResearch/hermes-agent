"""`hermes cron edit --thread-replies / --no-thread-replies`: opt-in only for an agent job delivering
to its origin chat with a known owner; a refusal writes nothing, and the state is shown beside
Continuity (real jobs.json in a temp cron dir)."""

import argparse

import pytest

from cron.jobs import create_job, get_job, load_jobs, save_jobs
from hermes_cli.cron import cron_command
from hermes_cli.subcommands.cron import build_cron_parser

ORIGIN = {"platform": "discord", "chat_id": "C1", "user_id": "U1"}


@pytest.fixture()
def edit(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr("cron.jobs.CRON_DIR", tmp_path / "cron")
    monkeypatch.setattr("cron.jobs.JOBS_FILE", tmp_path / "cron" / "jobs.json")
    monkeypatch.setattr("cron.jobs.OUTPUT_DIR", tmp_path / "cron" / "output")
    monkeypatch.setattr("hermes_cli.cron._warn_if_gateway_not_running", lambda: None)
    parser = argparse.ArgumentParser(prog="hermes")
    build_cron_parser(parser.add_subparsers(dest="command"), cmd_cron=cron_command)

    def run(job_id, *flags):
        capsys.readouterr()
        rc = cron_command(parser.parse_args(["cron", "edit", job_id, *flags]))
        return rc, capsys.readouterr().out
    return run


def _job(**fields):
    job = create_job(prompt="Daily brief", schedule="every 1h", origin=dict(ORIGIN))
    jobs = load_jobs()
    for stored in jobs:
        if stored["id"] == job["id"]:
            stored.update(fields)
    save_jobs(jobs)
    return job["id"]


def test_origin_job_toggles_and_shows_state_beside_continuity(edit):
    job_id = _job()
    rc, out = edit(job_id, "--thread-replies", "--continuity")
    assert rc == 0 and get_job(job_id)["thread_replies"] is True
    assert "Continuity: on" in out and "Thread replies: on" in out

    rc, out = edit(job_id, "--no-thread-replies")
    assert rc == 0 and get_job(job_id)["thread_replies"] is False
    assert "Thread replies: off" in out and "Continuity: on" in out


@pytest.mark.parametrize("fields, flags, reason", [
    ({"deliver": "local"}, (), "deliver=origin"),
    ({}, ("--deliver", "telegram"), "deliver=origin"),
    ({"no_agent": True, "script": "x.py"}, (), "agent job"),
    ({"origin": {"platform": "discord", "chat_id": "C1"}}, (), "user_id"),
])
def test_ineligible_job_refuses_and_writes_nothing(edit, fields, flags, reason):
    job_id = _job(**fields)
    before = get_job(job_id)
    rc, out = edit(job_id, "--thread-replies", "--name", "renamed", *flags)
    assert rc == 1 and reason in out
    assert get_job(job_id) == before
