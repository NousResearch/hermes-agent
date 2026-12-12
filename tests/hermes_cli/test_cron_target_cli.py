"""CLI script target selection reaches the cron API."""

import argparse

import pytest

from hermes_cli import cron as cron_cli
from hermes_cli.subcommands.cron import build_cron_parser


def parser():
    root = argparse.ArgumentParser()
    build_cron_parser(root.add_subparsers(), cmd_cron=lambda args: None)
    return root


def test_create_help_states_backend_default(capsys):
    with pytest.raises(SystemExit) as exc:
        parser().parse_args(["cron", "create", "--help"])
    assert exc.value.code == 0
    assert "New script jobs default to backend." in " ".join(capsys.readouterr().out.split())


def test_create_without_target_persists_backend(tmp_path, monkeypatch):
    from cron.jobs import list_jobs

    monkeypatch.setenv("TERMINAL_ENV", "local")
    script = tmp_path / "task.py"
    script.write_text("print('scheduled')\n")
    args = parser().parse_args([
        "cron", "create", "1h", "--name", "backend default", "--no-agent", "--script", str(script),
    ])
    assert cron_cli.cron_create(args) == 0
    job = next(job for job in list_jobs() if job["name"] == "backend default")
    assert job["target"] == "backend"


@pytest.mark.parametrize("target", ["scheduler", "backend"])
def test_create_forwards_target(monkeypatch, target):
    args = parser().parse_args(["cron", "create", "1h", "--script", "/tmp/job.py", "--target", target])
    calls = []
    monkeypatch.setattr(cron_cli, "_cron_api", lambda **kwargs: calls.append(kwargs) or {"success": False})
    assert cron_cli.cron_create(args) == 1
    assert calls[0]["target"] == target


@pytest.mark.parametrize("target", ["scheduler", "backend"])
def test_edit_forwards_target(monkeypatch, target):
    import cron.jobs

    args = parser().parse_args(["cron", "edit", "job-id", "--target", target])
    monkeypatch.setattr(cron.jobs, "resolve_job_ref", lambda job_id: {"id": job_id})
    calls = []
    monkeypatch.setattr(cron_cli, "_cron_api", lambda **kwargs: calls.append(kwargs) or {"success": False})
    assert cron_cli.cron_edit(args) == 1
    assert calls[0]["target"] == target


@pytest.mark.parametrize("command,argument", [("create", "1h"), ("edit", "job-id")])
def test_target_omission_and_invalid_choice(command, argument):
    assert parser().parse_args(["cron", command, argument]).target is None
    with pytest.raises(SystemExit):
        parser().parse_args(["cron", command, argument, "--target", "elsewhere"])
