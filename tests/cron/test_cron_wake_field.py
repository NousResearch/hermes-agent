"""Per-job ``wake``: strict storage normaliser, tool and CLI lanes, and no wake for a silent run.

The turn itself (admission, limit, restart) is ``tests/gateway/test_cron_wake_turn.py``.
"""
from __future__ import annotations

import argparse
import json
from unittest.mock import patch

import pytest

from cron.jobs import get_job
from cron.jobs_tristate import normalize_wake
from tools.cronjob_tools import cronjob


@pytest.fixture(autouse=True)
def _cron_dir(tmp_path, monkeypatch):
    monkeypatch.setattr("cron.jobs.CRON_DIR", tmp_path / "cron")
    monkeypatch.setattr("cron.jobs.JOBS_FILE", tmp_path / "cron" / "jobs.json")
    monkeypatch.setattr("cron.jobs.OUTPUT_DIR", tmp_path / "cron" / "output")


def _create(**kw) -> str:
    created = json.loads(cronjob(action="create", prompt="Watch backups", schedule="every 1h",
                                 deliver="local:chat1", **kw))
    assert created["success"] is True, created
    return created["job_id"]


def test_new_job_does_not_wake_by_default():
    assert get_job(_create()).get("wake") is None


def test_tool_turn_then_off_clears_it():
    job_id = _create(wake="turn")
    assert get_job(job_id)["wake"] == "turn"
    json.loads(cronjob(action="update", job_id=job_id, name="renamed"))
    assert get_job(job_id)["wake"] == "turn", "an omitted wake leaves it unchanged"
    updated = json.loads(cronjob(action="update", job_id=job_id, wake="off"))
    assert updated["success"] is True, updated
    assert get_job(job_id).get("wake") is None


@pytest.mark.parametrize("value", ["on", "note+turn", True, 1, "TURN"])
def test_normaliser_rejects_anything_but_off_or_turn(value):
    with pytest.raises(ValueError):
        normalize_wake(value)


def test_tool_refuses_an_unknown_wake_without_storing_it():
    result = json.loads(cronjob(action="create", prompt="x", schedule="every 1h", wake="always"))
    assert result["success"] is False


def test_cli_create_and_edit_take_wake():
    from hermes_cli.subcommands.cron import build_cron_parser
    parser = argparse.ArgumentParser()
    build_cron_parser(parser.add_subparsers(dest="command"), cmd_cron=lambda a: None)
    assert parser.parse_args(["cron", "create", "every 1h", "x", "--wake", "turn"]).wake == "turn"
    assert parser.parse_args(["cron", "edit", "abc123", "--wake", "off"]).wake == "off"
    assert parser.parse_args(["cron", "edit", "abc123"]).wake is None
    with pytest.raises(SystemExit):
        parser.parse_args(["cron", "create", "every 1h", "x", "--wake", "always"])


@pytest.mark.parametrize("response, delivered", [("[SILENT]", False), ("", False), ("Backup is 3 days old", True)])
def test_silent_or_empty_run_never_reaches_the_local_chat(response, delivered):
    """A wake job's silent or empty run delivers nothing, so nothing can start a turn (the delivered
    case's turn is ``test_scheduler_delivery_to_a_local_target_wakes_only_a_wake_job_result``)."""
    job = {"id": "wake-job", "name": "watchdog", "deliver": "local:chat1", "wake": "turn"}
    with patch("cron.scheduler.get_due_jobs", return_value=[job]), \
         patch("cron.scheduler.claim_job_for_fire", return_value=True), \
         patch("cron.scheduler.run_job", return_value=(True, "# output", response, None)), \
         patch("cron.scheduler.save_job_output", return_value="/tmp/out.md"), \
         patch("cron.delivery_queue.enqueue", return_value={"status": "queued"}) as deliver, \
         patch("cron.scheduler.mark_job_run"):
        from cron.scheduler import tick
        tick(verbose=False)
    assert deliver.called is delivered
