"""``deliver`` must always be stored/read as the ``platform:chat_id[:thread_id]`` string.

A routing dict (``{"platform", "chat_id", "thread_id"}``) written by an older desktop origin
picker, an MCP client or a hand-edited ``jobs.json`` is not a deliver value any reader understands:
``str(dict)`` yields an undeliverable Python repr, and the gateway's ``cron.manage`` wire contract
types ``CronJobRow.deliver`` as a plain string, so ONE such record made every cron.manage payload
fail validation (the 20-second error loop in the wild). These tests pin the coercion at every entry
point: create, update, store load, reader normalization, the tool param layer, and the wire model.
"""

import json

from typing import Any

import pytest

from cron import jobs as cron_jobs
from cron.jobs import create_job, get_job, list_jobs, load_jobs, save_jobs, update_job
from cron.job_args import _format_job, _normalize_deliver_param

ROUTING_DICT = {
    "platform": "discord",
    "chat_id": "1554121942066270250",
    "thread_id": "1554121942066270250",
}
CANONICAL = "discord:1554121942066270250:1554121942066270250"


@pytest.fixture()
def tmp_cron_dir(tmp_path, monkeypatch):
    """Redirect cron storage to a temp directory."""
    monkeypatch.setattr("cron.jobs.CRON_DIR", tmp_path / "cron")
    monkeypatch.setattr("cron.jobs.JOBS_FILE", tmp_path / "cron" / "jobs.json")
    monkeypatch.setattr("cron.jobs.OUTPUT_DIR", tmp_path / "cron" / "output")
    return tmp_path


def _write_raw_store(jobs):
    jobs_file = cron_jobs.JOBS_FILE
    jobs_file.parent.mkdir(parents=True, exist_ok=True)
    jobs_file.write_text(json.dumps({"jobs": jobs, "updated_at": "2026-11-22T00:00:00-05:00"}))
    return jobs_file


def _raw_record(deliver):
    return {
        "id": "bf09c0530f8c",
        "name": "plotdeck-opus-resume-1630",
        "prompt": "resume the plotdeck run",
        "schedule": {"kind": "once", "at": "2026-09-28T16:35:00-04:00", "display": "once"},
        "schedule_display": "2026-09-28 16:35 ET (one-shot)",
        "repeat": {"times": 1, "completed": 0},
        "enabled": False,
        "state": "paused",
        "next_run_at": None,
        "last_run_at": None,
        "deliver": deliver,
        "origin": None,
    }


def test_create_job_stores_string_for_a_routing_dict(tmp_cron_dir):
    bad_deliver: Any = dict(ROUTING_DICT)
    job = create_job(prompt="hello", schedule="every 5m", deliver=bad_deliver)

    assert job["deliver"] == CANONICAL
    # ... and what reached disk is the string, not the dict.
    on_disk = json.loads(cron_jobs.JOBS_FILE.read_text())["jobs"]
    assert on_disk[0]["deliver"] == CANONICAL


def test_update_job_coerces_a_routing_dict(tmp_cron_dir):
    job = create_job(prompt="hello", schedule="every 5m", deliver="local")

    bad_deliver: Any = dict(ROUTING_DICT)
    updated = update_job(job["id"], {"deliver": bad_deliver})

    assert updated is not None and updated["deliver"] == CANONICAL
    on_disk = json.loads(cron_jobs.JOBS_FILE.read_text())["jobs"]
    assert on_disk[0]["deliver"] == CANONICAL


def test_load_jobs_repairs_an_object_shaped_record_and_persists_it(tmp_cron_dir):
    """The exact live shape: an object-shaped deliver already sitting in jobs.json."""
    _write_raw_store([_raw_record(dict(ROUTING_DICT))])

    jobs = load_jobs()

    assert jobs[0]["deliver"] == CANONICAL
    # The repair is written back, so the bad shape cannot return on the next read.
    on_disk = json.loads(cron_jobs.JOBS_FILE.read_text())["jobs"]
    assert on_disk[0]["deliver"] == CANONICAL


def test_readers_never_expose_a_routing_dict(tmp_cron_dir):
    _write_raw_store([_raw_record(dict(ROUTING_DICT))])

    stored = get_job("bf09c0530f8c")
    assert stored is not None and stored["deliver"] == CANONICAL
    assert list_jobs(include_disabled=True)[0]["deliver"] == CANONICAL


def test_tool_param_layer_coerces_a_routing_dict():
    """``cronjob``/web-router param normalization: the old ``str(dict)`` path stored a repr."""
    bad_deliver: Any = dict(ROUTING_DICT)
    assert _normalize_deliver_param(bad_deliver) == CANONICAL
    assert _normalize_deliver_param(["telegram:-1001234567890:17585"]) == "telegram:-1001234567890:17585"
    assert _normalize_deliver_param(None) is None


def test_cron_manage_wire_row_accepts_the_listed_payload(tmp_cron_dir):
    """The contract that was failing: every listed row must validate as ``CronJobRow``."""
    from tui_gateway.contracts.tools_commands import CronJobRow

    _write_raw_store([_raw_record(dict(ROUTING_DICT))])
    rows = [_format_job(job) for job in list_jobs(include_disabled=True)]

    validated = CronJobRow(**rows[0])
    assert validated.deliver == CANONICAL
    # A dict would break the payload for every job in the listing, which is why it must never
    # reach _format_job.
    with pytest.raises(Exception):
        CronJobRow(**{**rows[0], "deliver": dict(ROUTING_DICT)})


def test_string_deliver_values_pass_through_unchanged(tmp_cron_dir):
    """No reformatting of healthy jobs (the store is not to be swept)."""
    job = create_job(prompt="hello", schedule="every 5m", deliver="discord:1509549613407928500")

    assert job["deliver"] == "discord:1509549613407928500"
    reloaded = get_job(job["id"])
    assert reloaded is not None and reloaded["deliver"] == "discord:1509549613407928500"


def test_save_jobs_round_trip_keeps_other_fields_intact(tmp_cron_dir):
    """Guard against the coercion touching anything but deliver."""
    record = _raw_record(dict(ROUTING_DICT))
    save_jobs([record])

    stored = json.loads(cron_jobs.JOBS_FILE.read_text())["jobs"][0]
    assert stored["schedule"] == record["schedule"]
    assert stored["enabled"] is False
    assert stored["name"] == record["name"]
