"""The report body: contract v1, and a ``status`` that holds only the allow-listed fields."""

from __future__ import annotations

import json
from datetime import UTC, datetime

import pytest

from gateway import status as gateway_status
from gateway.disk_status import collect_disk_status
from gateway.lifecycle_ledger import get_lifecycle_sentinel_path
from gateway.memory_status import collect_memory_status
from gateway.shutdown_watchdog import get_loop_heartbeat_path
from gateway.status_report import payload
from gateway.status_report.payload import allowlisted_status, build_report, read_status_source
from hermes_cli.version_info import get_version_info
from tests.gateway.status_report.support import assert_matches_contract, fixture

ERROR_TEXT = "401 from https://api.platform.example/bot<token>/getMe for owner@example.com"
MEMORY_BOOT_ID = "2026-01-01T00:00:00.000000+00:00"
# What a report carries beside the graded fields, and the part of the memory block it keeps.
RESOURCE_FIELDS = ("version", "memory", "disk")
MEMORY_FIELDS = ("pressure", "system_total_mb", "system_available_mb", "last_boot_suspected_oom", "boot_id")


def _full_status_body() -> dict:
    """An ``/api/status``-like body: the graded fields plus everything else that endpoint carries."""
    return {
        "version": "9.9.9", "release_date": "2026-01-01", "config_version": 30,
        "gateway_running": True, "gateway_state": "running",
        "gateway_exit_reason": "Shutdown after signal SIGTERM from pid 4242",
        "gateway_updated_at": "2026-01-01T00:00:00+00:00", "gateway_pid": 4242,
        "gateway_platforms": {
            "telegram": {"state": "connected", "updated_at": "2026-01-01T00:00:00+00:00", "writer_pid": 4242},
            "discord": {"state": "fatal", "error_code": "discord_login_failed", "error_message": ERROR_TEXT,
                        "needs_attention": True, "metrics": {"sent": 12}},
            "work:slack": {"state": "retrying", "error_code": "Socket closed: " + ERROR_TEXT,
                           "retrying_since": "2026-01-01T00:00:00+00:00"},
            "matrix": {"state": "exploded " + ERROR_TEXT},
            "not a platform key": {"state": "connected"},
            "signal": "connected",
        },
        "nous_session_valid": "valid",
        "install_id": "install-0001", "profiles": ["default", "work"], "parked_profiles": ["old"],
        "active_sessions": 3, "active_agents": 1, "auth_required": True, "auth_providers": ["password"],
        "memory": {"pressure": "elevated", "gateway_rss_mb": 310, "system_total_mb": 2048, "system_available_mb": 256,
                   "swap_used_mb": 12, "sampled_at": "2026-01-01T00:00:00+00:00", "last_boot_unclean": True,
                   "last_boot_suspected_oom": True, "last_boot_watchdog_exit": False,
                   "last_boot_memory_starved": False, "last_boot_oom_kill": "cgroup", "boot_id": MEMORY_BOOT_ID},
        "disk": {"pressure": "critical", "total_mb": 10240, "free_mb": 100, "used_percent": 99.0},
        "hermes_home": "/srv/hermes",
        "multiplex_standalone_reason": "profiles default and work share " + ERROR_TEXT,
    }


def test_status_keeps_only_the_allow_listed_fields():
    status = allowlisted_status(_full_status_body())

    assert status == {
        "gateway_running": True,
        "gateway_state": "running",
        "gateway_exit_reason": "signal",
        "gateway_platforms": {
            "telegram": {"state": "connected"},
            "discord": {"state": "fatal", "error_code": "discord_login_failed"},
            "work:slack": {"state": "retrying"},
            "matrix": {"state": "unknown"},
        },
        "nous_session_valid": "valid",
        "version": "9.9.9",
        "memory": {"pressure": "elevated", "system_total_mb": 2048, "system_available_mb": 256,
                   "last_boot_suspected_oom": True, "boot_id": MEMORY_BOOT_ID},
        "disk": {"pressure": "critical"},
    }


@pytest.mark.parametrize(
    "source",
    [
        {},
        {"gateway_running": "yes", "gateway_state": "Running since " + ERROR_TEXT, "gateway_platforms": ERROR_TEXT,
         "gateway_exit_reason": None, "nous_session_valid": ERROR_TEXT, "version": "9.9.9 " + ERROR_TEXT,
         "memory": {"pressure": ERROR_TEXT, "system_total_mb": 2048}, "disk": ERROR_TEXT},
        {"version": 9, "memory": ["ok"], "disk": {"free_mb": 100}},
    ],
)
def test_a_source_with_missing_or_misshapen_fields_gives_the_minimal_status(source):
    assert allowlisted_status(source) == {
        "gateway_running": False, "gateway_state": None, "gateway_exit_reason": None, "gateway_platforms": {}}


def test_a_misshapen_value_inside_the_memory_block_is_blanked_never_passed_on():
    status = allowlisted_status({"memory": {
        "pressure": "ok", "system_total_mb": "2048 " + ERROR_TEXT, "system_available_mb": -1,
        "last_boot_suspected_oom": "yes", "boot_id": ERROR_TEXT}})

    assert status["memory"] == {"pressure": "ok", "system_total_mb": None, "system_available_mb": None,
                                "last_boot_suspected_oom": False, "boot_id": None}


@pytest.mark.parametrize("kind", ["beat", "goodbye"])
def test_the_report_body_matches_the_v1_fixture(kind):
    raw = build_report(kind, seq=3, boot_id="0" * 32, source=_full_status_body())

    body = json.loads(raw)
    assert_matches_contract(body, kind)
    assert body["seq"] == 3 and body["boot_id"] == "0" * 32
    assert ERROR_TEXT not in raw.decode("utf-8") and "install-0001" not in raw.decode("utf-8")


@pytest.mark.parametrize("name", ["beat.json", "beat-minimal.json", "goodbye.json", "beat-stopping.json"])
def test_the_fixtures_are_what_the_sender_would_send(name):
    """A fixture the sender itself would reduce further is not a body it can produce."""
    example = fixture(name)

    assert_matches_contract(example, example["kind"], running=name != "beat-stopping.json")
    assert allowlisted_status(example["status"]) == example["status"]


def test_the_last_report_of_a_stopping_gateway_says_not_running_and_draining():
    """Whatever the runtime record read: a stop writes its state a moment after it begins, so the
    record can still say ``running`` when the last report is built."""
    source = _full_status_body()

    body = json.loads(build_report("beat", seq=4, boot_id="0" * 32, source=source, running=False))

    assert_matches_contract(body, "beat", running=False)
    running = json.loads(build_report("beat", seq=4, boot_id="0" * 32, source=source))
    assert running["status"]["gateway_running"] is True and running["status"]["gateway_state"] == "running"
    assert body == {**running, "status": {**running["status"], "gateway_running": False, "gateway_state": "draining"}}


def test_the_stopping_fixture_is_the_full_beat_saying_not_running():
    full, stopping = fixture("beat.json"), fixture("beat-stopping.json")

    built = build_report("beat", seq=stopping["seq"], boot_id=stopping["boot_id"], source=full["status"], running=False)

    assert json.loads(built) == stopping


def test_the_status_comes_from_this_gateways_runtime_record():
    """The gateway's own ``gateway_state.json`` is the source ``/api/status`` reads too."""
    assert gateway_status.write_runtime_status(
        gateway_state="running", exit_reason=None, active_agents=2, served_profiles=["default", "work"],
        platform="telegram", platform_state="fatal", error_code="telegram_polling_conflict",
        error_message=ERROR_TEXT, wait_timeout=10.0)
    assert gateway_status.write_runtime_status(platform="work:slack", platform_state="connected", wait_timeout=10.0)

    status = allowlisted_status(read_status_source())

    assert {key: value for key, value in status.items() if key not in RESOURCE_FIELDS} == {
        "gateway_running": True,
        "gateway_state": "running",
        "gateway_exit_reason": None,
        "gateway_platforms": {
            "telegram": {"state": "fatal", "error_code": "telegram_polling_conflict"},
            "work:slack": {"state": "connected"},
        },
        "nous_session_valid": "unknown",  # no sign-in in this home
    }


def test_version_memory_and_disk_are_what_api_status_reads_for_this_home():
    """The gateway's own heartbeat and lifecycle files and its home's volume, read as ``/api/status`` reads them."""
    heartbeat, sentinel = get_loop_heartbeat_path(), get_lifecycle_sentinel_path()
    heartbeat.parent.mkdir(parents=True, exist_ok=True)
    heartbeat.write_text(json.dumps({"updated_at": datetime.now(UTC).isoformat(), "mem": {
        "rss_kib": 300 * 1024, "mem_total_kib": 2048 * 1024, "mem_available_kib": 200 * 1024, "swap_used_kib": 0}}),
        encoding="utf-8")
    sentinel.write_text(json.dumps({"started_at": MEMORY_BOOT_ID, "prior_unclean_exit": True,
                                    "prior_suspected_oom": True}), encoding="utf-8")

    status = allowlisted_status(read_status_source())

    assert status["version"] == get_version_info().base_version
    assert status["memory"] == {"pressure": "elevated", "system_total_mb": 2048, "system_available_mb": 200,
                                "last_boot_suspected_oom": True, "boot_id": MEMORY_BOOT_ID}
    assert status["memory"] == {key: collect_memory_status()[key] for key in MEMORY_FIELDS}
    assert status["disk"] == {"pressure": collect_disk_status()["pressure"]} != {"pressure": "unknown"}


def test_a_platform_entry_left_by_an_earlier_gateway_process_is_not_reported(monkeypatch):
    """A restart keeps the old process's entries in the record: a platform removed since must not
    be reported as failing for good."""
    assert gateway_status.write_runtime_status(
        gateway_state="running", platform="telegram", platform_state="connected", wait_timeout=10.0)
    record = gateway_status.read_runtime_status()
    ours = record["platforms"]["telegram"]
    record["platforms"]["discord"] = {**ours, "state": "fatal", "writer_pid": ours["writer_pid"] + 1}
    monkeypatch.setattr(payload, "read_runtime_status", lambda: record)

    assert allowlisted_status(read_status_source())["gateway_platforms"] == {"telegram": {"state": "connected"}}


def test_an_unreadable_sign_in_state_leaves_the_field_out(monkeypatch):
    def unreadable():
        raise OSError("auth store unreadable")

    monkeypatch.setattr(payload, "get_nous_session_validity", unreadable)

    status = allowlisted_status(read_status_source())

    assert "nous_session_valid" not in status and status["gateway_running"] is True


@pytest.mark.parametrize("reader, field", [("get_version_info", "version"), ("collect_memory_status", "memory"),
                                           ("collect_disk_status", "disk")])
def test_an_unreadable_version_memory_or_disk_leaves_only_that_field_out(monkeypatch, reader, field):
    def unreadable(*_args):
        raise OSError("unreadable: " + ERROR_TEXT)

    monkeypatch.setattr(payload, reader, unreadable, raising=False)

    status = allowlisted_status(read_status_source())

    assert field not in status and status["gateway_running"] is True
    assert set(RESOURCE_FIELDS) - {field} <= set(status)
