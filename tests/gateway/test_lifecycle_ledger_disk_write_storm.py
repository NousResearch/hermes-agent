"""Disk-write-storm correlation in the lifecycle ledger (t_a6746309, follow-up to t_7633be88).

Root cause for the Dec-17 ``gateway.previous_unclean_exit``: the dying gateway was in a sustained
disk-write storm per macOS's own spindump/Microstackshots crash report (``Event: disk writes``) —
a stuck/blocked heartbeat thread kept writing for ~29 more minutes after its last heartbeat,
well past when the sentinel is declared unclean. ``_disk_write_storm`` globs
``/Library/Logs/DiagnosticReports`` (and the per-user one) for a ``.diag`` report naming the dead
PID whose end time falls in the heartbeat-loss window, and the unclean-exit evidence builder
carries the match as ``evidence["disk_write_storm"]`` — best-effort, like the sibling OOM-kill
enrichment: a miss or parse failure must never affect the unclean-exit verdict itself.
"""

from __future__ import annotations

import json
from datetime import datetime, UTC
from pathlib import Path

import pytest

from gateway import lifecycle_ledger
from gateway.lifecycle_ledger import (
    _disk_write_storm,
    _parse_diag_disk_write_storm,
    detect_unclean_exit,
    get_lifecycle_sentinel_path,
)
from gateway.shutdown_watchdog import get_loop_heartbeat_path

_DEAD_PID = 53666
# UTC equivalent of the fixture diag's "End time: 2026-12-17 16:43:02.366 +0100" (15:43:02 UTC),
# 74s later — the real Dec-17 gap between the diag's end time and the ledger's last heartbeat.
_LAST_HEARTBEAT_AT = "2026-12-17T15:44:16+00:00"

# Shortened real-world fixture (python3.14_2026-12-17-164305_*.diag, t_7633be88): the header
# fields the parser reads plus enough of the body to look like a genuine report.
_DIAG_DISK_WRITE_STORM = """\
Date/Time:        2026-12-17 05:43:36.824 +0100
End time:         2026-12-17 16:43:02.366 +0100
OS Version:       macOS 26.6.2 (Build 25G83)
Architecture:     arm64e
Report Version:   72
Incident Identifier: 496C159F-2496-41E7-AF31-BE76A93C502B

Command:          python3.14
PID:              {pid}

Event:            disk writes
Action taken:     none
Writes:           8590.86 MB of file backed memory dirtied over 39566 seconds (217.13 KB per second average), exceeding limit of 99.42 KB per second over 86400 seconds
Writes limit:     8589.93 MB
Limit duration:   86400s
Writes caused:    8590.86 MB
Writes duration:  39566s
Duration:         39565.54s
"""


def _write_diag(directory: Path, name: str, *, pid: int = _DEAD_PID, body: str | None = None) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / name
    path.write_text((body if body is not None else _DIAG_DISK_WRITE_STORM).format(pid=pid), encoding="utf-8")
    return path


@pytest.fixture
def diag_dirs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    system_dir, user_dir = tmp_path / "system_diag", tmp_path / "user_diag"
    monkeypatch.setattr(lifecycle_ledger, "_diag_reports_dirs", lambda: (system_dir, user_dir))
    return system_dir, user_dir


# ---------------------------------------------------------------------------
# _parse_diag_disk_write_storm — pure parser
# ---------------------------------------------------------------------------


def test_parse_extracts_writes_duration_and_end_time() -> None:
    found = _parse_diag_disk_write_storm(_DIAG_DISK_WRITE_STORM.format(pid=_DEAD_PID), _DEAD_PID)
    assert found is not None
    assert found["writes_mb"] == 8590.86
    assert found["duration_s"] == 39566.0
    # end_time parses the report's own offset (+0100) rather than assuming UTC.
    assert found["end_time"].utcoffset().total_seconds() == 3600
    assert found["end_time"].astimezone(UTC).isoformat() == "2026-12-17T15:43:02.366000+00:00"


def test_parse_rejects_wrong_pid() -> None:
    assert _parse_diag_disk_write_storm(_DIAG_DISK_WRITE_STORM.format(pid=_DEAD_PID), _DEAD_PID + 1) is None


def test_parse_rejects_non_disk_write_event() -> None:
    body = _DIAG_DISK_WRITE_STORM.replace("Event:            disk writes", "Event:            cpu usage")
    assert _parse_diag_disk_write_storm(body.format(pid=_DEAD_PID), _DEAD_PID) is None


@pytest.mark.parametrize("garbage", ["", "not a diag report at all", "PID: abc\nEvent: disk writes\n"])
def test_parse_never_raises_on_malformed_text(garbage: str) -> None:
    assert _parse_diag_disk_write_storm(garbage, _DEAD_PID) is None


# ---------------------------------------------------------------------------
# _disk_write_storm — glob + window correlation
# ---------------------------------------------------------------------------


@pytest.mark.platforms("macos")
def test_finds_report_ending_after_last_heartbeat(diag_dirs: tuple[Path, Path]) -> None:
    system_dir, _ = diag_dirs
    _write_diag(system_dir, "python3.14_2026-12-17-164305_host.diag")

    storm = _disk_write_storm(_DEAD_PID, _LAST_HEARTBEAT_AT)

    assert storm is not None
    assert storm["writes_mb"] == 8590.86
    assert storm["duration_s"] == 39566.0
    assert storm["report_end_at"].startswith("2026-12-17T16:43:02")


@pytest.mark.platforms("macos")
def test_searches_both_system_and_user_dirs(diag_dirs: tuple[Path, Path]) -> None:
    _, user_dir = diag_dirs
    _write_diag(user_dir, "python3.14_2026-12-17-164305_host.diag")

    assert _disk_write_storm(_DEAD_PID, _LAST_HEARTBEAT_AT) is not None


@pytest.mark.platforms("macos")
def test_ignores_report_for_a_different_pid(diag_dirs: tuple[Path, Path]) -> None:
    system_dir, _ = diag_dirs
    _write_diag(system_dir, "python3.14_2026-12-17-164305_host.diag", pid=_DEAD_PID + 1)

    assert _disk_write_storm(_DEAD_PID, _LAST_HEARTBEAT_AT) is None


@pytest.mark.platforms("macos")
def test_ignores_report_whose_end_time_is_far_outside_the_window(diag_dirs: tuple[Path, Path]) -> None:
    system_dir, _ = diag_dirs
    # Same PID, same event, but a report from days earlier — not this death.
    stale = _DIAG_DISK_WRITE_STORM.replace("2026-12-17 16:43:02.366 +0100", "2026-12-01 09:00:00.000 +0100")
    _write_diag(system_dir, "python3.14_2026-12-01-090000_host.diag", body=stale)

    assert _disk_write_storm(_DEAD_PID, _LAST_HEARTBEAT_AT) is None


@pytest.mark.platforms("macos")
def test_picks_the_largest_write_volume_when_several_reports_match(diag_dirs: tuple[Path, Path]) -> None:
    system_dir, _ = diag_dirs
    _write_diag(system_dir, "python3.14_a.diag")  # 8590.86 MB
    bigger = _DIAG_DISK_WRITE_STORM.replace("8590.86 MB", "34000.00 MB")
    _write_diag(system_dir, "python3.14_b.diag", body=bigger)

    storm = _disk_write_storm(_DEAD_PID, _LAST_HEARTBEAT_AT)

    assert storm is not None
    assert storm["writes_mb"] == 34000.00


@pytest.mark.platforms("macos")
def test_no_matching_report_returns_none(diag_dirs: tuple[Path, Path]) -> None:
    assert _disk_write_storm(_DEAD_PID, _LAST_HEARTBEAT_AT) is None


@pytest.mark.platforms("macos")
def test_missing_diag_directories_do_not_raise(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(lifecycle_ledger, "_diag_reports_dirs", lambda: (tmp_path / "does-not-exist",))
    assert _disk_write_storm(_DEAD_PID, _LAST_HEARTBEAT_AT) is None


@pytest.mark.platforms("not macos")
def test_off_macos_always_returns_none(diag_dirs: tuple[Path, Path]) -> None:
    """Darwin-only enrichment: elsewhere the lookup is a cheap no-op, never a lookup attempt."""
    system_dir, _ = diag_dirs
    _write_diag(system_dir, "python3.14_2026-12-17-164305_host.diag")

    assert _disk_write_storm(_DEAD_PID, _LAST_HEARTBEAT_AT) is None


def test_unparseable_heartbeat_timestamp_returns_none(diag_dirs: tuple[Path, Path]) -> None:
    assert _disk_write_storm(_DEAD_PID, "not-a-timestamp") is None
    assert _disk_write_storm(_DEAD_PID, None) is None


def test_unparseable_pid_returns_none(diag_dirs: tuple[Path, Path]) -> None:
    assert _disk_write_storm("not-a-pid", _LAST_HEARTBEAT_AT) is None
    assert _disk_write_storm(None, _LAST_HEARTBEAT_AT) is None


# ---------------------------------------------------------------------------
# End-to-end: detect_unclean_exit carries the match into the evidence dict
# ---------------------------------------------------------------------------


@pytest.mark.platforms("macos")
def test_detect_unclean_exit_enriches_evidence_with_disk_write_storm(
    tmp_path: Path, diag_dirs: tuple[Path, Path],
) -> None:
    system_dir, _ = diag_dirs
    _write_diag(system_dir, "python3.14_2026-12-17-164305_host.diag")

    sentinel = get_lifecycle_sentinel_path(tmp_path)
    sentinel.parent.mkdir(parents=True, exist_ok=True)
    sentinel.write_text(json.dumps({
        "phase": "running", "pid": _DEAD_PID, "start_time": 1000.0,
        "started_at": "2026-12-16T22:15:54+00:00",
    }), encoding="utf-8")
    get_loop_heartbeat_path(tmp_path).write_text(json.dumps({
        "pid": _DEAD_PID, "updated_at": _LAST_HEARTBEAT_AT, "monotonic": 1.0,
    }), encoding="utf-8")

    evidence = detect_unclean_exit(home=tmp_path)

    assert evidence is not None
    assert evidence["disk_write_storm"] == {
        "writes_mb": 8590.86, "duration_s": 39566.0,
        "report_end_at": evidence["disk_write_storm"]["report_end_at"],
    }
    assert evidence["disk_write_storm"]["report_end_at"].startswith("2026-12-17T16:43:02")


@pytest.mark.platforms("macos")
def test_detect_unclean_exit_omits_disk_write_storm_when_no_report_matches(
    tmp_path: Path, diag_dirs: tuple[Path, Path],
) -> None:
    sentinel = get_lifecycle_sentinel_path(tmp_path)
    sentinel.parent.mkdir(parents=True, exist_ok=True)
    sentinel.write_text(json.dumps({
        "phase": "running", "pid": _DEAD_PID, "start_time": 1000.0,
        "started_at": "2026-12-16T22:15:54+00:00",
    }), encoding="utf-8")
    get_loop_heartbeat_path(tmp_path).write_text(json.dumps({
        "pid": _DEAD_PID, "updated_at": _LAST_HEARTBEAT_AT, "monotonic": 1.0,
    }), encoding="utf-8")

    evidence = detect_unclean_exit(home=tmp_path)

    assert evidence is not None
    assert "disk_write_storm" not in evidence
