"""Tests for ``_prune_stale_platform_writers`` — a dead or PID-reused platform writer is pruned,
a live foreign writer is flagged (never silently removed), and the current writer / unstamped
legacy entries are left alone.

Review (arkheioncorp, PR #158432): liveness must be decided by ``_pid_exists`` (an explicit probe),
not ``_get_process_start_time`` returning None (which also returns None on psutil / permission /
transient probe errors). A writer whose PID has been reused since the entry was stamped (the live
start-time no longer matches ``writer_start_time``) is also stale and must be pruned.
"""

from unittest.mock import patch


def _entry(state="connected", writer_pid=424242, writer_start_time=111222333):
    return {"state": state, "writer_pid": writer_pid, "writer_start_time": writer_start_time}


def _prune(platforms, current_pid):
    from gateway.status import _prune_stale_platform_writers

    _prune_stale_platform_writers(platforms, current_pid)
    return platforms


def test_dead_writer_is_pruned():
    platforms = {"twitch": _entry()}
    with patch("gateway.status._pid_exists", return_value=False):
        out = _prune(platforms, current_pid=999)
    assert "twitch" not in out


def test_live_foreign_writer_flagged_not_pruned():
    platforms = {"twitch": _entry()}
    with (
        patch("gateway.status._pid_exists", return_value=True),
        patch("gateway.status._get_process_start_time", return_value=111222333),
    ):
        out = _prune(platforms, current_pid=999)
    assert "twitch" in out
    assert out["twitch"]["needs_attention"] is True


def test_pid_reused_writer_is_pruned():
    # writer_pid is alive, but its live start-time no longer matches the stamped fingerprint → stale.
    platforms = {"twitch": _entry(writer_start_time=111222333)}
    with (
        patch("gateway.status._pid_exists", return_value=True),
        patch("gateway.status._get_process_start_time", return_value=999999),
    ):
        out = _prune(platforms, current_pid=999)
    assert "twitch" not in out


def test_current_writer_is_left_alone():
    platforms = {"twitch": _entry(writer_pid=424242)}
    with patch("gateway.status._pid_exists", return_value=True):
        out = _prune(platforms, current_pid=424242)
    assert "twitch" in out
    assert "needs_attention" not in out["twitch"]


def test_unstamped_entry_is_left_alone():
    # A legacy entry without a writer_pid must not be touched (fail safe).
    platforms = {"twitch": {"state": "connected"}}
    out = _prune(platforms, current_pid=999)
    assert out == {"twitch": {"state": "connected"}}
