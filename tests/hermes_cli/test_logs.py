"""Tests for hermes_cli.logs — log viewing and filtering."""

from datetime import UTC, datetime, timedelta, timezone

import pytest

from hermes_cli.logs import (
    LOG_FILES,
    _line_matches_component,
    _matches_filters,
    _parse_line_timestamp,
    _parse_since,
    _read_last_n_lines,
    _read_tail,
)

# ---------------------------------------------------------------------------
# Timestamp parsing
# ---------------------------------------------------------------------------

class TestParseSince:
    def test_hours(self):
        cutoff = _parse_since("2h")
        assert cutoff is not None
        assert abs((datetime.now() - cutoff).total_seconds() - 7200) < 2

    def test_invalid_returns_none(self):
        assert _parse_since("abc") is None
        assert _parse_since("") is None
        assert _parse_since("10x") is None

    def test_whitespace_tolerance(self):
        cutoff = _parse_since("  5m  ")
        assert cutoff is not None

class TestParseLineTimestamp:
    def test_standard_format(self):
        ts = _parse_line_timestamp("2026-04-11 10:23:45 INFO gateway.run: msg")
        assert ts == datetime(2026, 4, 11, 10, 23, 45)

    def test_iso_t_separated_update_and_handoff_stamps(self):
        # posix.sh: date +%Y-%m-%dT%H:%M:%S%z; windows.ps1: yyyy-MM-ddTHH:mm:ssK
        assert _parse_line_timestamp("2026-09-29T21:36:18+08:00 update| step done") == datetime(
            2026, 9, 29, 21, 36, 18, tzinfo=timezone(timedelta(hours=8))
        )
        assert _parse_line_timestamp("2026-09-29T21:36:18Z step stalled") == datetime(
            2026, 9, 29, 21, 36, 18, tzinfo=UTC
        )

class TestLineMatchesComponent:

    def test_gateway_nested(self):
        # Migrated platform adapters log under plugins.platforms.* (#41112) and
        # must still resolve to the gateway component. Use the real expanded
        # gateway prefixes (COMPONENT_PREFIXES["gateway"]) the CLI passes, not a
        # bare ("gateway",), since the logger name no longer literally starts
        # with "gateway".
        from hermes_logging import COMPONENT_PREFIXES
        line = "2026-04-11 10:23:45 INFO plugins.platforms.telegram.adapter: msg"
        assert _line_matches_component(line, COMPONENT_PREFIXES["gateway"])

    def test_unparseable_line(self):
        assert not _line_matches_component("random text", ("gateway",))

# ---------------------------------------------------------------------------
# Combined filter
# ---------------------------------------------------------------------------

class TestMatchesFilters:

    def test_level_filter(self):
        assert _matches_filters(
            "2026-01-01 00:00:00 WARNING x: msg", min_level="WARNING")
        assert not _matches_filters(
            "2026-01-01 00:00:00 INFO x: msg", min_level="WARNING")

    def test_combined_filters(self):
        """All filters must pass for a line to match."""
        line = "2026-04-11 10:00:00 WARNING [sess_1] gateway.run: connection lost"
        assert _matches_filters(
            line,
            min_level="WARNING",
            session_filter="sess_1",
            component_prefixes=("gateway",),
        )
        # Fails component filter
        assert not _matches_filters(
            line,
            min_level="WARNING",
            session_filter="sess_1",
            component_prefixes=("tools",),
        )

    def test_since_filter(self):
        # Line with a very old timestamp should be filtered out
        assert not _matches_filters(
            "2020-01-01 00:00:00 INFO x: old msg",
            since=datetime.now() - timedelta(hours=1))
        # Line with a recent timestamp should pass
        recent = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        assert _matches_filters(
            f"{recent} INFO x: recent msg",
            since=datetime.now() - timedelta(hours=1))

# ---------------------------------------------------------------------------
# File reading
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("stamp_format", ["local", "Z", "+08:00", "+0800", "-05:00", "-0500"])
def test_since_filter_uses_the_instant_in_each_log_stamp(tmp_path, monkeypatch, capsys, stamp_format):
    from hermes_cli.logs import tail_log

    now = datetime.now(UTC)

    def stamp(instant):
        if stamp_format == "local":
            return instant.astimezone().strftime("%Y-%m-%d %H:%M:%S,%f")
        if stamp_format == "Z":
            return instant.isoformat().replace("+00:00", "Z")
        hours = 8 if stamp_format.startswith("+") else -5
        local = instant.astimezone(timezone(timedelta(hours=hours)))
        return local.strftime("%Y-%m-%dT%H:%M:%S") + stamp_format

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    log_dir = tmp_path / "logs"
    log_dir.mkdir()
    old_record = f"{stamp(now - timedelta(hours=2))} old record\n  old continuation\n"
    recent_record = f"{stamp(now - timedelta(minutes=30))} recent record\n  recent continuation\n"
    (log_dir / LOG_FILES["handoff"]).write_text(old_record + recent_record)

    tail_log("handoff", since="1h")

    output = capsys.readouterr().out
    assert old_record not in output
    assert "old continuation" not in output
    assert recent_record in output


@pytest.mark.parametrize("aware_cutoff", [False, True])
def test_since_filter_preserves_fractional_seconds(aware_cutoff):
    cutoff = datetime(2026, 10, 18, 12, 0, 0, 500000, tzinfo=UTC)
    if not aware_cutoff:
        cutoff = cutoff.astimezone().replace(tzinfo=None)
    assert not _matches_filters("2026-10-18T12:00:00.499Z old", since=cutoff)
    assert _matches_filters("2026-10-18T12:00:00.500Z boundary", since=cutoff)
    assert _matches_filters("2026-10-18T12:00:00.501Z recent", since=cutoff)


class TestReadTail:
    def test_read_small_file(self, tmp_path):
        log_file = tmp_path / "test.log"
        lines = [f"2026-01-01 00:00:0{i} INFO x: line {i}\n" for i in range(10)]
        log_file.write_text("".join(lines))

        result = _read_last_n_lines(log_file, 5)
        assert len(result) == 5
        assert "line 9" in result[-1]

    def test_unstamped_lines_share_the_verdict_of_the_record_above(self, tmp_path):
        old = (datetime.now() - timedelta(hours=3)).strftime("%Y-%m-%d %H:%M:%S,000")
        new = datetime.now().strftime("%Y-%m-%d %H:%M:%S,000")
        frames = ["Traceback (most recent call last):\n", '  File "x.py", line 1, in f\n']
        log_file = tmp_path / "errors.log"
        log_file.write_text("".join([
            "orphan tail of a record that started before the window\n",
            f"{old} ERROR gateway.run: old failure\n", *frames, "ValueError: old\n",
            f"{new} INFO tools.x: multi-line info\n", "  info continuation\n",
            f"{new} ERROR gateway.run: new failure\n", *frames, "ValueError: new\n",
        ]))
        since = datetime.now() - timedelta(hours=1)
        from hermes_logging import COMPONENT_PREFIXES

        def read(**filters):
            return "".join(_read_tail(log_file, 50, has_filters=True, **filters))

        assert read(since=since) == "".join([
            f"{new} INFO tools.x: multi-line info\n", "  info continuation\n",
            f"{new} ERROR gateway.run: new failure\n", *frames, "ValueError: new\n",
        ])
        new_failure = "".join([f"{new} ERROR gateway.run: new failure\n", *frames, "ValueError: new\n"])
        assert read(since=since, min_level="WARNING") == new_failure
        assert read(since=since, component_prefixes=COMPONENT_PREFIXES["gateway"]) == new_failure
        # No time/level filter: the orphan lines before the first stamp stay visible.
        assert read(session_filter="orphan") == "orphan tail of a record that started before the window\n"

# ---------------------------------------------------------------------------
# LOG_FILES registry
# ---------------------------------------------------------------------------

def _python_log_line(logger_name: str) -> str:
    import logging

    from agent.redact import RedactingFormatter
    from hermes_logging import _LOG_FORMAT

    record = logging.LogRecord(logger_name, logging.WARNING, __file__, 1, "sample", None, None)
    record.session_tag = ""
    return RedactingFormatter(_LOG_FORMAT).format(record)


def _mcp_output_line() -> str:
    import io

    from tools.mcp.transport import _StderrTee

    log = io.StringIO()
    tee = _StderrTee(log)
    tee.sink.write(b"server says hello\n")
    tee.close()
    return log.getvalue()


def _update_log_line() -> str:
    """The update.log run banner hermes_cli.main_dashboard writes on every update."""
    import datetime as dt

    return f"\n=== hermes update started {dt.datetime.now().isoformat(timespec='seconds')} ===\n".lstrip()


def _handoff_log_line() -> str:
    """A desktop-update-handoff.log line from scripts/desktop-update/posix.sh's log()."""
    import subprocess

    line = subprocess.run(
        ["bash", "-c", 'log() { echo "$(date +%Y-%m-%dT%H:%M:%S%z) $1"; }; log "update| → Checking if desktop app needs rebuilding..."'],
        capture_output=True, text=True, check=True,
    ).stdout
    return line.rstrip("\n")


def _log_file_samples() -> dict:
    """One line per LOG_FILES entry, produced by that file's real writer where Python can run it."""
    return {
        "agent": _python_log_line("run_agent"),
        "errors": _python_log_line("run_agent"),
        "gateway": _python_log_line("gateway.run"),
        "gui": _python_log_line("hermes_cli.web_server"),
        # Written by TypeScript; apps/desktop/electron/desktop-log-line.test.ts pins the same shape.
        "desktop": "2026-09-28 13:18:46,062 [hermes] [boot] ready",
        "mcp": _mcp_output_line(),
        # update.log mirrors raw update output; handoff lines carry the shim's ISO-8601 stamp.
        "update": _update_log_line(),
        "handoff": _handoff_log_line(),
    }


def test_every_log_file_writes_a_stamp_hermes_logs_since_can_read():
    samples = _log_file_samples()
    assert set(samples) == set(LOG_FILES), "add a real sample line for each new LOG_FILES entry"
    for name, line in samples.items():
        assert _parse_line_timestamp(line) is not None, (name, line)
    # gateway.error.log (launchd stderr, not in LOG_FILES) uses the shared stamper.
    from hermes_cli.stderr_timestamp import stamp_line
    assert _parse_line_timestamp(stamp_line("raw gateway stderr")) is not None


def test_update_logs_are_read_from_the_root_home_under_a_profile(tmp_path, monkeypatch, capsys):
    # ``hermes update`` mirrors to <root>/logs/update.log and the hand-off scripts write the root
    # too; `hermes logs update` under a sticky profile read the profile's (absent) copy.
    from hermes_cli.logs import list_logs, log_file_path, tail_log

    root = tmp_path / "root"
    profile = root / "profiles" / "coder"
    (root / "logs").mkdir(parents=True)
    (profile / "logs").mkdir(parents=True)
    (root / "logs" / "update.log").write_text("=== hermes update started 2026-10-03T10:00:00 ===\n✓ Update complete!\n")
    (profile / "logs" / "agent.log").write_text("2026-10-03 10:00:00,000 INFO run_agent: hi\n")
    monkeypatch.setenv("HERMES_HOME", str(profile))

    assert log_file_path("update") == root / "logs" / "update.log"
    assert log_file_path("handoff") == root / "logs" / "desktop-update-handoff.log"
    assert log_file_path("agent") == profile / "logs" / "agent.log"
    tail_log("update", num_lines=5)
    assert "✓ Update complete!" in capsys.readouterr().out
    list_logs()
    listing = capsys.readouterr().out
    assert "agent.log" in listing and "update.log (root)" in listing


class TestFollowLogRotation:
    def test_follow_survives_rotation(self, tmp_path, monkeypatch):
        """_follow_log keeps emitting lines written after a rename+recreate
        rotation (the pre-fix follower held the old fd and went silent)."""
        import threading
        import time as _time

        import hermes_cli.logs as logs_mod

        p = tmp_path / "agent.log"
        p.write_text("before\n")

        captured = []
        stop = threading.Event()

        real_sleep = _time.sleep

        def fake_print(line, end=""):
            captured.append(line)

        def fast_sleep(_secs):
            real_sleep(0.02)
            if stop.is_set():
                raise KeyboardInterrupt

        monkeypatch.setattr("builtins.print", fake_print)
        monkeypatch.setattr(logs_mod.time, "sleep", fast_sleep)

        t = threading.Thread(
            target=lambda: _swallow_kbi(logs_mod._follow_log, p), daemon=True
        )
        t.start()
        try:
            real_sleep(0.15)
            # Rotate: rename live file away, create a fresh one at the path.
            p.rename(tmp_path / "agent.log.1")
            with open(p, "w") as f:
                f.write("after-rotation\n")
            deadline = _time.time() + 5.0
            while _time.time() < deadline:
                if any("after-rotation" in ln for ln in captured):
                    break
                real_sleep(0.05)
        finally:
            stop.set()
            t.join(timeout=5.0)

        assert any("after-rotation" in ln for ln in captured), (
            f"follower missed post-rotation lines; captured={captured!r}"
        )


def _swallow_kbi(fn, *args):
    try:
        fn(*args)
    except KeyboardInterrupt:
        pass
