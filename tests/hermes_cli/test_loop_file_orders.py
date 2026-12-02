"""Tests for ``/loop file <interval> [path]`` — file-backed standing orders."""

from __future__ import annotations

import time

import pytest


# ──────────────────────────────────────────────────────────────────────
# Fixtures
# ──────────────────────────────────────────────────────────────────────


@pytest.fixture
def hermes_home(tmp_path, monkeypatch):
    """Isolated HERMES_HOME so state_meta writes and the default orders path stay out of the real one."""
    from pathlib import Path

    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(home))

    from hermes_cli import goals

    cache = getattr(goals, "_DB_CACHE", None)
    if cache is None:
        from hermes_cli.goals import manager as goals_manager

        cache = goals_manager._DB_CACHE
    cache.clear()
    yield home
    cache.clear()


def _due(mgr):
    """Make the manager's loop due now (the file form arms the first wakeup one interval out)."""
    state = mgr.state
    state.next_due_at = time.time() - 1
    return state


# ──────────────────────────────────────────────────────────────────────
# Argument parsing
# ──────────────────────────────────────────────────────────────────────


class TestParseFileForm:
    def test_interval_only(self):
        from hermes_cli.heartbeat import HEARTBEAT_FILE_MARKER
        from hermes_cli.loops import parse_loop_args

        p = parse_loop_args("file 60m")
        assert p["error"] is None
        assert p["interval_seconds"] == 3600
        assert p["prompt"] == HEARTBEAT_FILE_MARKER  # no path → the default orders file

    def test_explicit_path(self):
        from hermes_cli.loops import parse_loop_args

        p = parse_loop_args("file 30m orders/standing.md")
        assert p["interval_seconds"] == 1800
        assert p["prompt"] == "file:orders/standing.md"

    def test_arms_like_standing_orders(self):
        """First wakeup one interval out, no run cap — unless --times asks for a cap."""
        from hermes_cli.loops import parse_loop_args

        p = parse_loop_args("file 60m")
        assert p["later"] is True and p["forever"] is True
        capped = parse_loop_args("file 60m --times 4")
        assert capped["times"] == 4
        assert capped["later"] is False and capped["forever"] is False

    @pytest.mark.parametrize("text", ["file", "file nonsense", "file 5x watch"])
    def test_unusable_interval_is_a_usage_error(self, text):
        from hermes_cli.loops import parse_loop_args

        assert parse_loop_args(text)["error"] == "file_usage"

    def test_prompt_mode_is_untouched(self):
        from hermes_cli.loops import parse_loop_args

        p = parse_loop_args("5m check the deploy")
        assert p["prompt"] == "check the deploy"
        assert p["later"] is False and p["forever"] is False


# ──────────────────────────────────────────────────────────────────────
# Path resolution
# ──────────────────────────────────────────────────────────────────────


class TestResolvePath:
    def test_marker_without_path_anchors_at_hermes_home(self, hermes_home):
        from hermes_cli.heartbeat import heartbeat_file_path

        assert heartbeat_file_path("file:") == hermes_home / "HEARTBEAT.md"

    def test_relative_path_anchors_at_hermes_home(self, hermes_home):
        from hermes_cli.heartbeat import heartbeat_file_path

        assert heartbeat_file_path("file:notes/orders.md") == hermes_home / "notes" / "orders.md"

    def test_absolute_path_is_taken_as_given(self, tmp_path):
        from hermes_cli.heartbeat import heartbeat_file_path

        assert heartbeat_file_path(f"file:{tmp_path / 'orders.md'}") == tmp_path / "orders.md"

    def test_plain_prompt_has_no_path(self):
        from hermes_cli.heartbeat import heartbeat_file_path

        assert heartbeat_file_path("check the deploy") is None


# ──────────────────────────────────────────────────────────────────────
# Reading orders
# ──────────────────────────────────────────────────────────────────────


class TestReadOrders:
    def test_non_empty_file_is_the_orders(self, tmp_path):
        from hermes_cli.heartbeat import load_orders

        f = tmp_path / "orders.md"
        f.write_text("rotate the changelog\n", encoding="utf-8")
        dormant, orders = load_orders(f"file:{f}")
        assert dormant is False and orders.strip() == "rotate the changelog"

    @pytest.mark.parametrize("body", ["", "   \n\n\t\n"])
    def test_blank_file_is_dormant_not_empty_orders(self, tmp_path, body):
        from hermes_cli.heartbeat import load_orders

        f = tmp_path / "orders.md"
        f.write_text(body, encoding="utf-8")
        assert load_orders(f"file:{f}") == (True, "")

    def test_missing_file_is_never_dormant(self, tmp_path):
        from hermes_cli.heartbeat import load_orders

        dormant, orders = load_orders(f"file:{tmp_path / 'gone.md'}")
        assert dormant is False
        assert "FAILED TO READ" in orders

    def test_oversized_file_fails_loudly(self, tmp_path):
        from hermes_cli.heartbeat import HEARTBEAT_FILE_MAX_BYTES, load_orders

        f = tmp_path / "orders.md"
        f.write_text("x" * (HEARTBEAT_FILE_MAX_BYTES + 1), encoding="utf-8")
        assert "FAILED TO READ" in load_orders(f"file:{f}")[1]

    def test_plain_prompt_passes_through(self):
        from hermes_cli.heartbeat import load_orders

        assert load_orders("check the deploy") == (False, "check the deploy")


# ──────────────────────────────────────────────────────────────────────
# Set-time validation
# ──────────────────────────────────────────────────────────────────────


class TestSetValidation:
    def test_missing_default_file_raises_and_persists_nothing(self, hermes_home):
        from hermes_cli.loops import LoopManager, load_loop

        with pytest.raises(ValueError, match="does not exist"):
            LoopManager(session_id="s-missing").set("file:", interval_seconds=600)
        assert load_loop("s-missing") is None
        assert not (hermes_home / "HEARTBEAT.md").exists(), "the orders file is never auto-created"

    def test_blank_but_existing_file_is_accepted(self, hermes_home):
        from hermes_cli.loops import LoopManager

        (hermes_home / "HEARTBEAT.md").write_text("", encoding="utf-8")
        state = LoopManager(session_id="s-blank").set("file:", interval_seconds=600)
        assert state.prompt == "file:"

    def test_explicit_path_typo_surfaces_at_set_time(self, tmp_path):
        from hermes_cli.loops import LoopManager

        with pytest.raises(ValueError, match="does not exist"):
            LoopManager(session_id="s-typo").set(f"file:{tmp_path / 'nope.md'}", interval_seconds=600)

    def test_failed_set_leaves_a_running_loop_untouched(self, hermes_home):
        from hermes_cli.loops import LoopManager

        mgr = LoopManager(session_id="s-keep")
        mgr.set("check the deploy", interval_seconds=300)
        with pytest.raises(ValueError):
            mgr.set("file:", interval_seconds=600)
        state = mgr.state
        assert state is not None and state.prompt == "check the deploy"


# ──────────────────────────────────────────────────────────────────────
# Fire-time behaviour
# ──────────────────────────────────────────────────────────────────────


class TestFireTime:
    def test_orders_are_read_fresh_every_wakeup(self, hermes_home):
        from hermes_cli.loops import LoopManager

        orders = hermes_home / "HEARTBEAT.md"
        orders.write_text("first set of orders", encoding="utf-8")
        mgr = LoopManager(session_id="f-fresh")
        mgr.set("file:", interval_seconds=600)

        _due(mgr)
        first = mgr.fire_tick()
        assert first is not None and "first set of orders" in first
        mgr.complete_tick("done: first set of orders")

        orders.write_text("revised set of orders", encoding="utf-8")
        _due(mgr)
        second = mgr.fire_tick()
        assert second is not None
        assert "revised set of orders" in second
        assert "first set of orders" not in second

    def test_blank_file_claims_no_tick(self, hermes_home):
        """A blank file is deliberate dormancy: nothing injected, nothing recorded."""
        from hermes_cli.loops import LoopManager

        (hermes_home / "HEARTBEAT.md").write_text("   \n", encoding="utf-8")
        mgr = LoopManager(session_id="f-blank")
        mgr.set("file:", interval_seconds=600)

        state = _due(mgr)
        assert mgr.fire_tick() is None
        assert state.ticks_fired == 0
        assert state.awaiting_response is False

    def test_refilled_file_wakes_the_loop_again(self, hermes_home):
        from hermes_cli.loops import LoopManager

        orders = hermes_home / "HEARTBEAT.md"
        orders.write_text("", encoding="utf-8")
        mgr = LoopManager(session_id="f-refill")
        mgr.set("file:", interval_seconds=600)

        _due(mgr)
        assert mgr.fire_tick() is None

        orders.write_text("new standing orders", encoding="utf-8")
        _due(mgr)
        wakeup = mgr.fire_tick()
        assert wakeup is not None and "new standing orders" in wakeup

    def test_deleted_file_fails_loud_on_the_next_wakeup(self, hermes_home):
        from hermes_cli.loops import LoopManager

        orders = hermes_home / "HEARTBEAT.md"
        orders.write_text("watch the queue", encoding="utf-8")
        mgr = LoopManager(session_id="f-deleted")
        mgr.set("file:", interval_seconds=600)

        orders.unlink()
        state = _due(mgr)
        wakeup = mgr.fire_tick()
        assert wakeup is not None
        assert "FAILED TO READ" in wakeup
        assert "watch the queue" not in wakeup
        assert state.ticks_fired == 1  # a real (failed) wakeup, not a silent skip

    def test_prompt_mode_wakeup_is_unchanged(self, hermes_home):
        from hermes_cli.loops import LoopManager

        mgr = LoopManager(session_id="f-plain")
        mgr.set("poll the build", interval_seconds=300)
        _due(mgr)
        wakeup = mgr.fire_tick()
        assert wakeup is not None
        assert "poll the build" in wakeup
        assert "File loaded:" not in wakeup


# ──────────────────────────────────────────────────────────────────────
# Display
# ──────────────────────────────────────────────────────────────────────


class TestDisplay:
    def test_status_shows_basename_only(self, hermes_home):
        from hermes_cli.loops import LoopManager

        (hermes_home / "HEARTBEAT.md").write_text("orders", encoding="utf-8")
        mgr = LoopManager(session_id="d-status")
        mgr.set("file:", interval_seconds=600)

        line = mgr.status_line()
        assert "File loaded: HEARTBEAT.md" in line
        assert "file:" not in line
        assert str(hermes_home) not in line

    def test_status_says_when_the_file_is_blank(self, hermes_home):
        from hermes_cli.heartbeat import HeartbeatManager

        # The heartbeat surface keeps the same display contract for a saved row.
        (hermes_home / "HEARTBEAT.md").write_text("", encoding="utf-8")
        mgr = HeartbeatManager(session_id="d-blank")
        mgr.set("file:", interval_seconds=600)
        assert "File loaded: HEARTBEAT.md (blank — idle)" in mgr.status_line()

    def test_set_output_reads_as_the_file(self, hermes_home):
        from hermes_cli.loops import LoopManager, dispatch_loop_command

        (hermes_home / "HEARTBEAT.md").write_text("orders", encoding="utf-8")
        result = dispatch_loop_command(LoopManager(session_id="d-set"), "file 60m")
        assert result["created"] is True
        assert "File loaded: HEARTBEAT.md" in result["output"]
        assert "FRESH" in result["output"]
        assert str(hermes_home) not in result["output"]

    def test_usage_error_names_the_form(self, hermes_home):
        from hermes_cli.loops import LoopManager, dispatch_loop_command

        result = dispatch_loop_command(LoopManager(session_id="d-usage"), "file")
        assert result["created"] is False
        assert "/loop file <interval> [path]" in result["output"]
