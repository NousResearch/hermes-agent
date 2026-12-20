"""Foreground delivery still asks under yolo, and macOS windows leave the active display.

Placement is pure (Cocoa bottom-left in, AX top-left out). The menu-bar clamp and
title-bar-centre rule are the ones measured on a three-display Mac (#156670).
"""

from __future__ import annotations

import json
import subprocess

import pytest

from tools.computer_use.display_safety import (
    CocoaDisplay, DesktopSurvey, Rect, Screen, avoid_active_display,
    cocoa_display_to_top_left, cocoa_point_to_top_left, foreground_policy,
    is_foreground_delivery, judge_foreground, plan_move, preferred_displays,
    relocation_for,
)
from tools.computer_use import macos_display
from tools.computer_use.macos_display import _parse_survey, survey_desktop


@pytest.fixture(autouse=True)
def _clear_survey_latch():
    macos_display._survey_failed = False
    yield
    macos_display._survey_failed = False


def _main_and_side() -> tuple[Screen, Screen]:
    return Screen("Built-in", Rect(0, 0, 1920, 1080)), Screen("Side", Rect(1920, 0, 1920, 1080))


class TestForegroundPolicy:
    def test_input_and_raise_are_foreground_set_value_is_not(self):
        assert is_foreground_delivery("click", {"delivery_mode": "foreground"})
        assert is_foreground_delivery("type", {"bring_to_front": True})
        assert is_foreground_delivery("focus_app", {"raise_window": True})
        assert not is_foreground_delivery("set_value", {"delivery_mode": "foreground"})
        assert not is_foreground_delivery("focus_app", {"app": "Finder"})
        assert not is_foreground_delivery("click", {})

    def test_ask_resists_bypass_only_when_someone_can_answer(self):
        args = {"delivery_mode": "foreground"}
        assert judge_foreground("click", args, human_present=True, policy="ask").resist_bypass
        absent = judge_foreground("click", args, human_present=False, policy="ask")
        assert json.loads(absent.error)["code"] == "foreground_unattended"
        denied = judge_foreground("click", args, human_present=True, policy="deny")
        assert json.loads(denied.error)["code"] == "foreground_denied"
        allowed = judge_foreground("click", args, human_present=False, policy="allow")
        assert allowed.error is None and allowed.resist_bypass is False

    def test_background_is_unchanged_and_unknown_policy_asks(self):
        verdict = judge_foreground("click", {}, human_present=False, policy="ask")
        assert verdict.error is None and verdict.resist_bypass is False
        assert foreground_policy({"foreground": "sideways"}) == "ask"

    def test_loader_reads_the_three_keys(self, tmp_path, monkeypatch):
        (tmp_path / "config.yaml").write_text(
            "computer_use:\n  foreground: deny\n  avoid_active_display: false\n"
            "  agent_displays:\n    - LG FULL HD (2)\n",
            encoding="utf-8",
        )
        monkeypatch.setenv("HERMES_HOME", str(tmp_path))
        assert foreground_policy() == "deny"
        assert preferred_displays() == ["LG FULL HD (2)"]
        from tools.computer_use.display_safety import avoid_enabled
        assert avoid_enabled() is False


class TestPlacement:
    def test_cocoa_bottom_left_becomes_top_left(self):
        assert cocoa_point_to_top_left(10, 100, 1080) == (10, 980)
        screen = cocoa_display_to_top_left(CocoaDisplay("P", -1080, 0, 1080, 1920), 1080)
        assert screen.frame == Rect(-1080, -840, 1080, 1920)

    def test_title_bar_centre_not_the_origin_names_the_display(self):
        main, side = _main_and_side()
        # Origin sits on the main display; the title-bar centre is on the side one.
        straddling = Rect(1800, 100, 400, 400)
        assert plan_move(straddling, (main, side), (100, 100), []) is None
        on_main = Rect(100, 100, 200, 200)
        assert plan_move(on_main, (main, side), (50, 50), []) == Rect(1920, 40, 200, 200)

    def test_portrait_above_the_menu_bar_is_clamped_and_shrunk(self):
        """A display extending above the main one cannot use y<40 (krj56)."""
        survey = DesktopSurvey(
            displays=(
                CocoaDisplay("Built-in", 0, 0, 1920, 1080),
                CocoaDisplay("LG FULL HD (2)", -1080, 0, 1080, 1920),
            ),
            cursor=(100, 1000),  # Cocoa, near the top of the main display
            window=Rect(100, 80, 800, 1200),
            movable=True,
        )
        placed = relocation_for(survey, ["lg full hd (2)"])
        assert placed == Rect(-1080, 40, 800, 1040)

    def test_single_display_sheet_and_no_room_do_not_move(self):
        main = Screen("Built-in", Rect(0, 0, 1920, 1080))
        window = Rect(10, 10, 100, 100)
        assert plan_move(window, (main,), (10, 10), []) is None
        assert plan_move(Rect(0, 0, 0, 10), (main, Screen("S", Rect(1, 0, 1, 1))), (0, 0), []) is None
        above = Screen("Above", Rect(2000, -800, 800, 800))
        assert plan_move(window, (main, above), (10, 10), []) is None
        sheet = DesktopSurvey(
            displays=(CocoaDisplay("A", 0, 0, 100, 100), CocoaDisplay("B", 100, 0, 100, 100)),
            cursor=(10, 50), window=Rect(10, 10, 20, 20), movable=False,
        )
        assert relocation_for(sheet, []) is None


class TestAvoidCall:
    def _survey(self) -> DesktopSurvey:
        return DesktopSurvey(
            displays=(CocoaDisplay("A", 0, 0, 1000, 800), CocoaDisplay("B", 1000, 0, 1000, 800)),
            cursor=(10, 700), window=Rect(10, 40, 200, 200), movable=True,
        )

    def test_darwin_moves_and_other_platforms_do_not(self):
        moved: list[Rect] = []
        survey = self._survey()
        avoid_active_display(
            app="Finder", pid=1, platform="linux",
            survey=lambda app, pid: survey, move=lambda app, pid, rect: moved.append(rect),
        )
        assert moved == []
        avoid_active_display(
            app="Finder", pid=1, platform="darwin",
            survey=lambda app, pid: survey, move=lambda app, pid, rect: moved.append(rect),
        )
        assert moved and moved[0].y >= 40 and moved[0].x == 1000

    def test_disabled_config_skips_the_survey(self, monkeypatch):
        from tools.computer_use import display_safety
        monkeypatch.setattr(display_safety, "avoid_enabled", lambda cfg=None: False)
        called = {"n": 0}

        def survey(app, pid):
            called["n"] += 1

        avoid_active_display(
            app="Finder", pid=1, platform="darwin", survey=survey, move=lambda *a: None,
        )
        assert called["n"] == 0


class TestOsascriptAdapter:
    def test_parse_rounds_cocoa_floats(self):
        raw = json.dumps({
            "displays": [{"name": "Built-in Retina Display", "x": 0, "y": 0, "w": 1470.5, "h": 956}],
            "cursor": {"x": 31.2, "y": 679.9},
            "window": {"x": 0, "y": 40, "w": 800, "h": 600, "movable": True},
        })
        survey = _parse_survey(raw)
        assert survey.displays[0].w == 1470
        assert survey.cursor[0] == 31
        assert survey.window == Rect(0, 40, 800, 600)

    def test_a_timeout_is_remembered(self, monkeypatch):
        calls = {"n": 0}

        def boom(*args):
            calls["n"] += 1
            raise subprocess.TimeoutExpired(cmd="osascript", timeout=3)

        monkeypatch.setattr(macos_display, "_osascript", boom)
        assert survey_desktop("Finder", 1) is None
        assert survey_desktop("Finder", 1) is None
        assert calls["n"] == 1


def _use_backend(monkeypatch):
    from tests.computer_use_fakes import NoopBackend, reset_backend
    from tools.computer_use import tool as cu
    reset_backend()
    backend = NoopBackend()
    monkeypatch.setattr(cu, "_new_backend", lambda mode: backend)
    return cu, backend


class TestHandler:
    def test_yolo_still_prompts_for_foreground_and_not_for_background(
            self, monkeypatch, grant_computer_use_approvals):
        from approval import gate as approval
        cu, backend = _use_backend(monkeypatch)
        monkeypatch.setattr(approval, "_yolo_active", lambda: True)
        seen: list[str] = []

        def approve(command, description, **kwargs):
            seen.append(command)
            return "once"

        cu.set_approval_callback(approve)
        try:
            background = json.loads(cu.handle_computer_use({"action": "click", "element": 1}))
            assert "error" not in background and seen == []
            foreground = json.loads(cu.handle_computer_use(
                {"action": "click", "element": 1, "delivery_mode": "foreground"}))
        finally:
            cu.set_approval_callback(None)
        assert "error" not in foreground and len(seen) == 1 and "FOREGROUND" in seen[0]
        assert [name for name, _kw in backend.calls].count("click") == 2

    def test_approvals_off_still_prompts(self, monkeypatch, grant_computer_use_approvals):
        from approval import context as approval_context
        cu, _backend = _use_backend(monkeypatch)
        monkeypatch.setattr(approval_context, "_get_approval_mode", lambda: "off")
        seen: list[str] = []
        cu.set_approval_callback(lambda command, description, **kwargs: seen.append(command) or "once")
        try:
            cu.handle_computer_use({"action": "click", "element": 1, "delivery_mode": "foreground"})
        finally:
            cu.set_approval_callback(None)
        assert len(seen) == 1

    def test_deny_never_starts_the_backend(self, tmp_path, monkeypatch, grant_computer_use_approvals):
        (tmp_path / "config.yaml").write_text("computer_use:\n  foreground: deny\n", encoding="utf-8")
        monkeypatch.setenv("HERMES_HOME", str(tmp_path))
        from tools.computer_use import tool as cu

        def started(mode):
            raise AssertionError("backend started")

        monkeypatch.setattr(cu, "_new_backend", started)
        out = json.loads(cu.handle_computer_use(
            {"action": "click", "element": 1, "delivery_mode": "foreground"}))
        assert out["code"] == "foreground_denied"

    def test_cron_ask_refuses_foreground(self, monkeypatch, grant_computer_use_approvals):
        monkeypatch.setenv("HERMES_CRON_SESSION", "1")
        from tools.computer_use import tool as cu

        def started(mode):
            raise AssertionError("backend started")

        monkeypatch.setattr(cu, "_new_backend", started)
        out = json.loads(cu.handle_computer_use(
            {"action": "focus_app", "app": "Finder", "raise_window": True}))
        assert out["code"] == "foreground_unattended"

    def test_session_grant_covers_the_next_foreground_call_under_yolo(
            self, monkeypatch, grant_computer_use_approvals):
        from approval import gate as approval
        from approval.context import reset_current_session_key, set_current_session_key
        cu, _backend = _use_backend(monkeypatch)
        monkeypatch.setattr(approval, "_yolo_active", lambda: True)
        set_current_session_key("display-safety")
        seen: list[str] = []
        cu.set_approval_callback(lambda command, description, **kwargs: seen.append("ask") or "session")
        try:
            cu.handle_computer_use({"action": "key", "keys": "return", "delivery_mode": "foreground"})
            cu.handle_computer_use({"action": "key", "keys": "return", "delivery_mode": "foreground"})
        finally:
            cu.set_approval_callback(None)
            approval.clear_session("display-safety")
            reset_current_session_key(set_current_session_key(""))
        assert seen == ["ask"]

    def test_raise_window_asks_once_and_labels_foreground(
            self, monkeypatch, grant_computer_use_approvals):
        from approval import gate as approval
        cu, _backend = _use_backend(monkeypatch)
        cards: list[tuple[str, str]] = []
        real = approval._run_approval_gate

        def spy(**kwargs):
            cards.append((kwargs["pattern_key"], kwargs["display_target"]))
            return real(**kwargs)

        monkeypatch.setattr(approval, "_run_approval_gate", spy)
        cu.handle_computer_use({"action": "focus_app", "app": "Finder", "raise_window": True})
        assert cards == [(
            "cua:focus_app:foreground",
            "computer_use: focus 'Finder' (raise) "
            "[FOREGROUND — briefly raises the window / changes focus]",
        )]

    def test_move_runs_after_approval(self, monkeypatch, grant_computer_use_approvals):
        from approval import gate as approval
        cu, _backend = _use_backend(monkeypatch)
        monkeypatch.setattr(approval, "_yolo_active", lambda: True)
        order: list[str] = []
        cu.set_approval_callback(lambda command, description, **kwargs: order.append("approve") or "once")
        monkeypatch.setattr(cu, "_avoid_active_display", lambda *args, **kwargs: order.append("move"))
        try:
            cu.handle_computer_use({"action": "click", "element": 3, "delivery_mode": "foreground"})
        finally:
            cu.set_approval_callback(None)
        assert order == ["approve", "move"]
