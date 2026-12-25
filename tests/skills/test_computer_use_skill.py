"""Check the computer-use workflow and the individual-controls reference it links."""

import base64
import json
import runpy
from pathlib import Path
from unittest.mock import Mock

import pytest

SKILL = (
    Path(__file__).resolve().parents[2]
    / "skills/autonomous-ai-agents/computer-use/SKILL.md"
)


def test_computer_use_routes_and_reference():
    body = SKILL.read_text(encoding="utf-8")
    example = json.loads(body.split("```json", 1)[1].split("```", 1)[0])
    assert example["action"] == "run_steps"
    assert 1 <= len(example["steps"]) <= 16
    assert "`references/individual.md`" in body
    assert (SKILL.parent / "references/individual.md").is_file()


@pytest.fixture
def locked_window():
    return runpy.run_path(str(SKILL.parent / "scripts/locked_window.py"))


def test_locked_display_renews_before_expiry_and_stops_on_unlock():
    monitor = runpy.run_path(str(SKILL.parent / "scripts/capture_window.py"))
    elapsed = 0
    children = []

    def sleep(seconds):
        nonlocal elapsed
        elapsed += seconds

    def start(args):
        assert args[:3] == ["/usr/bin/caffeinate", "-d", "-t"]
        assert "-u" not in args and "-w" in args
        if children:
            previous, expiry = children[-1]
            assert elapsed < expiry
            previous.terminate.assert_not_called()
        child = Mock()
        child.poll.return_value = None
        children.append((child, elapsed + int(args[3])))
        return child

    monitor["run"](
        check=lambda: "session" if elapsed < 3700 else None,
        sleep=sleep,
        clock=lambda: elapsed,
        start=start,
    )
    assert 3700 <= elapsed < 3710
    assert len(children) > 2
    for child, _ in children:
        child.terminate.assert_called_once()


def test_no_display_hold_when_ineligible():
    monitor = runpy.run_path(str(SKILL.parent / "scripts/capture_window.py"))
    start = Mock()
    monitor["run"](check=lambda: None, start=start)
    start.assert_not_called()


def test_locked_session_must_belong_to_remote_user(locked_window):
    session = {
        "kCGSSessionOnConsoleKey": True,
        "kCGSSessionUserIDKey": 501,
        "CGSSessionScreenIsLocked": True,
        "CGSSessionUniqueSessionUUID": "session",
    }
    state = {"IOConsoleLocked": True, "IOConsoleUsers": [session]}
    session_id = locked_window["session_id"]
    assert session_id(state, 501) == "session"
    with pytest.raises(ValueError, match="lock_not_confirmed"):
        session_id(state, 502)
    with pytest.raises(ValueError, match="lock_not_confirmed"):
        session_id(dict(state, IOConsoleLocked=False), 501)
    del session["CGSSessionScreenIsLocked"]
    with pytest.raises(ValueError, match="lock_not_confirmed"):
        session_id(state, 501)


@pytest.mark.parametrize("power", [0, 1, 2, 3, None])
def test_sleeping_display_is_not_capture_ready(locked_window, power):
    assert not locked_window["display_ready"](
        {"IOPowerManagement": {"CurrentPowerState": power}}
    )


def test_failed_preflight_never_calls_driver(locked_window):
    guard = locked_window["safe_locked_session"]
    call = Mock()
    from unittest.mock import patch

    with patch.dict(
        guard.__globals__,
        locked_session=Mock(return_value="session"),
        capture_preflight=Mock(side_effect=ValueError("display_asleep_no_wake")),
    ):
        with pytest.raises(ValueError, match="display_asleep_no_wake"):
            locked_window["capture"]("Example", call, guard)
    call.assert_not_called()


def test_locked_capture_only_requests_one_window(locked_window):
    window = dict(
        app_name="Example",
        pid=42,
        window_id=71,
        layer=0,
        is_on_screen=True,
        on_current_space=True,
        bounds={"x": 4},
    )
    listing = {"structuredContent": {"windows": [window]}}
    image = {
        "content": [{"type": "image", "data": base64.b64encode(b"pixels").decode()}]
    }
    driver = Mock(side_effect=[listing, image, listing])
    guard = Mock(return_value="session")
    assert locked_window["capture"]("Example", driver, guard) == b"pixels"
    assert guard.call_count == 2
    assert [c.args[0] for c in driver.call_args_list] == [
        "list_windows",
        "screenshot",
        "list_windows",
    ]
    assert driver.call_args_list[1].kwargs == {"window_id": 71, "format": "png"}


@pytest.mark.parametrize(
    "failure", ["missing", "ambiguous", "off_space", "changed", "session", "no_pixels"]
)
def test_locked_capture_does_not_fall_back(locked_window, failure):
    window = dict(
        app_name="Example",
        pid=42,
        window_id=71,
        layer=0,
        is_on_screen=True,
        on_current_space=failure != "off_space",
        bounds={},
    )
    before = {"missing": [], "ambiguous": [window, window]}.get(failure, [window])
    after = dict(window, pid=99) if failure == "changed" else window
    driver = Mock(
        side_effect=[
            {"structuredContent": {"windows": before}},
            {
                "content": []
                if failure == "no_pixels"
                else [{"type": "image", "data": "YWJj"}]
            },
            {"structuredContent": {"windows": [after]}},
        ]
    )
    guard = Mock(
        side_effect=["session", "other" if failure == "session" else "session"]
    )
    with pytest.raises(ValueError):
        locked_window["capture"]("Example", driver, guard)
    if failure in ("missing", "ambiguous", "off_space"):
        assert driver.call_count == 1
