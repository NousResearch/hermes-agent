"""The Screen fits the desktop to the view of the human holding it and gives the size back when control returns:
``xrandr_modes`` (RandR modes on the display) and ``screen_size`` (what to record, when to give it back)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from bots.desktop import lease, screen_size, xrandr_modes
from hermes_constants import hermes_home_key
from tests.bot_desktop_lease import reset_lease
from tests.waiting import wait_until

# sl4's own Selkies display, as `xrandr --current` printed it.
_SELKIES = """Screen 0: minimum 1 x 1, current 1920 x 1080, maximum 3840 x 2160
screen connected primary 1920x1080+0+0 0mm x 0mm
   3840x2160      0.00  
   3440x1286     30.00  
   1920x1080     30.00* 
   selkies-1716x566  30.01  
   hermes-412x846  59.95  
   hermes-915x412  59.89  
"""

# Two outputs: only the first connected one is the screen's.
_TWO_OUTPUTS = """Screen 0: minimum 320 x 200, current 1280 x 720, maximum 8192 x 8192
VGA-0 disconnected (normal left inverted right x axis y axis)
HDMI-0 connected 1280x720+0+0 (normal left inverted right x axis y axis) 0mm x 0mm
   1280x720      60.00*+
   1024x768      60.00  
DP-0 connected
   800x600       60.00  
"""


def test_the_first_connected_output_its_modes_and_the_screens_limits_are_read():
    layout = xrandr_modes.parse(_SELKIES)
    assert layout is not None
    assert (layout.output, layout.current, layout.minimum, layout.maximum) == ("screen", (1920, 1080), (1, 1),
                                                                                 (3840, 2160))
    assert layout.active == "1920x1080"
    assert layout.modes == ["3840x2160", "3440x1286", "1920x1080", "selkies-1716x566", "hermes-412x846",
                            "hermes-915x412"]
    other = xrandr_modes.parse(_TWO_OUTPUTS)
    assert other is not None and other.output == "HDMI-0" and other.modes == ["1280x720", "1024x768"]
    assert xrandr_modes.parse("Screen 0: minimum 1 x 1, current 8 x 8, maximum 8 x 8\nscreen disconnected\n") is None


def test_a_mode_is_found_by_the_size_its_name_carries():
    layout = xrandr_modes.parse(_SELKIES)
    assert layout is not None
    assert xrandr_modes.mode_for(layout, 1716, 566) == "selkies-1716x566"
    assert xrandr_modes.mode_for(layout, 412, 846) == "hermes-412x846"
    assert xrandr_modes.mode_for(layout, 1920, 1080) == "1920x1080"
    assert xrandr_modes.mode_for(layout, 800, 600) is None


class _X:
    """A fake ``xrandr``: answers --current from a layout text and records every other call."""

    def __init__(self, text: str, fail: tuple[str, ...] = ()):
        self.text, self.calls, self.fail = text, [], fail

    def __call__(self, argv: list[str], env: dict[str, str]) -> str:
        assert env["DISPLAY"] == ":0", env
        if argv[1:] == ["--current"]:
            return self.text
        self.calls.append(argv[1:])
        if argv[1] in self.fail:
            raise RuntimeError(f"xrandr {argv[1]}: refused")
        return ""


_ENV = {"DISPLAY": ":0"}


def test_a_missing_mode_is_added_and_the_ones_left_from_before_are_removed():
    x = _X(_SELKIES)
    assert xrandr_modes.ensure_mode(_ENV, 1366, 768, run=x) == "hermes-1366x768"
    newmode = [c for c in x.calls if c[0] == "--newmode"]
    assert newmode and newmode[0][1] == "hermes-1366x768" and newmode[0][3] == "1366" and newmode[0][7] == "768"
    assert ["--addmode", "screen", "hermes-1366x768"] in x.calls
    # The modes this module added for earlier sizes go; Selkies' and the plain ones stay.
    assert ["--delmode", "screen", "hermes-412x846"] in x.calls and ["--rmmode", "hermes-915x412"] in x.calls
    assert not any("selkies-1716x566" in c for c in x.calls)


def test_an_existing_mode_is_reused_and_a_size_the_screen_cannot_take_is_left_to_the_server():
    x = _X(_SELKIES)
    assert xrandr_modes.ensure_mode(_ENV, 412, 846, run=x) == "hermes-412x846"
    assert not any(c[0] in ("--newmode", "--addmode") for c in x.calls)
    assert ["--delmode", "screen", "hermes-412x846"] not in x.calls, "the wanted mode is kept"
    x = _X(_SELKIES)
    assert xrandr_modes.ensure_mode(_ENV, 5000, 900, run=x) is None
    assert x.calls == []


def test_a_mode_left_from_an_earlier_session_is_added_back_to_the_output():
    x = _X(_SELKIES, fail=("--newmode",))
    assert xrandr_modes.ensure_mode(_ENV, 1280, 800, run=x) == "hermes-1280x800"
    assert ["--addmode", "screen", "hermes-1280x800"] in x.calls


def test_set_size_switches_the_output_only_when_it_is_not_that_size_already():
    x = _X(_SELKIES)
    assert xrandr_modes.set_size(_ENV, 1920, 1080, run=x) is True
    assert not any(c[0] == "--output" for c in x.calls)
    x = _X(_SELKIES)
    assert xrandr_modes.set_size(_ENV, 1716, 566, run=x) is True
    assert ["--output", "screen", "--mode", "selkies-1716x566"] in x.calls


@pytest.fixture
def screen(tmp_path, monkeypatch):
    """A profile home whose running screen published DISPLAY=:0, and an xrandr that reports and records."""
    sd = tmp_path / "bot-desktop"
    sd.mkdir()
    (sd / "env").write_text("DISPLAY=:0\nXAUTHORITY=/run/seat-xauth\n", encoding="utf-8")
    calls: list[tuple] = []
    size = {"now": (1920, 1080)}

    def layout_of(env, run=None):
        calls.append(("layout", env["DISPLAY"], env.get("XAUTHORITY")))
        return xrandr_modes.Layout(output="screen", current=size["now"], minimum=(1, 1), maximum=(3840, 2160))

    monkeypatch.setattr(xrandr_modes, "layout_of", layout_of)
    monkeypatch.setattr(xrandr_modes, "ensure_mode", lambda env, w, h, run=None: calls.append(("mode", w, h)))
    monkeypatch.setattr(xrandr_modes, "set_size", lambda env, w, h, run=None: calls.append(
        ("set", env["DISPLAY"], env.get("XAUTHORITY"), w, h)) or True)

    class Screen:
        home, state, record = str(tmp_path), sd, sd / screen_size.RESTORE_FILE
        log, current = calls, size

    return Screen


def test_a_takeovers_first_resize_records_the_size_to_give_back_once(screen):
    screen_size.prepare(screen.home)
    saved = json.loads(screen.record.read_text(encoding="utf-8"))
    assert saved == {"width": 1920, "height": 1080, "display": ":0", "xauthority": "/run/seat-xauth"}
    assert screen.record.stat().st_mode & 0o777 == 0o600
    # A later resize of the same takeover keeps the size from before the first one; Xvnc makes its own modes.
    screen.current["now"] = (412, 846)
    screen_size.prepare(screen.home)
    assert json.loads(screen.record.read_text(encoding="utf-8"))["width"] == 1920
    assert not any(call[0] == "mode" for call in screen.log)


def test_a_screen_that_published_no_local_display_is_left_alone(screen):
    (screen.state / "env").write_text("DISPLAY=sandbox:3\n", encoding="utf-8")
    screen_size.prepare(screen.home)
    assert screen.log == [] and not screen.record.exists()


def test_the_size_is_given_back_on_the_display_it_was_taken_on_and_forgotten(screen):
    screen.record.write_text(json.dumps({"width": 1920, "height": 1080, "display": ":0", "xauthority": "/x"}),
                             encoding="utf-8")
    (screen.state / "env").unlink()  # nothing published any more: the record still knows the display
    screen_size.restore(screen.home)
    assert ("set", ":0", "/x", 1920, 1080) in screen.log and not screen.record.exists()
    screen.log.clear()
    screen_size.restore(screen.home)
    assert screen.log == []


def test_a_display_that_is_gone_or_a_broken_record_never_raises(screen, monkeypatch):
    def gone(env, w, h, run=None):
        raise RuntimeError("Can't open display :0")

    monkeypatch.setattr(xrandr_modes, "set_size", gone)
    screen.record.write_text(json.dumps({"width": 1920, "height": 1080, "display": ":0"}), encoding="utf-8")
    screen_size.restore(screen.home)
    assert not screen.record.exists()
    screen.record.write_text("{", encoding="utf-8")
    screen_size.restore(screen.home)
    assert not screen.record.exists()


def _fresh_leases() -> None:
    # reset_lease() drops every lease listener, screen_size's included: let it subscribe again.
    reset_lease()
    screen_size._watch.clear()


def test_control_returning_to_the_agent_gives_the_size_back(screen):
    _fresh_leases()
    try:
        screen.record.write_text(json.dumps({"width": 1920, "height": 1080, "display": ":0"}), encoding="utf-8")
        lease.acquire("phone", profile_key=screen.home)
        screen_size.watch()
        screen_size.watch()  # one listener however often a viewer connects
        lease.acquire("laptop", profile_key=screen.home)  # another human taking over is not a return
        assert screen.record.exists()
        lease.release("laptop", profile_key=screen.home)
        wait_until(lambda: not screen.record.exists(), timeout=5, what="the size to be given back")
        assert screen.log.count(("set", ":0", None, 1920, 1080)) == 1
    finally:
        _fresh_leases()


def test_a_record_an_earlier_gateway_left_is_given_back_by_this_one(screen):
    """The record is on disk and the lease key is the profile's home: a gateway restarted mid-takeover, which never
    saw that resize, still gives the size back once control returns."""
    _fresh_leases()
    try:
        assert hermes_home_key(screen.home) == str(Path(screen.home).resolve())
        lease.acquire("phone", profile_key=screen.home)
        screen.record.write_text(json.dumps({"width": 1600, "height": 900, "display": ":0"}), encoding="utf-8")
        screen_size.watch()  # the viewer bridge of the new process
        lease.release("phone", profile_key=screen.home)
        wait_until(lambda: not screen.record.exists(), timeout=5, what="the size to be given back")
        assert ("set", ":0", None, 1600, 900) in screen.log
        # Nothing recorded: a return gives nothing back.
        screen.log.clear()
        lease.acquire("phone", profile_key=screen.home)
        lease.release("phone", profile_key=screen.home)
        assert not any(call[0] == "set" for call in screen.log)
    finally:
        _fresh_leases()
