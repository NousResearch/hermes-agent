"""macOS off-screen window discovery: the darwin list_windows fallback and the display diagnosis."""

from __future__ import annotations

from tools.computer_use import cua_backend, cua_backend_capture


class FakeSession:
    """MCP session stub answering list_windows; a CLI re-fetch fails loudly."""

    def __init__(self, *, windows=()):
        self.windows = list(windows)
        self.calls: list[tuple[str, dict]] = []
        self.cli_calls = 0

    def call_tool(self, name, args):
        self.calls.append((name, dict(args)))
        if name != "list_windows":
            raise AssertionError(name)
        if args.get("on_screen_only", True):
            return {"structuredContent": {"windows": []}, "data": "", "images": [], "isError": False}
        return {"structuredContent": {"windows": self.windows}, "data": "", "images": [], "isError": False}

    def _call_tool_via_cli(self, name, args, timeout):
        self.cli_calls += 1
        raise AssertionError("CLI re-fetch must not run for a well-formed windows payload")


WINDOWS = [
    {"app_name": "Ghostty", "pid": 21588, "window_id": 8366, "title": "~", "is_on_screen": False,
     "z_index": None, "bounds": {}},
    {"app_name": "ProRDP", "pid": 8567, "window_id": 8195, "title": "Experience", "is_on_screen": False,
     "z_index": None, "bounds": {}},
]


class _Backend(cua_backend_capture._CaptureMixin):
    def __init__(self, session):
        self._session = session
        self._session_id = "test"
        self._active_pid = None
        self._active_window_id = None

    def _clear_active_target(self):
        self._active_pid = None


def test_darwin_falls_back_to_the_off_screen_inclusive_list(monkeypatch):
    monkeypatch.setattr(cua_backend_capture.sys, "platform", "darwin")
    session = FakeSession(windows=WINDOWS)
    backend = _Backend(session)
    assert [w["window_id"] for w in backend.list_windows()] == [8366, 8195]
    assert [c[1].get("on_screen_only") for c in session.calls] == [True, False]
    assert session.cli_calls == 0


def test_linux_does_not_fall_back_to_off_screen_windows(monkeypatch):
    monkeypatch.setattr(cua_backend_capture.sys, "platform", "linux")
    session = FakeSession(windows=WINDOWS)
    backend = _Backend(session)
    assert backend.list_windows() == []
    assert [c[1].get("on_screen_only") for c in session.calls] == [True]


def test_list_windows_payload_accepts_an_empty_array_but_not_a_blank_reply():
    assert cua_backend_capture._list_windows_payload({"structuredContent": {"windows": []}}) is True
    assert cua_backend_capture._list_windows_payload({"structuredContent": {}, "data": ""}) is False


def test_discovery_reason_names_the_awake_display_and_the_explicit_target(monkeypatch):
    monkeypatch.setattr(cua_backend.sys, "platform", "darwin")
    monkeypatch.setattr(cua_backend, "_mac_display_note", lambda: "the main display is online and awake")
    reason = cua_backend._empty_discovery_reason()
    assert "online and awake" in reason and "off-screen" in reason and "pid" in reason


def test_discovery_reason_keeps_the_wake_hint_for_a_sleeping_display(monkeypatch):
    monkeypatch.setattr(cua_backend.sys, "platform", "darwin")
    monkeypatch.setattr(cua_backend, "_mac_display_note", lambda: "the main display is ASLEEP")
    reason = cua_backend._empty_discovery_reason()
    assert "ASLEEP" in reason and "wake the display" in reason
