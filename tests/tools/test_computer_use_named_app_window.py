"""``app=`` naming a running app that shows no window must not resolve to another app's window."""
from unittest.mock import MagicMock

import pytest

from tools.computer_use.cua_backend import CuaDriverBackend


def _backend(windows, apps):
    replies = {
        "list_windows": {"windows": windows},
        "list_apps": {"apps": apps},
        "get_window_state": None,
    }
    backend = CuaDriverBackend()
    backend._session = MagicMock()
    backend._session.call_tool.side_effect = lambda name, args, **_: {
        "data": "", "images": [], "isError": False, "structuredContent": replies[name]}
    return backend


@pytest.mark.parametrize("app, other", [
    ("Code", {"app_name": "Visual Studio Code", "title": "main.py"}),
    ("Signal", {"app_name": "", "title": "Download Signal - Browser"}),
])
def test_running_app_without_a_window_never_resolves_to_another_app(app, other):
    windows = [{**other, "pid": 200, "window_id": 2, "is_on_screen": True, "z_index": 1}]

    backend = _backend(windows, [{"name": app, "pid": 100}])
    cap = backend.capture(mode="ax", app=app)
    assert (cap.app, cap.elements, backend._active_pid) == ("", [], None)
    assert app in cap.window_title  # the no-match diagnostic
    assert backend.focus_app(app).ok is False
    assert backend._active_pid is None

    # With no running app of that exact name, substring and title matches still work.
    backend = _backend(windows, [])
    backend.capture(mode="ax", app=app)
    assert backend._active_pid == 200


def test_running_app_with_a_localized_window_name_is_found():
    windows = [
        {"app_name": "Calculator Notes", "pid": 200, "window_id": 2, "is_on_screen": True, "title": "", "z_index": 2},
        {"app_name": "計算機", "pid": 100, "window_id": 1, "is_on_screen": True, "title": "", "z_index": 1},
    ]
    backend = _backend(windows, [{"name": "Calculator", "pid": 100}])
    backend.capture(mode="ax", app="Calculator")
    assert backend._active_pid == 100
