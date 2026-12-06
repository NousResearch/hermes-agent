"""Finder background navigation verifies actual folders and never retries an uncertain AX open."""
import base64
import copy
import io
from pathlib import Path

import pytest
from PIL import Image

from hermes_constants import get_hermes_home
from tools.computer_use.backend import ActionResult
from tools.computer_use.cua_backend import CuaDriverBackend
from tools.computer_use import cua_finder, cua_finder_state as state

pytestmark = pytest.mark.platforms("macos")


def tree(folder="Parent", selected=True):
    parts = ["Disk", "Parent"] + (["Child"] if folder == "Child" else [])
    result = [{"element_index": 0, "role": "AXWindow", "label": folder,
               "frame": {"x": 20, "y": 30, "w": 800, "h": 600}},
              {"element_index": 1, "role": "AXList", "label": "path", "parent_index": 0}]
    result += [{"element_index": i + 2, "role": "AXStaticText", "value": part, "parent_index": 1}
               for i, part in enumerate(parts)]
    result += [{"element_index": 10, "role": "AXList", "label": "icon view", "parent_index": 0},
               {"element_index": 11, "role": "AXImage", "label": "Child", "parent_index": 10,
                "selected": selected, "frame": {"x": 120, "y": 130, "w": 80, "h": 80}}]
    return result


@pytest.fixture
def finder(tmp_path, monkeypatch):
    volume = tmp_path / "Volumes"; (volume / "Disk/Parent/Child").mkdir(parents=True)
    monkeypatch.setattr(state, "Path", lambda value: volume if value == "/Volumes" else Path(value))
    (get_hermes_home() / "config.yaml").write_text("computer_use:\n  background_only: true\n")
    backend = CuaDriverBackend()
    backend._active_pid, backend._active_window_id, backend._last_app = 12, 34, "Finder"
    data = {"elements": tree(), "calls": [], "reads": 0, "mutate": True, "driver_ok": False}
    bitmap = io.BytesIO(); Image.new("RGB", (400, 300)).save(bitmap, format="PNG")
    def read(tool, args):
        assert tool == "get_window_state"
        assert (args["pid"], args["window_id"]) == (12, 34)
        data["reads"] += 1
        elements = copy.deepcopy(data["elements"])
        for e in elements:
            e["element_token"] = f's{data["reads"]}:{e["element_index"]}'
        return {"structuredContent": {"elements": elements},
                "images": [base64.b64encode(bitmap.getvalue()).decode()] if args["include_screenshot"] else []}
    def action(tool, args):
        assert tool == "click" and args["delivery_mode"] == "background"
        data["calls"].append(args)
        if data["mutate"]:
            data["elements"] = tree("Child" if data["elements"][0]["label"] == "Parent" else "Parent")
        return ActionResult(ok=data["driver_ok"], action=tool, message="AXOpen returned -25205")
    monkeypatch.setattr(backend, "call_tool", read)
    monkeypatch.setattr(backend, "_action", action)
    return backend, data, volume


def test_shortcuts_verify_the_folder_even_when_ax_returns_error(finder):
    backend, data, _ = finder
    opened = backend.key("cmd+down", delivery_mode="background")
    assert opened.ok and opened.verified and opened.effect == "confirmed"
    parent = backend.key("cmd+up", delivery_mode="background")
    assert parent.ok and parent.verified
    assert len(data["calls"]) == 2  # one write each; never repeat after the driver's error
    assert data["calls"][0]["element_token"] == "s1:11"
    assert data["calls"][1]["element_token"].endswith(":3")


@pytest.mark.parametrize("address", ["element", "pixel"])
def test_double_click_opens_exact_folder_without_keys_or_selection_retry(finder, address):
    backend, data, _ = finder
    backend._finder_snapshot = copy.deepcopy(data["elements"])
    kwargs = {"element": 11} if address == "element" else {"x": 70, "y": 70}
    result = backend.click(click_count=2, delivery_mode="background", **kwargs)
    assert result.ok and result.verified
    assert len(data["calls"]) == 1 and data["calls"][0]["action"] == "open"


def test_driver_success_without_navigation_is_not_success_or_retried(finder, monkeypatch):
    backend, data, _ = finder
    data.update(mutate=False, driver_ok=True)
    ticks = iter([0, 3]); monkeypatch.setattr(cua_finder.time, "monotonic", lambda: next(ticks))
    result = backend.key("cmd+down", delivery_mode="background")
    assert not result.ok and result.code == "finder_navigation_unverified"
    assert len(data["calls"]) == 1


def test_stale_element_index_does_not_open_a_replacement(finder):
    backend, data, volume = finder
    backend._finder_snapshot = copy.deepcopy(data["elements"])
    (volume / "Disk/Parent/Replacement").mkdir()
    data["elements"][-1]["label"] = "Replacement"
    result = backend.click(element=11, click_count=2, delivery_mode="background")
    assert not result.ok and not data["calls"]


@pytest.mark.parametrize("kind", ["file", "package", "alias", "multiple"])
def test_unsafe_or_ambiguous_open_is_refused_before_dispatch(finder, kind):
    backend, data, volume = finder
    parent = volume / "Disk/Parent"
    if kind == "file":
        (parent / "Readme.txt").write_text("fixture")
        data["elements"][-1]["label"] = "Readme.txt"
    elif kind == "package":
        (parent / "Example.app").mkdir()
        data["elements"][-1]["label"] = "Example.app"
    elif kind == "alias":
        (parent / "Alias").symlink_to(parent / "Child", target_is_directory=True)
        data["elements"][-1]["label"] = "Alias"
    else:
        data["elements"].append({**data["elements"][-1], "element_index": 12, "label": "Other"})
    result = backend.key("cmd+o", delivery_mode="background")
    assert not result.ok and result.code == "finder_background_unavailable" and not data["calls"]


def test_missing_or_ambiguous_path_bar_never_uses_a_menu(finder):
    backend, data, _ = finder
    data["elements"][1]["label"] = "not the path bar"
    result = backend.key("cmd+up", delivery_mode="background")
    assert not result.ok and not data["calls"]


@pytest.mark.parametrize("entry", ["shortcut", "double_click"])
def test_file_open_uses_default_app_background_once_and_follows_window(finder, monkeypatch, entry):
    from tools.computer_use import cua_file_open
    from bots.desktop import native
    from types import SimpleNamespace
    backend, data, volume = finder
    path = volume / "Disk/Parent/Read me; $fixture.txt"
    path.write_text("fixture")
    data["elements"][-1]["label"] = path.name
    backend._finder_snapshot = copy.deepcopy(data["elements"])
    (get_hermes_home() / "config.yaml").write_text("computer_use:\n  background_only: true\n  background_file_open: any\n")
    commands, targets = [], []
    def run(argv):
        commands.append(argv)
        return SimpleNamespace(returncode=0, stdout='{"app":"/Applications/Editor.app","bundle":"test.editor","pids":[56],"front":99}')
    monkeypatch.setattr(cua_file_open, "_run", run)
    window = {"pid":56,"window_id":78,"app_name":"Editor","title":path.name}
    monkeypatch.setattr(backend, "list_windows", lambda: [window] if any(c[0] == "/usr/bin/open" for c in commands) else [])
    monkeypatch.setattr(native, "record_file_target", targets.append)
    result = (backend.key("cmd+o", delivery_mode="background") if entry == "shortcut"
              else backend.click(element=11, click_count=2, delivery_mode="background"))
    assert result.ok and not result.verified and result.meta["file_contents_verified"] is False
    assert [c for c in commands if c[0] == "/usr/bin/open"] == [["/usr/bin/open", "-g", "-a", "/Applications/Editor.app", str(path)]]
    assert targets == [window] and backend._active_pid is None and not data["calls"]


@pytest.mark.parametrize("case", ["off", "untested", "foreground", "symlink", "executable", "failed", "unobserved", "existing", "activated"])
def test_file_open_refusals_and_uncertain_results_never_retry(finder, monkeypatch, case):
    from tools.computer_use import cua_file_open
    from types import SimpleNamespace
    backend, data, volume = finder
    path = volume / "Disk/Parent/Readme.txt"; path.write_text("fixture")
    data["elements"][-1]["label"] = path.name
    policy = "off" if case == "off" else "tested" if case == "untested" else "any"
    (get_hermes_home() / "config.yaml").write_text(f"computer_use:\n  background_only: true\n  background_file_open: {policy!r}\n")
    if case == "symlink":
        alias = path.with_name("Alias.txt"); alias.symlink_to(path); data["elements"][-1]["label"] = alias.name
    if case == "executable": path.chmod(0o755)
    commands = []
    def run(argv):
        commands.append(argv)
        return SimpleNamespace(returncode=1 if case == "failed" and argv[0] == "/usr/bin/open" else 0,
                               stdout='{"app":"/Applications/Editor.app","bundle":"test.editor","pids":[56],"front":' + ('56' if case == "foreground" or (case == "activated" and any(c[0] == "/usr/bin/open" for c in commands)) else '99') + '}')
    monkeypatch.setattr(cua_file_open, "_run", run)
    monkeypatch.setattr(backend, "list_windows", lambda: [{"pid":56,"window_id":78,"app_name":"Editor","title":path.name}] if case == "existing" else [])
    ticks = iter([0,6]); monkeypatch.setattr(cua_file_open.time, "monotonic", lambda: next(ticks))
    result = backend.key("cmd+down", delivery_mode="background")
    assert not result.ok and not data["calls"]
    opens = [c for c in commands if c[0] == "/usr/bin/open"]
    assert len(opens) == (1 if case in ("failed", "unobserved", "activated") else 0)


def test_receiving_app_permission_dialog_is_reported_without_retry(finder, monkeypatch):
    from tools.computer_use import cua_file_open
    from bots.desktop import native
    from types import SimpleNamespace
    backend, data, volume = finder
    path = volume / "Disk/Parent/Readme.txt"; path.write_text("fixture")
    data["elements"][-1]["label"] = path.name
    (get_hermes_home() / "config.yaml").write_text("computer_use:\n  background_only: true\n  background_file_open: any\n")
    commands, targets = [], []
    def run(argv):
        commands.append(argv)
        return SimpleNamespace(returncode=0, stdout='{"app":"/Applications/Editor.app","bundle":"test.editor","pids":[56],"front":99}')
    monkeypatch.setattr(cua_file_open, "_run", run)
    dialog = {"pid":56,"window_id":78,"app_name":"Editor","title":""}
    monkeypatch.setattr(backend, "list_windows", lambda: [dialog] if any(c[0] == "/usr/bin/open" for c in commands) else [])
    read = backend.call_tool
    def state(tool, args):
        if args['pid'] == 12: return read(tool, args)
        return {"structuredContent":{"elements":[{"role":"AXStaticText","label":"Readme.txt: You don't have permission."}]}}
    monkeypatch.setattr(backend, "call_tool", state)
    monkeypatch.setattr(native, "record_file_target", targets.append)
    result = backend.key("cmd+o", delivery_mode="background")
    assert not result.ok and "permission" in result.message and targets == [dialog]
    assert len([c for c in commands if c[0] == "/usr/bin/open"]) == 1
