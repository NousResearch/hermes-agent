"""A new capture removes capture files past the media-cache age: a CLI-only session has no gateway sweep."""
import os
import time

from tools.computer_use import tool
from tools.computer_use.backend import CaptureResult, UIElement

_PNG_B64 = ("iVBORw0KGgoAAAANSUhEUgAAAAgAAAAICAYAAADED76L"
            "AAAADUlEQVR4nGNgGAUgAAABCAABgukLHQAAAABJRU5ErkJggg==")


def test_new_capture_removes_expired_capture_files_only(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(tool, "_should_route_through_aux_vision", lambda: False)
    files = {}
    for folder, names in (("images", ("computer_use_{}.png", "photo_{}.png")),
                          ("computer_use", ("elements_{}.json", "other_{}.json"))):
        (tmp_path / "cache" / folder).mkdir(parents=True)
        for name in names:
            for age, hours in (("old", 25), ("recent", 23)):
                path = tmp_path / "cache" / folder / name.format(age)
                path.write_bytes(b"x")
                os.utime(path, (time.time() - hours * 3600,) * 2)
                files[path.name] = path

    # More elements than one response carries, so the capture writes a screenshot and an element tree.
    elements = [UIElement(index=i, role="Button", label=str(i), bounds=(0, 0, 4, 4)) for i in range(120)]
    out = tool._capture_response(CaptureResult(
        mode="som", width=8, height=8, png_b64=_PNG_B64, image_mime_type="image/png", elements=elements))

    assert os.path.exists(out["meta"]["screenshot_path"]) and os.path.exists(out["meta"]["elements_file"])
    assert {name for name, path in files.items() if not path.exists()} == {"computer_use_old.png", "elements_old.json"}
