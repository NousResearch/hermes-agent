"""Path completion must survive directory entries Windows cannot relativise.

``methods_complete`` is rebound onto ``server``'s globals at import, so the handlers are exercised through
``tui_gateway.server``.
"""

import ntpath
import os
import sys

import pytest

from tui_gateway import server


def _texts(items):
    return [item["text"] for item in items]


def test_listing_skips_entry_whose_relpath_raises(tmp_path, monkeypatch):
    """A ``ValueError`` from ``relpath`` for one entry must not abort the whole listing."""
    (tmp_path / "alpha.txt").write_text("a")
    (tmp_path / "bad.txt").write_text("b")
    (tmp_path / "gamma.txt").write_text("g")

    real_relpath = os.path.relpath

    def flaky(path, start=os.curdir):
        if os.path.basename(path) == "bad.txt":
            raise ValueError("path is on a different mount")
        return real_relpath(path, start)

    monkeypatch.setattr(os.path, "relpath", flaky)

    items = server._dir_listing_items(str(tmp_path), "", "", "", True, None, True)

    texts = _texts(items)
    assert "@file:alpha.txt" in texts
    assert "@file:gamma.txt" in texts
    assert "@file:bad.txt" not in texts


def test_listing_skips_entry_whose_home_relpath_raises(tmp_path, monkeypatch):
    """The ``~`` branch derives a second ``relpath``; it needs the same guard."""
    (tmp_path / "alpha.txt").write_text("a")
    (tmp_path / "bad.txt").write_text("b")
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))

    calls = []
    real_relpath = os.path.relpath

    def flaky(path, start=os.curdir):
        calls.append(os.path.basename(path))
        if os.path.basename(path) == "bad.txt" and start == os.path.expanduser("~"):
            raise ValueError("different mount")
        return real_relpath(path, start)

    monkeypatch.setattr(os.path, "relpath", flaky)

    items = server._dir_listing_items(str(tmp_path), "~/", "~/", "", False, None, True)

    displays = [item["display"] for item in items]
    assert "alpha.txt" in displays
    assert "bad.txt" not in displays


@pytest.mark.skipif(sys.platform != "win32", reason="reserved device names are Windows-only")
def test_listing_survives_real_nul_file(tmp_path):
    """Regression: a file literally named ``nul`` (easy to create from MSYS ``> nul``)."""
    (tmp_path / "alpha.txt").write_text("a")
    nul_path = "\\\\?\\" + os.path.join(str(tmp_path), "nul")
    with open(nul_path, "w") as handle:
        handle.write("x")
    try:
        with pytest.raises(ValueError):
            ntpath.relpath(os.path.join(str(tmp_path), "nul"), str(tmp_path))  # the underlying stdlib behaviour

        items = server._dir_listing_items(str(tmp_path), "", "", "", True, None, True)

        assert "@file:alpha.txt" in _texts(items)
        assert all(not text.endswith("nul") for text in _texts(items))
    finally:
        os.remove(nul_path)
