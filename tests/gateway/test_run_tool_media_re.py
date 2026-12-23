"""Windows absolute paths in a tool's ``MEDIA:`` tag are picked up like POSIX ones (#34632)."""

import pytest

from gateway.run_media_append import _TOOL_MEDIA_RE


@pytest.mark.parametrize("path", [
    "C:\\Users\\test\\image.png",
    "D:/data/report.pdf",
    "C:\\path\\file.JPG",
])
def test_windows_paths_match(path):
    match = _TOOL_MEDIA_RE.search(f"MEDIA:{path}")
    assert match is not None and match.group(1) == path
