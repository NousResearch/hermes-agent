"""A diagnostics URI maps back to the key ``open_file`` registered the document under (#127810).

Servers that normalize URIs through vscode-uri (intelephense, among others) send
``file:///c%3A/...``: lowercase drive, percent-encoded colon. Decoding has to happen before
the drive-letter check, or every pushed diagnostic lands under a key no lookup matches.
"""

from __future__ import annotations

import os

import pytest

from agent.lsp.client import _windows_drive_path, file_uri, uri_to_path


@pytest.mark.platforms("windows")
def test_encoded_lowercase_drive_uri_maps_to_the_opened_path() -> None:
    opened = os.path.abspath(r"C:\project\Home.php")
    assert uri_to_path("file:///c%3A/project/Home.php") == opened
    assert uri_to_path(file_uri(opened)) == opened


@pytest.mark.platforms("windows")
def test_file_opened_under_a_lowercase_drive_still_matches_its_own_uri() -> None:
    opened = os.path.abspath(r"c:\project\Home.php")
    assert opened.startswith("c:")
    assert uri_to_path(file_uri(opened)) == opened


def test_drive_rewrite_leaves_posix_paths_and_escapes_alone() -> None:
    assert _windows_drive_path("/c:/CNews/Home.php", upper=True) == "C:/CNews/Home.php"
    assert _windows_drive_path("/c:/CNews/Home.php") == "c:/CNews/Home.php"
    for body in ("/home/user/project", "/c", ""):
        assert _windows_drive_path(body) == body
    for name in ("plain.py", "with space.py", "中文.py"):
        path = os.path.abspath(os.path.join(os.sep, "workspace", name))
        assert uri_to_path(file_uri(path)) == os.path.normpath(path)
