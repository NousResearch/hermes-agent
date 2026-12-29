"""Connector file names from macOS often arrive decomposed (NFD). The wire manifest requires
NFC, so downloads and uploads normalize a name before validating or hashing its path.

Regression for #174360.
"""

import hashlib
import sys
import unicodedata
from pathlib import Path

import pytest

from tools.connectors.gateway import downloads, wire
from tools.connectors.gateway.errors import ToolGatewayError
from tools.connectors.gateway.file_paths import check_tree_paths
from tools.connectors.gateway.file_storage import entries, scan

# Written as escapes so the literal in this file does not depend on its own encoding.
KOREAN = "\ubcf4\uace0\uc11c.pdf"          # 보고서.pdf, already NFC
ACCENT = "r\u00e9sum\u00e9.pdf"            # résumé.pdf, already NFC
DIRECTORY = "\ub9ac\ud3ec\ud2b8"             # 리포트
CAFE = "caf\u00e9.pdf"                     # café.pdf, already NFC
RESUME = "r\u00e9sum\u00e9"                 # résumé, already NFC
FINNISH = "P\u00e4\u00e4t\u00f6s 22.12.2026.pdf"   # Päätös 22.12.2026.pdf, already NFC


def _nfd(text: str) -> str:
    return unicodedata.normalize("NFD", text)


def _delivered(name: str, *, path: str | None = None) -> wire.DeliveredFile:
    return wire.DeliveredFile(
        name=name,
        path=path,
        mimetype="application/pdf",
        size=10,
        sha256=hashlib.sha256(b"%PDF-1.4 x").hexdigest(),
        url="https://files.example.test/get",
    )


class TestDownloadedNames:
    @pytest.mark.parametrize("form", ["NFC", "NFD"])
    def test_a_delivered_filename_is_saved_under_its_nfc_name(self, form):
        item = _delivered(unicodedata.normalize(form, KOREAN))

        assert downloads._names([item], False, False) == [KOREAN]

    def test_finnish_name_from_an_apple_device_is_saved_as_nfc(self):
        item = _delivered(_nfd(FINNISH))

        names = downloads._names([item], False, False)

        assert names == [FINNISH]
        assert unicodedata.is_normalized("NFC", names[0])

    def test_an_automatic_name_keeps_its_stamp_and_ends_nfc(self):
        names = downloads._names([_delivered(_nfd(ACCENT))], False, True)

        assert len(names) == 1
        assert names[0].endswith(ACCENT)
        assert names[0][:17].isascii() and names[0][17:] == ACCENT
        assert unicodedata.is_normalized("NFC", names[0])

    def test_a_directory_manifest_normalizes_each_relative_path(self):
        item = _delivered(KOREAN, path=_nfd(f"{DIRECTORY}/{KOREAN}"))

        assert downloads._names([item], True, False) == [f"{DIRECTORY}/{KOREAN}"]

    def test_two_encodings_of_the_same_manifest_path_are_still_a_conflict(self):
        nfc_path = f"{DIRECTORY}/{KOREAN}"
        items = [_delivered(KOREAN, path=nfc_path), _delivered(KOREAN, path=_nfd(nfc_path))]

        with pytest.raises(ToolGatewayError) as caught:
            downloads._names(items, True, False)

        assert caught.value.code == "FILE_NOT_ALLOWED"
        assert "Conflicting file paths." in str(caught.value)


class TestUploadedNames:
    def test_a_local_file_with_an_nfd_name_scans_under_its_nfc_name(self, tmp_path):
        source_file = tmp_path / _nfd(KOREAN)
        source_file.write_bytes(b"%PDF-1.4 x")

        source = scan(source_file, "file")
        (entry,) = entries(source)

        assert source.files[0].path == KOREAN
        assert entry.path == KOREAN
        check_tree_paths([entry.path])

    def test_a_scanned_directory_maps_every_nfd_entry_to_its_nfc_path(self, tmp_path):
        folder = tmp_path / "docs"
        (folder / DIRECTORY).mkdir(parents=True)
        (folder / DIRECTORY / _nfd(KOREAN)).write_bytes(b"%PDF-1.4 a")
        (folder / _nfd(ACCENT)).write_bytes(b"%PDF-1.4 b")

        source = scan(folder, "directory")
        staged = entries(source)

        expected = sorted([f"{DIRECTORY}/{KOREAN}", ACCENT])
        assert sorted(item.path for item in source.files) == expected
        assert sorted(item.path for item in staged) == expected
        check_tree_paths([item.path for item in staged])

    @pytest.mark.skipif(sys.platform == "darwin", reason="APFS treats NFC and NFD spellings as one file")
    def test_a_scan_refuses_two_files_that_compose_to_the_same_path(self, tmp_path):
        folder = tmp_path / "docs"
        folder.mkdir()
        (folder / _nfd(CAFE)).write_bytes(b"%PDF-1.4 first")
        (folder / CAFE).write_bytes(b"%PDF-1.4 second")

        with pytest.raises(ToolGatewayError) as caught:
            scan(folder, "directory")

        assert caught.value.code == "FILE_NOT_ALLOWED"
        assert "Conflicting file paths." in str(caught.value)

    def test_a_scan_keeps_utf8_order_after_composing_a_name_past_its_sibling(self, tmp_path):
        folder = tmp_path / "docs"
        (folder / _nfd(RESUME)).mkdir(parents=True)
        (folder / _nfd(RESUME) / "a.txt").write_bytes(b"a")
        (folder / "rz.txt").write_bytes(b"b")

        source = scan(folder, "directory")

        assert [item.path for item in source.files] == ["rz.txt", f"{RESUME}/a.txt"]

