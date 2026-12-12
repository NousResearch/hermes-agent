"""The launch gate must notice an app.asar that disagrees with its unpacked files.

The failure this covers: an update replaces ``app.asar.unpacked/dist`` without
repacking ``app.asar``. Electron resolves the main process's ESM imports through
the asar header, so the app dies with ``ERR_MODULE_NOT_FOUND`` on an
``electron-chunk-*.mjs`` before any window opens — on every launch, while the
source stamp still reads current. Nothing in the existing gates looked at the
header/unpacked pair, so the app crash-looped windowless.
"""
from __future__ import annotations

import json
import struct
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from hermes_cli.desktop_update_verify import _verify_packaged_entry  # noqa: E402
from hermes_cli.main_desktop import _asar_bundle_torn, _asar_dist_entries  # noqa: E402


def _write_asar(resources: Path, dist: dict, *, top: dict | None = None) -> None:
    """Write a minimal, format-accurate asar whose header declares *dist*."""
    files = {"dist": {"files": dist}, "package.json": {"size": 2}}
    files.update(top or {})
    payload = json.dumps({"files": files}).encode()
    padded = ((len(payload) + 3) // 4) * 4
    header_size = 4 + padded
    resources.mkdir(parents=True, exist_ok=True)
    with (resources / "app.asar").open("wb") as stream:
        stream.write(struct.pack("<4I", 4, header_size + 4, header_size, len(payload)))
        stream.write(payload + b"\0" * (padded - len(payload)))


def _unpacked(resources: Path, files: dict[str, bytes]) -> None:
    for rel, data in files.items():
        target = resources / "app.asar.unpacked" / "dist" / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)


def _entry(data: bytes, *, unpacked: bool = True) -> dict:
    return {"size": len(data), "unpacked": unpacked}


MAIN = b"import './electron-chunk-chunk-AAAA1111.mjs'\n"
CHUNK = b"export const a = 1\n"


def _healthy(tmp_path: Path) -> Path:
    resources = tmp_path / "resources"
    _write_asar(resources, {
        "electron-main.mjs": _entry(MAIN),
        "electron-chunk-chunk-AAAA1111.mjs": _entry(CHUNK),
        "assets": {"files": {"app-1234.js": _entry(b"console.log(1)\n")}},
    })
    _unpacked(resources, {
        "electron-main.mjs": MAIN,
        "electron-chunk-chunk-AAAA1111.mjs": CHUNK,
        "assets/app-1234.js": b"console.log(1)\n",
    })
    return resources


def test_healthy_bundle_is_not_torn(tmp_path):
    assert _asar_bundle_torn(_healthy(tmp_path)) is False


def test_missing_asar_is_not_judged(tmp_path):
    assert _asar_bundle_torn(tmp_path / "resources") is False


def test_asar_without_dist_is_not_judged(tmp_path):
    resources = tmp_path / "resources"
    _write_asar(resources, {})
    (resources / "app.asar").write_bytes(struct.pack("<4I", 4, 20, 16, 12) + b'{"files":{}}')
    assert _asar_bundle_torn(resources) is False


def test_chunk_replaced_with_a_different_build_is_torn(tmp_path):
    """The incident: same filename, different bytes — size gives it away."""
    resources = _healthy(tmp_path)
    main = resources / "app.asar.unpacked" / "dist" / "electron-main.mjs"
    main.write_bytes(MAIN + b"// second build\n")
    assert _asar_bundle_torn(resources) is True


def test_declared_file_missing_on_disk_is_torn(tmp_path):
    resources = _healthy(tmp_path)
    (resources / "app.asar.unpacked" / "dist" / "electron-chunk-chunk-AAAA1111.mjs").unlink()
    assert _asar_bundle_torn(resources) is True


def test_nested_asset_drift_is_torn(tmp_path):
    resources = _healthy(tmp_path)
    (resources / "app.asar.unpacked" / "dist" / "assets" / "app-1234.js").write_bytes(b"x" * 40)
    assert _asar_bundle_torn(resources) is True


def test_extra_chunk_on_disk_the_header_never_declared_is_torn(tmp_path):
    """The real shape: 45 chunks in the header, 90 generations on disk."""
    resources = _healthy(tmp_path)
    extra = resources / "app.asar.unpacked" / "dist" / "electron-chunk-chunk-N25PMDXT.mjs"
    extra.write_bytes(b"export const newer = true\n")
    assert _asar_bundle_torn(resources) is True


def test_extra_non_module_file_is_left_alone(tmp_path):
    """Stray build scratch (a .map, a backup) is not a generation mismatch."""
    resources = _healthy(tmp_path)
    (resources / "app.asar.unpacked" / "dist" / "electron-main.mjs.map").write_bytes(b"{}")
    assert _asar_bundle_torn(resources) is False


def test_dist_entries_are_paths_to_sizes(tmp_path):
    resources = _healthy(tmp_path)
    declared = _asar_dist_entries(resources)
    assert declared == {
        "electron-main.mjs": len(MAIN),
        "electron-chunk-chunk-AAAA1111.mjs": len(CHUNK),
        "assets/app-1234.js": len(b"console.log(1)\n"),
    }


@pytest.mark.parametrize("junk", [b"", b"not an asar", struct.pack("<4I", 4, 999, 8, 4)])
def test_garbage_asar_is_not_judged(tmp_path, junk):
    resources = tmp_path / "resources"
    resources.mkdir()
    (resources / "app.asar").write_bytes(junk)
    assert _asar_bundle_torn(resources) is False


# ─── the receipt boundary (update verify) ──────────────────────────────────
# The gate above runs at launch, a launch after the harm. The update receipt is
# where a half-applied swap must fail, so the broken build never installs.

INDEX = b'<!doctype html><script type="module" src="./app-1234.js"></script>'
PACKAGE = b'{"main": "dist/electron-main.mjs"}'
ASSET = b"console.log(1)\n"


def _receipt(tmp_path: Path) -> Path:
    """A resources dir that satisfies every receipt check, as a good build does."""
    resources = tmp_path / "resources"
    _write_asar(resources, {
        "electron-main.mjs": _entry(MAIN),
        "electron-chunk-chunk-AAAA1111.mjs": _entry(CHUNK),
        "index.html": _entry(INDEX),
        "assets": {"files": {"app-1234.js": _entry(ASSET)}},
    }, top={"package.json": _entry(PACKAGE)})
    _unpacked(resources, {
        "electron-main.mjs": MAIN,
        "electron-chunk-chunk-AAAA1111.mjs": CHUNK,
        "index.html": INDEX,
        "assets/app-1234.js": ASSET,
    })
    (resources / "app.asar.unpacked" / "package.json").write_bytes(PACKAGE)
    return resources


def test_receipt_verify_accepts_a_whole_bundle(tmp_path):
    _verify_packaged_entry(_receipt(tmp_path))


def test_receipt_verify_rejects_a_torn_bundle(tmp_path):
    """A newer generation beside the older header is not a good receipt."""
    resources = _receipt(tmp_path)
    (resources / "app.asar.unpacked" / "dist" / "electron-chunk-chunk-N25PMDXT.mjs").write_bytes(
        b"export const newer = true\n"
    )
    with pytest.raises(RuntimeError, match="different builds"):
        _verify_packaged_entry(resources)


def test_receipt_verify_rejects_a_drifted_main_module(tmp_path):
    """A shorter/longer main module trips the member length check before the tear check."""
    resources = _receipt(tmp_path)
    (resources / "app.asar.unpacked" / "dist" / "electron-main.mjs").write_bytes(MAIN + b"// newer\n")
    with pytest.raises(RuntimeError, match="incomplete ASAR entry"):
        _verify_packaged_entry(resources)


def test_receipt_verify_rejects_a_rebuilt_chunk(tmp_path):
    """A chunk the verifier never reads still has to be the build the header names."""
    resources = _receipt(tmp_path)
    (resources / "app.asar.unpacked" / "dist" / "electron-chunk-chunk-AAAA1111.mjs").write_bytes(
        b"export const a = 22222\n"
    )
    with pytest.raises(RuntimeError, match="different builds"):
        _verify_packaged_entry(resources)

