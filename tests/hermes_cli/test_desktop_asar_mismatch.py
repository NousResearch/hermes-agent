"""A current build receipt must not hide a packaged app whose ``app.asar`` indexes another build's modules."""
import hashlib
import json
import shutil
import struct
import sys

import pytest

from hermes_cli import main_desktop, source_build
from tests.hermes_cli.test_source_build import copy_freshness_scripts, stamp_product, use_host_node_as_pm_node

LAYOUT = {
    "darwin": ("mac-arm64/Hermes.app/Contents/MacOS/Hermes", "mac-arm64/Hermes.app/Contents/Resources"),
    "win32": ("win-unpacked/Hermes.exe", "win-unpacked/resources"),
}.get(sys.platform, ("linux-unpacked/hermes", "linux-unpacked/resources"))
NATIVE = "node_modules/node-pty/build/Release/pty.node"


def _modules(chunk, body=b"export const a = 1;\n"):
    return {"electron-main.mjs": f"import './{chunk}';\n".encode(), chunk: body}


def _write_dist(root, dist, modules):
    shutil.rmtree(dist, ignore_errors=True)
    (dist / NATIVE).parent.mkdir(parents=True)
    (dist / NATIVE).write_bytes(b"unsigned")
    for name, data in modules.items():
        (dist / name).write_bytes(data)
    stamp_product(root, "desktop", dist)


def _write_header(resources, header):
    raw = json.dumps(header).encode()
    padded = raw + b"\0" * (-len(raw) % 4)
    (resources / "app.asar").write_bytes(struct.pack("<4I", 4, 8 + len(padded), 4 + len(padded), len(raw)) + padded)


def _index(directory):
    files = {}
    for path in directory.iterdir():
        if path.is_dir():
            files[path.name] = _index(path)
        else:
            data = path.read_bytes()
            digest = hashlib.sha256(data).hexdigest()
            files[path.name] = {"size": len(data), "unpacked": True, "integrity": {
                "algorithm": "SHA256", "hash": digest, "blockSize": 4194304, "blocks": [digest]}}
    return {"files": files}


@pytest.fixture
def package(tmp_path, monkeypatch):
    use_host_node_as_pm_node(monkeypatch)
    root = tmp_path / "repo"
    desktop = root / "apps/desktop"
    (desktop / "src").mkdir(parents=True)
    (desktop / "src/main.ts").write_text("export {}\n", encoding="utf-8")
    copy_freshness_scripts(root)
    exe, resources = (desktop / "release" / part for part in LAYOUT)
    exe.parent.mkdir(parents=True)
    exe.write_bytes(b"")
    dist = resources / "app.asar.unpacked/dist"
    _write_dist(root, dist, _modules("electron-chunk-chunk-AAAAAAAA.mjs"))
    _write_header(resources, {"files": {"dist": _index(dist)}})
    return root, resources, dist


def _needed(root):
    return main_desktop._desktop_build_needed(root / "apps/desktop", root, source_mode=False)


@pytest.mark.parametrize("newer", [
    _modules("electron-chunk-chunk-BBBBBBBB.mjs"),
    _modules("electron-chunk-chunk-AAAAAAAA.mjs", b"export const a = 2;\n"),
], ids=["renamed-chunk", "same-name-same-size"])
def test_current_modules_beside_another_builds_archive_are_rebuilt(package, newer):
    root, _resources, dist = package
    assert not _needed(root)

    _write_dist(root, dist, newer)

    assert source_build.source_product_current(root, "desktop", dist)
    assert _needed(root)


@pytest.mark.parametrize("name", [NATIVE, "._electron-main.mjs"], ids=["signed-binary", "appledouble"])
def test_file_changed_after_packing_outside_the_modules_keeps_the_app(package, name):
    root, _resources, dist = package
    (dist / name).write_bytes(b"written after packing")
    assert not _needed(root)


def _header(entry):
    return {"files": {"dist": {"files": {"electron-main.mjs": entry}}}}


@pytest.mark.parametrize("header", [
    [], {"files": None}, _header(1),
    _header({"unpacked": True, "integrity": {"algorithm": "SHA256", "hash": None}}),
])
def test_unreadable_archive_index_does_not_force_a_rebuild(package, header):
    root, resources, _dist = package
    _write_header(resources, header)
    assert not _needed(root)
