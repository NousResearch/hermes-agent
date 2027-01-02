"""``uv-cache.hpkg`` leaves out what the payload venv holds, and still seeds the original cache."""

import json
from pathlib import Path
import struct
import subprocess
import sys
import zipfile

import pytest

from hermes_constants import get_default_hermes_root
from pm import packages, paths
from pm.lock import Lockfile
from pm.store import current_target
from pm.uv_cache_archive import VENV_FILES_NAME
from scripts.bundles import native, payload as payload_script

CODE = b"code" * 5000


def _executable(*, magic: int = 0x20B, signature: bytes = b"", checksum: int = 7) -> bytes:
    """A minimal PE whose certificate table, when signed, is the end of the file."""
    header = bytearray(0x200)
    header[:2] = b"MZ"
    struct.pack_into("<I", header, 60, 0x40)
    header[0x40:0x44] = b"PE\0\0"
    optional = 0x40 + 24
    struct.pack_into("<H", header, optional, magic)
    struct.pack_into("<I", header, optional + 64, checksum)
    body = CODE + b"\0" * (-(len(header) + len(CODE)) % 8 if signature else 0)
    if signature:
        table = optional + (112 if magic == 0x20B else 96) + 32
        struct.pack_into("<II", header, table, len(header) + len(body), len(signature))
    return bytes(header) + body + signature


ORIGINALS = {
    "plain.pyd": _executable(),
    "win32.dll": _executable(magic=0x10B),
    "vendor-signed.dll": _executable(signature=b"vendor certificate" * 20),
}


@pytest.fixture
def shipped(tmp_path, monkeypatch):
    """A signed payload packed the way the bundle does it, and the cache it was packed from."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    root = tmp_path / "payload"
    site = root / "venv" / "Lib" / "site-packages"
    (root / "tools").mkdir(parents=True)
    source = tmp_path / "staged-uv-cache"
    cache = {
        "archive-v0/wheel/pkg/module.py": b"value = 1\n" * 900,
        "archive-v0/wheel/pkg/__init__.py": b"",
        "archive-v0/wheel/sdk/client.py": b"class Client: ...\n" * 300,
        "archive-v0/wheel/pkg-1.0.dist-info/RECORD": b"only in the cache\n",
        "archive-v0/built/native.py": b"built = True\n" * 700,
        "wheels-v7/pypi/pkg/1.0-py3-none-any": b"archive-v0/wheel",
        "sdists-v10/pypi/native/1.0/rev/native-1.0-cp314-win_arm64.whl": b"wheel zip",
        "sdists-v10/pypi/native/1.0/rev/native-1.0-cp314-win_arm64": b"archive-v0/built",
        **{f"archive-v0/wheel/pkg/{name}": data for name, data in ORIGINALS.items()},
    }
    for name, data in cache.items():
        for path in (source / name, *([site / name.split("/", 2)[2]] if "RECORD" not in name and "archive" in name else [])):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
    (site / "sdk" / "client.py").unlink()
    with zipfile.ZipFile(site / "sdk.hpkg", "w") as package:
        package.writestr("sdk/client.py", cache["archive-v0/wheel/sdk/client.py"])

    native.pack_uv_cache_archive(source, root / "uv-cache.hpkg", venv=root / "venv")
    for name, data in ORIGINALS.items():  # release signing, after the pack
        magic = 0x10B if name == "win32.dll" else 0x20B
        signed = _executable(magic=magic, signature=b"our certificate!" * 64, checksum=99)
        assert signed != data
        (site / "pkg" / name).write_bytes(signed)
    monkeypatch.setattr(paths, "store_root", lambda: root / "tools")
    return root, cache


def _machine_cache() -> dict[str, bytes]:
    machine = get_default_hermes_root() / "cache" / "uv"
    return {path.relative_to(machine).as_posix(): path.read_bytes()
            for path in machine.rglob("*") if path.is_file() and not path.name.startswith(".")}


def test_a_signed_payload_ships_each_file_once_and_seeds_the_original_cache(shipped):
    root, cache = shipped
    with zipfile.ZipFile(root / "uv-cache.hpkg") as archive:
        packed = {name for name in archive.namelist() if name.startswith("archive-v0/")}
    assert packed == {"archive-v0/wheel/pkg/__init__.py", "archive-v0/wheel/pkg-1.0.dist-info/RECORD"}
    assert packages.uv_cache_seed_bytes() == sum(-(-len(data) // 4096) * 4096 for data in cache.values())

    # The bucket of a source-built wheel holds no packed file at all, and still has to seed.
    packages.uv_cache_dir(scope="sdists")
    assert _machine_cache() == {name: data for name, data in cache.items() if name.startswith(("archive-v0/built", "sdists"))}

    packages.uv_cache_dir()
    assert _machine_cache() == cache
    assert packages.uv_cache_seed_bytes() == 0


@pytest.mark.parametrize("damage", ["changed", "missing", "package"])
def test_a_venv_file_that_no_longer_matches_is_never_offered_to_uv(shipped, damage):
    root, _cache = shipped
    site = root / "venv" / "Lib" / "site-packages"
    if damage == "changed":
        path = site / "pkg" / "plain.pyd"
        path.write_bytes(path.read_bytes().replace(b"code", b"edoc", 1))
    elif damage == "missing":
        (site / "pkg" / "module.py").unlink()
    else:
        zipfile.ZipFile(site / "sdk.hpkg", "w").close()

    packages.uv_cache_dir()

    # uv finds a wheel through its pointer, so an incomplete bucket stays invisible and is retried.
    assert not [name for name in _machine_cache() if not name.startswith("archive-v0/")]
    assert packages.uv_cache_full_seed_pending()


@pytest.mark.parametrize("field, value", [
    (0, "9000"), (0, False), (0, -1), (2, None), (2, "venv/\0"), (4, []),
    (5, "!"),  # the original certificate's base64, inside the signable record
], ids=["text-size", "boolean-size", "negative-size", "no-source", "nul-source", "short-signable", "bad-base64"])
def test_a_malformed_venv_file_record_leaves_the_seed_pending(shipped, field, value):
    root, _cache = shipped
    archive = root / "uv-cache.hpkg"
    with zipfile.ZipFile(archive) as packed:
        members = {name: packed.read(name) for name in packed.namelist()}
    manifest = json.loads(members[VENV_FILES_NAME])
    record = manifest["files"]["archive-v0/wheel/pkg/plain.pyd"]
    (record if field < len(record) else record[4])[field] = value
    members[VENV_FILES_NAME] = json.dumps(manifest).encode()
    with zipfile.ZipFile(archive, "w") as packed:
        for name, data in members.items():
            packed.writestr(name, data)

    assert packages.uv_cache_seed_bytes() == 0
    packages.uv_cache_dir()

    assert not _machine_cache()
    assert packages.uv_cache_full_seed_pending()


@pytest.mark.parametrize("damage", ["borrowed", "packed"])
def test_the_build_step_after_signing_rejects_a_cache_it_cannot_restore(shipped, tmp_path, damage):
    root, cache = shipped
    (root / "tools" / "uv").mkdir()
    (root / "tools" / "uv" / "uv.exe").write_bytes(b"tool")
    lock = Lockfile(tmp_path / "lock.json")
    lock.set_pin("uv", "1.0", {current_target(): {"url": "https://example.invalid/uv.zip", "sha256": "a" * 64}})
    lock.save()
    payload_script.record_tools(root, lock.path, current_target(), {"uv": "uv"})
    command = [sys.executable, str(Path(payload_script.__file__)), "rehash", str(root)]
    result = subprocess.run(command, cwd=tmp_path, capture_output=True, text=True, encoding="utf-8", timeout=60, check=False)
    assert result.returncode == 0, result.stderr
    assert f"verified {len(cache)} uv cache files" in result.stdout

    if damage == "borrowed":
        (root / "venv" / "Lib" / "site-packages" / "pkg" / "module.py").write_bytes(b"rewritten by a later build step")
        message = "pkg/module.py no longer matches"
    else:
        archive = root / "uv-cache.hpkg"
        archive.write_bytes(archive.read_bytes().replace(b"only in the cache", b"ONLY in the cache"))
        message = "Bad CRC-32"
    result = subprocess.run(command, cwd=tmp_path, capture_output=True, text=True, encoding="utf-8", timeout=60, check=False)
    assert result.returncode != 0
    assert message in result.stderr
