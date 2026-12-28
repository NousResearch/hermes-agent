from __future__ import annotations

import hashlib
import os

import pytest

from agent.outbound_files import OutboundFileError, scan_outbound_directory, scan_outbound_file

PNG = b"\x89PNG\r\n\x1a\n" + b"\0" * 24
FAKE_TOKEN = "ghp_" + "A1b2" * 9
FAKE_KEY = ("-----BEGIN OPENSSH PRIVATE KEY-----\n"
            "b3BlbnNzaC1rZXktdjEAAAAABG5vbmUAAAAEbm9uZQAAAAAAAAABAAAAMwAAAAtzc2gtZW\n"
            "-----END OPENSSH PRIVATE KEY-----\n")


def _write(base, files: dict[str, bytes | str]) -> None:
    for rel, data in files.items():
        path = base / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data.encode() if isinstance(data, str) else data)


def test_directory_scan_uploads_ordinary_files_and_reports_every_exclusion(tmp_path):
    outer = tmp_path / "outer"
    root = outer / "site"
    kept = {"index.html": "<h1>hi</h1>", "keep_me.txt": "plain", "img/logo.png": PNG, "src/app.py": "print('ok')\n",
            ".gitignore": "build/\n*.log\n", "docs/.hermesignore": "draft.md\n", "docs/guide.md": "# Guide\n"}
    _write(root, kept)
    _write(root, {".env": "A=1", ".netrc": "machine x", "id_rsa": "k", "deploy.pem": "k", ".bash_history": "ls",
                  ".git/config": "[core]", "node_modules/x.js": "x", "build/out.js": "x", "debug.log": "x",
                  "docs/draft.md": "x"})
    _write(outer, {".gitignore": "keep_me.txt\n", "outside.txt": "outside"})  # the root's parent: never applied
    (root / "linked.txt").symlink_to(root / "src" / "app.py")
    (root / "other.txt").symlink_to(root / "docs" / "draft.md")
    (root / "escape.txt").symlink_to(outer / "outside.txt")
    (root / "dirlink").symlink_to(root / "src", target_is_directory=True)
    skipped = {".env", ".netrc", "id_rsa", "deploy.pem", ".bash_history", ".git", "node_modules", "build",
               "debug.log", "docs/draft.md", "escape.txt", "dirlink", "other.txt"}
    if hasattr(os, "mkfifo"):
        os.mkfifo(root / "pipe")
        skipped.add("pipe")

    scan = scan_outbound_directory(root)

    expected = {**kept, "linked.txt": kept["src/app.py"]}
    raw = {rel: data.encode() if isinstance(data, str) else data for rel, data in expected.items()}
    assert [f.path for f in scan.files] == sorted(raw)
    assert {f.path: (f.size, f.sha256) for f in scan.files} == {
        rel: (len(data), hashlib.sha256(data).hexdigest()) for rel, data in raw.items()}
    assert {f.path: f.mimetype for f in scan.files}["img/logo.png"] == "image/png"
    assert set(scan.skipped) == skipped


@pytest.mark.parametrize(("files", "limits", "code", "paths"), [
    ({"a.txt": "ok", "config.md": f"token: {FAKE_TOKEN}\n"}, {}, "FILE_SECRET_DETECTED", ("config.md",)),
    ({"a.txt": "ok", "logo.png": b"\x7fELF" + b"\0" * 60}, {}, "FILE_TYPE_NOT_ALLOWED", ("logo.png",)),
    ({"a.txt": "ok", "photo.png": "not a png"}, {}, "FILE_TYPE_NOT_ALLOWED", ("photo.png",)),
    ({"a.txt": "1", "b.txt": "2", "c.txt": "3"}, {"max_files": 2}, "TREE_TOO_LARGE", ()),
    ({"a.txt": "ok", "big.txt": "12345"}, {"max_file_bytes": 4}, "FILE_TOO_LARGE", ("big.txt",)),
    ({"a.txt": "123", "b.txt": "456"}, {"max_total_bytes": 5}, "TREE_TOO_LARGE", ()),
], ids=["secret", "elf-as-png", "png-mismatch", "file-count", "file-size", "total-size"])
def test_directory_scan_refuses_the_whole_tree(tmp_path, files, limits, code, paths):
    _write(tmp_path / "root", files)

    with pytest.raises(OutboundFileError) as caught:
        scan_outbound_directory(tmp_path / "root", **limits)

    assert (caught.value.code, caught.value.paths) == (code, paths)


@pytest.mark.parametrize(("name", "code"), [
    (".netrc", "FILE_NOT_ALLOWED"), ("repo/.git/config", "FILE_NOT_ALLOWED"), ("notes.txt", "FILE_NOT_ALLOWED"),
    ("empty.txt", "FILE_EMPTY"), ("key.txt", "FILE_SECRET_DETECTED"),
])
def test_single_file_scan_refuses_credentials_secrets_and_empty_files(tmp_path, name, code):
    _write(tmp_path, {".netrc": "machine x", "repo/.git/config": "[core]", ".npmrc": "//r/:_authToken=x",
                      "empty.txt": "", "key.txt": FAKE_KEY})
    (tmp_path / "notes.txt").symlink_to(tmp_path / ".npmrc")

    with pytest.raises(OutboundFileError) as caught:
        scan_outbound_file(tmp_path / name)

    assert caught.value.code == code


def test_codex_home_files_are_not_uploaded(tmp_path, monkeypatch):
    for var in ("HOME", "USERPROFILE"):
        monkeypatch.setenv(var, str(tmp_path))
    _write(tmp_path, {".codex/auth.json": "{}", "project/auth.json": "{}"})
    assert scan_outbound_file(tmp_path / "project/auth.json").files
    with pytest.raises(OutboundFileError) as caught:
        scan_outbound_file(tmp_path / ".codex/auth.json")
    assert caught.value.code == "FILE_NOT_ALLOWED"


def test_open_yields_the_scanned_bytes_and_refuses_a_replaced_file(tmp_path):
    data = b"%PDF-1.7\n" + b"x" * 100
    _write(tmp_path, {"report.pdf": data})

    (upload,) = scan_outbound_file(tmp_path / "report.pdf").files
    with upload.open() as handle:
        sent = handle.read()
    (tmp_path / "swap.pdf").write_bytes(b"%PDF-1.7\n" + b"y" * 100)
    os.replace(tmp_path / "swap.pdf", tmp_path / "report.pdf")

    assert (upload.path, upload.size, upload.sha256, upload.mimetype) == (
        "report.pdf", len(data), hashlib.sha256(data).hexdigest(), "application/pdf")
    assert sent == data
    with pytest.raises(OutboundFileError) as caught, upload.open():
        pass
    assert caught.value.code == "FILE_CHANGED"
