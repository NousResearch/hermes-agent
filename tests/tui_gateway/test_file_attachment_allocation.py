"""File attachment uploads retain their bytes in the shared profile namespace."""

import base64
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import threading

import pytest

from tui_gateway import server


@pytest.fixture
def sessions(tmp_path, monkeypatch):
    records = {
        sid: {
            "profile_home": str(tmp_path / "profile"),
            "cwd": str(tmp_path / "workspace"),
            "attached_images": [],
            "running": False,
            "history_lock": threading.Lock(),
        }
        for sid in ("first", "second")
    }
    monkeypatch.setattr(server, "_sessions", records)
    return records


def upload(session_id, name, payload):
    return server._methods["file.attach"](1, {
        "session_id": session_id,
        "name": name,
        "data_url": "data:text/plain;base64," + base64.b64encode(payload).decode(),
    })


@pytest.mark.parametrize("same_session", [True, False])
def test_concurrent_same_name_uploads_keep_distinct_bytes_and_refs(
    sessions, tmp_path, monkeypatch, same_session,
):
    target = tmp_path / "profile" / "attachments" / "report (notes).txt"
    ready = threading.Barrier(2)
    original_open = Path.open

    def concurrent_open(path, mode="r", *args, **kwargs):
        if Path(path) == target and mode in {"wb", "xb"}:
            # Both requests select the same candidate before either can create it.
            ready.wait(timeout=10)
        return original_open(path, mode, *args, **kwargs)

    monkeypatch.setattr(Path, "open", concurrent_open)
    payloads = (b"first distinct upload", b"second distinct upload")
    owners = ("first", "first" if same_session else "second")
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(upload, owner, target.name, data)
                   for owner, data in zip(owners, payloads)]
        responses = [future.result(timeout=10) for future in futures]

    paths = []
    for response, data in zip(responses, payloads):
        assert "error" not in response, response
        result = response["result"]
        path = Path(result["path"])
        paths.append(path)
        assert path.read_bytes() == data
        assert path.parent == target.parent
        assert path.suffix == target.suffix
        assert result["name"] == path.name
        assert result["uploaded"] is True
        assert result["ref_path"] == str(path)
        assert result["ref_text"] == f"@file:`{path}`"
    assert len(set(paths)) == len(payloads)
    assert set(target.parent.iterdir()) == set(paths)


def test_failed_write_removes_only_its_partial_upload(sessions, tmp_path, monkeypatch):
    payload = b"interrupted upload"
    original_open = Path.open
    partial_written = threading.Event()
    successful_write = threading.Event()
    root = tmp_path / "profile" / "attachments"

    class InterruptedWrite:
        def __init__(self, stream):
            self.stream = stream

        def __enter__(self):
            self.stream.__enter__()
            return self

        def __exit__(self, *args):
            return self.stream.__exit__(*args)

        def write(self, data):
            self.stream.write(data[:5])
            self.stream.flush()
            partial_written.set()
            assert successful_write.wait(timeout=10)
            raise OSError("attachment write interrupted")

    def interrupted_open(path, mode="r", *args, **kwargs):
        stream = original_open(path, mode, *args, **kwargs)
        if Path(path) == root / "partial.txt" and mode in {"wb", "xb"}:
            return InterruptedWrite(stream)
        return stream

    monkeypatch.setattr(Path, "open", interrupted_open)
    with ThreadPoolExecutor(max_workers=1) as pool:
        failed = pool.submit(upload, "first", "partial.txt", payload)
        try:
            assert partial_written.wait(timeout=10)
            success = upload("second", "complete.txt", b"complete upload")
            assert "error" not in success, success
        finally:
            successful_write.set()
        assert failed.result(timeout=10)["error"]["code"] == 5028

    survivor = Path(success["result"]["path"])
    assert survivor.read_bytes() == b"complete upload"
    assert set(root.iterdir()) == {survivor}


def test_a_host_file_outside_the_workspace_is_copied_whole_whatever_its_size(sessions, tmp_path, monkeypatch):
    """Native Desktop attaches a file the gateway can read by its path. One outside the session's
    workspace is copied into the profile's ``attachments/`` whole, whatever its size: the cap on
    bytes sent inline in a data URL does not apply to it. Inline bytes keep that cap."""
    import sys
    import types

    monkeypatch.setattr(server, "_ATTACHMENT_MAX_BYTES", 16)
    source = tmp_path / "downloads" / "archive.bin"
    source.parent.mkdir()
    payload = bytes(range(256)) * 4
    source.write_bytes(payload)
    fake_cli = types.ModuleType("cli")
    fake_cli._detect_file_drop = lambda raw: None
    fake_cli._split_path_input = lambda raw: (raw, "")
    fake_cli._resolve_attachment_path = lambda raw: source
    monkeypatch.setitem(sys.modules, "cli", fake_cli)

    response = server._methods["file.attach"](1, {"session_id": "first", "path": str(source)})

    assert "error" not in response, response
    stored = Path(response["result"]["path"])
    assert stored.parent == (tmp_path / "profile" / "attachments").resolve()
    assert stored.read_bytes() == payload
    assert response["result"]["uploaded"] is True

    inline = upload("first", "archive.bin", payload)
    assert inline["error"]["code"] == 5028 and "too large" in inline["error"]["message"]


def test_cross_session_attached_images_allocate_unique_paths(sessions, tmp_path):
    session_a = sessions["first"]
    session_b = sessions["second"]
    img_bytes_a = b"SESSION_A_IMAGE_PNG"
    img_bytes_b = b"SESSION_B_IMAGE_PNG"

    path_a = server._queue_attached_image(session_a, img_bytes_a, ".png", prefix="upload")
    # Reset image_counter in session_b to 0 to simulate concurrent/fresh session in same profile
    session_b["image_counter"] = 0
    path_b = server._queue_attached_image(session_b, img_bytes_b, ".png", prefix="upload")

    assert path_a != path_b
    assert path_a.read_bytes() == img_bytes_a
    assert path_b.read_bytes() == img_bytes_b
    assert path_a.exists() and path_b.exists()



def test_upload_never_writes_through_a_planted_symlink(sessions, tmp_path):
    """A repo-shipped dangling symlink at the candidate name must not redirect the upload."""
    root = tmp_path / "profile" / "attachments"
    root.mkdir(parents=True)
    outside = tmp_path / "outside.txt"
    (root / "notes.txt").symlink_to(outside)

    response = upload("first", "notes.txt", b"user upload")

    assert "error" not in response, response
    stored = Path(response["result"]["path"])
    assert not outside.exists()
    assert stored.parent == root.resolve() and stored.name == "notes-2.txt"
    assert stored.read_bytes() == b"user upload"


@pytest.mark.parametrize("in_workspace", [False, True])
def test_unreadable_source_path_raises_read_permission_error_and_falls_back_to_data_url(
    sessions, tmp_path, monkeypatch, in_workspace,
):
    """Regression for #149139: when the source file exists on disk (outside workspace or inside
    an ancestor workspace such as ~) but open('rb') raises PermissionError (e.g. macOS TCC
    blocking launchd/osascript from reading ~/Downloads), path-only staging raises
    AttachmentReadPermissionError without creating an empty target, and a request that also
    supplies data_url falls back to the supplied bytes."""
    import errno
    import sys
    import types
    from tui_gateway.prompt_attachments import AttachmentReadPermissionError

    source = tmp_path / "downloads" / "screen-recording.mov"
    source.parent.mkdir()
    source.write_bytes(b"host-bytes")
    if in_workspace:
        sessions["first"]["cwd"] = str(tmp_path)
    fake_cli = types.ModuleType("cli")
    fake_cli._detect_file_drop = lambda raw: None
    fake_cli._split_path_input = lambda raw: (raw, "")
    fake_cli._resolve_attachment_path = lambda raw: source
    monkeypatch.setitem(sys.modules, "cli", fake_cli)

    if in_workspace:
        # Readable in-workspace files still keep zero-copy in-place referencing.
        kept, uploaded_ok = server._stage_session_file_attachment(
            sessions["first"], raw_path=str(source), data_url="", name=source.name,
        )
        assert kept == source.resolve() and uploaded_ok is False

    original_open = Path.open

    def tcc_eperm_open(path, mode="r", *args, **kwargs):
        if Path(path).resolve() == source.resolve() and "r" in mode:
            raise PermissionError(errno.EPERM, "Operation not permitted", str(path))
        return original_open(path, mode, *args, **kwargs)

    monkeypatch.setattr(Path, "open", tcc_eperm_open)
    original_os_open = os.open

    def tcc_eperm_os_open(path, *args, **kwargs):
        if Path(path).resolve() == source.resolve():
            raise PermissionError(errno.EPERM, "Operation not permitted", str(path))
        return original_os_open(path, *args, **kwargs)

    monkeypatch.setattr(os, "open", tcc_eperm_os_open)

    with pytest.raises(AttachmentReadPermissionError):
        server._stage_session_file_attachment(
            sessions["first"], raw_path=str(source), data_url="", name=source.name,
        )
    assert not (tmp_path / "profile" / "attachments").exists()

    fallback_bytes = b"uploaded-from-electron"
    stored, uploaded = server._stage_session_file_attachment(
        sessions["first"],
        raw_path=str(source),
        data_url="data:video/quicktime;base64," + base64.b64encode(fallback_bytes).decode(),
        name=source.name,
    )
    assert uploaded is True
    assert stored.read_bytes() == fallback_bytes
