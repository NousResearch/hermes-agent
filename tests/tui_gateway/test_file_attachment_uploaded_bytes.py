"""An uploaded attachment's bytes beat a same-path file sitting on the gateway.

A remote Desktop client sends ``path`` alongside ``data_url`` only when it has
already read the file itself: the path is the *client's*, and the gateway can
only ever guess that its own file at that path is the same file. #142876 is the
case where that guess is wrong -- two machines with the same user name make
`~/Downloads/report.md` exist on both, so the gateway silently attached its own
(older) copy while the chip looked normal. ``data_url`` present therefore means
"this path is not yours"; the bytes are the attachment.
"""

import base64
from pathlib import Path
import sys
import threading
import types

import pytest

from tui_gateway import server


@pytest.fixture
def session(tmp_path, monkeypatch):
    cwd = tmp_path / "workspace"
    cwd.mkdir()
    records = {
        "s": {
            "profile_home": str(tmp_path / "profile"),
            "cwd": str(cwd),
            "attached_images": [],
            "running": False,
            "history_lock": threading.Lock(),
        }
    }
    monkeypatch.setattr(server, "_sessions", records)
    return cwd, records["s"]


def _pin_path_resolution(monkeypatch, resolved: Path) -> None:
    """Make the gateway's path lookup answer ``resolved`` exactly as it would for a real file."""
    fake_cli = types.ModuleType("cli")
    fake_cli._detect_file_drop = lambda raw: None
    fake_cli._split_path_input = lambda raw: (raw, "")
    fake_cli._resolve_attachment_path = lambda raw: resolved
    monkeypatch.setitem(sys.modules, "cli", fake_cli)


def _data_url(payload: bytes, mime: str = "text/plain") -> str:
    return f"data:{mime};base64,{base64.b64encode(payload).decode()}"


def test_uploaded_bytes_win_over_an_in_tree_path_collision(session, monkeypatch):
    """The reported shape: the client's path exists inside the gateway's own cwd."""
    cwd, session_record = session
    gateway_copy = cwd / "Downloads" / "HANDOFF.md"
    gateway_copy.parent.mkdir()
    gateway_copy.write_bytes(b"OLD - the gateway's own copy of that path")
    _pin_path_resolution(monkeypatch, gateway_copy)

    client_bytes = b"NEW - the file the user actually picked on the client"
    stored, uploaded = server._stage_session_file_attachment(
        session_record,
        raw_path=str(gateway_copy),
        data_url=_data_url(client_bytes, "text/markdown"),
        name="HANDOFF.md",
    )

    assert uploaded is True, "uploaded bytes must be staged, not referenced in place"
    assert stored.read_bytes() == client_bytes
    assert stored != gateway_copy.resolve(), "the gateway's own file must not be reused"
    assert stored.parent == Path(session_record["profile_home"]) / "attachments"


def test_uploaded_bytes_win_over_an_out_of_tree_path_collision(session, monkeypatch):
    _, session_record = session
    gateway_copy = Path(session_record["profile_home"]) / "Downloads" / "report.md"
    gateway_copy.parent.mkdir(parents=True)
    gateway_copy.write_bytes(b"OLD")
    _pin_path_resolution(monkeypatch, gateway_copy)

    client_bytes = b"NEW"
    stored, uploaded = server._stage_session_file_attachment(
        session_record, raw_path=str(gateway_copy), data_url=_data_url(client_bytes), name="report.md",
    )

    assert uploaded is True
    assert stored.read_bytes() == client_bytes


def test_path_only_attach_still_references_a_workspace_file_in_place(session, monkeypatch):
    """Local (same-filesystem) attachments send no bytes and must keep zero-copy refs."""
    cwd, session_record = session
    in_tree = cwd / "notes.md"
    in_tree.write_bytes(b"shared through the same filesystem")
    _pin_path_resolution(monkeypatch, in_tree)

    stored, uploaded = server._stage_session_file_attachment(
        session_record, raw_path=str(in_tree), data_url="", name="notes.md",
    )

    assert (stored, uploaded) == (in_tree.resolve(), False)


def test_path_only_attach_still_copies_an_out_of_tree_file(session, monkeypatch):
    _, session_record = session
    outside = Path(session_record["profile_home"]) / "elsewhere" / "notes.md"
    outside.parent.mkdir(parents=True)
    outside.write_bytes(b"copied for the sandbox")
    _pin_path_resolution(monkeypatch, outside)

    stored, uploaded = server._stage_session_file_attachment(
        session_record, raw_path=str(outside), data_url="", name="notes.md",
    )

    assert uploaded is True
    assert stored.read_bytes() == b"copied for the sandbox"
    assert stored != outside.resolve()

