from __future__ import annotations

import io
import sys
import pytest

from hermes_cli import windows_ssh_runtime


def _stdin_with(payload: bytes):
    return type("_FakeStdin", (), {"buffer": io.BytesIO(payload)})()


def test_read_json_stdin_rejects_malformed_or_non_utf8_with_value_error(monkeypatch: pytest.MonkeyPatch) -> None:
    for bad in (b"{bad", b"\xff\xfe"):
        monkeypatch.setattr(sys, "stdin", _stdin_with(bad))
        with pytest.raises(ValueError, match="runtime payload is not valid JSON"):
            windows_ssh_runtime._read_json_stdin()


def test_read_json_stdin_accepts_object_and_rejects_non_object(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "stdin", _stdin_with(b'{"op":"probe"}'))
    assert windows_ssh_runtime._read_json_stdin() == {"op": "probe"}

    monkeypatch.setattr(sys, "stdin", _stdin_with(b"[1, 2]"))
    with pytest.raises(ValueError, match="runtime payload must be an object"):
        windows_ssh_runtime._read_json_stdin()
