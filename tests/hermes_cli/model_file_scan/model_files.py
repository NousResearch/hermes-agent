"""Harmless made-up model files. Nothing here is a real model, and no payload does anything if run."""

from __future__ import annotations

import struct
from pathlib import Path

PLAIN_TEMPLATE = "{% for message in messages %}<|{{ message.role }}|>\n{{ message.content }}\n{% endfor %}"
TEMPLATE_KEY = "tokenizer.chat_template"
_ALIGNMENT = 32


def gguf_string(text: str) -> bytes:
    data = text.encode()
    return struct.pack("<Q", len(data)) + data


def _value(value: str | int | list[str]) -> bytes:
    if isinstance(value, str):
        return struct.pack("<I", 8) + gguf_string(value)
    if isinstance(value, int):
        return struct.pack("<II", 4, value)
    return struct.pack("<IIQ", 9, 8, len(value)) + b"".join(map(gguf_string, value))


def gguf_bytes(
    template: str | None = PLAIN_TEMPLATE, *, metadata: list[tuple[str, str | int | list[str]]] = (),
    offsets: tuple[int, ...] = (0, 64), ggml_type: int = 0, tail: bytes = b"",
) -> bytes:
    """A GGUF v3 file with one 16-element f32 tensor (64 bytes) at each of ``offsets``."""
    entries = [*metadata, *([(TEMPLATE_KEY, template)] if template is not None else [])]
    out = b"GGUF" + struct.pack("<IQQ", 3, len(offsets), len(entries))
    out += b"".join(gguf_string(key) + _value(value) for key, value in entries)
    for i, offset in enumerate(offsets):
        out += gguf_string(f"blk.{i}.weight") + struct.pack("<IQIQ", 1, 16, ggml_type, offset)
    out += b"\0" * (-len(out) % _ALIGNMENT)
    data = bytearray(max(offsets, default=0) + 64 if offsets else 0)
    return out + bytes(data) + tail


def write_repo(root: Path, repo: str, files: dict[str, bytes]) -> Path:
    folder = root / repo
    folder.mkdir(parents=True)
    for name, data in files.items():
        (folder / name).write_bytes(data)
    return folder
