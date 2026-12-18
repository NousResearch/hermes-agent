"""Inline text documents and the text files inside a .zip for inbound Buzz attachments.

``documents_text`` is the adapter's entry point: it turns the cached document attachments of one
message into ``[Content of <name>]:`` blocks. ``document_text`` handles one file. Archives are read
in memory with bounded reads and never extracted; every name shown comes from the sender and is
sanitized first.
"""

import asyncio
import codecs
import os
import re
import zipfile
import zlib

from gateway.platforms.base import _TEXT_INJECT_EXTENSIONS

MAX_TEXT_BYTES = 100 * 1024  # per message: one document, or all archive members together
MAX_ZIP_MEMBERS = 50
_MAX_LISTED_NAMES = 20
_MAX_NAME_CHARS = 120
_ZIP_ERRORS = (zipfile.BadZipFile, RuntimeError, NotImplementedError, zlib.error, OSError, EOFError)
_UNSAFE_NAME_CHARS = re.compile(r"[^\w.\-/ ]")
_TRUNCATED = "\n[... truncated]"


def _safe_name(name: str) -> str:
    return _UNSAFE_NAME_CHARS.sub("_", name)[:_MAX_NAME_CHARS]


def _decode(data: bytes, truncated: bool) -> str | None:
    """BOM-aware, else strict UTF-8, else cp1252; None when the bytes are binary (NUL)."""
    if data.startswith(codecs.BOM_UTF8):
        encodings = ["utf-8-sig"]
    elif data.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        encodings = ["utf-16"]
    else:
        encodings = ["utf-8", "cp1252"]
    for index, encoding in enumerate(encodings):
        # A cut-off tail may end mid-character, so only a complete read is decoded as final.
        decoder = codecs.getincrementaldecoder(encoding)("strict" if index + 1 < len(encodings) else "replace")
        try:
            text = decoder.decode(data, final=not truncated)
            break
        except UnicodeDecodeError:
            continue
    return None if "\x00" in text else text


def _block(label: str, data: bytes, budget: int) -> tuple[str | None, int]:
    """Render one file read with ``read(budget + 1)``: (block, chars used); block None = binary."""
    truncated = len(data) > budget
    text = _decode(data[:budget], truncated)
    if text is None:
        return None, 0
    return f"[Content of {label}]:\n{text}{_TRUNCATED if truncated else ''}", len(text)


def _zip_text(path: str, archive: str) -> str:
    blocks: list[str] = []
    skipped: list[str] = []
    budget = MAX_TEXT_BYTES
    try:
        with zipfile.ZipFile(path) as zf:
            members = zf.infolist()
            for info in members[:MAX_ZIP_MEMBERS]:
                if info.is_dir():
                    continue
                name = _safe_name(info.filename)
                is_text = os.path.splitext(info.filename)[1].lower() in _TEXT_INJECT_EXTENSIONS
                if info.flag_bits & 0x1 or not is_text or budget <= 0:
                    skipped.append(name)
                    continue
                try:
                    with zf.open(info) as member:
                        data = member.read(budget + 1)  # file_size is attacker-controlled; bound the read
                except _ZIP_ERRORS:
                    skipped.append(name)
                    continue
                block, used = _block(f"{archive}/{name}", data, budget)
                if block is None:
                    skipped.append(name)
                    continue
                blocks.append(block)
                budget = 0 if len(data) > budget else budget - used
            hidden = max(len(members) - MAX_ZIP_MEMBERS, 0)
    except _ZIP_ERRORS:
        return f"[{archive} could not be opened as a zip archive]"
    if skipped or hidden:
        listed = ", ".join(skipped[:_MAX_LISTED_NAMES])
        more = len(skipped) - _MAX_LISTED_NAMES + hidden
        blocks.append(f"[{archive}: not shown as text: {listed}" + (f" and {more} more" if more > 0 else "") + "]")
    return "\n\n".join(blocks)


def document_text(path: str, filename: str) -> str:
    """Text to hand the agent for one cached document; empty when there is nothing to add."""
    name = _safe_name(filename)
    extension = os.path.splitext(filename)[1].lower()
    if extension == ".zip":
        return _zip_text(path, name)
    if extension not in _TEXT_INJECT_EXTENSIONS:
        return ""
    try:
        with open(path, "rb") as handle:
            data = handle.read(MAX_TEXT_BYTES + 1)
    except OSError:
        return ""
    block, _ = _block(name, data, MAX_TEXT_BYTES)
    return block if block is not None else f"[{name} looks binary and was skipped]"


async def documents_text(attachments) -> str:
    """Join ``document_text`` of every cached document attachment, read off the event loop."""
    texts = await asyncio.gather(*(
        asyncio.to_thread(document_text, item.path, item.display_name) for item in attachments if item.kind == "document"
    ))
    return "\n\n".join(filter(None, texts))
