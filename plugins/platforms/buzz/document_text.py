"""Inline text documents and the text files inside a .zip for inbound Buzz attachments.

``documents_text`` is the adapter's entry point: it turns the cached document attachments of one
message into ``[Content of <name>]:`` blocks. ``document_text`` handles one file. Archives are read
in memory with bounded reads and never extracted; every name shown comes from the sender and is
sanitized first.
"""

import asyncio
import codecs
import os
import logging
import re
import zipfile

from gateway.platforms.base import TEXT_INJECT_EXTENSIONS

logger = logging.getLogger(__name__)

MAX_TEXT_BYTES = 100 * 1024  # per document: a plain file, or all members of one archive together (a message carries up to 4)
MAX_ZIP_MEMBERS = 50
_MAX_LISTED_NAMES = 20
_MAX_NAME_CHARS = 120
_INLINE_METHODS = (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED)  # bzip2/LZMA/zstd decompress whole blocks past any read bound
_UNSAFE_NAME_CHARS = re.compile(r"[^\w.\-/ ]")
_ZIP_MIME_TYPES = ("application/zip", "application/x-zip-compressed")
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
    """Render one file read with ``read(budget + 1)``: (block, bytes used); block None = binary."""
    truncated = len(data) > budget
    text = _decode(data[:budget], truncated)
    if text is None:
        return None, 0
    return f"[Content of {label}]:\n{text}{_TRUNCATED if truncated else ''}", min(len(data), budget)


def _zip_text(path: str, archive: str) -> tuple[str, bool]:
    blocks: list[str] = []
    skipped: list[str] = []
    budget = MAX_TEXT_BYTES
    with zipfile.ZipFile(path) as zf:
        members = zf.infolist()
        for info in members[:MAX_ZIP_MEMBERS]:
            if info.is_dir():
                continue
            name = _safe_name(info.filename)
            is_text = os.path.splitext(info.filename)[1].lower() in TEXT_INJECT_EXTENSIONS
            if info.flag_bits & 0x1 or info.compress_type not in _INLINE_METHODS or not is_text or budget <= 0:
                skipped.append(name)
                continue
            try:
                with zf.open(info) as member:
                    data = member.read(budget + 1)  # file_size is attacker-controlled; bound the read
            except Exception:  # health: allow BLE001 -- stdlib decompressors raise version-dependent types on hostile input
                skipped.append(name)
                continue
            block, used = _block(f"{archive}/{name}", data, budget)
            if block is None:
                skipped.append(name)
                continue
            blocks.append(block)
            budget -= used
    inlined = bool(blocks)
    hidden = max(len(members) - MAX_ZIP_MEMBERS, 0)
    if skipped or hidden:
        more = max(len(skipped) - _MAX_LISTED_NAMES, 0) + hidden
        if skipped:
            note = f"not shown as text: {', '.join(skipped[:_MAX_LISTED_NAMES])}" + (f" and {more} more" if more else "")
        else:
            note = f"{more} more entries not inspected"
        blocks.append(f"[{archive}: {note}]")
    return "\n\n".join(blocks), inlined


def _plain_text(path: str, name: str) -> tuple[str, bool]:
    with open(path, "rb") as handle:
        data = handle.read(MAX_TEXT_BYTES + 1)
    block, _ = _block(name, data, MAX_TEXT_BYTES)
    return (block, True) if block is not None else (f"[{name} looks binary and was skipped]", False)


def document_text(path: str, filename: str, media_type: str = "") -> tuple[str, bool]:
    """``(text, inlined)`` for one cached document: the text to hand the agent (empty when there is nothing
    to add) and whether it carries a ``[Content of ...]`` block. The sender's MIME type decides only when the
    file name has no extension or ends in ``.bin`` (what the adapter names a nameless attachment); otherwise the
    extension decides. Never raises."""
    name = _safe_name(filename)
    extension = os.path.splitext(filename)[1].lower()
    mime = media_type.split(";")[0].strip().lower() if extension in ("", ".bin") else ""
    is_zip = extension == ".zip" or mime in _ZIP_MIME_TYPES
    if not is_zip and extension not in TEXT_INJECT_EXTENSIONS and not mime.startswith("text/"):
        return "", False
    try:
        return _zip_text(path, name) if is_zip else _plain_text(path, name)
    except Exception:  # stdlib parsers over hostile input raise version-dependent types (UnicodeDecodeError, LZMAError, ...)
        logger.warning("Buzz: could not read document %s", name, exc_info=True)
        return (f"[{name} could not be opened as a zip archive]" if is_zip else f"[{name} could not be read]"), False


async def documents_text(attachments) -> tuple[str, list[bool]]:
    """``document_text`` of every cached attachment, read off the event loop.

    Returns the joined text and one flag per attachment: True when a ``[Content of ...]`` block was produced for it.
    """
    results = await asyncio.gather(*(
        asyncio.to_thread(document_text, item.path, item.display_name, item.media_type) if item.kind == "document" else asyncio.sleep(0, ("", False))
        for item in attachments
    ))
    return "\n\n".join(text for text, _ in results if text), [inlined for _, inlined in results]
