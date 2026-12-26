"""Filename helpers for the inbound-media cache: keep a hostile name from becoming a path.

Both inputs are sender-controlled (a remote ``Content-Type`` suffix, a remote document name), so
each helper returns something that is safe to join onto a cache directory and keeps the file
identifiable. Kept out of ``base.py`` so the cache path logic there does not grow.
"""

from __future__ import annotations

import hashlib
import os

from gateway.platforms.event import clean_attachment_filename

# The caller adds the 17-byte doc_<uuid12>_ prefix.
_MAX_DOCUMENT_NAME_BYTES = 79
_WINDOWS_FORBIDDEN = str.maketrans({ch: "_" for ch in '<>:"|?*'})


def safe_cache_extension(ext: str) -> str:
    """Return the final suffix with up to ten ASCII alphanumeric characters."""
    tail = ext.strip().rsplit(".", 1)[-1]
    alnum = "".join(ch for ch in tail if ch.isascii() and ch.isalnum())[:10]
    return f".{alnum}" if alnum else ""


def capped_document_name(filename: str) -> str:
    """Return one filename component with room for the random cache prefix."""
    name = clean_attachment_filename(filename).encode("utf-8", "ignore").decode("utf-8")
    # Cached paths are echoed into text that the gateway scans for @ references.
    name = name.replace("@", "_")
    if os.name == "nt":
        # A colon would open an NTFS alternate stream instead of a regular file.
        name = name.translate(_WINDOWS_FORBIDDEN).rstrip(" .")
    name = name or "document"
    encoded = name.encode("utf-8")
    if len(encoded) <= _MAX_DOCUMENT_NAME_BYTES:
        return name

    stem, dot, extension = name.rpartition(".")
    if not stem or not dot or len(extension.encode("utf-8")) > 10:
        stem, dot, extension = name, "", ""
    digest = hashlib.sha256(encoded).hexdigest()[:12]
    ending = f"_{digest}{dot}{extension}"
    budget = _MAX_DOCUMENT_NAME_BYTES - len(ending.encode("utf-8"))
    short_stem = stem.encode("utf-8")[:budget].decode("utf-8", "ignore")
    return f"{short_stem}{ending}"
