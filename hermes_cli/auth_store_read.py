"""Reading Hermes' own credential stores (``auth.json``, the shared Nous store) while other processes save them."""
from __future__ import annotations

import json
import logging
import random
import shutil
import time
from pathlib import Path
from typing import Any, Optional

from hermes_platform.host.facts import os_family

logger = logging.getLogger("hermes_cli.auth")

# A reader that opens the store while another process's ``os.replace`` swaps it in, or while a scanner holds it
# without read sharing, gets a bare ``PermissionError`` on Windows (the C runtime maps the sharing violation to
# EACCES); the file is intact a moment later. ~0.5 s in all, so a genuine ACL denial still raises, just later.
_READ_RETRY_DELAYS_S = (0.02, 0.04, 0.08, 0.1, 0.1, 0.1)


def _read_with_retry(read):
    """Run *read* and ride out a transient Windows sharing hold (see :func:`read_store_text`)."""
    for delay in _READ_RETRY_DELAYS_S:
        try:
            return read()
        except PermissionError:
            if os_family() != "win32":
                raise
            time.sleep(delay + random.SystemRandom().uniform(0, 0.5 * delay))  # jitter: concurrent readers decorrelate
    return read()


def read_store_text(path: Path) -> str:
    """``path.read_text`` (``utf-8-sig``) that rides out a transient Windows sharing hold: the reader-side twin of
    ``utils.files.atomic_replace``'s rename retry. Any other error, and any error off Windows, raises at once."""
    return _read_with_retry(lambda: path.read_text(encoding="utf-8-sig"))


def read_store_bytes(path: Path) -> bytes:
    """``path.read_bytes`` under the same Windows sharing-hold retry as :func:`read_store_text`."""
    return _read_with_retry(path.read_bytes)


def _salvage_auth_store(auth_file: Path) -> Optional[dict[str, Any]]:
    """Return the leading JSON object of a store whose text continues past it, else None.

    A complete JSON document followed by stray bytes (a record written into the file by a
    recycled fd, a partial append at EOF) still holds every credential; only ``json.loads``'s
    strict end-of-input check rejects it. Only the bytes AFTER the document may be invalid: a
    non-UTF-8 byte inside the document is genuine corruption, so decoding stops at the first
    invalid byte and the document has to parse entirely within that prefix. An unreadable file
    raises OSError like the loader's own read — it is not a corrupt store.
    """
    data = read_store_bytes(auth_file)
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError as bad:
        # ``bad.object`` is the BOM-stripped buffer and ``bad.start`` indexes into it.
        text = bad.object[:bad.start].decode("utf-8")
    try:
        raw, _end = json.JSONDecoder().raw_decode(text.lstrip())
    except (ValueError, RecursionError):
        return None
    if isinstance(raw, dict) and (
        isinstance(raw.get("providers"), dict) or isinstance(raw.get("credential_pool"), dict)
        or isinstance(raw.get("systems"), dict)):
        return raw
    return None


def recover_corrupt_auth_store(auth_file: Path, exc: BaseException) -> Optional[dict[str, Any]]:
    """Handle a store the loader could not parse: preserve a copy, then try to salvage it.

    Returns the salvaged leading JSON document when there is one (the caller normalizes it
    like a parsed store), or None when the store is genuinely corrupt. The salvage read runs
    first and raises OSError like the loader's own read: an unreadable store is not a corrupt
    one. A preserved copy is only advertised when it was actually written.
    """
    salvaged = _salvage_auth_store(auth_file)
    corrupt_path = auth_file.with_suffix(".json.corrupt")
    try:
        shutil.copy2(auth_file, corrupt_path)
        preserved = True
    except Exception:
        preserved = False
        logger.debug("auth: could not preserve a copy of the corrupt store at %s", corrupt_path,
                     exc_info=True)
    if salvaged is None:
        logger.warning(
            "auth: failed to parse %s (%s), starting with empty store. %s %s",
            auth_file, exc,
            "Corrupt file preserved at" if preserved else "A copy could NOT be preserved at",
            corrupt_path)
        return None
    logger.warning(
        "auth: failed to parse %s (%s), but its leading JSON document parsed; using the "
        "salvaged store instead of an empty one. %s %s",
        auth_file, exc,
        "Corrupt file preserved at" if preserved else "A copy could NOT be preserved at",
        corrupt_path)
    return salvaged
