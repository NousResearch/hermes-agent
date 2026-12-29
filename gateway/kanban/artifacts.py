"""Which files of a finished Kanban card the notifier may upload to the subscribed chats."""

from __future__ import annotations

import os
import re
from contextlib import suppress

from agent.file_safety import _CREDENTIAL_FILE_NAMES, is_credential_name
from gateway.kanban_watchers_common import logger
from gateway.platforms.base_log_safety import _log_safe_path

# Endings the credential globs also catch although the file holds no secret: templates and public keys.
_SECRET_FREE_SUFFIXES = (".example", ".sample", ".template", ".dist", ".defaults", ".pub")
# What the board puts into a repeated name: ``auth_1.json`` on completion, ``auth (1).json`` on attach.
# Two digits at most, so ``auth_2024.json`` stays an ordinary name.
_REPEAT_NUMBER = re.compile(r"(?:_[1-9][0-9]?| \([1-9][0-9]?\))(\.|$)")


def without_credential_files(paths: list[str]) -> list[str]:
    """``paths`` minus the files that are named, or link to a file named, like a credential; each skip is logged."""
    kept = []
    for path in paths:
        if any(_names_credential(os.path.basename(p), path) for p in (path, os.path.realpath(path))):
            logger.warning("kanban notifier: not uploading %s: its name marks a credential file", _log_safe_path(path))
        else:
            kept.append(path)
    return kept


def _names_credential(name: str, path: str) -> bool:
    """True for ``CREDENTIAL_NAME_GLOBS`` names and for a Hermes store's own name (``auth.json``) in any folder."""
    folded = name.casefold()
    if folded.endswith(_SECRET_FREE_SUFFIXES) or (folded.endswith(".key") and _is_zip(path)):
        return False
    stores = {os.path.basename(store) for store in _CREDENTIAL_FILE_NAMES}
    return any(n in stores or is_credential_name(n) for n in (folded, _REPEAT_NUMBER.sub(r"\1", folded)))


def _is_zip(path: str) -> bool:
    """A Keynote deck shares the private-key extension, but is a zip archive."""
    with suppress(OSError), open(path, "rb") as fh:
        return fh.read(4) == b"PK\x03\x04"
    return False
