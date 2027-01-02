"""Which files of a finished Kanban card the notifier may upload to the subscribed chats."""

from __future__ import annotations

import os
import re
from contextlib import suppress

from agent.file_safety import _CREDENTIAL_FILE_NAMES, is_credential_name
from gateway.kanban_watchers_common import logger
from gateway.platforms.base import MEDIA_DELIVERY_EXTS, SUPPORTED_DOCUMENT_TYPES
from gateway.platforms.base_kanban_media import _kanban_attachment_roots, _kanban_board_dirs, _kanban_root
from gateway.platforms.base_log_safety import _log_safe_path

# Endings the credential globs also catch although the file holds no secret: templates and public keys.
_SECRET_FREE_SUFFIXES = (".example", ".sample", ".template", ".dist", ".defaults", ".tmpl", ".tpl", ".j2", ".jinja2", ".pub")
# What the board puts into a repeated name: ``auth_1.json`` on completion, ``auth (1).json`` on attach.
# A numbered copy stored again gets another one: ``auth_1 (1).json``. ``_N`` has two digits at most, so
# ``auth_2024.json`` stays an ordinary name.
_REPEAT_NUMBER = re.compile(r"(?:_[1-9][0-9]?| \([1-9][0-9]*\))+(\.|$)")
# Source files and diagrams a project commonly calls ``env``; the gateway's own lists cover the documents.
_SOURCE_SUFFIXES = (".js", ".mjs", ".cjs", ".jsx", ".tsx", ".go", ".rs", ".rb", ".ipynb", ".php", ".java", ".kt", ".sql", ".drawio")
# ``envelope.json``, ``environment.py``: ``env`` is only the start of a longer word, unlike in ``env.prod`` or ``envrc_1``.
_LONGER_ENV_WORD = re.compile(r"env(?!rc(?![a-z]))[a-z]")


def without_credential_files(paths: list[str]) -> list[str]:
    """``paths`` minus the files that are named, or link to a file named, like a credential; each skip is logged."""
    kept = []
    for path in paths:
        real = os.path.realpath(path)
        if any(_names_credential(name, path) for name in (os.path.basename(path), os.path.basename(real), _undotted(real))):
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


def _undotted(real: str) -> str:
    """The dotted name an attachment may have had, or ``""``: attaching stores ``.env`` as ``env``. Elsewhere on disk a
    file called ``npmrc`` is just that. ``env.md`` and ``env.js`` are taken for the document or source they look like."""
    name = os.path.basename(real).casefold()
    if name.startswith("env") and (
            _LONGER_ENV_WORD.match(name) or name.endswith((*MEDIA_DELIVERY_EXTS, *SUPPORTED_DOCUMENT_TYPES, *_SOURCE_SUFFIXES))):
        return ""
    # Wider than the folders uploads are allowed from: a board named on attach outranks a pinned folder, and a board can
    # be a link.
    roots = [*_kanban_attachment_roots(), *(d / "attachments" for d in (_kanban_root() / "kanban", *_kanban_board_dirs()))]
    return f".{name}" if any(real.startswith(os.path.join(os.path.realpath(root), "")) for root in roots) else ""


def _is_zip(path: str) -> bool:
    """A Keynote deck shares the private-key extension, but is a zip archive."""
    with suppress(OSError), open(path, "rb") as fh:
        return fh.read(4) == b"PK\x03\x04"
    return False
