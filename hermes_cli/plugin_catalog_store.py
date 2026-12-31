"""The shipped plugin catalog's parsed entry files, kept for the next process.

Every gateway start waits (up to its plugin-recovery head start) on a read of the whole in-tree catalog,
thousands of YAML files, and CLI plugin commands read it too. :func:`hermes_cli.plugin_catalog._read_yaml`
keeps each parse for the life of one process, keyed on the file's :func:`utils.file_cache_version`; this
store hands those same ``(signature, mapping)`` pairs to the next process, so an unchanged catalog is
parsed once per checkout instead of once per start. A file whose signature differs from the stored one is
parsed again, so the store only saves parses: it never serves a mapping a fresh parse would not give.
"""

from __future__ import annotations

import json
import logging
import threading
from collections.abc import Iterable, MutableMapping
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

STORE_NAME = "plugin-catalog-parsed.json"
_FORMAT = 1
# Catalog dir -> {file path: signature} as this process last read or wrote the store: a read that
# parsed nothing new (the usual start) writes nothing.
_known: dict[str, dict[str, tuple]] = {}
_lock = threading.Lock()


def store_path() -> Path:
    """One store for every profile: it holds only the checkout's own files, nothing a profile configures. Kept per
    profile home, the first process start of each profile parsed the whole catalog again."""
    from hermes_constants import get_default_hermes_root, get_hermes_home
    return get_default_hermes_root(home=get_hermes_home()) / "cache" / STORE_NAME


def _read(root: Path) -> dict[str, tuple[tuple, Any]]:
    """``{file path: (signature, mapping)}`` the store holds for *root*; empty when it is missing,
    unreadable, malformed, or written for another catalog dir."""
    try:
        doc = json.loads(store_path().read_bytes())
    except (OSError, ValueError):
        return {}
    if not isinstance(doc, dict) or doc.get("format") != _FORMAT or doc.get("root") != str(root):
        return {}
    files = doc.get("files")
    if not isinstance(files, dict):
        return {}
    return {str(root / name): (tuple(item[0]), item[1]) for name, item in files.items()
            if isinstance(item, list) and len(item) == 2 and isinstance(item[0], list)}


def adopt(root: Path, cache: MutableMapping[Path, tuple[tuple, Any]]) -> None:
    """Once per process and catalog dir: add the stored parses to *cache* (the caller holds its lock).
    An entry already in *cache* is this process's own parse and stays."""
    key = str(root)
    if key in _known:
        return
    held = _read(root)
    _known[key] = {path: signature for path, (signature, _data) in held.items()}
    for path, item in held.items():
        cache.setdefault(Path(path), item)


def _encode(root: Path, files: dict[str, list]) -> str:
    """The store document, holding only the entries that read back from JSON as the same mapping (a
    YAML date or a non-string key does not): checked once for the whole catalog, per file only on a miss."""
    def doc(held: dict[str, list]) -> str:
        return json.dumps({"format": _FORMAT, "root": str(root), "files": held})
    try:
        text = doc(files)
        if json.loads(text)["files"] == files:
            return text
    except (TypeError, ValueError):
        pass
    return doc({name: item for name, item in files.items() if _portable(item)})


def _portable(item: Any) -> bool:
    try:
        return json.loads(json.dumps(item)) == item
    except (TypeError, ValueError):
        return False


def save(root: Path, items: Iterable[tuple[Path, tuple[tuple, Any]]]) -> None:
    """Store *items* (``(path, (signature, mapping))`` for the files of *root* just read) when they differ
    from what the store last held. Best effort: a read-only or full home keeps parsing per process."""
    current = {str(path): item for path, item in items}
    signatures = {path: signature for path, (signature, _data) in current.items()}
    with _lock:
        if _known.get(str(root)) == signatures:
            return
        _known[str(root)] = signatures  # an entry JSON cannot hold must not rewrite the store every read
        text = _encode(root, {Path(path).name: [list(signature), data] for path, (signature, data) in current.items()})
        try:
            from utils import atomic_write_text
            target = store_path()
            target.parent.mkdir(parents=True, exist_ok=True)
            atomic_write_text(target, text, tmp_prefix=f".{STORE_NAME}.tmp-")
        except OSError as exc:
            logger.debug("Plugin catalog: could not store parsed entries: %s", exc)
