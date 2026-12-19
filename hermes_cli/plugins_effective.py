"""Which copy of a plugin name is in effect: a user override, or the bundled copy it shadows (#125437 R).

A same-named user (or project) copy of a bundled plugin overrides it by design. When that copy fails to load,
for example an old copy left behind by an earlier install that calls code core no longer ships, it is simply
off in that process, as before. The failure is persisted, keyed by the copy's path, together with a fingerprint
of the copy's files. At the NEXT start, if the copy is unchanged, every consumer selects the bundled copy
instead: the plugin loader, dashboard discovery, rescans, the host-isolation mount and doctor all ask
:func:`use_bundled`. Editing the copy changes its fingerprint, so the copy gets tried again. A successful load of
the copy clears its record.

The answer is decided once per process. The records are read the first time anything asks, and each copy's
fingerprint is cached on its first decision. A failure inside a running process never swaps copies under it.
"""

from __future__ import annotations

from contextlib import suppress
import hashlib
import json
import logging
import os
from pathlib import Path
import threading

logger = logging.getLogger(__name__)

_LOCK = threading.Lock()
_STARTUP: dict[str, dict[str, dict]] = {}  # record file -> its records as this process first read them
_DECIDED: dict[tuple[str, str], bool] = {}  # (record file, record key) -> use the bundled copy


def _records_path() -> Path:
    from hermes_constants import get_default_hermes_root

    return Path(get_default_hermes_root()) / "plugin_override_failures.json"


def _key(kind: str, path: str | os.PathLike) -> str:
    return f"{kind}:{os.path.normcase(os.path.abspath(path))}"


def fingerprint(path: str | os.PathLike) -> str:
    """Path, size and mtime of every file of the copy (bytecode caches aside): any edit changes it."""
    root = Path(path)
    digest = hashlib.sha256()
    for directory, dirs, files in sorted(os.walk(root)):
        dirs[:] = sorted(d for d in dirs if d != "__pycache__")
        for name in sorted(files):
            if name.endswith((".pyc", ".pyo")):
                continue
            with suppress(OSError):
                stat = (Path(directory) / name).stat()
                digest.update(f"{os.path.relpath(Path(directory) / name, root)}\0{stat.st_size}\0{stat.st_mtime_ns}\n"
                              .encode("utf-8", "surrogateescape"))
    return digest.hexdigest()


def _read(path: Path) -> dict[str, dict]:
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return {}
    return {k: v for k, v in data.items() if isinstance(v, dict)} if isinstance(data, dict) else {}


def _write(path: Path, records: dict[str, dict]) -> None:
    with suppress(OSError):
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
        tmp.write_text(json.dumps(records, indent=2, sort_keys=True), encoding="utf-8")
        os.replace(tmp, path)


def use_bundled(kind: str, path: str | os.PathLike) -> bool:
    """True when the copy at *path* failed to load in an earlier process and is unchanged since: the bundled
    copy of its name is then in effect. ``kind`` is ``"agent"`` (plugin.yaml) or ``"dashboard"``."""
    records_path = _records_path()
    key = _key(kind, path)
    with _LOCK:
        startup = _STARTUP.setdefault(str(records_path), _read(records_path))
        decided = _DECIDED.get((str(records_path), key))
        if decided is None:
            record = startup.get(key)
            decided = record is not None and record.get("fingerprint") == fingerprint(path)
            _DECIDED[(str(records_path), key)] = decided
    return decided


def record_failure(kind: str, name: str, path: str | os.PathLike, error: str) -> None:
    """The user copy at *path* of the bundled plugin *name* failed to load. It stays off in this process, and the
    bundled copy is used from the next start while the copy is unchanged."""
    records_path = _records_path()
    with _LOCK:
        records = _read(records_path)
        records[_key(kind, path)] = {"kind": kind, "name": name, "path": str(path), "error": str(error)[:500],
                                     "fingerprint": fingerprint(path)}
        _write(records_path, records)
    logger.warning("%s", notice(records[_key(kind, path)]))


def record_success(kind: str, path: str | os.PathLike) -> None:
    """The user copy at *path* loaded: it no longer owes a fallback."""
    records_path = _records_path()
    with _LOCK:
        records = _read(records_path)
        if records.pop(_key(kind, path), None) is not None:
            _write(records_path, records)


def notice(record: dict) -> str:
    label = f"Dashboard plugin '{record.get('name')}'" if record.get("kind") == "dashboard" \
        else f"Plugin '{record.get('name')}'"
    return (f"{label}: your copy at {record.get('path')} failed to load ({record.get('error')}); Hermes will use "
            f"the built-in copy from the next start — remove or fix your copy to stop this.")


def notices() -> list[str]:
    """One line per recorded failure whose copy is still there unchanged (what doctor and the dashboard show)."""
    out = []
    for record in _read(_records_path()).values():
        path = record.get("path")
        if path and Path(path).is_dir() and record.get("fingerprint") == fingerprint(path):
            out.append(notice(record))
    return sorted(out)
