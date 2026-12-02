"""LRU + TTL audio cache under TTS_HUB_HOME/cache. Sensitive results are never stored."""

from __future__ import annotations

import dataclasses
import datetime
import json
import os
import shutil
import tempfile
import time
from pathlib import Path
from typing import Dict, Optional

INDEX_FILENAME = "cache_index.json"


@dataclasses.dataclass
class _Entry:
    filename: str
    size: int
    created_unix: float
    last_used_unix: float


class AudioCache:
    def __init__(self, root: Path, max_bytes: int, ttl_days: float) -> None:
        self.root = Path(root)
        self.max_bytes = max_bytes
        self.ttl_seconds = ttl_days * 86400
        self.root.mkdir(parents=True, exist_ok=True)
        self._index_path = self.root / INDEX_FILENAME
        self._entries: dict[str, _Entry] = {}
        self._load()

    def _load(self) -> None:
        if not self._index_path.is_file():
            return
        try:
            raw = json.loads(self._index_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return
        now = time.time()
        for key, val in raw.items():
            entry = _Entry(
                filename=val["filename"],
                size=int(val["size"]),
                created_unix=float(val["created_unix"]),
                last_used_unix=float(val["last_used_unix"]),
            )
            if (
                self.root / entry.filename
            ).is_file() and entry.last_used_unix >= now - self.ttl_seconds:
                self._entries[key] = entry

    def _save(self) -> None:
        raw = {key: dataclasses.asdict(entry) for key, entry in self._entries.items()}
        fd, tmp = tempfile.mkstemp(dir=str(self.root), suffix=".tmp")
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(raw, fh, ensure_ascii=False)
        os.replace(tmp, self._index_path)

    def _evict_locked_bytes(self) -> None:
        """Drop oldest-last-used entries (files + index rows) until under the cap."""
        while sum(entry.size for entry in self._entries.values()) > self.max_bytes:
            oldest_key = min(
                self._entries, key=lambda k: self._entries[k].last_used_unix
            )
            oldest = self._entries.pop(oldest_key)
            (self.root / oldest.filename).unlink(missing_ok=True)

    def get(self, key: str) -> Optional[Path]:
        entry = self._entries.get(key)
        if entry is None:
            return None
        path = self.root / entry.filename
        if not path.is_file() or entry.last_used_unix < time.time() - self.ttl_seconds:
            self._entries.pop(key, None)
            path.unlink(missing_ok=True)
            self._save()
            return None
        entry.last_used_unix = time.time()
        self._save()
        return path

    def put(self, key: str, src_path: Path, sensitive: bool = False) -> None:
        if sensitive:
            return
        src_path = Path(src_path)
        if not src_path.is_file():
            return
        size = src_path.stat().st_size
        if size > self.max_bytes:
            return
        filename = f"{key}{src_path.suffix or '.audio'}"
        shutil.copyfile(src_path, self.root / filename)
        now = time.time()
        self._entries[key] = _Entry(
            filename=filename, size=size, created_unix=now, last_used_unix=now
        )
        self._evict_locked_bytes()
        self._save()

    def clear_expired(self) -> None:
        cutoff = time.time() - self.ttl_seconds
        stale = [
            key for key, entry in self._entries.items() if entry.last_used_unix < cutoff
        ]
        for key in stale:
            (self.root / self._entries.pop(key).filename).unlink(missing_ok=True)
        if stale:
            self._save()

    def total_bytes(self) -> int:
        return sum(entry.size for entry in self._entries.values())

    def stats(self) -> dict[str, object]:
        oldest = min(
            (entry.created_unix for entry in self._entries.values()), default=None
        )
        return {
            "entries": len(self._entries),
            "bytes": self.total_bytes(),
            "max_bytes": self.max_bytes,
            "oldest": (
                datetime.datetime.fromtimestamp(oldest).isoformat(timespec="seconds")
                if oldest
                else None
            ),
        }
