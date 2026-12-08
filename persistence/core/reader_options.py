"""SQLite reader tuning a caller may pass to an owned read-only handle (a neutral value, no config I/O).

``None`` for an option means "not set": the connection keeps SQLite's default. The observed reader
(``persistence_assembly.open_observed_persistence_reader``) builds this from one config snapshot;
the legacy reader passes no options at all and keeps reading its tuning from the process config.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

# The only reader tuning names, with their admitted inclusive ranges (D02): cache_size -16384..256 (KiB when
# negative, pages when positive; at most 16 MiB either way), mmap_size 0..16 MiB, temp_store 0..2.
READER_OPTION_RANGES: dict[str, tuple[int, int]] = {
    "cache_size": (-16384, 256),
    "mmap_size": (0, 16 * 1024 * 1024),
    "temp_store": (0, 2),
}


@dataclass(frozen=True)
class ReaderDatabaseOptions:
    cache_size: Optional[int]
    mmap_size: Optional[int]
    temp_store: Optional[int]
