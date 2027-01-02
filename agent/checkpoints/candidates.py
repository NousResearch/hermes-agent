"""Count the files a snapshot of a directory would stage, re-reading only directories that changed.

The count runs before every checkpoint. Creating, deleting or renaming an entry changes its
directory's timestamps, so an unchanged directory costs one ``stat`` instead of a listing.
Process-wide, because the gateway builds a new CheckpointManager for every turn.
"""

import fnmatch
import os
import re
import threading
import time
from functools import lru_cache
from typing import NamedTuple, Optional


class _Listing(NamedTuple):
    stamp: Optional[tuple[int, int, int, int]]  # None: an entry could not be classified, never reused
    files: int
    subdirs: Optional[tuple[str, ...]]  # None: reading stopped at the limit, ``files`` is a minimum


# A directory this recently changed may change again within one timestamp tick (2 s on FAT).
_SETTLE_NS = 2_000_000_000
# Full re-read this often, for filesystems that do not maintain directory timestamps.
_FULL_READ_EVERY_S = 300.0
_MAX_ROOTS = 8
_MAX_PATHS = 20_000  # remembered per root; folders past it are simply listed every time
_roots: dict[tuple, tuple[float, dict[str, _Listing]]] = {}
_roots_lock = threading.Lock()


@lru_cache(maxsize=1)
def _exclude_matchers(patterns: tuple[str, ...]) -> tuple[re.Pattern[str], re.Pattern[str]]:
    """Compile the case-sensitive basename globs: (any entry, directories only)."""
    def compile_group(directory_only: bool) -> re.Pattern[str]:
        parts = (fnmatch.translate(p.removesuffix("/")) for p in patterns if p.endswith("/") == directory_only)
        return re.compile("|".join(parts) or r"(?!)")  # an empty group matches nothing

    return compile_group(False), compile_group(True)


def _read(path: str, stamp: tuple[int, int, int, int], excludes: tuple[str, ...], room: int) -> _Listing:
    """List one directory, stopping at the first file past ``room``."""
    exclude, exclude_dir = _exclude_matchers(excludes)
    files, subdirs, kept_stamp = 0, [], stamp
    with os.scandir(path) as entries:
        for entry in entries:
            # Slash-less git patterns also apply to directories. A directory
            # symlink is staged as a file, even if its name matches 'build/'.
            if exclude.match(entry.name):
                continue
            try:
                is_dir = entry.is_dir(follow_symlinks=False)
            except OSError:  # os.walk treats an unclassifiable entry as a file; the error may pass
                is_dir, kept_stamp = False, None
            if is_dir:
                if not exclude_dir.match(entry.name):
                    subdirs.append(entry.path)
            else:
                files += 1
                if files > room:
                    return _Listing(kept_stamp, files, None)
    return _Listing(kept_stamp, files, tuple(subdirs))


def count_candidates(root: str, excludes: tuple[str, ...], limit: int, *, fresh: bool = False) -> int:
    """Number of candidate files below ``root``, or ``limit + 1`` as soon as there are more.

    ``fresh`` lists every directory again, for a decision a stale timestamp must not make.
    """
    key = (root, excludes, limit)
    now = time.monotonic()
    first_read, known = _roots.get(key, (now, {}))
    if fresh or now - first_read > _FULL_READ_EVERY_S:
        first_read, known = now, {}
    settled_before = time.time_ns() - _SETTLE_NS
    listings: dict[str, _Listing] = {}
    count, paths, pending = 0, 0, [root]
    while pending and count <= limit:
        path = pending.pop()
        try:
            st = os.stat(path)  # not lstat: a Windows junction is walked, so its target must be stamped
            stamp = (st.st_dev, st.st_ino, st.st_mtime_ns, st.st_ctime_ns)
            listing = known.get(path)
            if (listing is None or listing.stamp != stamp
                    or (listing.subdirs is None and count + listing.files <= limit)):
                listing = _read(path, stamp, excludes, limit - count)
        except OSError:
            continue  # an unreadable directory does not hide its siblings
        subdirs = listing.subdirs or ()
        size = 1 + len(subdirs)
        if (listing.stamp is not None and max(st.st_mtime_ns, st.st_ctime_ns) < settled_before
                and paths + size <= _MAX_PATHS):
            listings[path] = listing
            paths += size
        count += listing.files
        pending.extend(subdirs)
    with _roots_lock:
        _roots.pop(key, None)
        _roots[key] = (first_read, listings)
        while len(_roots) > _MAX_ROOTS:
            del _roots[next(iter(_roots))]
    return min(count, limit + 1)
