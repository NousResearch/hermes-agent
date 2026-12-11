"""Active write probes for mutating commands only. Never called by read-only check_all."""

import os
import stat
from contextlib import ExitStack
from pathlib import Path
from tempfile import mkstemp

from hermes_upgrade.engine.home import Installation, reserved
from hermes_upgrade.preflight.problem import Problem


def _probe(directory: Path) -> None:
    before = directory.stat()
    created = False
    try:
        with ExitStack() as cleanup:
            files = []
            for _ in range(2):
                fd, name = mkstemp(dir=directory, prefix='.hermes-upgrade-check-')
                created = True
                item = Path(name)
                cleanup.callback(item.unlink, missing_ok=True)
                os.close(fd)
                files.append(item)
            files[0].replace(files[1])
    finally:
        if created:
            os.utime(directory, ns=(before.st_atime_ns, before.st_mtime_ns))


def writability(installation: Installation) -> list[Problem]:
    """Exercise create/replace/unlink under the invocation lock, restoring directory mtime.

    Without a write set, cover existing home directories and resolved link parents.
    Never recursively probe unrelated external trees, or mutate retained backups.
    Directory ctime is kernel-owned; unlike mtime it cannot be restored.
    """
    pending = {home.path for home in installation.homes}
    visited = set()
    probes = set()
    blocked = set()
    while pending:
        directory = pending.pop()
        if directory in visited:
            continue
        visited.add(directory)
        probes.add(directory)
        try:
            for entry in directory.iterdir():
                if reserved(entry.name):
                    continue
                info = entry.lstat()
                if stat.S_ISLNK(info.st_mode) or entry.is_junction():
                    target = entry.resolve(strict=True)
                    probes.add(target if target.is_dir() else target.parent)
                elif stat.S_ISDIR(info.st_mode):
                    pending.add(entry)
        except OSError as exc:
            blocked.add(str(exc.filename or directory))
    work = installation.root / '.upgrade'
    if work.is_symlink() or work.is_junction():
        blocked.add(str(work))
    elif work.exists():
        probes.add(work)
        for name in ('lock', 'journal.jsonl', 'state.json'):
            path = work / name
            if path.is_symlink() or (path.exists() and (not path.is_file() or not os.access(path, os.W_OK))):
                blocked.add(str(path))
    for directory in sorted(probes):
        try:
            _probe(directory)
        except OSError:
            blocked.add(str(directory))
    return [Problem('not-writable', f'Cannot verify write access to {p}.', (p,)) for p in sorted(blocked)]
