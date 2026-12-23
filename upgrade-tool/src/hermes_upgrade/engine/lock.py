"""Process-scoped exclusive installation lock."""

import errno
import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from hermes_upgrade.engine.api import CommitAccessError, UpgradeError
from hermes_upgrade.lib.fsx import private_directory, remove_tree


class LockHeldError(UpgradeError):
    """Another invocation owns this installation."""


@contextmanager
def installation_lock(root: Path, *, create: bool = True) -> Iterator[None]:
    """Exclusively bind an invocation; mutating commands erase private probes left by crashes."""
    p = root / '.upgrade' / 'lock'
    if p.parent.is_symlink() or p.is_symlink():
        raise UpgradeError('unsafe lock path')
    # An existing but insecure workspace remains a security refusal, not an
    # inability to create the workspace in a restricted installation root.
    missing = create and not p.parent.exists()
    try:
        private_directory(p.parent, create=create)
    except PermissionError as exc:
        if not missing:
            raise
        raise CommitAccessError(f'cannot access upgrade workspace: {p.parent}: {exc}') from exc
    if not create and not p.exists():
        yield
        return
    with p.open('a+b' if create else 'rb') as f:
        if create and os.name != 'nt':
            os.fchmod(f.fileno(), 0o600)
        try:
            if os.name == 'nt':
                import msvcrt

                f.seek(0)
                msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            if exc.errno not in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
                raise
            raise LockHeldError(str(p)) from exc
        if create:
            probe = p.parent / 'probe'
            private_directory(probe, create=False)
            for directory, _, _ in probe.walk():
                private_directory(directory, create=False)
            remove_tree(probe)
        yield
