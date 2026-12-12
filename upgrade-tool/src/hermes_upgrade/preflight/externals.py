"""Read-only permission checks for declared, atomically replaced external files."""

import os
import stat
from collections.abc import Iterable
from pathlib import Path

from hermes_upgrade.engine.api import UpgradeError
from hermes_upgrade.engine.external import ExternalLocation, file_info, missing_parents, target
from hermes_upgrade.engine.home import Installation
from hermes_upgrade.preflight.problem import Problem


def _access(path: Path, mode: int) -> bool:
    if os.access in os.supports_effective_ids:
        return os.access(path, mode, effective_ids=True)
    return os.access(path, mode)


def check(installation: Installation, declarations: Iterable[ExternalLocation]) -> list[Problem]:
    """Check the permissions needed to retain a pre-image and rename a temporary sibling."""
    problems = []
    for entry in declarations:
        path = Path(entry.locations[0])
        try:
            real = target(path, installation)
            info = file_info(real)
            parents = list(missing_parents(real))
            ancestor = (parents[-1] if parents else real).parent
            if not _access(ancestor, os.W_OK | os.X_OK):
                raise PermissionError(f'cannot create entries in {ancestor}')
            if info is not None:
                # POSIX can replace a read-only inode in a writable parent. Windows cannot.
                required = os.R_OK | (os.W_OK if os.name == 'nt' else 0)
                if not _access(real, required):
                    raise PermissionError(f'cannot read or replace {real}')
                if os.name != 'nt':
                    directory = ancestor.stat()
                    if directory.st_mode & stat.S_ISVTX and os.geteuid() not in (
                        0, directory.st_uid, info.st_uid,
                    ):
                        raise PermissionError(f'cannot replace a foreign entry in {ancestor}')
        except (OSError, UpgradeError) as exc:
            problems.append(Problem('external-not-writable', f'{entry.id}: {exc}', (str(path),)))
    return problems
