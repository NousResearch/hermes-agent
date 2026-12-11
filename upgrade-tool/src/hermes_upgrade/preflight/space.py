"""Budget the stage and retained baseline on the filesystem of the upgrade workspace."""

import shutil
import stat
from fractions import Fraction
from math import ceil
from pathlib import Path

from hermes_upgrade.engine.home import SIDECARS, Installation, reserved
from hermes_upgrade.preflight.problem import Problem

_SMALL = {"config.yaml", ".env", "auth.json", "sessions/sessions.json"}
_STORES = tuple(ext + sidecar for ext in (".db", ".sqlite3") for sidecar in ("", *SIDECARS))


def estimate(installation: Installation) -> int:
    """Count stores and sidecars twice and other migration inputs once, excluding engine workspaces."""
    total = 0
    for home in installation.homes:
        pending = [(home.path, frozenset[Path]())]
        while pending:
            directory, ancestors = pending.pop()
            parents = ancestors | {directory.resolve()}
            for path in directory.iterdir():
                rel = path.relative_to(home.path).as_posix()
                if reserved(path.name) or (home.profile is None and rel == "profiles"):
                    continue
                if path.is_symlink() and any(reserved(n) for n in path.resolve().parts):
                    continue
                try:
                    info = path.stat()
                except FileNotFoundError:
                    if path.is_symlink():
                        continue
                    raise
                if stat.S_ISDIR(info.st_mode):
                    if path.resolve() not in parents:
                        pending.append((path, parents))
                elif stat.S_ISREG(info.st_mode):
                    if path.name.endswith(_STORES):
                        total += info.st_size * 2
                        # SQLite opens sidecars beside the resolved main file, not its alias.
                        if path.is_symlink() and path.suffix in {".db", ".sqlite3"}:
                            for suffix in SIDECARS:
                                try:
                                    total += Path(str(path.resolve()) + suffix).stat().st_size * 2
                                except FileNotFoundError:
                                    continue
                    elif rel in _SMALL or rel.startswith("cron/"):
                        total += info.st_size
    return total


def _free(path: Path) -> int:
    return shutil.disk_usage(path).free


def check(installation: Installation, estimated_bytes: int, margin: float = 0.10) -> list[Problem]:
    """Refuse if the workspace filesystem cannot accommodate the estimate plus the specified margin."""
    work = installation.root / ".upgrade"
    required = ceil(estimated_bytes * (1 + Fraction(str(margin))))
    try:
        try:
            available = _free(work)
        except FileNotFoundError:
            available = _free(installation.root)
    except OSError as exc:
        return [Problem("space-inconclusive", f"Check available space for {work}: {exc}.", (str(work),))]
    if available < required:
        return [
            Problem("insufficient-space", f"Free {required - available} more bytes for {work}.", (str(work),))
        ]
    return []
