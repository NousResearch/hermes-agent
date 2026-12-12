"""Combine independent preflight checks in deterministic reporting order."""

from collections.abc import Iterable, Sequence
from pathlib import Path

from hermes_upgrade.engine.api import Migration
from hermes_upgrade.engine.external import ExternalLocation
from hermes_upgrade.engine.home import Installation
from hermes_upgrade.preflight import capabilities, externals, liveness, space
from hermes_upgrade.preflight.problem import Problem


def required_capabilities(migrations: Sequence[Migration]) -> frozenset[str]:
    """Until steps declare individual SQLite requirements, conservatively require all four."""
    return frozenset({'json', 'fts5', 'trigram', 'writable-schema'})


def check_all(
    installation: Installation, *, required_capabilities: frozenset[str], assume_stopped: bool,
    probe_dir: Path | None = None, external_files: Iterable[ExternalLocation] = (),
) -> list[Problem]:
    """Check liveness, SQLite and disk space in order; an operator override skips only liveness."""
    problems = [] if assume_stopped else liveness.check(installation, probe_dir=probe_dir)
    problems.extend(capabilities.check(required_capabilities))
    try:
        size = space.estimate(installation)
    except OSError as exc:
        path = str(exc.filename or installation.root)
        problems.append(
            Problem("space-inconclusive", f"Check access to {path} before estimating space.", (path,))
        )
    else:
        problems.extend(space.check(installation, size))
    problems.extend(externals.check(installation, external_files))
    return problems
