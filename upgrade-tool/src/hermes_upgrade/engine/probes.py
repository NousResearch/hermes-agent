"""Private scratch for reads that must not create even a workspace in a home."""

import os
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from hermes_upgrade.engine.home import Installation


def outside(installation: Installation, probe_dir: Path | None) -> Path:
    """Resolve before creating anything; tempfile may itself write when discovering defaults."""
    if probe_dir is None:
        if tempfile.tempdir is not None:
            probe_dir = Path(os.fsdecode(tempfile.tempdir))
        else:
            configured = next((os.environ[k] for k in ('TMPDIR', 'TEMP', 'TMP') if os.getenv(k)), None)
            probe_dir = Path(configured or tempfile.gettempdir())
    parent = probe_dir.resolve(strict=True)
    if any(parent.is_relative_to(h.path) for h in installation.homes):
        raise ValueError(f'select a temporary directory outside the installation instead of {parent}')
    return parent
