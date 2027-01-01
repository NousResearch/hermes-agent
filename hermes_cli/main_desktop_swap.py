"""Stage-and-swap for an installed macOS ``Hermes.app``."""

import contextlib
import os
import shutil
import subprocess
from collections.abc import Callable
from pathlib import Path

_LSREGISTER = ("/System/Library/Frameworks/CoreServices.framework/Frameworks/"
               "LaunchServices.framework/Support/lsregister")


def _staging_dir(app: Path) -> Path:
    """Hidden folder beside *app*; ``mac_bundle_recover`` in ``scripts/desktop-update/posix.sh`` knows the name."""
    return app.parent / f".{app.name}.hermes-update-new"


def _discard_staged_bundle(app: Path) -> None:
    """Remove the staging folder of *app* and LaunchServices' record of the bundle copied into it."""
    staging = _staging_dir(app)
    if not os.path.lexists(staging):
        return
    if os.path.exists(_LSREGISTER):
        with contextlib.suppress(OSError, subprocess.SubprocessError):
            subprocess.run([_LSREGISTER, "-u", str(staging / app.name)], stdin=subprocess.DEVNULL,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=15, check=False)
    shutil.rmtree(staging, ignore_errors=True)


def discard_spent_staging(app: Path) -> None:
    """Remove the staging folder a swap left when it died after moving its copy into *app*."""
    if not os.path.lexists(_staging_dir(app) / app.name):
        _discard_staged_bundle(app)


def install_staged_bundle(rebuilt: Path, app: Path, copy: Callable[[Path, Path], object]) -> None:
    """Replace *app* with a copy of *rebuilt*. Raises ``OSError`` or ``CalledProcessError`` on failure."""
    staging = _staging_dir(app)
    staged = staging / app.name  # Spotlight can keep the name a bundle was copied under
    old = app.parent / f"{app.name}.hermes-update-old"
    shutil.rmtree(app.parent / f"{app.name}.hermes-update-new", ignore_errors=True)
    _discard_staged_bundle(app)
    staging.mkdir(mode=0o700, parents=True)
    try:
        copy(rebuilt, staged)
        _swap_in_new_macos_bundle(staged, app, old)
    finally:
        _discard_staged_bundle(app)


def _swap_in_new_macos_bundle(tmp: Path, target: Path, old: Path) -> None:
    """Move a staged macOS bundle into place without losing the old bundle."""
    moved_old = False
    if target.exists():
        try:
            target.rename(old)
        except OSError:
            shutil.rmtree(tmp, ignore_errors=True)
            raise
        moved_old = True

    try:
        tmp.rename(target)
    except OSError as install_error:
        rollback_error: OSError | None = None
        if moved_old:
            try:
                old.rename(target)
            except OSError as exc:
                rollback_error = exc
        shutil.rmtree(tmp, ignore_errors=True)
        if rollback_error is not None:
            raise OSError(
                f"installing the staged bundle failed and rollback remains at {old}: "
                f"{rollback_error}"
            ) from install_error
        raise

    shutil.rmtree(old, ignore_errors=True)
