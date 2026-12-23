from hermes_upgrade.passes.api import Deviation, Variant

from . import sweep

ROUTINE = sweep.ROUTINE
# Owner ruling D6=A (2026-12-16): through 0.22.5 the sweep copies the root `.env` with
# `shutil.copy2`, which also copies its access and modification times; the engine has no utime, so
# the copy carries the bytes and the final 0600 mode but the time of the migration.
NO_TIMESTAMPS = Deviation(
    "D6",
    "A seeded profile .env gets the bytes and mode of the root .env but not its timestamps",
    "shutil.copy2 copies atime/mtime; the engine API has no utime (owner ruling D6=A, no timestamps)",
    "docs/catalogue/credentials.md:45",
)
# Original: the engine can stage external writes through links (DESIGN, Symlinks), but a
# missing profile file must not cause installation data to be exported to a new external file.
LOCAL_ONLY = Deviation(
    "HI-12",
    "Report rather than create a profile .env whose real destination is outside the installation",
    "The release follows the link even when that would export the root .env",
    "docs/catalogue/credentials.md:66",
)
# One implementation; the five catalogue cells differ in the roster filter and the content rule,
# which sweep selects by target (seed_profile_env_memory.roster and root_source). From 0.22.6 the
# sweep writes the placeholder header only, so the timestamp deviation stops there.
VARIANTS = tuple(
    Variant(ROUTINE, since, sweep.pending, run=sweep.run,
            deviations=(LOCAL_ONLY, NO_TIMESTAMPS) if since in ("0.20.0", "0.21.0", "0.21.4")
            else (LOCAL_ONLY,))
    for since in ("0.20.0", "0.21.0", "0.21.4", "0.22.6", "0.23.4")
)

__all__ = ["ROUTINE", "VARIANTS"]
