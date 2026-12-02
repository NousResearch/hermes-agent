"""Whether a profile name refers to a given home: the path comparison behind ``profile_matches_home``.

Split out of ``hermes_cli.profiles`` (at its size cap), which re-exports both names; import them from
there. ``get_profile_dir`` is read from ``hermes_cli.profiles`` at call time, so a patched resolver
is honoured.
"""

from __future__ import annotations

from pathlib import Path


def resolved_profile_dir(name: str) -> Path | None:
    """*name*'s profile directory with symlinks resolved, the same target side
    :func:`profile_matches_home` compares, for callers that test one name against many homes.
    ``None`` for an invalid name."""
    try:
        from hermes_cli.profiles import get_profile_dir

        return Path(get_profile_dir(name)).expanduser().resolve(strict=False)
    except Exception:  # health: allow BLE001 -- an invalid or unresolvable name matches no home
        return None


def profile_matches_home(name: str, home: Path | None = None) -> bool:
    """True when *name* refers to the profile served from *home* (default: current home).

    Lets single-profile gateways decide whether a ``/p/<profile>/`` URL prefix is
    self-referential (safe on the bare route) or names a different profile, which must fail
    closed rather than silently resolve the owner's config. Invalid names return False."""
    try:
        from hermes_cli.profiles import get_profile_dir

        target = get_profile_dir(name)
        if home is None:
            from hermes_constants import get_hermes_home
            home = get_hermes_home()
        return Path(target).expanduser().resolve(strict=False) == Path(home).expanduser().resolve(strict=False)
    except Exception:  # health: allow BLE001 -- the predicate fails closed on any bad name or home
        return False
