"""When a supervised long-lived service should restart to let go of a superseded dependency generation.

Every Hermes process leases the dependency generation it boots on (``pm.environments.activate_dependencies``),
and an in-process adoption (``pm.environments_adopt.adopt``) keeps that lease while it takes one on the new
generation. Nothing moves a running process off a generation, so a service that runs for weeks (the
container's dashboard, a supervised gateway) pins every generation it booted on or adopted, and the
collector (``hermes_cli.runtime_state.collect_generations``) can never reclaim any of them. Each is a
full virtualenv (1.5-2 GB with the usual extras), so a few plugin installs fill a hosted volume.

A service whose supervisor restarts it polls :func:`superseded_reason` and, once it is provably idle,
exits; the supervisor starts it again on the committed selection, and :func:`collect_unused` in the
new process reclaims what the old one pinned. Every uncertain read (unreadable selection, a publication
or update in flight) answers "stay".
"""

from __future__ import annotations

import logging
from pathlib import Path

from hermes_cli.runtime_state import collect_generations, held_generations
from pm.environments import install_state_dir, selected_venv

log = logging.getLogger(__name__)


def superseded_generations(project_root: Path) -> list[Path]:
    """Generations of *project_root* this process leases that the install no longer selects."""
    environments = (install_state_dir(project_root) / "environments").resolve()
    held = [generation for generation in held_generations() if generation.parent.resolve() == environments]
    if not held:
        return []
    try:
        if (install_state_dir(project_root) / "publication.json").exists():
            return []  # a publication is mid-commit (or awaits recovery): its selection may still roll back
        selected = selected_venv(project_root).parent.resolve()
    except (OSError, RuntimeError, ValueError):
        return []
    return [generation for generation in held if generation.resolve() != selected]


def _update_in_progress(project_root: Path) -> bool:
    try:
        from hermes_cli.update_lock import update_in_progress

        return update_in_progress(project_root)
    except Exception:  # health: allow BLE001 -- an unreadable update lock cannot prove the swap is over
        log.debug("update lock unreadable; treating as an update in progress", exc_info=True)
        return True


def superseded_reason(project_root: Path) -> str | None:
    """Why this process should restart to release a superseded generation, or None to stay up.

    None while an update owns the tree: a restart then could boot half-swapped code.
    """
    generations = superseded_generations(project_root)
    if not generations or _update_in_progress(project_root):
        return None
    names = ", ".join(sorted(generation.name for generation in generations))
    return (f"this process still pins dependency generation(s) {names}, which the install no longer "
            f"selects; restarting so its supervisor boots the selected one and the old one can be reclaimed")


def collect_unused(project_root: Path) -> list[Path]:
    """Best-effort generation collection for a service or pre-build maintenance pass.

    Reclaims unused application dependency generations and unused PM runtime generations,
    keeping each collector's own rules (selected, leased, legacy and day-young generations stay)
    and never raising: reclaiming space must not take a service down or block a sync.
    """
    from pm.runtime import collect_runtime_generations

    removed: list[Path] = []
    try:
        removed.extend(collect_generations(project_root, wait=False))
    except (OSError, RuntimeError, ValueError):
        log.warning("dependency generation collection failed", exc_info=True)
    try:
        removed.extend(collect_runtime_generations(install_state_dir(project_root) / "pm-runtime"))
    except (OSError, RuntimeError, ValueError):
        log.warning("PM runtime generation collection failed", exc_info=True)
    if removed:
        log.info("collected %d unused generation(s): %s", len(removed),
                 ", ".join(sorted(generation.name for generation in removed)))
    return removed
