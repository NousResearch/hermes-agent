from hermes_upgrade.lib.writers import since
from hermes_upgrade.passes.api import Variant
from hermes_upgrade.passes.left_core_memory import OFFLINE, SPLIT, reported, unreadable

from . import (
    since_0_21_6,
    since_0_21_7,
    since_0_22_0,
    since_0_22_5,
    since_0_22_6,
    since_0_23_1,
    since_0_23_5,
    since_0_23_6,
    since_1_0_0,
)

MODULES = (
    since_0_21_6,
    since_0_21_7,
    since_0_22_0,
    since_0_22_5,
    since_0_22_6,
    since_0_23_1,
    since_0_23_5,
    since_0_23_6,
    since_1_0_0,
)


__all__ = ["MODULES", "sweep", "tree_names"]


# plugins-defaults' data-only discovery (v1.0.x hermes_cli/plugin_identity.py), for the left-core pass
# (passes/left_core_memory.tree_identity, which also applies it at 0.23.6).
# Original: the names each plugin tree in this home answers to under `target`'s loader, by tree path.
def tree_names(home, target: str) -> dict[str, set[str]]:
    from types import SimpleNamespace

    from hermes_upgrade.routines.plugins_record_settled_defaults import identity

    return identity.installed(SimpleNamespace(home=home, target=target))


# Original: the release's sweep order at a target (its registry rows, mcp-serve omitted: never in use).
def sweep(target: str) -> tuple[str, ...]:
    return next((m.ROWS for m in reversed(MODULES) if since(target, m.SINCE)), ())


VARIANTS = tuple(
    Variant(
        m.ROUTINE,
        m.SINCE,
        unreadable(m.pending),
        run=reported(m.run),
        publishes=True,
        deviations=(OFFLINE, SPLIT) if "camofox" in m.ROWS else (OFFLINE,),
    )
    for m in MODULES
)
