"""A process that outlived an update keeps one object per module when a package moves.

Such a process holds the modules it had loaded, with their state, under their old names. Code it
loads after the update imports the current names, and a second copy of a module would not see that
state (a notifier registered on the gate, a table of live sessions). A moved package's ``__init__``
calls :func:`rebind_loaded_modules` before anything imports its children. In a process started on
the current layout an old name is an alias of the current module, so nothing is rebound.
"""
from __future__ import annotations

import runpy
import sys
from pathlib import Path


def _current_name(name: str, moves: dict[str, str]) -> str:
    parts = name.split(".")
    for size in range(len(parts), 0, -1):
        old = ".".join(parts[:size])
        if old in moves:
            return moves[old] + name[len(old):]
    return name


def rebind_loaded_modules(package: str) -> None:
    """Bind each module this process loaded under an old name to its current name in ``package``."""
    from hermes_agent.compat.moves import MOVES as moves

    if not any(new == package or new.startswith(f"{package}.") for new in moves.values()):
        # This process read the table before the package moved; the tree it runs now has the rows.
        moves = runpy.run_path(str(Path(__file__).with_name("moves.py")))["MOVES"]
    moved_packages = tuple(f"{old}." for old, new in moves.items() if new == package)
    for name in [name for name in list(sys.modules) if name in moves or name.startswith(moved_packages)]:
        module, current = sys.modules[name], _current_name(name, moves)
        # An old-path file that is forwarding here right now is still being loaded: it is not a module
        # the process held. A package object keeps its old search path, so only its modules are rebound.
        held = not hasattr(module, "__path__") and not getattr(module.__spec__, "_initializing", False)
        if held and current.rpartition(".")[0] == package and current not in sys.modules:
            sys.modules[current] = module
            setattr(sys.modules[package], current.rpartition(".")[2], module)
