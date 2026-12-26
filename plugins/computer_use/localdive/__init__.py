"""Opt-in ``localdive`` computer-use provider.

Selected only when ``computer_use.backend`` is ``localdive``. The default
backend remains cua-driver. This package registers a ComputerUseProvider and
does not add a second model-facing toolset.
"""

from __future__ import annotations

import sys

from tools.computer_use.backend import ComputerUseBackend, ComputerUseProvider


class LocalDiveProvider(ComputerUseProvider):
    name = "localdive"
    display_name = "localdive (local grounding)"

    def create_backend(self, *, permission_mode: str) -> ComputerUseBackend:
        from tools.computer_use.localdive_backend import LocalDiveBackend
        return LocalDiveBackend(permission_mode=permission_mode)

    def is_available(self) -> bool:
        if sys.platform not in ("darwin", "win32", "linux"):
            return False
        from tools.computer_use.localdive_backend import LocalDiveBackend
        return LocalDiveBackend().is_available()

    def doctor(self) -> int:
        from tools.computer_use.localdive_client import resolve_command
        from tools.computer_use.localdive_config import load_localdive_settings
        settings = load_localdive_settings()
        print(f"localdive enabled: {settings.enabled}")
        print(f"localdive mode: {settings.mode}")
        print(f"localdive command: {settings.command}")
        found = resolve_command(settings.command)
        print(f"localdive executable: {found or 'not found'}")
        if not settings.enabled:
            print("Enable computer_use.localdive.enabled and set computer_use.backend: localdive.")
            return 1
        return 0 if found else 1


def register(ctx):
    ctx.register_computer_use_provider(LocalDiveProvider())
