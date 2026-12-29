"""CLI launcher-name fallback for ``gateway.status`` when ``pm.environments`` predates ``cli_launcher_names``."""

from __future__ import annotations

from functools import cache
import importlib
from pathlib import Path
from typing import Callable


def resolve_cli_launcher_names() -> Callable[[], frozenset[str]]:
    """Return ``pm.environments.cli_launcher_names`` when available, else a v0.23.6-safe fallback."""
    pm_env = importlib.import_module("pm.environments")
    if (fn := getattr(pm_env, "cli_launcher_names", None)) is not None:
        return fn

    # v0.23.6 processes cache pm.environments at boot before cli_launcher_names existed,
    # but already expose cli_command_name(project_root) for named channel builds (e.g. hermes-canary).
    @cache
    def _legacy_cli_launcher_names() -> frozenset[str]:
        from hermes_cli._startup_fast import project_root_str
        try:
            name = pm_env.cli_command_name(Path(project_root_str())).lower()
        except (AttributeError, RuntimeError, ValueError, OSError):
            return frozenset({"hermes", "hermes.exe"})
        return frozenset({"hermes", "hermes.exe", name, f"{name}.exe"})

    return _legacy_cli_launcher_names
