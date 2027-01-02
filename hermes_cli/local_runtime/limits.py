"""User-configured ceilings for the managed llama.cpp runtime.

``local_runtime.vram_gb`` / ``local_runtime.ram_gb`` in config.yaml are hard ceilings in GiB.
0 (the default) keeps Hermes's automatic hardware budget. This module is deliberately tiny and
dependency-free so the hardware probe, preset planner and supervisor can all read it without
import cycles.
"""

from __future__ import annotations

_GIB = 1 << 30


def _configured_gib(key: str) -> int:
    try:
        from hermes_cli.config import load_config_readonly

        section = load_config_readonly().get("local_runtime")
    except Exception:  # health: allow BLE001 -- a broken config layer must not drop the auto budget
        return 0
    if not isinstance(section, dict):
        return 0
    try:
        value = float(section.get(key) or 0)
    except (TypeError, ValueError):
        return 0
    return int(value * _GIB) if value > 0 else 0


def vram_cap_bytes() -> int:
    """Ceiling on GPU memory the managed runtime may use, in bytes; 0 = automatic."""
    return _configured_gib("vram_gb")


def ram_cap_bytes() -> int:
    """Ceiling on host RAM the managed runtime may use, in bytes; 0 = automatic."""
    return _configured_gib("ram_gb")
