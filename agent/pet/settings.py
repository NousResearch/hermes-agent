"""Effective pet settings — one shared pet, optional per-profile override.

The pet's installed sprites live in ONE shared store (``<root>/pets``, see
``agent.pet.store``) and its settings are GLOBAL by default: ``display.pet`` in
the root ``config.yaml`` (the default profile's home). Every profile inherits
that pet without a config block of its own, so "the pet" is one thing across
``hermes -p <profile>``, the TUI, the gateway and the desktop app.

A profile may still pin its own settings: any key present in that profile's
``display.pet`` block wins over the root value **key by key**. Writes follow the
same rule — a key that the profile already defines is updated in the profile
(a profile override stays an override), every other key lands in the root
config (the shared default). Removing the profile's block returns it to the
shared pet.

The two desktop-only extras live here too:

``click_action``
    What a click on the desktop pet does: ``"app"`` (default) opens/raises the
    Hermes Desktop window, ``"hud"`` opens the mini HUD window on the most
    recent session.
``terminal``
    Whether the CLI and TUI render the pet at all. ``false`` hides it in both
    terminal surfaces; the desktop mascot is unaffected.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from hermes_constants import get_hermes_home, hermes_home_key, profile_layout_root

PET_SECTION = "display.pet"
CLICK_ACTIONS = ("app", "hud")


def shared_pet_home(home: str | Path | None = None) -> Path:
    """Home that owns the shared pet store + the global ``display.pet`` block.

    The root home: a named profile's path (``<root>/profiles/<name>``) collapses
    to ``<root>``; the default profile already IS the root. Custom HERMES_HOME
    layouts resolve through :func:`profile_layout_root` so a plain root comes
    back as itself. ``home`` overrides the active profile home (callers that
    resolve their own home, e.g. the gateway change watcher).
    """
    return profile_layout_root(Path(home) if home is not None else get_hermes_home())


def _read_pet_block(home: Path) -> dict[str, Any]:
    """``display.pet`` as written in *home*'s config.yaml (no defaults), ``{}`` on any miss."""
    try:
        from hermes_cli.config_store import ConfigLayer, ConfigStore

        cfg = ConfigStore.for_home(home).read(ConfigLayer.RAW, backup=False)
    except Exception:  # health: allow BLE001 -- an unreadable config degrades to the shared defaults
        return {}
    display = cfg.get("display") if isinstance(cfg, dict) else None
    pet = display.get("pet") if isinstance(display, dict) else None
    return dict(pet) if isinstance(pet, dict) else {}


def _defaults() -> dict[str, Any]:
    """Shipped ``display.pet`` defaults (``config_defaults.DEFAULT_CONFIG``)."""
    try:
        from hermes_cli.config_defaults import DEFAULT_CONFIG

        display = DEFAULT_CONFIG.get("display")
        pet = display.get("pet") if isinstance(display, dict) else None
        return dict(pet) if isinstance(pet, dict) else {}
    except Exception:  # health: allow BLE001 -- pet is cosmetic; a defaults import hiccup must not break the surface
        return {}


def profile_pet_block(home: str | Path | None = None) -> dict[str, Any]:
    """The active profile's own ``display.pet`` block — ``{}`` for the shared home."""
    profile_home = Path(home) if home is not None else get_hermes_home()
    if hermes_home_key(profile_home) == hermes_home_key(shared_pet_home(profile_home)):
        return {}
    return _read_pet_block(profile_home)


def pet_config(home: str | Path | None = None) -> dict[str, Any]:
    """Effective ``display.pet``: defaults ← shared root block ← active profile block."""
    profile_home = Path(home) if home is not None else get_hermes_home()
    block = _read_pet_block(shared_pet_home(profile_home))
    block.update(profile_pet_block(profile_home))
    return {**_defaults(), **block}


def pet_terminal_enabled(cfg: dict[str, Any] | None = None) -> bool:
    """Whether terminal surfaces (CLI/TUI) render the pet — ``display.pet.terminal``, default true."""
    from utils import is_truthy_value

    block = pet_config() if cfg is None else cfg
    return is_truthy_value(block.get("terminal"), default=True)


def pet_click_action(cfg: dict[str, Any] | None = None) -> str:
    """Normalized ``display.pet.click_action`` — ``"app"`` (default) or ``"hud"``."""
    block = pet_config() if cfg is None else cfg
    action = str(block.get("click_action", "app") or "app").strip().lower()
    return action if action in CLICK_ACTIONS else "app"


def update_pet_config(**values: Any) -> bool:
    """Persist ``display.pet.*`` keys; each key goes where it already resolves from.

    A key the active profile's block defines is updated there (keeping the
    override local); any other key is written to the shared root config so all
    profiles follow it. Returns whether the write succeeded.
    """
    if not values:
        return True
    from hermes_cli.config_store import ConfigStore

    profile_home = get_hermes_home()
    shared_home = shared_pet_home()
    overrides = profile_pet_block()
    profile_writes: dict[str, Any] = {}
    shared_writes: dict[str, Any] = {}
    for key, value in values.items():
        target = profile_writes if key in overrides else shared_writes
        target[f"{PET_SECTION}.{key}"] = value
    try:
        if profile_writes and hermes_home_key(profile_home) != hermes_home_key(shared_home):
            ConfigStore.for_home(profile_home).patch_keys(set_keys=profile_writes)
        if shared_writes:
            ConfigStore.for_home(shared_home).patch_keys(set_keys=shared_writes)
    except Exception:  # health: allow BLE001 -- callers report the False (cosmetic setting; never raise mid-turn)
        return False
    return True


def pet_wire_extras(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """Non-sprite pet settings the desktop polls beside the sprite: click behavior + terminal toggle."""
    block = pet_config() if cfg is None else cfg
    return {"clickAction": pet_click_action(block), "terminal": pet_terminal_enabled(block)}
