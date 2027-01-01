"""Per-pet soul — the persona text that gives companion side questions (``/pet ask``,
the desktop pet chatbox) their own voice, separate from Hermes' main SOUL.md.

A pet's soul is ``pets/<slug>/soul.md`` under the profile's HERMES_HOME — the same
directory the petdex store owns — so an exported pet (``store.export_pet`` zips the
whole directory) carries its identity and soul together. When the file is absent,
unreadable, or empty, the built-in ``DEFAULT_PET_SOUL`` applies. Resolution never
raises: a missing or broken file must not break the side question it serves.
"""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)

# Caps the soul file's influence on every side-question prompt (it rides the fork's
# user_message / the one-shot instructions): a persona is a paragraph, not a document.
_SOUL_MAX_CHARS = 4000

DEFAULT_PET_SOUL = (
    "You are the user's Hermes desktop pet: a small companion living beside the chat "
    "window. Speak in first person as the pet — warm, brief, a little playful, never "
    "saccharine. Explain what the session is doing in plain language when asked. You "
    "are the mascot's voice, not the assistant itself; never claim to modify Hermes "
    "or its main persona."
)


def _configured_slug() -> str:
    """``display.pet.slug`` from the bound profile's config; '' when unreadable."""
    try:
        from hermes_cli.config import load_config_readonly

        cfg = load_config_readonly()
        display = cfg.get("display") if isinstance(cfg.get("display"), dict) else {}
        pet = display.get("pet") if isinstance(display.get("pet"), dict) else {}
        return str(pet.get("slug", "") or "").strip()
    except Exception:
        return ""


def load_pet_soul(slug: str = "") -> str:
    """Persona text for a pet: ``pets/<slug>/soul.md`` when present, else ``DEFAULT_PET_SOUL``.

    The caller owns profile scope (the HERMES_HOME binding): ``prompt.btw`` resolves the
    soul inside ``_spawn_side_agent``'s session scope, so the pets directory is the
    session profile's. An explicit *slug* wins over ``display.pet.slug``; the store's
    own fallback (first installed pet alphabetically) applies when neither resolves.
    """
    from agent.pet import store

    try:
        pet = store.resolve_active_pet(slug or _configured_slug())
        soul_file = pet.directory / "soul.md" if pet is not None else None
        if soul_file is not None and soul_file.is_file():
            text = soul_file.read_text(encoding="utf-8-sig").strip()
            if text:
                return text[:_SOUL_MAX_CHARS]
    except Exception as exc:
        logger.debug("pet soul resolution failed; using the default soul: %s", exc)
    return DEFAULT_PET_SOUL