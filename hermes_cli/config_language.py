"""``display.language`` validation and explicit selection — pluggable, on-demand languages.

The accepted set is ``agent.i18n.supported_languages()``: bundled catalogs ∪ the profile's overlay dir
∪ every loaded plugin language pack ∪ the packs the official catalog offers for download. Packs only
exist after discovery, and ``hermes config`` never imports ``model_tools`` (the usual discovery
trigger), so this runs ``discover_plugins()`` first — otherwise ``hermes config set display.language pl``
would refuse the very pack the user just installed.

Validation and listing never install. Only ``select_display_language`` — the explicit switch every CLI
surface (``hermes config set``, ``/language``, ``hermes setup language``) calls right before it writes
``display.language`` — runs ``ensure_language_pack`` for the canonical id. English never downloads.
"""

from __future__ import annotations

import logging
from typing import Optional

DISPLAY_LANGUAGE_KEY = "display.language"
_ENGLISH = "en"


def _refresh_language_layers() -> None:
    from agent.i18n import reset_language_cache
    try:
        from hermes_cli.plugins import discover_plugins
        discover_plugins()
    except Exception:
        logging.getLogger(__name__).warning("Language discovery failed; using local layers", exc_info=True)
    reset_language_cache()  # packs registered during discovery must be visible to this check


def resolve_display_language(value: str) -> Optional[str]:
    """Canonical id for *value* (alias/region-tolerant) or ``None`` when no layer supplies or offers it."""
    from agent.i18n import resolve_language_id
    _refresh_language_layers()
    return resolve_language_id(value)


def available_languages_text() -> str:
    """``id (Endonym)`` list for refusals and the ``/language`` / setup listings; never installs."""
    from agent.i18n import language_options
    return ", ".join(f"{opt['id']} ({opt['endonym']})" if opt["endonym"] != opt["id"] else opt["id"]
                     for opt in language_options())


def display_language_error(value: str) -> Optional[str]:
    """User-facing refusal for an unsupported ``display.language`` value, ``None`` when acceptable.
    Auto-detect (empty) is always accepted. Never installs."""
    if not str(value).strip():
        return None
    if resolve_display_language(value) is not None:
        return None
    return (f"✗ Unknown language {value!r} for {DISPLAY_LANGUAGE_KEY}. Available: "
            f"{available_languages_text()}.\n  Install a language pack plugin "
            "(hermes plugins install <pack>) or drop <HERMES_HOME>/locales/<id>.yaml to add one.")


class LanguageSelectionError(ValueError):
    """The explicit switch was refused; ``str()`` is the user-facing line. Nothing was written."""


def select_display_language(value: str) -> str:
    """Explicit switch: canonical id for *value* with its pack installed, ready to persist.

    Empty means auto-detect and returns ``""``. Raises ``LanguageSelectionError`` for an unknown
    language or a failed install — the caller must not write ``display.language`` then.
    """
    if not str(value).strip():
        return ""
    canonical = resolve_display_language(value)
    if canonical is None:
        raise LanguageSelectionError(display_language_error(value))
    if canonical != _ENGLISH:
        from hermes_cli.language_packs import ensure_language_pack
        try:
            ensure_language_pack(canonical)
        except Exception as exc:
            raise LanguageSelectionError(f"✗ Could not install language {canonical!r}: {exc}") from exc
        _refresh_language_layers()  # the freshly installed pack must be what t() renders next
    return canonical


__all__ = ["DISPLAY_LANGUAGE_KEY", "LanguageSelectionError", "available_languages_text",
           "display_language_error", "resolve_display_language", "select_display_language"]
