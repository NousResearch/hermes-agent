"""Language identity — endonym and script direction — for the first-party language ids, plus the picker list.

One Python table; ``apps/shared/src/i18n.ts`` ``LOCALE_ENDONYMS`` / ``RTL_LOCALES`` must agree for the
ids both sides know (the desktop lane's test checks the relationship). Only ``en`` is bundled in source; the other
first-party ids come from the official catalog language pack, installed on demand, or from the snapshot
of it a native build stages (``agent.i18n.pack_snapshot``), which lists them as ``bundled``. Other pack-only
languages take their endonym/rtl from the pack registration
(``PluginContext.register_locale(endonym=..., rtl=...)``) and fall back to the bare id.
"""

from __future__ import annotations

from typing import Iterable, TypedDict

from agent.i18n_layers import SURFACES


class LanguageOption(TypedDict):
    id: str
    endonym: str
    rtl: bool
    source: str
    surfaces: list[str]


# First-party id -> (endonym, rtl), bundled or offered. Keep sorted by id; ``en`` is listed first by ``language_options`` regardless.
BUNDLED_LANGUAGE_INFO: dict[str, tuple[str, bool]] = {
    "af": ("Afrikaans", False),
    "ar": ("العربية", True),
    "ca": ("Català", False),
    "cs": ("Čeština", False),
    "de": ("Deutsch", False),
    "el": ("Ελληνικά", False),
    "en": ("English", False),
    "es": ("Español", False),
    "fr": ("Français", False),
    "ga": ("Gaeilge", False),
    "he": ("עברית", True),
    "hu": ("Magyar", False),
    "it": ("Italiano", False),
    "ja": ("日本語", False),
    "ko": ("한국어", False),
    "nb": ("Norsk bokmål", False),
    "nn": ("Norsk nynorsk", False),
    "pl": ("Polski", False),
    "pt": ("Português", False),
    "pt-br": ("Português (Brasil)", False),
    "ru": ("Русский", False),
    "sv": ("Svenska", False),
    "th": ("ไทย", False),
    "tr": ("Türkçe", False),
    "uk": ("Українська", False),
    "vi": ("Tiếng Việt", False),
    "zh": ("简体中文", False),
    "zh-hant": ("繁體中文", False),
}

BUNDLED_SOURCE = "bundled"
OVERLAY_SOURCE = "overlay"
CATALOG_SOURCE = "catalog"


def describe_language(lang: str, *, pack: dict | None, overlay: bool, surfaces: Iterable[str],
                      bundled: bool = False, offered: Iterable[str] | None = None) -> LanguageOption:
    """One picker row. Precedence for endonym/rtl: first-party table → pack metadata → bare id / LTR.
    ``source`` names the highest layer that supplies the language (``plugin:<name>`` > ``catalog`` >
    ``overlay`` > ``bundled``): ``catalog`` means an official pack offers it but is not installed, so a
    picker installs before switching (an overlay alone does not hide the offer). ``surfaces`` are the
    surfaces some installed layer has strings for (``agent.i18n.language_surfaces``) plus, for an offer,
    the surfaces the pack declares, so a renderer can leave out a language it would only show in English."""
    known = BUNDLED_LANGUAGE_INFO.get(lang)
    endonym, rtl = known if known else ((pack or {}).get("endonym") or lang, bool((pack or {}).get("rtl")))
    surface_set = set(surfaces)
    if pack is not None:
        source = str(pack.get("source") or "plugin")
    elif overlay and offered is not None and set(offered).issubset(surface_set):
        source = OVERLAY_SOURCE
    elif offered is not None and not bundled:
        source = CATALOG_SOURCE
        surface_set.update(offered)
    elif overlay and not bundled:
        source = OVERLAY_SOURCE
    else:
        source = BUNDLED_SOURCE
    return {"id": lang, "endonym": endonym, "rtl": rtl, "source": source,
            "surfaces": [s for s in SURFACES if s in surface_set]}


def language_options() -> list[LanguageOption]:
    """``[{"id", "endonym", "rtl", "source", "surfaces"}, ...]`` for every supported language, ``en`` first then sorted
    by id — the list ``i18n.languages`` serves and every switcher renders (endonym only, no flags)."""
    from agent import i18n, i18n_layers
    from hermes_constants import get_hermes_home

    home = get_hermes_home()
    overlay_langs = i18n_layers.overlay_languages(home)
    bundled = set(i18n.bundled_languages())  # a staged pack snapshot's languages need no install
    surfaces = i18n.language_surfaces(str(home), for_picker=True)
    offered = i18n.offered_language_surfaces()
    return [
        describe_language(lang, pack=i18n_layers.pack_info(lang, home), overlay=lang in overlay_langs,
                          surfaces=surfaces.get(lang, ()), bundled=lang in bundled,
                          offered=offered.get(lang))
        for lang in i18n.supported_languages(str(home))
    ]


__all__ = ["BUNDLED_LANGUAGE_INFO", "CATALOG_SOURCE", "LanguageOption", "describe_language", "language_options"]