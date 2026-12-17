"""Pluggable languages (``methods_i18n.py``): the language list and the pack/overlay catalog layer a
renderer merges over its own bundled English. These and installation use ``profile`` so a multiplexed backend answers
for the profile whose overlay dir and ``display.language`` the client is showing.
"""

from __future__ import annotations

from .base import Params, Result, WireEnum
from .common import ProfileParams
from .registry import method

# ── shapes ────────────────────────────────────────────────────────────────────────────────────


class LocaleSurface(WireEnum):
    core = "core"
    tui = "tui"
    desktop = "desktop"


class LanguageOption(Result):
    """``agent.i18n_languages.language_options`` row. ``source`` is ``bundled``, ``catalog`` (downloadable), ``overlay`` or
    ``plugin:<name>`` — the highest layer that supplies the language. ``surfaces`` are the surfaces some
    layer has strings for; a renderer leaves out a language it does not bundle and that lacks its surface,
    since picking it would only show English."""

    id: str
    endonym: str
    rtl: bool
    source: str
    surfaces: list[LocaleSurface]


class I18nLanguagesResult(Result):
    languages: list[LanguageOption]


class I18nCatalogParams(ProfileParams):
    lang: str
    surface: LocaleSurface = LocaleSurface.core


class I18nCatalogResult(Result):
    """``messages`` is ONLY the pack + user-overlay layer for that surface (flat dotted keys); the
    client merges it over its bundled ``en``/``<lang>``. ``lang`` is the canonical id the request
    resolved to (``pt-BR`` → ``pt-br``; an unknown id resolves to ``en`` with an empty layer)."""

    lang: str
    surface: LocaleSurface
    messages: dict[str, str]


class I18nRestoreResult(Result):
    installed: bool


class I18nInstallParams(ProfileParams):
    lang: str


class I18nInstallResult(Result):
    """``lang`` is the canonical id now installed (``en`` installs nothing)."""

    lang: str


# ── methods ───────────────────────────────────────────────────────────────────────────────────

method("i18n.languages", params=ProfileParams, result=I18nLanguagesResult,
       doc="Available and downloadable languages, English first. Listing does not install packs.")
method("i18n.catalog", params=I18nCatalogParams, result=I18nCatalogResult,
       doc="Pack + overlay messages for one language and surface; the renderer merges them over its bundled catalog.")
method("i18n.restore", params=ProfileParams, result=I18nRestoreResult,
       doc="Restore only the server profile’s saved official language under its automatic install policy.")
method("i18n.install", params=I18nInstallParams, result=I18nInstallResult,
       doc="Install pinned official or community language data (no-op for en); the client then persists display.language.")
