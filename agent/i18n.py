"""Lightweight i18n for Hermes' static user-facing strings (approval prompts, gateway replies, CLI, tips).

Catalogs are flat dotted-key mappings resolved through layers, top first:

1. the user overlay ``$HERMES_HOME/locales/<lang>.yaml`` of the current profile home (partial by design,
   so it corrects a pack instead of hiding it)
2. the current home's plugin language packs (``PluginContext.register_locale``; last registered wins),
   then its downloaded community data — ``agent.i18n_layers``
3. the bundled ``locales/<lang>.yaml``, then the official pack snapshot a native build may stage under
   ``locales/language-packs/`` (data only; see :class:`PackSnapshot`)
4. the same chain for ``en``
5. the bare key

Every layer may be partial. Language resolution: explicit ``lang=`` > ``HERMES_LANGUAGE`` >
``display.language`` > ``en``; any id that some layer supplies is accepted, so a pack-only language
(``pl``) works the moment its plugin loads. ``t()`` is a hot path: one cached merged dict per
``(home, lang)``, invalidated by :func:`reset_language_cache` (which every pack registration calls).
"""

from __future__ import annotations

import logging
import os
import threading
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from agent import i18n_layers
from agent.i18n_languages import language_options

logger = logging.getLogger(__name__)

# Bundled catalogs: English only. Every other first-party language ships as an official catalog pack
# installed on demand; ``supported_languages()`` is the live set (bundled ∪ overlay ∪ packs ∪ offered).
SUPPORTED_LANGUAGES: tuple[str, ...] = ("en",)
DEFAULT_LANGUAGE = "en"
# Catalog tiers that may offer a language pack, preferred first when several entries offer one language.
_OFFERING_TIERS: tuple[str, ...] = ("official", "community")

# Natural aliases so "chinese" / "zh-CN" / "jp" hit the right catalog instead of
# silently falling back to English. Bare "chinese" defaults to Simplified;
# Taiwan/HK/Macau tags route to the distinct Traditional catalog. pt-br shares
# the pt catalog unless a pack supplies a real pt-br one (a supplied id always wins over an alias; an
# alias whose target is not supplied falls back to the target's base).
_LANGUAGE_ALIASES: dict[str, str] = {
    "english": "en", "en-us": "en", "en-gb": "en",
    "chinese": "zh", "mandarin": "zh", "zh-cn": "zh", "zh-hans": "zh", "zh-sg": "zh",
    "traditional-chinese": "zh-hant", "traditional_chinese": "zh-hant",
    "zh-tw": "zh-hant", "zh-hk": "zh-hant", "zh-mo": "zh-hant",
    "japanese": "ja", "jp": "ja", "ja-jp": "ja",
    "german": "de", "deutsch": "de", "de-de": "de", "de-at": "de", "de-ch": "de",
    "spanish": "es", "español": "es", "espanol": "es", "es-es": "es", "es-mx": "es", "es-ar": "es",
    "french": "fr", "français": "fr", "france": "fr", "fr-fr": "fr", "fr-be": "fr", "fr-ca": "fr", "fr-ch": "fr",
    "ukrainian": "uk", "ukrainisch": "uk", "українська": "uk", "uk-ua": "uk", "ua": "uk",
    "turkish": "tr", "türkçe": "tr", "tr-tr": "tr",
    "afrikaans": "af", "af-za": "af",
    "korean": "ko", "한국어": "ko", "ko-kr": "ko",
    "italian": "it", "italiano": "it", "it-it": "it", "it-ch": "it",
    "irish": "ga", "gaeilge": "ga", "ga-ie": "ga",
    "portuguese": "pt", "português": "pt", "portugues": "pt",
    "pt-pt": "pt", "brazilian": "pt-br", "brasileiro": "pt-br", "português brasileiro": "pt-br",
    "russian": "ru", "русский": "ru", "ru-ru": "ru",
    "hungarian": "hu", "magyar": "hu", "hu-hu": "hu",
    "arabic": "ar", "العربية": "ar",
    "ar-sa": "ar", "ar-eg": "ar", "ar-ae": "ar", "ar-ma": "ar", "ar-dz": "ar",
    "norwegian": "nb", "no": "nb", "nb-no": "nb", "no-no": "nb", "bokmål": "nb", "bokmal": "nb", "norsk": "nb",
    "nynorsk": "nn", "nn-no": "nn",
    "czech": "cs", "čeština": "cs", "cestina": "cs", "cs-cz": "cs",
    "catalan": "ca", "català": "ca", "catala": "ca", "ca-es": "ca",
    "greek": "el", "ελληνικά": "el", "el-gr": "el",
    "hebrew": "he", "עברית": "he", "iw": "he", "he-il": "he",
    "vietnamese": "vi", "tiếng việt": "vi", "tieng viet": "vi", "vi-vn": "vi",
    "polish": "pl", "polski": "pl", "pl-pl": "pl",
    "swedish": "sv", "svenska": "sv", "sv-se": "sv",
    "thai": "th", "ไทย": "th", "th-th": "th",
}

# (home, lang) -> merged catalog (overlay over packs over community data over bundled). home -> supported tuple.
_catalog_cache: dict[tuple[str, str], dict[str, str]] = {}
_supported_cache: dict[str, tuple[str, ...]] = {}
_catalog_lock = threading.Lock()


def _locales_dir() -> Path:
    """Locale dir: ``HERMES_BUNDLED_LOCALES`` (sealed packaging, e.g. Nix) if it exists, else ``<repo-root>/locales``.

    The source path is returned even when missing so ``_load_bundled`` can log
    the path it looked at rather than raise.
    """
    override = os.getenv("HERMES_BUNDLED_LOCALES", "").strip()
    if override and Path(override).is_dir():
        return Path(override)
    if override:
        logger.warning(
            "HERMES_BUNDLED_LOCALES points to a non-directory path (%s); "
            "falling back to bundled/source locale resolution", override,
        )
    from hermes_cli._startup_fast import project_root_str
    return Path(project_root_str()) / "locales"


#: Where a native build stages the official language pack's DATA (``locales/*.yaml``, ``web/*.json``,
#: ``plugin.yaml``, ``LICENSE``) inside :func:`_locales_dir` so its languages work offline, first use included.
SNAPSHOT_DIRNAME = "language-packs"
_SNAPSHOT_MANIFEST_MAX_BYTES = 64 * 1024


@dataclass(frozen=True)
class PackSnapshot:
    """The staged official pack: its manifest ``name``/``version`` and the languages it declares
    (``provides_locales``) AND ships a core catalog for. Read as data only — nothing in it is imported,
    registered as a plugin or executed — and it sits at the bundled tier, so an enabled profile install
    of the pack (newer or not) and the user overlay both stay above it."""
    root: Path
    name: str
    version: str
    languages: frozenset[str]

    def contains(self, path: Path) -> bool:
        """*path* is a regular file whose real location is inside the snapshot (no symlink escape)."""
        try:
            return path.is_file() and path.resolve().is_relative_to(self.root.resolve())
        except OSError:
            return False

    def locale_file(self, lang: str, surface: str = i18n_layers.CORE_SURFACE) -> Path | None:
        if lang not in self.languages or surface not in i18n_layers.SURFACES:
            return None
        name = f"{lang}.yaml" if surface == i18n_layers.CORE_SURFACE else f"{lang}.{surface}.yaml"
        path = self.root / "locales" / name
        return path if self.contains(path) else None

    def web_catalog(self, lang: str) -> Path | None:
        """``web/<lang>.json`` (the dashboard catalog) for a snapshot language; the caller validates the data."""
        path = self.root / "web" / f"{lang}.json"
        return path if lang in self.languages and self.contains(path) else None


@lru_cache(maxsize=4)
def _snapshot_at(locales_dir: str) -> PackSnapshot | None:
    root = Path(locales_dir) / SNAPSHOT_DIRNAME
    manifest_path = root / "plugin.yaml"
    if not manifest_path.is_file():
        return None
    try:
        if manifest_path.stat().st_size > _SNAPSHOT_MANIFEST_MAX_BYTES:
            raise ValueError("plugin.yaml is too large")
        import hermes_yaml
        manifest = hermes_yaml.safe_load(manifest_path.read_text(encoding="utf-8-sig"))
        if not isinstance(manifest, dict) or not isinstance(manifest.get("name"), str) or not manifest["name"].strip():
            raise ValueError("plugin.yaml needs a name")
        declared = manifest.get("provides_locales")
        if not isinstance(declared, list):
            raise ValueError("plugin.yaml needs a provides_locales list")
    except Exception as exc:  # health: allow BLE001 -- a broken staged manifest (I/O, YAML) must never stop i18n
        logger.warning("Ignoring language pack snapshot %s: %s", root, exc)
        return None
    ids = {i18n_layers.normalize_language_id(item.get("id") if isinstance(item, dict) else item) for item in declared}
    probe = PackSnapshot(root, manifest["name"].strip(), str(manifest.get("version") or ""), frozenset())
    langs = frozenset(lang for lang in ids if lang != DEFAULT_LANGUAGE and i18n_layers.is_language_id(lang)
                      and probe.contains(root / "locales" / f"{lang}.yaml"))
    return PackSnapshot(probe.root, probe.name, probe.version, langs) if langs else None


def pack_snapshot() -> PackSnapshot | None:
    """The official pack snapshot staged under :func:`_locales_dir`, or ``None`` (source checkouts)."""
    return _snapshot_at(str(_locales_dir()))


def bundled_languages() -> tuple[str, ...]:
    """Languages shipped with this install: :data:`SUPPORTED_LANGUAGES` plus the staged pack snapshot's."""
    snapshot = pack_snapshot()
    return (*SUPPORTED_LANGUAGES, *sorted(snapshot.languages if snapshot else ()))


def snapshot_serves(lang: str, entry_name: str | None = None) -> bool:
    """True when the staged snapshot supplies *lang* (and, given *entry_name*, is that catalog entry's
    pack) — so switching to it needs no download."""
    snapshot = pack_snapshot()
    return bool(snapshot and lang in snapshot.languages and (entry_name is None or snapshot.name == entry_name))


def _current_home() -> str:
    from hermes_constants import get_hermes_home
    return str(get_hermes_home())


def installed_languages(home: str | None = None) -> tuple[str, ...]:
    """Languages some local layer supplies for the profile home (bundled ∪ user overlay ∪ its plugin packs),
    ``en`` first then sorted — what ``t()`` can render. Cached until :func:`reset_language_cache`."""
    home = home or _current_home()
    with _catalog_lock:
        cached = _supported_cache.get(home)
        if cached is not None:
            return cached
    langs = set(bundled_languages()) | i18n_layers.layered_languages(home)
    result = (DEFAULT_LANGUAGE, *sorted(langs - {DEFAULT_LANGUAGE}))
    with _catalog_lock:
        _supported_cache[home] = result
    return result


@dataclass(frozen=True)
class OfferedPack:
    """The catalog entry that offers one language: its name, tier and declared surfaces."""
    entry: str
    tier: str
    surfaces: tuple[str, ...]


@lru_cache(maxsize=1)
def offered_language_packs() -> dict[str, OfferedPack]:
    """Per language, the pinned, non-default in-tree catalog entry that explicitly declares it
    (``provides_locales`` / ``locale_surfaces``) — languages installable on demand. When entries overlap
    the better tier wins (official > community), then the first by file name. English is
    never offered: it is bundled and never downloads. The in-tree catalog only changes with the checkout,
    so this is read once per process, lazily (never at import, never from ``t()``)."""
    offered: dict[str, OfferedPack] = {}
    entries = [e for e in _language_pack_entries() if e.tier in _OFFERING_TIERS and not e.default and e.sha]
    for entry in sorted(entries, key=lambda e: _OFFERING_TIERS.index(e.tier)):  # stable: file order within a tier
        surfaces = tuple(s for s in i18n_layers.SURFACES if s in entry.locale_surfaces)
        for raw in entry.provides_locales:
            lang = i18n_layers.normalize_language_id(raw)
            if lang != DEFAULT_LANGUAGE and i18n_layers.is_language_id(lang):
                offered.setdefault(lang, OfferedPack(entry.name, entry.tier, surfaces))
    return dict(sorted(offered.items()))


def preinstalled_catalog_entries() -> tuple[str, ...]:
    """Official catalog entries this install already ships as the staged snapshot, so a marketplace
    need not offer them for install. Only a snapshot naming the reviewed official entry that offers its
    languages counts; a community entry is never covered."""
    snapshot = pack_snapshot()
    if snapshot is None:
        return ()
    official = {pack.entry for pack in offered_language_packs().values() if pack.tier == _OFFERING_TIERS[0]}
    return (snapshot.name,) if snapshot.name in official else ()


def offered_language_surfaces() -> dict[str, tuple[str, ...]]:
    """``{lang: surfaces}`` view of :func:`offered_language_packs`."""
    return {lang: pack.surfaces for lang, pack in offered_language_packs().items()}


def _language_pack_entries() -> list[Any]:
    # Catalog CI reserves this prefix for picker discovery so startup need not parse every plugin.
    from hermes_cli.plugin_catalog import load_catalog
    return load_catalog(pattern="hermes-lang*.yaml")


def supported_languages(home: str | None = None) -> tuple[str, ...]:
    """Every language a user may pick for the profile home: :func:`installed_languages` ∪ the languages
    official catalog packs offer, ``en`` first then sorted."""
    langs = set(installed_languages(home)) | offered_language_surfaces().keys()
    return (DEFAULT_LANGUAGE, *sorted(langs - {DEFAULT_LANGUAGE}))


@lru_cache(maxsize=4)
def _bundled_surfaces(locales_dir: str) -> frozenset[tuple[str, str]]:
    """``(lang, surface)`` for every bundled ``locales/<lang>[.<surface>].yaml`` and every snapshot catalog.
    Keyed by directory so a ``HERMES_BUNDLED_LOCALES`` switch re-scans; cleared with the other layer views
    by :func:`reset_language_cache`."""
    pairs = {(lang, surface) for lang, surface, _path in i18n_layers.scan_locale_dir(Path(locales_dir))}
    snapshot = _snapshot_at(locales_dir)
    if snapshot is not None:
        pairs.update((lang, surface) for lang, surface, path in i18n_layers.scan_locale_dir(snapshot.root / "locales")
                     if lang in snapshot.languages and snapshot.contains(path))
    return frozenset(pairs)


def language_surfaces(home: str | None = None, *, for_picker: bool = False) -> dict[str, tuple[str, ...]]:
    """Per language, the surfaces some layer has strings for (bundled ∪ user overlay ∪ plugin packs), in
    ``SURFACES`` order. An overlay file or pack that loaded no strings (empty, comment-only, unparseable)
    does not count. A renderer that bundles its own catalog for a language does not need this; for any
    other language a missing surface means that renderer would show English."""
    home = home or _current_home()
    # The picker already advertises the reviewed pack's declared surfaces before install.
    # Don't parse every file just to rediscover those same rows after install.
    declared: set[tuple[str, str]] = set()
    if for_picker:
        offers = offered_language_packs()
        declared = {(p.lang, p.surface) for p in i18n_layers.registered_packs(home)
                    if (offer := offers.get(p.lang)) and offer.tier == "official"
                    and p.source == f"plugin:{offer.entry}" and p.surface in offer.surfaces
                    and isinstance(p.messages, i18n_layers.DirectoryCatalog)}
    layered = {(lang, surface) for lang, surface in i18n_layers.overlay_surfaces(home) | i18n_layers.pack_surfaces(home)
               if (lang, surface) in declared or i18n_layers.overlay_layer(home, lang, surface)
               or i18n_layers.pack_layer(lang, surface, home)}
    pairs = _bundled_surfaces(str(_locales_dir())) | layered
    found: dict[str, set[str]] = {}
    for lang, surface in pairs:
        found.setdefault(lang, set()).add(surface)
    return {lang: tuple(s for s in i18n_layers.SURFACES if s in surfaces) for lang, surfaces in found.items()}


def resolve_language_id(value: Any, home: str | None = None) -> str | None:
    """Canonical supported id for a user-supplied value (code, alias, regional tag), or ``None`` when no
    layer supplies or offers it — the validation ``hermes config set display.language`` runs. An offered
    id is returned before its pack is installed; the caller installs it before switching."""
    return _match_language_id(value, supported_languages(home))


def installed_language_id(value: Any, home: str | None = None) -> str | None:
    """The installed id ``t()`` renders for *value* (alias/region-tolerant), ``None`` when it would show
    English for want of a layer. Local only: never reads the catalog."""
    return _match_language_id(value, installed_languages(home))


def complete_language_id(value: Any, home: str | None = None) -> str | None:
    """Like :func:`installed_language_id`, counting only layers that carry a whole language: bundled, the
    staged snapshot, a pack this home loaded or its community data. A user overlay never counts: it is
    a partial correction, and treating it as the language would leave every other string English."""
    home = home or _current_home()
    langs = set(bundled_languages()) | i18n_layers.pack_languages(home) | i18n_layers.community_languages(home)
    return _match_language_id(value, (DEFAULT_LANGUAGE, *sorted(langs - {DEFAULT_LANGUAGE})))


def _match_language_id(value: Any, supported: tuple[str, ...]) -> str | None:
    key = i18n_layers.normalize_language_id(value)
    if not key:
        return None
    if key in supported:
        return key
    alias = _LANGUAGE_ALIASES.get(key, key)
    # alias, then its base (``brazilian`` -> pt-br -> pt), then the typed id's base (region suffix stripped)
    return next((c for c in (alias, alias.split("-", 1)[0], key.split("-", 1)[0]) if c in supported), None)


def _normalize_lang(value: Any, home: str | None = None) -> str:
    """Map a user-supplied value to an installed code (any local layer), else the default. Offered but
    uninstalled languages render English anyway, so the hot path never reads the catalog."""
    return _match_language_id(value, installed_languages(home)) or DEFAULT_LANGUAGE


def _load_bundled(lang: str) -> dict[str, str]:
    """One bundled catalog (``<lang>`` or ``<lang>.<surface>``) flattened to dotted keys: the staged pack
    snapshot's file under core's own ``locales/<name>.yaml`` (empty dict on any failure — never crashes)."""
    base, _, surface = lang.partition(".")
    snapshot = pack_snapshot()
    snapshot_file = snapshot.locale_file(base, surface or i18n_layers.CORE_SURFACE) if snapshot else None
    merged = _parse_bundled(snapshot_file) if snapshot_file else {}
    path = _locales_dir() / f"{lang}.yaml"
    if path.is_file():
        merged.update(_parse_bundled(path))
    elif snapshot_file is None:
        logger.debug("i18n catalog missing for %s at %s", lang, path)
    return merged


def _parse_bundled(path: Path) -> dict[str, str]:
    try:
        return i18n_layers.parse_locale_file(path)
    except Exception as exc:  # health: allow BLE001 -- a broken shipped catalog falls back to English, never crashes
        logger.warning("Failed to load i18n catalog %s: %s", path, exc)
        return {}


def _flatten_into(node: Any, prefix: str, out: dict[str, str]) -> None:
    """Flatten a nested mapping into ``out`` (text leaves only)."""
    i18n_layers.flatten(node, prefix, out)


def _load_catalog(lang: str, home: str | None = None) -> dict[str, str]:
    """Merged catalog for ``lang`` in ``home`` (overlay > packs > community > bundled); cached per (home, lang)."""
    home = home or _current_home()
    key = (home, lang)
    with _catalog_lock:
        cached = _catalog_cache.get(key)
        if cached is not None:
            return cached
    merged = _load_bundled(lang)
    merged.update(i18n_layers.surface_catalog(home, lang))
    with _catalog_lock:
        _catalog_cache[key] = merged
    return merged


def surface_catalog(lang: str, surface: str = i18n_layers.CORE_SURFACE) -> dict[str, str]:
    """What ``i18n.catalog`` serves for one surface: overlay > packs > community > bundled
    ``locales/<lang>.<surface>.yaml``.

    The core surface omits the bundled layer (the Python renderer already has it); the TUI ships only an
    English catalog in-tree, so its bundled translations live in ``locales/<lang>.tui.yaml`` and ride
    along here."""
    lang = _normalize_lang(lang)
    merged: dict[str, str] = {}
    if surface != i18n_layers.CORE_SURFACE:
        merged.update(_load_bundled(f"{lang}.{surface}"))
    merged.update(i18n_layers.surface_catalog(_current_home(), lang, surface))
    return merged


@lru_cache(maxsize=8)
def _config_language_cached(hermes_home: str) -> str | None:
    """``display.language`` from config.yaml, read once per profile home (``t()`` is a hot path).
    Keyed by home so a multiplexed gateway serving several profiles doesn't freeze the first
    profile's language for every other profile."""
    try:
        from hermes_cli.config import load_config_readonly
        lang = (load_config_readonly().get("display") or {}).get("language")
        return _normalize_lang(lang, hermes_home) if lang else None
    except Exception as exc:
        logger.debug("Could not read display.language from config: %s", exc)
        return None


def reset_language_cache() -> None:
    """Invalidate cached language resolution, merged catalogs and every layer view (call after
    ``save_config`` changes ``display.language``, after a pack registers/unregisters, or after editing
    an overlay file)."""
    _config_language_cached.cache_clear()
    _bundled_surfaces.cache_clear()
    _snapshot_at.cache_clear()
    with _catalog_lock:
        _catalog_cache.clear()
        _supported_cache.clear()
    i18n_layers.clear_cache()


def _resolve_language(home: str) -> str:
    from agent.secret_scope import UnscopedSecretError, get_secret
    try:
        env_lang = get_secret("HERMES_LANGUAGE")
    except UnscopedSecretError:
        env_lang = os.environ.get("HERMES_LANGUAGE")  # unscoped default-profile path: environ IS its own value
    return _normalize_lang(env_lang, home) if env_lang else _config_language_cached(home) or DEFAULT_LANGUAGE


def get_language() -> str:
    """Resolve the active language using env > config > default order. ``HERMES_LANGUAGE`` is a
    per-profile ``.env`` value, so it is read through the secret scope: under multiplexing a raw
    environ read would impose the default profile's language on every other profile."""
    return _resolve_language(_current_home())


def t(key: str, lang: str | None = None, **format_kwargs: Any) -> str:
    """Translate a dotted catalog key to the active (or explicit ``lang``) language.

    ``format_kwargs`` are applied with ``str.format``. Falls back to English,
    then to the bare key; a format failure returns the unformatted string.
    """
    home = _current_home()
    target = _normalize_lang(lang, home) if lang else _resolve_language(home)
    value = _load_catalog(target, home).get(key)
    if value is None and target != DEFAULT_LANGUAGE:
        value = _load_catalog(DEFAULT_LANGUAGE, home).get(key)
    if value is None:
        logger.debug("i18n miss: key=%r lang=%r", key, target)
        value = key
    if not format_kwargs:
        return value
    try:
        return value.format(**format_kwargs)
    except (KeyError, IndexError, ValueError) as exc:
        logger.warning("i18n format failed for key=%r lang=%r kwargs=%r: %s", key, target, format_kwargs, exc)
        return value


__all__ = [
    "DEFAULT_LANGUAGE",
    "SNAPSHOT_DIRNAME",
    "SUPPORTED_LANGUAGES",
    "OfferedPack",
    "PackSnapshot",
    "bundled_languages",
    "complete_language_id",
    "get_language",
    "installed_language_id",
    "installed_languages",
    "language_options",
    "language_surfaces",
    "offered_language_packs",
    "offered_language_surfaces",
    "pack_snapshot",
    "preinstalled_catalog_entries",
    "reset_language_cache",
    "resolve_language_id",
    "snapshot_serves",
    "supported_languages",
    "surface_catalog",
    "t",
]
