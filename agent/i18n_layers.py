"""Catalog layers above the bundled ``locales/`` tree: plugin language packs and the user overlay.

A language pack is per-language and multi-surface: ``<lang>.yaml`` (core, read by ``agent.i18n.t``),
``<lang>.tui.yaml`` and ``<lang>.desktop.yaml`` (opaque to Python: parsed, flattened, served to the
renderers over ``i18n.catalog``). Every layer is a flat ``{dotted.key: text}`` mapping and may be
PARTIAL — it only carries the keys it overrides.

Three layers live here, top first:

- **user overlay** — ``$HERMES_HOME/locales/<lang>[.<surface>].yaml`` of the *current* profile home. It
  sits ON TOP of the packs: it is partial by design (a few corrected strings), so it must never hide
  the pack underneath it;
- **packs** — registered by plugins through ``PluginContext.register_locale`` (last registered wins).
  A registration belongs to the profile home it was made in (plugin discovery binds the manager's
  home), and every read is filtered to the reading home: one process serving profiles A and B never
  shows B the pack only A installed;
- **community data** — ``<home>/cache/community-locales/<lang>.json`` (a data-only community pack).

Merged views are cached per ``(home, lang, surface)``; :func:`clear_cache` (called by
``agent.i18n.reset_language_cache``) drops them, and every pack mutation resets the facade's caches
so the next ``t()`` sees the new layer.
"""

from __future__ import annotations

import logging
import re
import threading
from dataclasses import dataclass, field
from functools import cached_property, lru_cache
from itertools import count
from pathlib import Path
from typing import Any, Iterator, Mapping

logger = logging.getLogger(__name__)

CORE_SURFACE = "core"
SURFACES: tuple[str, ...] = (CORE_SURFACE, "tui", "desktop")

# ``en``, ``zh-hant``, ``pt-br``, ``sr-latn-rs``: lowercase language subtag + optional region/script parts.
_LANGUAGE_ID_RE = re.compile(r"^[a-z]{2,3}(-[a-z0-9]{2,8})*$")
# ``pl.yaml`` -> (pl, core); ``pl.tui.yaml`` -> (pl, tui). Anything else in a locales dir is ignored.
_LOCALE_FILE_RE = re.compile(r"^(?P<lang>[a-z]{2,3}(?:-[a-z0-9]{2,8})*)(?:\.(?P<surface>[a-z]+))?\.ya?ml$")


def normalize_language_id(value: Any) -> str:
    """Canonical spelling of a language id: lowercase, ``_`` -> ``-``, surrounding whitespace dropped."""
    return str(value).strip().lower().replace("_", "-") if isinstance(value, str) else ""


def is_language_id(value: Any) -> bool:
    return bool(_LANGUAGE_ID_RE.match(normalize_language_id(value)))


# ── parsing ───────────────────────────────────────────────────────────────────────────────────


def flatten(node: Any, prefix: str = "", out: dict[str, str] | None = None) -> dict[str, str]:
    """Nested mapping -> ``{dotted.key: text}``. Non-string, non-mapping leaves are dropped (catalogs are
    text-only); :func:`non_text_leaves` reports them for the validator."""
    flat: dict[str, str] = {} if out is None else out
    if isinstance(node, Mapping):
        for key, value in node.items():
            flatten(value, f"{prefix}.{key}" if prefix else str(key), flat)
    elif isinstance(node, str):
        flat[prefix] = node
    return flat


def non_text_leaves(node: Any, prefix: str = "") -> list[str]:
    """Dotted paths of leaves that are neither text nor a mapping (numbers, lists, booleans, nulls)."""
    if isinstance(node, Mapping):
        found: list[str] = []
        for key, value in node.items():
            found.extend(non_text_leaves(value, f"{prefix}.{key}" if prefix else str(key)))
        return found
    return [] if isinstance(node, str) else [prefix or "<root>"]


def parse_locale_file(path: Path) -> dict[str, str]:
    """Parse one locale YAML into a flat catalog. Raises on unreadable/unparseable input or a non-mapping
    document — the strict form for registration and validation."""
    import hermes_yaml as yaml
    data = yaml.safe_load(path.read_text(encoding="utf-8-sig"))
    return _catalog_mapping(path, data)


def _catalog_mapping(path: Path, data: Any) -> dict[str, str]:
    if data is None:
        return {}
    if not isinstance(data, Mapping):
        raise ValueError(f"{path}: top level must be a mapping, got {type(data).__name__}")
    return flatten(data)


def load_locale_source(source: Any) -> dict[str, str]:
    """``register_locale`` input -> flat catalog: a mapping (nested or already flat) is flattened; a path
    is parsed with :func:`parse_locale_file`."""
    if isinstance(source, Mapping):
        return flatten(source)
    if isinstance(source, (str, Path)):
        return parse_locale_file(Path(source))
    raise TypeError(f"locale source must be a mapping or a path to a YAML file, got {type(source).__name__}")


def scan_locale_dir(directory: Path) -> list[tuple[str, str, Path]]:
    """``(lang, surface, path)`` for every ``<lang>[.<surface>].yaml`` under *directory* (sorted; empty when
    the directory is missing). Unknown surfaces are reported so a typo like ``pl.tiu.yaml`` is visible."""
    directory = Path(directory)
    if not directory.is_dir():
        return []
    found: list[tuple[str, str, Path]] = []
    for path in sorted(directory.iterdir()):
        match = _LOCALE_FILE_RE.match(path.name)
        if match is None or not path.is_file():
            continue
        surface = match.group("surface") or CORE_SURFACE
        if surface not in SURFACES:
            logger.warning("Ignoring locale file %s: unknown surface %r (expected one of %s)",
                           path, surface, ", ".join(SURFACES))
            continue
        found.append((match.group("lang"), surface, path))
    return found


# ── plugin packs ──────────────────────────────────────────────────────────────────────────────


class DirectoryCatalog(Mapping[str, str]):
    """Snapshot a pack file at registration, but parse only surfaces actually used.

    Parsing every language during discovery can exhaust the plugin load deadline.
    Keeping the bytes also prevents a later plugin update mixing two versions.
    """

    def __init__(self, path: Path) -> None:
        self.path = path
        self._data = path.read_bytes()

    @cached_property
    def _messages(self) -> dict[str, str]:
        import hermes_yaml

        try:
            return _catalog_mapping(self.path, hermes_yaml.safe_load(self._data.decode("utf-8-sig")))
        except Exception as exc:
            logger.warning("Skipping broken locale file %s: %s", self.path, exc, exc_info=True)
            return {}

    def __getitem__(self, key: str) -> str:
        return self._messages[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._messages)

    def __len__(self) -> int:
        return len(self._messages)


@dataclass(frozen=True)
class PackEntry:
    """One registered pack layer. ``token`` orders registrations; the last one registered wins.
    ``home`` is the ``hermes_home_key`` of the profile home that registered it."""

    lang: str
    surface: str
    messages: Mapping[str, str]
    source: str
    endonym: str | None = None
    rtl: bool = False
    token: int = field(default=0, compare=False)
    home: str = ""


_lock = threading.RLock()
_tokens = count(1)
_packs: list[PackEntry] = []
_pack_cache: dict[tuple[str, str, str], dict[str, str]] = {}
_overlay_cache: dict[tuple[str, str, str], dict[str, str]] = {}
_overlay_files_cache: dict[str, frozenset[tuple[str, str]]] = {}


def _reset_facade() -> None:
    from agent.i18n import reset_language_cache  # lazy: the facade imports this module
    reset_language_cache()


def _home_key(home: Path | str | None) -> str:
    """The registry key of *home* (the active home when ``None``): the same ``hermes_home_key`` the
    per-profile plugin managers use, so a pack and its reader agree on whose home it is."""
    from hermes_constants import get_hermes_home, hermes_home_key
    return hermes_home_key(Path(home) if home is not None else Path(get_hermes_home()).absolute())


def register_pack(lang: str, surface: str, messages: Mapping[str, str], *, source: str,
                  endonym: str | None = None, rtl: bool = False, home: Path | str | None = None) -> PackEntry:
    """Add a pack layer for ``(lang, surface)`` owned by *home* (default: the active home, which plugin
    discovery binds to the manager's home); later registrations shadow earlier ones key by key."""
    lang_id = normalize_language_id(lang)
    if not is_language_id(lang_id):
        raise ValueError(f"invalid language id {lang!r} (expected e.g. 'pl', 'pt-br', 'zh-hant')")
    if surface not in SURFACES:
        raise ValueError(f"unknown locale surface {surface!r} (expected one of {', '.join(SURFACES)})")
    snapshot = messages if isinstance(messages, DirectoryCatalog) else dict(messages)
    owner = _home_key(home)
    entry = PackEntry(lang_id, surface, snapshot, source, endonym or None, bool(rtl), next(_tokens), owner)
    with _lock:
        _packs.append(entry)
    _reset_facade()
    logger.debug("i18n pack registered: %s/%s from %s for %s", lang_id, surface, source, owner)
    return entry


def unregister_pack(entry: PackEntry) -> bool:
    """Drop one registration (``PluginRegistration`` release). ``False`` when it was already gone."""
    with _lock:
        try:
            _packs.remove(entry)
        except ValueError:
            return False
    _reset_facade()
    return True


def registered_packs(home: Path | str | None = None) -> tuple[PackEntry, ...]:
    """The pack registrations *home* (default: the active home) owns, oldest first."""
    key = _home_key(home)
    with _lock:
        return tuple(entry for entry in _packs if entry.home == key)


def pack_layer(lang: str, surface: str = CORE_SURFACE, home: Path | str | None = None) -> dict[str, str]:
    """Merged messages of *home*'s packs for ``(lang, surface)`` in registration order (last wins); cached."""
    owner = _home_key(home)
    key = (owner, lang, surface)
    with _lock:
        cached = _pack_cache.get(key)
        if cached is not None:
            return cached
        merged: dict[str, str] = {}
        for entry in _packs:
            if entry.home == owner and entry.lang == lang and entry.surface == surface:
                merged.update(entry.messages)
        _pack_cache[key] = merged
        return merged


def pack_surfaces(home: Path | str | None = None) -> frozenset[tuple[str, str]]:
    """``(lang, surface)`` for every pack layer *home* registered."""
    return frozenset((entry.lang, entry.surface) for entry in registered_packs(home))


def pack_languages(home: Path | str | None = None) -> frozenset[str]:
    return frozenset(lang for lang, _surface in pack_surfaces(home))


def pack_info(lang: str, home: Path | str | None = None) -> dict[str, Any] | None:
    """``{endonym, rtl, source}`` of *home*'s newest pack registration for *lang* (``None`` when none of
    its packs has it). ``endonym``/``rtl`` come from the newest registration that declared them."""
    entries = [entry for entry in registered_packs(home) if entry.lang == lang]
    if not entries:
        return None
    endonym = next((entry.endonym for entry in reversed(entries) if entry.endonym), None)
    rtl = next((entry.rtl for entry in reversed(entries) if entry.endonym is not None), entries[-1].rtl)
    return {"endonym": endonym, "rtl": rtl, "source": entries[-1].source}


# ── user overlay ──────────────────────────────────────────────────────────────────────────────


def overlay_dir(home: Path | str) -> Path:
    return Path(home) / "locales"


def community_cache_dir(home: Path | str) -> Path:
    """Downloaded community locale data of *home*: ``<lang>.json`` = ``{"surfaces": {surface: {key: text}}}``,
    written only by ``hermes_cli.community_locales``. Read as the bottom of that home's overlay."""
    return Path(home) / "cache" / "community-locales"


@lru_cache(maxsize=16)
def _community_surfaces(home: Path | str, lang: str) -> dict[str, dict[str, str]]:
    """Validated ``{surface: flat catalog}`` from *home*'s community cache for *lang*; ``{}`` when absent or
    malformed (logged). Only text-to-text mappings under known surfaces survive."""
    path = community_cache_dir(home) / f"{lang}.json"
    if not is_language_id(lang) or not path.is_file():
        return {}
    import json
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        surfaces = data["surfaces"] if isinstance(data, dict) and data.get("lang") == lang else None
        if not isinstance(surfaces, dict):
            raise ValueError("missing 'surfaces' mapping for this language")
    except (OSError, ValueError, KeyError) as exc:
        logger.warning("Ignoring community locale cache %s: %s", path, exc)
        return {}
    return {s: {k: v for k, v in m.items() if isinstance(k, str) and isinstance(v, str)}
            for s, m in surfaces.items() if s in SURFACES and isinstance(m, dict)}


def community_layer(home: Path | str, lang: str, surface: str = CORE_SURFACE) -> dict[str, str]:
    """*home*'s downloaded community data for ``(lang, surface)`` (below the packs)."""
    return _community_surfaces(home, lang).get(surface, {})


def community_languages(home: Path | str) -> frozenset[str]:
    """Languages *home*'s community cache has strings for: a whole pack's data, unlike a user overlay."""
    cache = community_cache_dir(home)
    langs = sorted(p.stem for p in cache.glob("*.json")) if cache.is_dir() else []
    return frozenset(lang for lang in langs if any(_community_surfaces(home, lang).values()))


def user_overlay_layer(home: Path | str, lang: str, surface: str = CORE_SURFACE) -> dict[str, str]:
    """``<home>/locales/<lang>[.<surface>].yaml`` flattened; ``{}`` (logged) when missing or broken. Cached
    per home so a multiplexed process serving profile A then B then A never mixes overlays."""
    key = (str(home), lang, surface)
    with _lock:
        cached = _overlay_cache.get(key)
        if cached is not None:
            return cached
    name = f"{lang}.yaml" if surface == CORE_SURFACE else f"{lang}.{surface}.yaml"
    path = overlay_dir(home) / name
    flat: dict[str, str] = {}
    if path.is_file():
        try:
            flat = parse_locale_file(path)
        except Exception as exc:
            logger.warning("Failed to load i18n overlay %s: %s", path, exc)
            flat = {}
    with _lock:
        _overlay_cache[key] = flat
    return flat


def overlay_layer(home: Path | str, lang: str, surface: str = CORE_SURFACE) -> dict[str, str]:
    """*home*'s own data for ``(lang, surface)``: the user overlay file over its community cache."""
    return {**community_layer(home, lang, surface), **user_overlay_layer(home, lang, surface)}


def overlay_surfaces(home: Path | str) -> frozenset[tuple[str, str]]:
    """``(lang, surface)`` for every overlay file and community-cache surface under *home*."""
    key = str(home)
    with _lock:
        cached = _overlay_files_cache.get(key)
        if cached is not None:
            return cached
    files = {(lang, surface) for lang, surface, _path in scan_locale_dir(overlay_dir(home))}
    files.update((lang, s) for lang in community_languages(home)
                 for s, m in _community_surfaces(home, lang).items() if m)
    found = frozenset(files)
    with _lock:
        _overlay_files_cache[key] = found
    return found


def overlay_languages(home: Path | str) -> frozenset[str]:
    """Language ids that have at least one overlay file (any surface) under *home*."""
    return frozenset(lang for lang, _surface in overlay_surfaces(home))


def surface_catalog(home: Path | str, lang: str, surface: str = CORE_SURFACE) -> dict[str, str]:
    """Everything above bundled for one surface, bottom to top: community data < *home*'s packs < the user
    overlay file. What ``i18n.catalog`` ships to a renderer (which merges it over its own bundled catalog)
    and what ``t()`` merges over the bundled catalog; bundled locales are NOT included."""
    return {**community_layer(home, lang, surface), **pack_layer(lang, surface, home),
            **user_overlay_layer(home, lang, surface)}


def layered_languages(home: Path | str) -> frozenset[str]:
    """Languages supplied by any layer above bundled (overlay of *home* ∪ *home*'s packs)."""
    return overlay_languages(home) | pack_languages(home)


def clear_cache() -> None:
    """Drop merged views (not the registrations); the facade's ``reset_language_cache`` calls this."""
    with _lock:
        _pack_cache.clear()
        _overlay_cache.clear()
        _overlay_files_cache.clear()
        _community_surfaces.cache_clear()


def _reset_registry_for_tests() -> None:
    with _lock:
        _packs.clear()
    clear_cache()


__all__ = [
    "CORE_SURFACE",
    "SURFACES",
    "DirectoryCatalog",
    "PackEntry",
    "clear_cache",
    "community_cache_dir",
    "community_languages",
    "community_layer",
    "flatten",
    "is_language_id",
    "layered_languages",
    "load_locale_source",
    "non_text_leaves",
    "normalize_language_id",
    "overlay_dir",
    "overlay_languages",
    "overlay_layer",
    "overlay_surfaces",
    "pack_info",
    "pack_languages",
    "pack_layer",
    "pack_surfaces",
    "parse_locale_file",
    "register_pack",
    "registered_packs",
    "scan_locale_dir",
    "surface_catalog",
    "unregister_pack",
    "user_overlay_layer",
]
