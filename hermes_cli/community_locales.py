"""On-demand community language packs: locale DATA only, never plugin code.

A community catalog entry that declares ``provides_locales`` can be used as a language source without
installing the plugin: :func:`install_locale_data` downloads exactly ``locales/<lang>.yaml`` plus the
``locales/<lang>.<surface>.yaml`` files the entry declares in ``locale_surfaces``, from
``raw.githubusercontent.com`` at the entry's pinned 40-hex ``sha``. Nothing else from the repository is
fetched, nothing is executed, and no plugin is installed, enabled or loaded.

Each file is size-capped, decoded as UTF-8, parsed with ``safe_load``, required to be a text-only
mapping and bounded in key count and text length. A surface sharing no key with this Hermes's English
catalog (``en.yaml`` for core, the TS packages' ``locales/_keys.<surface>.json`` for tui/desktop) is
refused. Every message is then kept only when English fills each of its placeholders at that key:
core's ``str.format`` fields; for tui/desktop (``locales/_placeholders.<surface>.json``), positional
``{0}`` on a function-valued key, or a string key's own English ``{name}`` tokens. A Desktop case
line ``<key>#<case>`` is kept only when its case is well formed and ``<key>`` is a function there, and
then only with positional placeholders, like the function itself. Unknown keys are discarded. A
dropped message falls back to English instead of showing a raw ``{count}``. All surfaces of one
language are then written atomically as one JSON object,
``<HERMES_HOME>/cache/community-locales/<lang>.json`` keyed by surface.
There is no process-wide registration and no startup hook: ``agent.i18n_layers.overlay_layer`` and
``overlay_surfaces`` read that file as the bottom of the same home's overlay, beneath the user's own
``<HERMES_HOME>/locales/`` files (never written here), and never look at another home's cache.
"""

from __future__ import annotations

import re
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from string import Formatter
from typing import Any, Callable, Mapping

from agent.i18n_layers import (
    CORE_SURFACE, SURFACES, community_cache_dir, flatten, is_language_id, non_text_leaves, normalize_language_id,
)
from hermes_cli.github_raw import github_repository, raw_file_url
from hermes_cli.plugin_validate_locales import (
    brace_tokens, reference_case, reference_key, reference_keys, reference_placeholders,
)
from hermes_cli.urllib_security import NoRedirectHandler
from hermes_constants import get_hermes_home
from utils.files import atomic_json_write, read_json_or_empty

_SHA = re.compile(r"^[0-9a-f]{40}$")
_NAME = re.compile(r"^[a-z0-9_-]{1,64}$")
_SUBDIR_SEGMENT = re.compile(r"^[A-Za-z0-9._@+-]+$")
_TIMEOUT = 10.0
_MAX_BYTES = 1024 * 1024       # Czech Desktop exceeds 512 KiB
_MAX_KEYS = 20_000
_MAX_TEXT = 8_192              # per message
_MAX_KEY = 256
_CACHE_VERSION = 4              # 4: Desktop case lines kept; a v3 file (which dropped them) is refetched on next pick


class CommunityLocaleError(ValueError):
    """A catalog entry, download or locale file was refused; the cache was left as it was."""


@dataclass(frozen=True)
class _Source:
    name: str
    repository: str  # owner/repo
    sha: str
    subdir: str


# ── validation ────────────────────────────────────────────────────────────────────────────────


def _source(entry: Any) -> _Source:
    if getattr(entry, "tier", "") != "community":
        raise CommunityLocaleError(f"{getattr(entry, 'name', '?')!r} is not a community catalog entry")
    name, sha = str(entry.name), str(entry.sha).lower()
    repository = github_repository(str(entry.repo))
    if not _NAME.match(name) or not _SHA.match(sha) or repository is None:
        raise CommunityLocaleError(f"{name!r}: needs a catalog name, a GitHub https repo and a 40-hex sha")
    segments = [s for s in str(entry.subdir or "").strip("/").split("/") if s]
    if any(s in (".", "..") or not _SUBDIR_SEGMENT.match(s) for s in segments):
        raise CommunityLocaleError(f"{name!r}: unsafe subdir {entry.subdir!r}")
    return _Source(name, repository, sha, "/".join(segments))


def _surfaces(entry: Any) -> tuple[str, ...]:
    declared = {str(s).strip().lower() for s in getattr(entry, "locale_surfaces", []) or []}
    unknown = declared - set(SURFACES)
    if unknown:
        raise CommunityLocaleError(f"{entry.name!r}: unknown locale_surfaces {sorted(unknown)}")
    return (CORE_SURFACE, *(s for s in SURFACES if s in declared and s != CORE_SURFACE))


def _file_name(lang: str, surface: str) -> str:
    return f"{lang}.yaml" if surface == CORE_SURFACE else f"{lang}.{surface}.yaml"


def _validate(raw: bytes, label: str) -> dict[str, str]:
    import hermes_yaml as yaml
    if len(raw) > _MAX_BYTES:
        raise CommunityLocaleError(f"{label}: larger than {_MAX_BYTES} bytes")
    try:
        data = yaml.safe_load(raw.decode("utf-8-sig"))
    except (UnicodeDecodeError, yaml.YAMLError) as exc:
        raise CommunityLocaleError(f"{label}: not valid UTF-8 YAML ({exc})") from exc
    if not isinstance(data, Mapping):
        raise CommunityLocaleError(f"{label}: top level must be a mapping")
    bad = non_text_leaves(data)
    if bad:
        raise CommunityLocaleError(f"{label}: non-text values at {', '.join(bad[:5])}")
    flat = flatten(data)
    if not flat or len(flat) > _MAX_KEYS:
        raise CommunityLocaleError(f"{label}: needs 1..{_MAX_KEYS} messages, got {len(flat)}")
    if any(len(k) > _MAX_KEY or len(v) > _MAX_TEXT or "\x00" in v for k, v in flat.items()):
        raise CommunityLocaleError(f"{label}: a key or message exceeds the length limits")
    return flat


# ── download + cache ──────────────────────────────────────────────────────────────────────────


def _fetch(url: str, label: str) -> bytes:
    opener = urllib.request.build_opener(NoRedirectHandler())
    request = urllib.request.Request(url, headers={"User-Agent": "hermes-agent/community-locales"})
    try:
        with opener.open(request, timeout=_TIMEOUT) as response:
            if response.status != 200 or response.geturl() != url:
                raise CommunityLocaleError(f"{label}: HTTP {response.status}")
            declared = response.headers.get("Content-Length")
            if declared and declared.isdigit() and int(declared) > _MAX_BYTES:
                raise CommunityLocaleError(f"{label}: larger than {_MAX_BYTES} bytes")
            body = response.read(_MAX_BYTES + 1)
    except OSError as exc:  # URLError/HTTPError/timeouts
        raise CommunityLocaleError(f"{label}: download failed ({exc})") from exc
    if len(body) > _MAX_BYTES:
        raise CommunityLocaleError(f"{label}: larger than {_MAX_BYTES} bytes")
    return body


def _matching_fields(text: str, english: str) -> bool:
    """Keep the same format arguments, conversions and widths, in any order."""
    def fields(template: str) -> set[tuple[str, str | None, str | None]]:
        return {(name, spec, conv) for _, name, spec, conv in Formatter().parse(template) if name is not None}

    try:
        return fields(text) == fields(english)
    except ValueError:
        return False


@dataclass(frozen=True)
class _English:
    """This Hermes's English catalog for one surface, as the two questions a translation must answer."""

    knows: Callable[[str], bool]       # key -> English has it
    fills: Callable[[str, str], bool]  # (key, text) -> English fills every placeholder of text there


def _core_english() -> _English:
    from agent.i18n import DEFAULT_LANGUAGE, _load_bundled
    english = _load_bundled(DEFAULT_LANGUAGE)
    return _English(english.__contains__, lambda key, text: key in english and _matching_fields(text, english[key]))


def _client_english(surface: str) -> _English:
    keys, placeholders = reference_keys(surface), reference_placeholders(surface)
    if keys is None or placeholders is None:
        raise CommunityLocaleError(f"Cannot validate translations: missing English {surface} references")

    def english_key(key: str) -> str | None:
        return reference_key(surface, key, keys) or reference_case(surface, key, keys, placeholders)

    def fills(key: str, text: str) -> bool:
        target = english_key(key)
        return target is not None and placeholders.allows(target, brace_tokens(text))

    return _English(lambda key: english_key(key) is not None, fills)


def _renderable(surface: str, messages: dict[str, str], label: str) -> dict[str, str]:
    """Reject unrelated surfaces and discard unknown or incompatible translations."""
    english = _core_english() if surface == CORE_SURFACE else _client_english(surface)
    if not any(map(english.knows, messages)):
        raise CommunityLocaleError(f"{label}: no key matches this Hermes's English {surface} catalog")
    return {key: text for key, text in messages.items() if english.fills(key, text)}


def locale_data_current(entry: Any, lang: str) -> bool:
    """An overlay is not proof that we fetched this pin's data."""
    if not is_language_id(lang):
        return False
    data = read_json_or_empty(community_cache_dir(get_hermes_home()) / f"{lang}.json")
    source, surfaces = data.get("source"), data.get("surfaces")
    return (data.get("version") == _CACHE_VERSION and data.get("lang") == lang
            and isinstance(source, dict) and source.get("sha") == entry.sha and source.get("name") == entry.name
            and isinstance(surfaces, dict) and all(isinstance(surfaces.get(s), dict) for s in _surfaces(entry)))


def install_locale_data(entry: Any, lang: str, *, home: Path | str | None = None) -> None:
    """Fetch, validate and filter (module docstring) every declared surface of *lang* from a community
    catalog *entry*, then write them atomically as ONE JSON object,
    ``<home>/cache/community-locales/<lang>.json`` (default: the current profile home), and reset the
    language caches so the next lookup sees it. Raises :class:`CommunityLocaleError` on any refusal,
    leaving the previous cache file untouched."""
    lang_id = normalize_language_id(lang)
    src = _source(entry)
    declared = {normalize_language_id(x) for x in getattr(entry, "provides_locales", []) or []}
    if not is_language_id(lang_id) or lang_id not in declared:
        raise CommunityLocaleError(f"{src.name!r} does not declare locale {lang!r}")
    surfaces: dict[str, dict[str, str]] = {}
    for surface in _surfaces(entry):
        name = _file_name(lang_id, surface)
        label = f"{src.name}@{src.sha[:12]}:locales/{name}"
        url = raw_file_url(src.repository, src.sha, src.subdir, "locales", name)
        surfaces[surface] = _renderable(surface, _validate(_fetch(url, label), label), label)
    document = {
        "version": _CACHE_VERSION, "lang": lang_id, "surfaces": surfaces,
        "source": {"name": src.name, "repo": str(entry.repo), "sha": src.sha, "subdir": src.subdir},
    }
    target = community_cache_dir(home or get_hermes_home()) / f"{lang_id}.json"
    atomic_json_write(target, document, indent=None, mode=0o600, sort_keys=True)
    from agent.i18n import reset_language_cache
    reset_language_cache()
