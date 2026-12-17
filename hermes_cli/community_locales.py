"""On-demand community language packs: locale DATA only, never plugin code.

A community catalog entry that declares ``provides_locales`` can be used as a language source without
installing the plugin: :func:`install_locale_data` downloads exactly ``locales/<lang>.yaml`` plus the
``locales/<lang>.<surface>.yaml`` files the entry declares in ``locale_surfaces``, from
``raw.githubusercontent.com`` at the entry's pinned 40-hex ``sha``. Nothing else from the repository is
fetched, nothing is executed, and no plugin is installed, enabled or loaded.

Each file is size-capped, decoded as UTF-8, parsed with ``safe_load``, required to be a text-only
mapping and bounded in key count and text length. All surfaces of one language are then written
atomically as one JSON object, ``<HERMES_HOME>/cache/community-locales/<lang>.json`` keyed by surface.
There is no process-wide registration and no startup hook: ``agent.i18n_layers.overlay_layer`` and
``overlay_surfaces`` read that file as the bottom of the same home's overlay, beneath the user's own
``<HERMES_HOME>/locales/`` files (never written here), and never look at another home's cache.
"""

from __future__ import annotations

import json
import os
import re
import tempfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from string import Formatter
from typing import Any, Mapping

from agent.i18n_layers import (
    CORE_SURFACE, SURFACES, community_cache_dir, flatten, is_language_id, non_text_leaves, normalize_language_id,
)
from hermes_constants import get_hermes_home

_GITHUB_REPO = re.compile(r"^https://github\.com/([A-Za-z0-9_.-]+)/([A-Za-z0-9_.-]+?)(?:\.git)?/?$")
_SHA = re.compile(r"^[0-9a-f]{40}$")
_NAME = re.compile(r"^[a-z0-9_-]{1,64}$")
_SUBDIR_SEGMENT = re.compile(r"^[A-Za-z0-9._@+-]+$")
_TIMEOUT = 10.0
_MAX_BYTES = 1024 * 1024       # Czech Desktop exceeds 512 KiB
_MAX_KEYS = 20_000
_MAX_TEXT = 8_192              # per message
_MAX_KEY = 256


class CommunityLocaleError(ValueError):
    """A catalog entry, download or locale file was refused; the cache was left as it was."""


@dataclass(frozen=True)
class _Source:
    name: str
    owner: str
    repo: str
    sha: str
    subdir: str


# ── validation ────────────────────────────────────────────────────────────────────────────────


def _source(entry: Any) -> _Source:
    if getattr(entry, "tier", "") != "community":
        raise CommunityLocaleError(f"{getattr(entry, 'name', '?')!r} is not a community catalog entry")
    name, sha = str(entry.name), str(entry.sha).lower()
    match = _GITHUB_REPO.match(str(entry.repo).strip())
    if not _NAME.match(name) or not _SHA.match(sha) or match is None:
        raise CommunityLocaleError(f"{name!r}: needs a catalog name, a GitHub https repo and a 40-hex sha")
    segments = [s for s in str(entry.subdir or "").strip("/").split("/") if s]
    if any(s in (".", "..") or not _SUBDIR_SEGMENT.match(s) for s in segments):
        raise CommunityLocaleError(f"{name!r}: unsafe subdir {entry.subdir!r}")
    return _Source(name, match.group(1), match.group(2), sha, "/".join(segments))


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


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args: Any, **kwargs: Any) -> None:
        return None  # a pinned raw URL never needs one; following it would leave the pinned host


def _fetch(url: str, label: str) -> bytes:
    opener = urllib.request.build_opener(_NoRedirect())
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


def _raw_url(src: _Source, file_name: str) -> str:
    path = "/".join(p for p in (src.subdir, "locales", file_name) if p)
    return f"https://raw.githubusercontent.com/{src.owner}/{src.repo}/{src.sha}/{path}"


def _atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def _matching_fields(text: str, english: str) -> bool:
    """Keep the same format arguments, conversions and widths, in any order."""
    def fields(template: str) -> set[tuple[str, str, str | None]]:
        return {(name, spec, conv) for _, name, spec, conv in Formatter().parse(template) if name is not None}

    try:
        return fields(text) == fields(english)
    except ValueError:
        return False


def locale_data_current(entry: Any, lang: str) -> bool:
    """An overlay is not proof that we fetched this pin's data."""
    from utils import read_json_or_empty
    if not is_language_id(lang):
        return False
    data = read_json_or_empty(community_cache_dir(get_hermes_home()) / f"{lang}.json")
    source, surfaces = data.get("source"), data.get("surfaces")
    return (data.get("version") == 2 and data.get("lang") == lang
            and isinstance(source, dict) and source.get("sha") == entry.sha and source.get("name") == entry.name
            and isinstance(surfaces, dict) and all(isinstance(surfaces.get(s), dict) for s in _surfaces(entry)))


def install_locale_data(entry: Any, lang: str, *, home: Path | str | None = None) -> None:
    """Fetch and validate every declared surface of *lang* from a community catalog *entry*, then write
    them atomically as ONE JSON object, ``<home>/cache/community-locales/<lang>.json`` (default: the
    current profile home), and reset the language caches so the next lookup sees it. Raises
    :class:`CommunityLocaleError` on any refusal, leaving the previous cache file untouched."""
    lang_id = normalize_language_id(lang)
    src = _source(entry)
    declared = {normalize_language_id(x) for x in getattr(entry, "provides_locales", []) or []}
    if not is_language_id(lang_id) or lang_id not in declared:
        raise CommunityLocaleError(f"{src.name!r} does not declare locale {lang!r}")
    surfaces: dict[str, dict[str, str]] = {}
    for surface in _surfaces(entry):
        name = _file_name(lang_id, surface)
        label = f"{src.name}@{src.sha[:12]}:locales/{name}"
        surfaces[surface] = _validate(_fetch(_raw_url(src, name), label), label)
    if CORE_SURFACE in surfaces:
        from agent.i18n import DEFAULT_LANGUAGE, _load_bundled
        english = _load_bundled(DEFAULT_LANGUAGE)
        surfaces[CORE_SURFACE] = {key: value for key, value in surfaces[CORE_SURFACE].items()
                                  if _matching_fields(value, english.get(key, ""))}
    document = {
        "version": 2, "lang": lang_id, "surfaces": surfaces,
        "source": {"name": src.name, "repo": str(entry.repo), "sha": src.sha, "subdir": src.subdir},
    }
    target = community_cache_dir(home or get_hermes_home()) / f"{lang_id}.json"
    _atomic_write(target, json.dumps(document, ensure_ascii=False, sort_keys=True).encode("utf-8"))
    from agent.i18n import reset_language_cache
    reset_language_cache()
