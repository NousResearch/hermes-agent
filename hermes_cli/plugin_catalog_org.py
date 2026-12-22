"""Organization plugin indexes: named, authenticated, read-only feeds listed beside the curated catalog.

Opt-in through ``plugins.org_indexes`` in ``config.yaml``::

    plugins:
      org_indexes:
        - name: acme
          url: https://plugins.acme.example/hermes-index.json
          token_env: ACME_PLUGIN_INDEX_TOKEN

``hermes plugins org sync`` downloads the WHOLE index with the bearer token named by ``token_env`` (read
through the profile's secret scope; never written). Only entries marked ``approved: true`` with a full
40-hex ``sha`` pin are kept, validated by the curated catalog's own parser. Searches run against that local
copy, so a search term never leaves the machine. Each index keeps its own origin: a private entry and a
curated entry of the same name are both listed, neither replaces the other, and neither changes what
``hermes plugins install <name>`` resolves. ``hermes plugins org logout`` deletes the copy, as does a
missing credential or a 401/403 answer.
"""

from __future__ import annotations

import ipaddress
import json
import logging
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional
from urllib.parse import urlsplit

from hermes_cli.plugin_catalog import PluginCatalogEntry, entry_from_mapping, filter_entries

logger = logging.getLogger(__name__)

_NAME_RE = re.compile(r"^[a-z0-9_-]{1,64}$")
_ENV_RE = re.compile(r"^[A-Z_][A-Z0-9_]{0,127}$")
_VISIBILITIES = frozenset({"private", "internal", "public"})
_MAX_BYTES = 8 * 1024 * 1024
_TIMEOUT = 10.0


class OrgIndexError(Exception):
    """A user-facing reason an organization index could not be read."""


@dataclass(frozen=True)
class OrgIndex:
    name: str
    url: str
    token_env: str

    @property
    def origin(self) -> str:
        return f"org:{self.name}"


@dataclass(frozen=True)
class OrgEntry:
    """One approved entry of a named index: catalog fields plus where it came from."""

    entry: PluginCatalogEntry
    index: str
    organization: str
    visibility: str

    def to_dict(self) -> dict[str, Any]:
        return {**self.entry.to_dict(), "origin": f"org:{self.index}", "organization": self.organization,
                "visibility": self.visibility, "trust": f"approved by {self.organization}"}


def _loopback(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _url_ok(url: str) -> bool:
    """https anywhere; plain http only to this machine (a local mirror or test fixture)."""
    parts = urlsplit(url)
    return bool(parts.hostname) and (parts.scheme == "https"
                                     or (parts.scheme == "http" and _loopback(parts.hostname or "")))


def configured_indexes(config: Optional[dict[str, Any]] = None) -> list[OrgIndex]:
    """Well-formed ``plugins.org_indexes`` rows; a malformed row is skipped with a warning."""
    if config is None:
        from hermes_cli.config import load_config_readonly
        config = load_config_readonly()
    plugins = config.get("plugins") if isinstance(config, dict) else None
    rows = plugins.get("org_indexes") if isinstance(plugins, dict) else None
    out: list[OrgIndex] = []
    for row in rows if isinstance(rows, list) else []:
        if not isinstance(row, dict):
            continue
        idx = OrgIndex(str(row.get("name") or ""), str(row.get("url") or "").strip(),
                       str(row.get("token_env") or "").strip())
        if not (_NAME_RE.match(idx.name) and _url_ok(idx.url) and _ENV_RE.match(idx.token_env)):
            logger.warning("plugins.org_indexes: ignoring %r (needs name, https url, token_env)", idx.name)
            continue
        if all(o.name != idx.name for o in out):
            out.append(idx)
    return out


def find_index(name: str) -> OrgIndex:
    idx = next((i for i in configured_indexes() if i.name == name), None)
    if idx is None:
        raise OrgIndexError(f"No organization index named '{name}' in plugins.org_indexes")
    return idx


def _cache_path(name: str) -> Path:
    from hermes_constants import get_hermes_home
    return get_hermes_home() / "cache" / "plugin-org-index" / f"{name}.json"


def purge(name: str) -> bool:
    """Delete the local copy of index *name*; True when one existed."""
    if not _NAME_RE.match(name):
        raise OrgIndexError(f"'{name}' is not an organization index name")
    path = _cache_path(name)
    try:
        path.unlink()
        return True
    except FileNotFoundError:
        return False


def has_copy(name: str) -> bool:
    return _cache_path(name).is_file()


def _token(idx: OrgIndex) -> str:
    from agent.secret_scope import get_secret
    return (get_secret(idx.token_env) or "").strip()


def _download(idx: OrgIndex, token: str) -> bytes:
    import httpx
    # No redirects: the bearer token is for this URL only.
    with httpx.Client(timeout=_TIMEOUT, follow_redirects=False) as client, client.stream(
            "GET", idx.url, headers={"Authorization": f"Bearer {token}", "Accept": "application/json"}) as resp:
        if resp.status_code in (401, 403):
            purge(idx.name)
            raise OrgIndexError(f"'{idx.name}' refused the credential in {idx.token_env} "
                                f"(HTTP {resp.status_code}); its cached entries were removed")
        if resp.status_code != 200:
            raise OrgIndexError(f"'{idx.name}' answered HTTP {resp.status_code}")
        body = bytearray()
        for chunk in resp.iter_bytes():
            body.extend(chunk)
            if len(body) > _MAX_BYTES:
                raise OrgIndexError(f"'{idx.name}' index is larger than {_MAX_BYTES // (1024 * 1024)} MiB")
        return bytes(body)


def _approved_rows(idx: OrgIndex, payload: Any) -> tuple[str, list[dict[str, Any]]]:
    if not isinstance(payload, dict) or not isinstance(payload.get("entries"), list):
        raise OrgIndexError(f"'{idx.name}' did not return an index (expected an object with 'entries')")
    org = str(payload.get("organization") or idx.name).strip()[:80] or idx.name
    rows = [r for r in payload["entries"] if isinstance(r, dict) and r.get("approved") is True
            and entry_from_mapping(r, f"{idx.origin}:{r.get('name')!r}") is not None]
    return org, rows


def sync(idx: OrgIndex) -> int:
    """Fetch index *idx* and store its approved pinned entries locally; returns how many were kept."""
    token = _token(idx)
    if not token:
        purge(idx.name)
        raise OrgIndexError(f"Set {idx.token_env} to read the '{idx.name}' organization index")
    import httpx
    try:
        payload = json.loads(_download(idx, token))
    except ValueError as exc:
        raise OrgIndexError(f"'{idx.name}' returned invalid JSON: {exc}") from exc
    except (OSError, httpx.HTTPError) as exc:
        raise OrgIndexError(f"Could not reach '{idx.name}': {exc}") from exc
    org, rows = _approved_rows(idx, payload)
    from utils.files import atomic_json_write
    path = _cache_path(idx.name)
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_json_write(path, {"url": idx.url, "organization": org, "fetched_at": time.time(), "entries": rows},
                      mode=0o600)
    return len(rows)


def cached_entries(idx: OrgIndex) -> list[OrgEntry]:
    """The local copy of *idx*. Without its credential the copy is deleted and nothing is listed."""
    if not _token(idx):
        purge(idx.name)
        return []
    try:
        data = json.loads(_cache_path(idx.name).read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return []
    if not isinstance(data, dict) or data.get("url") != idx.url:  # re-pointed index: stale copy, not this feed
        return []
    org = str(data.get("organization") or idx.name)
    out = []
    for row in data.get("entries") or []:
        entry = entry_from_mapping(row, f"{idx.origin}:{row.get('name')!r}") if isinstance(row, dict) else None
        if entry is not None:
            vis = str(row.get("visibility") or "private")
            out.append(OrgEntry(entry, idx.name, org, vis if vis in _VISIBILITIES else "private"))
    return out


def search(term: str, indexes: list[OrgIndex]) -> list[OrgEntry]:
    """Local match over each index's copy, with the curated catalog's own matcher."""
    out: list[OrgEntry] = []
    for idx in indexes:
        rows = cached_entries(idx)
        keep = {id(e) for e in filter_entries([r.entry for r in rows], term)}
        out.extend(r for r in rows if id(r.entry) in keep)
    return out
