"""Bulk import of logins into the local Hermes vault.

Sources:
- ``bitwarden``: the unlocked Bitwarden CLI (``bw list items``) read in memory
  through :class:`agent.vault_backends.bitwarden.BitwardenLoginBackend`.
- ``json``: a generic JSON export (a list, or ``{"items": [...]}`` /
  ``{"logins": [...]}``) from a file or stdin. Bitwarden-shaped items and
  flat ``{name, url, username, password}`` objects are both accepted.

Security contract: passwords stay in memory between the source and the
encrypted batch write. They are never written to a temp file, logged, printed
or included in error messages. Import output is counters only.

Deduplication is exact on ``(normalized origin, identifier)`` — both within
the source and against logins already in the local vault — so re-running an
import is a no-op for items already stored.
"""

from __future__ import annotations

import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable
from urllib.parse import urlsplit

from agent.vault_store import LOGIN_IDENTIFIER_TYPES, VaultError, normalize_origin

SCOPE_SOURCES = ("bitwarden", "json")


@dataclass
class ImportCounters:
    source_items: int = 0
    imported: int = 0
    duplicates: int = 0
    skipped_no_origin: int = 0
    skipped_incomplete: int = 0
    invalid: int = 0

    def format(self) -> str:
        return (
            f"source_items={self.source_items} imported={self.imported} "
            f"duplicates={self.duplicates} skipped_no_origin={self.skipped_no_origin} "
            f"skipped_incomplete={self.skipped_incomplete} invalid={self.invalid}"
        )


@dataclass
class _Candidate:
    label: str
    origin: str
    identifier: str
    identifier_type: str
    password: str = field(repr=False)
    otp_secret: str = field(default="", repr=False)


def _normalize_url(value: Any) -> str | None:
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        origin = normalize_origin(value)
    except VaultError:
        return None
    if urlsplit(origin).scheme not in ("http", "https"):
        return None
    return origin


def _normalize_urls(values: Iterable[Any]) -> list[str]:
    out: list[str] = []
    for value in values:
        if isinstance(value, dict):
            value = value.get("uri", value.get("url"))
        origin = _normalize_url(value)
        if origin and origin not in out:
            out.append(origin)
    return out


def _infer_identifier_type(identifier: str) -> str:
    if "@" in identifier and not identifier.startswith("@"):
        return "email"
    digits = re.sub(r"[\s+().-]", "", identifier)
    if digits.isdigit() and len(digits) >= 7:
        return "phone"
    return "username"


def _identifier_type(value: Any, identifier: str) -> str:
    if isinstance(value, str) and value.strip().lower() in LOGIN_IDENTIFIER_TYPES:
        return value.strip().lower()
    return _infer_identifier_type(identifier)


def _bitwarden_candidate(item: dict[str, Any]) -> tuple[_Candidate | None, str | None]:
    login = item.get("login")
    if not isinstance(login, dict):
        return None, "incomplete"
    username = str(login.get("username") or "").strip()
    password = login.get("password")
    password = password if isinstance(password, str) else ""
    if not username or not password:
        return None, "incomplete"
    uris = login.get("uris")
    usable: list[Any] = []
    if isinstance(uris, list):
        for uri in uris:
            if isinstance(uri, dict) and uri.get("match") == 5:  # Bitwarden URI match "Never"
                continue
            usable.append(uri)
    origins = _normalize_urls(usable)
    if not origins:
        return None, "no_origin"
    origin = origins[0]
    label = str(item.get("name") or "").strip() or origin
    otp = login.get("totp") or login.get("otp_secret") or ""
    return _Candidate(
        label=label,
        origin=origin,
        identifier=username,
        identifier_type=_identifier_type(login.get("identifier_type"), username),
        password=password,
        otp_secret=str(otp) if isinstance(otp, str) else "",
    ), None


def _generic_candidate(item: dict[str, Any]) -> tuple[_Candidate | None, str | None]:
    # Bitwarden-export shaped entries are accepted inside a generic JSON source too.
    if isinstance(item.get("login"), dict):
        return _bitwarden_candidate(item)
    identifier = item.get("identifier")
    if identifier is None:
        identifier = item.get("username")
    if identifier is None:
        identifier = item.get("email")
    identifier = str(identifier or "").strip()
    password = item.get("password")
    if password is None:
        password = item.get("pass")
    password = password if isinstance(password, str) else ""
    if not identifier or not password:
        return None, "incomplete"
    raw_urls: list[Any] = []
    for key in ("origin", "url", "uri", "site"):
        if item.get(key):
            raw_urls.append(item[key])
    for key in ("urls", "uris"):
        value = item.get(key)
        if isinstance(value, list):
            raw_urls.extend(value)
    origins = _normalize_urls(raw_urls)
    if not origins:
        return None, "no_origin"
    origin = origins[0]
    label = str(item.get("label") or item.get("name") or item.get("title") or "").strip() or origin
    otp = item.get("otp_secret") or item.get("totp") or item.get("otp") or ""
    return _Candidate(
        label=label,
        origin=origin,
        identifier=identifier,
        identifier_type=_identifier_type(item.get("identifier_type"), identifier),
        password=password,
        otp_secret=str(otp) if isinstance(otp, str) else "",
    ), None


def _raw_entries(data: Any) -> list[Any]:
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        if data.get("encrypted") is True:
            raise VaultError(
                "encrypted exports are not supported — export unencrypted JSON "
                "or use the bitwarden source while the CLI vault is unlocked"
            )
        for key in ("items", "logins"):
            value = data.get(key)
            if isinstance(value, list):
                return value
    raise VaultError("JSON export must be a list of logins or an object with an 'items'/'logins' list")


def _parse_candidates(data: Any, source: str, counters: ImportCounters) -> list[_Candidate]:
    if source not in SCOPE_SOURCES:
        raise VaultError(f"unknown import source {source!r} (expected one of {', '.join(SCOPE_SOURCES)})")
    candidates: list[_Candidate] = []
    for raw in _raw_entries(data):
        if not isinstance(raw, dict):
            continue
        if source == "bitwarden":
            if raw.get("type") != 1:
                continue  # cards, notes and identities are not logins
            counters.source_items += 1
            candidate, reason = _bitwarden_candidate(raw)
        else:
            role = raw.get("type")
            if isinstance(role, int) and role != 1:
                continue
            counters.source_items += 1
            candidate, reason = _generic_candidate(raw)
        if candidate is None:
            if reason == "no_origin":
                counters.skipped_no_origin += 1
            else:
                counters.skipped_incomplete += 1
            continue
        candidates.append(candidate)
    return candidates


def _existing_login_keys(store: Any) -> set[tuple[str, str]]:
    keys: set[tuple[str, str]] = set()
    for meta in store.list_items():
        if meta.kind == "login" and meta.origin and meta.identifier:
            keys.add((meta.origin, meta.identifier))
    return keys


def import_logins(
    data: Any,
    *,
    source: str = "bitwarden",
    store: Any = None,
) -> ImportCounters:
    """Import login items from *data* into the local vault (in-memory).

    Returns counters only; passwords never leave the encrypted payload.
    """
    from agent.vault_store import get_vault_store

    store = store if store is not None else get_vault_store()
    counters = ImportCounters()
    candidates = _parse_candidates(data, source, counters)
    seen = _existing_login_keys(store)
    entries: list[dict[str, Any]] = []
    for candidate in candidates:
        key = (candidate.origin, candidate.identifier)
        if key in seen:
            counters.duplicates += 1
            continue
        seen.add(key)
        secret: dict[str, Any] = {
            "identifier_type": candidate.identifier_type,
            "identifier": candidate.identifier,
            "password": candidate.password,
        }
        if candidate.otp_secret.strip():
            secret["otp_secret"] = candidate.otp_secret
        entries.append(
            {
                "kind": "login",
                "label": candidate.label,
                "origin": candidate.origin,
                "secret": secret,
            }
        )
    if not entries:
        return counters
    metas, errors = store.add_items_batch(entries)
    counters.imported = len(metas)
    counters.invalid = len(errors)
    return counters


def load_bitwarden_items(backend: Any = None) -> list[dict[str, Any]]:
    """Read raw items from the unlocked Bitwarden CLI, in memory only."""
    if backend is None:
        from agent.vault_backends.bitwarden import BitwardenLoginBackend
        from hermes_cli.config import load_config_readonly

        cfg = load_config_readonly().get("vault") or {}
        section = cfg.get("bitwarden") if isinstance(cfg, dict) else None
        backend = BitwardenLoginBackend(section if isinstance(section, dict) else {})
    if not backend.is_unlocked():
        raise VaultError(
            "Bitwarden is locked — unlock it first; this import never prompts for "
            "or stores your master password"
        )
    try:
        raw = backend.export_items()
    except VaultError:
        raise
    except Exception as exc:
        from agent.vault_backends.base import UnlockRequired

        if isinstance(exc, UnlockRequired):
            raise VaultError(
                "Bitwarden is locked — unlock it first; this import never prompts for "
                "or stores your master password"
            ) from exc
        raise VaultError(str(exc) or "Bitwarden export failed") from exc
    return raw if isinstance(raw, list) else []


def load_json_export(path: str | Path) -> Any:
    """Read a JSON export from a path or stdin (``-``) without copying it."""
    if str(path) == "-":
        text = sys.stdin.read()
    else:
        export_path = Path(path)
        if not export_path.is_file():
            raise VaultError(f"JSON export not found: {export_path}")
        text = export_path.read_text(encoding="utf-8")
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        raise VaultError(f"JSON export is not valid JSON (line {exc.lineno}, column {exc.colno})") from None


def import_from_bitwarden(*, store: Any = None, backend: Any = None) -> ImportCounters:
    return import_logins(load_bitwarden_items(backend), source="bitwarden", store=store)


def import_from_json(path: str | Path, *, store: Any = None) -> ImportCounters:
    return import_logins(load_json_export(path), source="json", store=store)
