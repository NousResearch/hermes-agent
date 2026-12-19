"""``/api/i18n/*``: the dashboard's on-demand language packs.

``POST /api/i18n/install`` is the dashboard picker's explicit, trusted install: it runs
:func:`hermes_cli.language_packs.ensure_language_pack` for an allowlisted language in the requested
profile. ``GET /api/i18n/web/{lang}`` only reads: it serves the installed, enabled official pack's
``web/<lang>.json`` (data only: strings and string arrays), else the official pack snapshot a native build
staged under ``locales/language-packs/``, and answers 404 when neither has it, so a stored browser
preference on reload falls back to English and never installs anything.
Mounted on the config/env router, so both routes sit behind the same session-token gate.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any, Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from hermes_cli.web_deps import late
from hermes_cli.web_routers._common import http_failure

router = APIRouter()

_profile_scope = late("_profile_scope", "hermes_cli.web_server_profiles")

#: The dashboard's non-English locales (``web/src/i18n/types.ts`` ``Locale`` minus ``en``).
WEB_PACK_LOCALES = frozenset({
    "de", "fr", "es", "it", "pt", "ru", "uk", "tr", "hu", "ga", "af", "ar", "ja", "ko", "zh", "zh-hant",
})
_MAX_CATALOG_BYTES = 512 * 1024


class LanguageInstall(BaseModel):
    lang: str


def _allowed(lang: str) -> str:
    if lang not in WEB_PACK_LOCALES:
        raise HTTPException(status_code=404, detail=f"No dashboard language pack for '{lang}'.")
    return lang


def _installed_pack_dir(lang: str) -> Optional[Path]:
    """This profile's install dir of the official in-tree catalog pack for *lang*, when enabled.
    Reads the shipped catalog and the install record only: no network, no install."""
    from hermes_cli import plugins_cmd
    from hermes_cli.language_packs import language_pack_entry

    entry = language_pack_entry(lang)
    if entry is None or entry.tier != "official":
        return None
    target = plugins_cmd._catalog_installed_dir(entry.name)
    if target is None:
        return None
    name = str(plugins_cmd._read_manifest(target).get("name") or target.name)
    return target if name in plugins_cmd._get_enabled_set() else None


def _is_data(value: Any) -> bool:
    if isinstance(value, str):
        return True
    if isinstance(value, list):
        return all(isinstance(v, str) for v in value)
    return isinstance(value, dict) and all(isinstance(k, str) and _is_data(v) for k, v in value.items())


def _snapshot_catalog(lang: str) -> Optional[Path]:
    """The build-staged official pack's ``web/<lang>.json`` (data only, contained in the snapshot)."""
    from agent.i18n import pack_snapshot

    snapshot = pack_snapshot()
    return snapshot.web_catalog(lang) if snapshot else None


def _catalog_path(lang: str) -> Path:
    """This profile's enabled install of the official pack wins (it may be newer); else the staged
    snapshot, so an offline build serves a saved or first-picked language without any download."""
    from hermes_cli.language_packs import LanguagePackError

    try:
        target = _installed_pack_dir(lang)
    except LanguagePackError as exc:
        if (staged := _snapshot_catalog(lang)) is not None:
            return staged
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    if target is not None:
        root = target.resolve()
        path = (root / "web" / f"{lang}.json").resolve()
        if path.is_relative_to(root) and path.is_file():
            return path
    if (staged := _snapshot_catalog(lang)) is not None:
        return staged
    if target is None:
        raise HTTPException(status_code=404, detail=f"The '{lang}' language pack is not installed.")
    raise HTTPException(status_code=404, detail=f"The '{lang}' language pack has no dashboard catalog.")


def _read_catalog(lang: str) -> dict:
    path = _catalog_path(lang)
    if path.stat().st_size > _MAX_CATALOG_BYTES:
        raise HTTPException(status_code=422, detail=f"The '{lang}' dashboard catalog is too large.")
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise HTTPException(status_code=422, detail=f"The '{lang}' dashboard catalog is unreadable.") from exc
    if not isinstance(data, dict) or not _is_data(data):
        raise HTTPException(status_code=422, detail=f"The '{lang}' dashboard catalog is not data-only.")
    return data


@router.get("/api/i18n/web/{lang}")
async def get_web_catalog(lang: str, profile: Optional[str] = None) -> dict:
    _allowed(lang)

    def _run() -> dict:
        with _profile_scope(profile):
            return _read_catalog(lang)

    return await asyncio.to_thread(_run)


@router.post("/api/i18n/install")
async def install_language(body: LanguageInstall, profile: Optional[str] = None) -> dict:
    lang = _allowed(body.lang)

    def _run() -> dict:
        from hermes_cli.language_packs import LanguagePackError, ensure_language_pack

        with _profile_scope(profile):
            try:
                ensure_language_pack(lang)
            except TimeoutError as exc:
                raise HTTPException(status_code=503, detail="Language installer busy. Try again shortly.") from exc
            except LanguagePackError as exc:
                raise HTTPException(status_code=502, detail=str(exc)) from exc
            return {"lang": lang}

    with http_failure("POST /api/i18n/install failed", 500, detail="Internal server error"):
        return await asyncio.to_thread(_run)
