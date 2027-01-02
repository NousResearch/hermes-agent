"""Retirement days that providers publish ahead of time in their live catalogs.

OpenRouter-schema ``/v1/models`` documents (OpenRouter, Nous Portal) carry ``expiration_date``
(``YYYY-MM-DD`` or null) per model. ``model_retirement`` is the static table of models already gone.
The value is a calendar day with no time zone, so it stays that string and is compared with the
user's own calendar day; it never becomes an instant. Display only: nothing here blocks or changes a
selection, because a provider may keep serving a model past its day.
"""

from __future__ import annotations

import logging
import re
from datetime import date
from typing import Any, Optional

logger = logging.getLogger(__name__)

_ISO_DAY = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")
_MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")

# Endpoint root -> {model id: day}, from every ``/v1/models`` document this process parsed. A typed
# ``/model`` already downloads that document to validate the pick, so its confirmation needs no request.
_days_by_endpoint: dict[str, dict[str, str]] = {}


def _parse(value: Any) -> Optional[date]:
    if not isinstance(value, str) or not _ISO_DAY.fullmatch(value):
        return None
    try:
        return date.fromisoformat(value)
    except ValueError:
        return None


def retirement_day(item: Any) -> Optional[str]:
    """The valid ISO day in a catalog item's (or pricing entry's) ``expiration_date``, else None."""
    value = item.get("expiration_date") if isinstance(item, dict) else None
    return value if _parse(value) is not None else None


def _endpoint(url: str) -> str:
    return (url or "").strip().rstrip("/").removesuffix("/models").removesuffix("/v1").rstrip("/")


def _disk_path():
    from hermes_constants import get_hermes_home
    return get_hermes_home() / "cache" / "model_retirement_days.json"


def note_catalog(url: str, items: Any) -> None:
    """Remember the days in a ``/v1/models`` ``data`` array; a newer document replaces the older one.
    Mirrored on disk: a pick served from a cached model list downloads no catalog."""
    from hermes_cli.models import _read_json_cache, _write_json_cache
    if not isinstance(items, list):
        return
    endpoint = _endpoint(url)
    days = _days_by_endpoint[endpoint] = {str(item.get("id")): day for item in items if (day := retirement_day(item))}
    if "@" in endpoint or "?" in endpoint:
        return  # a private endpoint's URL can carry a credential: never written out
    try:
        disk = _read_json_cache(_disk_path()) or {}
        if days != disk.get(endpoint, {}):
            _write_json_cache(_disk_path(), {**disk, endpoint: days})
    except OSError as exc:
        logger.debug("retirement days not saved: %s", exc)


def _known_days(base_url: str) -> dict[str, str]:
    """The days last published at *base_url*: this process's own read, else the disk copy. Never fetches."""
    from hermes_cli.models import _read_json_cache
    endpoint = _endpoint(base_url)
    if endpoint in _days_by_endpoint:
        return _days_by_endpoint[endpoint]
    saved = (_read_json_cache(_disk_path()) or {}).get(endpoint)
    return saved if isinstance(saved, dict) else {}


def _day_for(days: dict, model: str, *, openrouter: bool) -> Optional[str]:
    """*model*'s day. OpenRouter lists only the base id of a routing pick (``:nitro``, ``@preset/x``);
    ``:free`` and the like are models of their own. TypeScript twin: ``retirementDay``."""
    if model in days or not openrouter:
        return days.get(model)
    from hermes_constants import openrouter_variant_base
    base = model.partition("@preset/")[0]
    return days.get(base) or days.get(openrouter_variant_base(base) or "")


def known_retirement_day(model: str, base_url: str) -> Optional[str]:
    """The day the catalog at *base_url* gave *model*. Never fetches."""
    from utils import base_url_host_matches
    return _day_for(_known_days(base_url), model, openrouter=base_url_host_matches(base_url, "openrouter.ai"))


def retirement_line(day: Any, lang: Optional[str] = None) -> str:
    """``Retires Jan 8, 2027`` (``Retired ...`` once the day has passed); ``""`` without a valid day.
    Languages other than English get the ISO day: the catalogs carry no month names."""
    from agent.i18n import get_language, t
    when = _parse(day)
    if when is None:
        return ""
    lang = lang or get_language()
    shown = f"{_MONTHS[when.month - 1]} {when.day}, {when.year}" if lang == "en" else when.isoformat()
    # The day itself still reads "Retires": the provider names no hour.
    return t("gateway.model.retired" if when < date.today() else "gateway.model.retires", lang=lang, date=shown)


def row_retirement_days(row: dict, pricing: dict) -> dict[str, str]:
    """A provider row's ``{model id: day}``: from *pricing*'s entries, else the last known days of the row's
    endpoint (a named custom endpoint has no pricing source, and after a restart none is loaded yet).
    Never fetches."""
    if days := {mid: day for mid, entry in pricing.items() if (day := retirement_day(entry))}:
        return days
    from hermes_cli.auth import DEFAULT_NOUS_INFERENCE_URL
    from hermes_cli.models_pricing import get_cached_nous_inference_base_url
    from hermes_constants import OPENROUTER_BASE_URL
    slug = str(row.get("slug") or "").lower()
    base_url = row.get("api_url") or (OPENROUTER_BASE_URL if slug == "openrouter" else "")
    if slug == "nous":
        base_url = base_url or get_cached_nous_inference_base_url() or DEFAULT_NOUS_INFERENCE_URL
    return dict(_known_days(base_url)) if base_url else {}


def tag_retiring_rows(provider_row: Any, model_ids: list, labels: list) -> list:
    """*labels* (one per id) with the retirement line appended to the rows that have a day."""
    row = provider_row if isinstance(provider_row, dict) else {}
    openrouter, days = str(row.get("slug") or "").lower() == "openrouter", row.get("retiring")
    if not isinstance(days, dict):  # built without pricing
        days = row_retirement_days(row, {})
    lines = [retirement_line(_day_for(days, mid, openrouter=openrouter)) for mid in model_ids]
    return [f"{label}  · {line}" if line else label for label, line in zip(labels, lines)]
