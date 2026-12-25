"""Retirement days that providers publish ahead of time in their live catalogs.

OpenRouter-schema ``/v1/models`` documents (OpenRouter, Nous Portal) carry ``expiration_date``
(``YYYY-MM-DD`` or null) per model. ``model_retirement`` is the static table of models already gone.
The value is a calendar day with no time zone, so it stays that string and is compared with the
user's own calendar day; it never becomes an instant. Display only: nothing here blocks or changes a
selection, because a provider may keep serving a model past its day.
"""

from __future__ import annotations

import re
from datetime import date
from typing import Any, Optional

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


def note_catalog(url: str, items: Any) -> None:
    """Remember the days in a ``/v1/models`` ``data`` array; a newer document replaces the older one."""
    if isinstance(items, list):
        _days_by_endpoint[_endpoint(url)] = {
            str(item.get("id")): day for item in items if (day := retirement_day(item))}


def known_retirement_day(model: str, base_url: str) -> Optional[str]:
    """The day the catalog at *base_url* gave *model*. Never fetches."""
    return _days_by_endpoint.get(_endpoint(base_url), {}).get(model)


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


def tag_retiring_rows(provider_row: Any, model_ids: list, labels: list) -> list:
    """*labels* (one per id) with the retirement line appended to the rows that have a day."""
    days = provider_row.get("retiring") if isinstance(provider_row, dict) else None
    if not isinstance(days, dict):
        return labels
    lines = [retirement_line(days.get(mid)) for mid in model_ids]
    return [f"{label}  · {line}" if line else label for label, line in zip(labels, lines)]
