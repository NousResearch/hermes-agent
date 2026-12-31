"""xAI Imagine storage: ``storage_options`` for generated media and the one-time storage notice.

Shared by the xAI image and video plugins; config lives under ``<section>.xai.storage``.
"""

from __future__ import annotations

import datetime
import uuid
from typing import Any, Optional


MAX_XAI_STORAGE_EXPIRES_AFTER_SECONDS = 30 * 24 * 60 * 60
SAFE_XAI_STORAGE_EXPIRES_AFTER_SECONDS = 2 * 24 * 60 * 60


def _dict_get(obj: Any, key: str) -> Any:
    return obj.get(key) if isinstance(obj, dict) else None


_TRUE_WORDS = {"1", "true", "yes", "on", "enabled"}
_FALSE_WORDS = {"0", "false", "no", "off", "disabled"}


def _coerce_bool(value: Any, default: bool) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str) and (normalized := value.strip().lower()) in _TRUE_WORDS | _FALSE_WORDS:
        return normalized in _TRUE_WORDS
    return default


def _coerce_expires_after(value: Any) -> Optional[int]:
    """Normalize an xAI storage TTL: int seconds, or None for permanent storage (omit on the wire)."""
    if value is None:
        return None
    if isinstance(value, str):
        value = value.strip().lower()
        if value in {"", "default", "none", "null", "never", "permanent", "forever", "0"}:
            return None
        try:
            value = int(value)
        except ValueError:
            return SAFE_XAI_STORAGE_EXPIRES_AFTER_SECONDS
    if not isinstance(value, (int, float)):
        return SAFE_XAI_STORAGE_EXPIRES_AFTER_SECONDS
    return None if int(value) <= 0 else min(int(value), MAX_XAI_STORAGE_EXPIRES_AFTER_SECONDS)


def read_xai_imagine_storage_config(section_name: str) -> dict[str, Any]:
    """Read ``<section_name>.xai.storage`` (``image_gen``/``video_gen``) -> {enabled, public_url, expires_after}.
    On by default so xAI returns permanent public URLs, not short-lived CDN ones; null TTL = permanent."""
    try:
        from hermes_cli.config import load_config
        storage = _dict_get(_dict_get(_dict_get(load_config(), section_name), "xai"), "storage")
    except Exception:
        storage = None
    storage = storage if isinstance(storage, dict) else {}
    return {
        "enabled": _coerce_bool(storage.get("enabled"), True),
        "public_url": _coerce_bool(storage.get("public_url"), True),
        "expires_after": _coerce_expires_after(storage.get("expires_after")),
    }


def build_xai_storage_options(
    section_name: str, *, filename_prefix: str, extension: str,
) -> Optional[dict[str, Any]]:
    """Return an xAI ``storage_options`` payload, or None when disabled."""
    cfg = read_xai_imagine_storage_config(section_name)
    if not cfg["enabled"]:
        return None
    ts = datetime.datetime.now(datetime.UTC).strftime("%Y%m%d-%H%M%S")
    filename = f"{filename_prefix}-{ts}-{uuid.uuid4().hex[:8]}.{extension.lstrip('.') or 'bin'}"
    payload: dict[str, Any] = {"filename": filename, "public_url": bool(cfg["public_url"])}
    if cfg["expires_after"] is not None:
        payload["expires_after"] = cfg["expires_after"]
    return payload


def xai_storage_notice_text(section_name: str) -> str:
    """User-facing notice for first xAI Imagine storage use."""
    cfg = read_xai_imagine_storage_config(section_name)
    if not cfg["enabled"]:
        return ""
    retention = "without an automatic expiry"
    if cfg["expires_after"] is not None:
        days = cfg["expires_after"] / (24 * 60 * 60)
        retention = f"for about {days:g} day{'s' if days != 1 else ''}"
    return (
        "xAI Imagine storage is enabled so generated media gets a reusable "
        f"public URL {retention}. xAI may bill for stored files and public URL "
        f"hosting. Disable this with `{section_name}.xai.storage.enabled: false` "
        "or set `expires_after` to change the retention."
    )


def maybe_mark_xai_storage_notice_seen(section_name: str) -> Optional[str]:
    """Return the storage notice once per Hermes home, then mark it seen."""
    notice = xai_storage_notice_text(section_name)
    if not notice:
        return None
    try:
        from hermes_constants import get_hermes_home
        marker_dir = get_hermes_home() / "state"
        marker_dir.mkdir(parents=True, exist_ok=True)
        marker = marker_dir / f"{section_name}_xai_storage_notice_seen"
        if marker.exists():
            return None
        marker.write_text(datetime.datetime.now(datetime.UTC).isoformat() + "\n", encoding="utf-8")
        return notice
    except Exception:
        return notice
